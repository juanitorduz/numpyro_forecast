"""The ``job`` command line: one function per command, and `main`.

``factory/bin/job`` is the only writer of ``factory/jobs/<job-id>/job.json``
and the only code that talks to GitHub for the factory. It never marks a pull
request ready and never lands one.

A command function raises `Refused` when it cannot go ahead. Only `main`
prints the reason and sets the exit code.
"""

import os
import re
import shutil
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

from factorylib import shell
from factorylib.context import Factory, LinkedWorktreeError, use_callers_environment
from factorylib.github import GitHub, Issue, repo_slug
from factorylib.issue import replied_since_question, write_issue_md
from factorylib.jobs import Job, JobStore
from factorylib.shell import Refused, Run
from factorylib.stages import TERMINAL, WAITING, Session, advance, git, now, require_slot, running, sync

# Printed by `--help` and after a bad command. Other tools and the prompts
# quote it, so it stays as it is, byte for byte.
USAGE = """\
The only writer of factory/jobs/<job-id>/job.json.

Every stage change goes through `advance`, which checks the files that justify
it and refuses anything else. GitHub side effects that belong to a transition
(labels, comments, the worktree, the push, the draft PR) happen here too, so
the orchestrator never improvises them. This script is the only code that
talks to GitHub for the factory. It never marks a PR ready and never lands one.

Usage:
  job queue                      what /factory run should do with each labeled issue assigned to you
  job create <issue>             new job and worktree for an open, labeled issue assigned to you; prints the job id
  job advance <job> <stage>      move a job to <stage>, or refuse
  job answer <job>               needs-info → intake, with your answer (stdin) posted on the issue
  job feedback <job>             needs-human → build, with your feedback (stdin) as feedback-<k>.md
  job reject <job>               any unfinished job → rejected, with your reason (stdin) as rejection.md
  job sync <job>                 refresh reviews, gate and cost from the job's files
  job summary [<job>...]         table of jobs: issue, stage, PR, cost, time
  job prune                      delete the worktrees and folders of merged jobs, so the dashboard no longer shows them

<job> is a job id (004-dark-mode) or an issue number (12)."""

type Row = tuple[str, int, str, str, str]  # a line of `job queue`: action, issue, job id, stage, note


def die(msg: str) -> NoReturn:
    """Print a message on stderr after ``job:`` and exit with code 1.

    Only `main` calls it, so that every other function can be called from a
    test without ending the process.

    Parameters
    ----------
    msg : str
        The reason the command did not go ahead.
    """
    print(f"job: {msg}", file=sys.stderr)
    sys.exit(1)


def slugify(title: str) -> str:
    """Make the readable part of a job id from an issue title.

    Parameters
    ----------
    title : str
        The issue title to shorten.

    Returns
    -------
    str
        The first four runs of ASCII letters and digits, in lower case, joined
        with dashes; ``issue`` when the title has none.
    """
    words = re.findall(r"[a-z0-9]+", title.lower())[:4]
    return "-".join(words) or "issue"


def create(s: Session, number: str) -> None:
    """Start a job for an issue: its folder, branch, worktree and ``issue.md``.

    Prints the new job id.

    Parameters
    ----------
    s : Session
        Gives the job store, the remotes and the worktree root from the
        config, the client that reads the issue, and the function that starts
        git in the main checkout.
    number : str
        The issue number, as digits.

    Raises
    ------
    Refused
        If the issue already has a job, no concurrency slot is free, the issue
        is not open, lacks the queue label or is not assigned to the operator,
        or if the base cannot be fetched or the worktree cannot be made. In
        the last two cases the job's empty folder stays, so the next try takes
        a new number.
    """
    config, labels, store = s.factory.config, s.factory.config["labels"], s.store
    existing = [j for j in store.all() if j["issue"] == int(number)]
    if existing:
        raise Refused(f"issue #{number} already has job {existing[0]['id']} ({existing[0]['stage']})")
    require_slot(s.factory, store, None)
    issue = s.github.fetch_issue(number)
    if issue["state"] != "OPEN":
        raise Refused(f"issue #{number} is {issue['state'].lower()}")
    if labels["queue"] not in {lab["name"] for lab in issue["labels"]}:
        raise Refused(f"issue #{number} isn't labeled {labels['queue']}")
    if s.github.operator() not in {a["login"] for a in issue["assignees"]}:
        raise Refused(f"issue #{number} isn't assigned to @{s.github.operator()}")
    store.root.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name.split("-")[0]) for p in store.root.iterdir() if p.name[:3].isdigit()]
    job_id = f"{max(numbers, default=0) + 1:03d}-{slugify(issue['title'])}"
    branch = f"factory/{job_id}"
    worktree = Path(config["worktree_root"]).expanduser() / f"{s.factory.main.name}-{job_id}"
    # The folder comes first: it takes the number, so a retry after a kill gets a new one.
    store.job_dir(job_id).mkdir()
    # The worktree exists before intake, so intake reads the base branch and
    # not whatever the main checkout has checked out.
    s.run(["git", "fetch", config["base_remote"], config["base_branch"]], cwd=s.factory.repo)
    worktree.parent.mkdir(parents=True, exist_ok=True)
    s.run(["git", "worktree", "add", "--no-track", "-b", branch, str(worktree), s.factory.base_ref],
          cwd=s.factory.repo)
    job = {
        "id": job_id, "issue": issue["number"], "title": issue["title"], "issue_url": issue["url"],
        "pr": None, "pr_url": None,
        "branch": branch,
        "worktree": str(worktree),
        "stage": "intake", "round": 0, "round_limit": config["max_rounds"],
        "intake": None, "agents": None, "gate": None, "reviews": {},
        "pr_says_not_ready": False,  # the PR's last factory comment is "Draft, not ready"
        "cost_usd": 0.0, "started": now(), "ended": None,
    }
    write_issue_md(s.github, job["issue"], store.job_dir(job_id) / "issue.md")
    store.save(job)
    print(job_id)


def queue_rows(issues: list[Issue], jobs: dict[int, Job], failed: dict[int, str],
               replied: Callable[[int], bool], concurrency: int, label: str) -> list[Row]:
    """Decide what ``/factory run`` should do with each issue and each job.

    Parameters
    ----------
    issues : list[Issue]
        The open issues that carry the queue label and are assigned to the
        operator, each with ``number`` and ``title``.
    jobs : dict[int, Job]
        Every job, by issue number.
    failed : dict[int, str]
        Per issue number, why the job's merged pull request could not be
        closed out. Such a job gets a ``skip`` row and no other.
    replied : Callable[[int], bool]
        Tells whether the author or the operator answered the factory's last
        question on an issue. It is called only for a job in ``needs-info``.
    concurrency : int
        How many jobs may run at once.
    label : str
        The queue label, for the note of a ``skip`` row.

    Returns
    -------
    list[Row]
        Rows in the order to start them: running jobs as ``resume``, then
        answered jobs and new issues, as ``resume`` and ``new`` while slots
        are free and ``hold`` after that, then ``wait`` and ``skip`` rows.
    """
    open_numbers = {i["number"] for i in issues}
    running_rows: list[Row] = []
    replied_rows: list[Row] = []
    new_rows: list[Row] = []
    other_rows: list[Row] = []
    for issue in sorted(issues, key=lambda i: i["number"]):
        n = issue["number"]
        j = jobs.get(n)
        if n in failed:
            continue
        if not j:
            new_rows.append(("new", n, "-", "-", issue["title"]))
        elif j["stage"] == "needs-info":
            if replied(n):
                replied_rows.append(("resume", n, j["id"], j["stage"], "author replied"))
            else:
                other_rows.append(("wait", n, j["id"], j["stage"], "waiting for the author"))
        elif j["stage"] == "needs-human":
            other_rows.append(("wait", n, j["id"], j["stage"],
                               f"review draft PR #{j['pr']}, mark it ready and merge it on GitHub, or give feedback"
                               if j["pr"] else "give feedback"))
        elif j["stage"] == "rejected":
            other_rows.append(("skip", n, j["id"], j["stage"], f"rejected; delete factory/jobs/{j['id']} to retry"))
        elif j["stage"] == "merged":
            other_rows.append(("skip", n, j["id"], j["stage"], "merged"))
        else:
            running_rows.append(("resume", n, j["id"], j["stage"], f"round {j['round']}"))
    for n, j in sorted(jobs.items()):
        if n in failed:
            other_rows.append(("skip", n, j["id"], j["stage"], f"can't check or close out PR #{j['pr']}: {failed[n]}"))
        elif n not in open_numbers and j["stage"] not in TERMINAL | WAITING:
            other_rows.append(("skip", n, j["id"], j["stage"],
                               f"issue is closed, unassigned or no longer labeled {label}: "
                               f"fix the issue, or reject the job with `job reject`"))
    # Jobs already in a running stage hold a slot whether or not an agent is on them.
    slots = concurrency - len(running(jobs.values()))
    rows = list(running_rows)
    for row in replied_rows + new_rows:
        if slots > 0:
            rows.append(row)
            slots -= 1
        else:
            rows.append(("hold", row[1], row[2], row[3], f"concurrency {concurrency} reached"))
    return rows + other_rows


def queue(s: Session) -> None:
    """Print one tab-separated row per issue and job, in the order to start them.

    ``resume`` and ``new`` rows fit in the concurrency slots; the rest show as
    ``hold`` until a running job finishes. Before that, every job whose pull
    request was merged on GitHub moves to ``merged``.

    Parameters
    ----------
    s : Session
        Gives every job, the queue label and ``concurrency`` from the config,
        the client that lists the issues and reads pull request states, and
        what `advance` needs to close out a merged job.

    Raises
    ------
    Refused
        If the issues cannot be listed, or an issue of a job in ``needs-info``
        cannot be read. A failure while closing out one merged job is not
        raised: that job gets a ``skip`` row with the reason.
    """
    config = s.factory.config
    jobs = {j["issue"]: j for j in s.store.all()}
    # A job is done once its PR is merged on GitHub, which also closes the issue.
    # A failure here is one job's problem: it gets a `skip` row and the rest still print.
    failed = {}
    for j in jobs.values():
        if j["stage"] not in TERMINAL and j["pr"]:
            try:
                if s.github.pr_state(j["pr"]) == "MERGED":
                    s.store.save(advance(s, sync(s.factory, s.store, j), "merged"))
            except Refused as e:
                failed[j["issue"]] = " ".join(str(e).split())
    issues = s.github.queued_issues(config["labels"]["queue"])
    rows = queue_rows(issues, jobs, failed,
                      lambda n: replied_since_question(s.github.fetch_issue(n), s.github.operator),
                      config["concurrency"], config["labels"]["queue"])
    for row in rows:
        print("\t".join(str(c) for c in row))


def feedback(s: Session, job: Job, text: str) -> None:
    """Send a ``needs-human`` job back to the builder with the operator's feedback.

    Writes ``feedback-<k>.md`` and moves the job to ``build``.

    Parameters
    ----------
    s : Session
        Gives the job's folder, the push remote from the config, the function
        that pulls in the job's worktree, and what `advance` needs.
    job : Job
        The job to send back, as loaded.
    text : str
        The feedback, as read from stdin. It goes into the file for the
        builder and is not posted on GitHub.

    Raises
    ------
    Refused
        If the job is not in ``needs-human`` or the text is empty. If the job
        has a pull request and the worktree cannot be fast-forwarded to its
        branch: no feedback file is written then, because the builder would
        start from the wrong commit. If `advance` refuses.
    """
    push_remote = s.factory.config["push_remote"]
    if job["stage"] != "needs-human":
        raise Refused(f"{job['id']} is in {job['stage']}, not needs-human")
    if not text.strip():
        raise Refused("no feedback on stdin")
    if job["pr"]:
        # The PR branch may hold commits a person pushed; the builder must start from them.
        pulled = git(s.run, job, "pull", "--ff-only", push_remote, job["branch"], check=False)
        if pulled.returncode != 0:
            raise Refused(f"{job['id']}: can't fast-forward {job['branch']} to {push_remote}/{job['branch']}. "
                          f"Make the worktree branch match the PR branch, then give the feedback again.\n"
                          f"{(pulled.stderr or pulled.stdout).strip()}")
    d = s.store.job_dir(job["id"])
    k = len(list(d.glob("feedback-*.md"))) + 1
    (d / f"feedback-{k}.md").write_text(f"# Feedback {k}\n\nFrom @{s.github.operator()} after the job escalated.\n\n{text.strip()}\n")
    s.store.save(advance(s, sync(s.factory, s.store, job), "build"))
    print(f"{job['id']}: feedback-{k}.md, round {job['round']}")


def reject(s: Session, job: Job, text: str) -> None:
    """Reject an unfinished job with the operator's reason.

    Writes ``rejection.md`` and moves the job to ``rejected``.

    Parameters
    ----------
    s : Session
        Gives the job's folder, the client that names the operator, and what
        `advance` needs.
    job : Job
        The job to reject, as loaded. It may be in any unfinished stage, so a
        job whose issue was closed mid-build can give its slot back.
    text : str
        The reason, as read from stdin. `advance` posts it on the issue.

    Raises
    ------
    Refused
        If the job is already merged or rejected, the text is empty, or
        `advance` refuses. ``rejection.md`` stays after a refusal by
        `advance`.
    """
    if job["stage"] in TERMINAL:
        raise Refused(f"{job['id']} is already {job['stage']}")
    if not text.strip():
        raise Refused("no reason on stdin")
    (s.store.job_dir(job["id"]) / "rejection.md").write_text(f"REJECTED\n\nBy @{s.github.operator()} while the job was {job['stage']}.\n\n{text.strip()}\n")
    s.store.save(advance(s, sync(s.factory, s.store, job), "rejected"))
    print(f"{job['id']}: rejected")


def answer(s: Session, job: Job, text: str) -> None:
    """Post the operator's answer on the issue and send the job back to intake.

    Parameters
    ----------
    s : Session
        Gives the jobs and ``concurrency`` for the slot check, the client that
        posts the answer, and what `advance` needs.
    job : Job
        The job that waits for the answer, as loaded.
    text : str
        The answer, as read from stdin. It is posted without the factory
        marker.

    Raises
    ------
    Refused
        If the job is not in ``needs-info``, the text is empty, or no
        concurrency slot is free: nothing is posted in these cases. If the
        comment cannot be posted. If `advance` refuses: the answer is on the
        issue by then, so move the job with ``job advance <job> intake`` and
        do not answer again.
    """
    if job["stage"] != "needs-info":
        raise Refused(f"{job['id']} is in {job['stage']}, not needs-info")
    if not text.strip():
        raise Refused("no answer on stdin")
    # The slot is checked before the comment, so a refusal posts nothing.
    require_slot(s.factory, s.store, job["id"])
    # No marker: this is a person's reply, and intake reads it as one.
    s.github.reply(job["issue"], text.strip())
    s.store.save(advance(s, sync(s.factory, s.store, job), "intake"))
    print(f"{job['id']}: intake")


def elapsed(job: Job) -> str:
    """Return how long a job has taken.

    Parameters
    ----------
    job : Job
        The job. The time runs from ``started`` to ``ended``, or to now while
        ``ended`` is None.

    Returns
    -------
    str
        Whole minutes below an hour, such as ``42m``; hours and minutes from
        then on, such as ``1h05m``.
    """
    start = datetime.fromisoformat(job["started"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(job["ended"].replace("Z", "+00:00")) if job["ended"] else datetime.now(UTC)
    minutes = int((end - start).total_seconds() // 60)
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


def summary(factory: Factory, store: JobStore, args: list[str]) -> None:
    """Print a table of jobs: issue, stage, round, pull request, cost and time.

    It makes no git or ``gh`` call and saves nothing.

    Parameters
    ----------
    factory : Factory
        Passed to `sync`, which reads the cost with it.
    store : JobStore
        Finds the jobs to show.
    args : list[str]
        Job ids or issue numbers. Empty means every job.

    Raises
    ------
    Refused
        If an argument names no job.
    """
    jobs = [store.resolve(a) for a in args] if args else store.all()
    rows = [("job", "issue", "stage", "round", "pr", "cost", "time")]
    for j in jobs:
        sync(factory, store, j)  # for display only; the orchestrator owns the saved state
        rows.append((j["id"], f"#{j['issue']}", j["stage"], str(j["round"]),
                     f"#{j['pr']}" if j["pr"] else "-", f"${j['cost_usd']:.2f}", elapsed(j)))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip())
    print(f"total ${sum(j['cost_usd'] for j in jobs):.2f} (API-equivalent, factory agents only)")


def prune(s: Session) -> None:
    """Delete the worktree, local branch and folder of every merged job, and print its id.

    The move to ``merged`` already removes the worktree and the branch; prune
    removes any that are left, then the folder. It makes no ``gh`` call. The
    next job may reuse a pruned job's number, because `create` numbers from
    the folders.

    Parameters
    ----------
    s : Session
        Gives the jobs, the main checkout and the function that runs git.
    """
    for j in s.store.all():
        if j["stage"] != "merged":
            continue
        if Path(j["worktree"]).exists():
            s.run(["git", "worktree", "remove", "--force", j["worktree"]], cwd=s.factory.repo)
        if j["branch"].startswith("factory/"):
            s.run(["git", "branch", "-D", j["branch"]], cwd=s.factory.repo, check=False)
        shutil.rmtree(s.store.job_dir(j["id"]))
        print(f"{j['id']}: pruned")


def main(argv: list[str], script: Path, run: Run = shell.run) -> None:
    """Run one ``job`` command.

    The order of the start-up matters. The environment is cleaned first. The
    worktree guard runs before the config is read, because a copy in a linked
    worktree may have none worth reading. The base repository is looked up
    before the arguments, but a failure is only kept: ``--help`` must work in
    a checkout that has no such remote, and every other command then refuses.

    Parameters
    ----------
    argv : list[str]
        The arguments after the program name.
    script : Path
        The entry point that was started, ``<repo>/factory/bin/job``. It tells
        which checkout's factory to use.
    run : Run
        The function that starts every git and ``gh`` command after the
        start-up. The tests pass a recorder.
    """
    use_callers_environment(os.environ, sys.prefix)
    try:
        factory = Factory.load(script)
    except LinkedWorktreeError as e:
        die(f"this copy is in a linked worktree; run {e.main / 'factory' / 'bin' / 'job'}")
    # Every gh call targets the repo that holds the issues. Start-up needs the
    # real checkout, like the worktree guard in `Factory.load`, so this
    # look-up uses `shell.run`. `run` serves the commands after start-up.
    slug, no_base_repo = "", None
    try:
        slug = repo_slug(factory.config["base_remote"], factory.repo, shell.run)
        os.environ["GH_REPO"] = slug
    except Refused as e:
        no_base_repo = str(e)  # refuses every command but --help
    if not argv or argv[0] in {"-h", "--help"}:
        print(USAGE)
        return
    cmd, args = argv[0], argv[1:]
    if no_base_repo:
        die(no_base_repo)
    with JobStore(factory.jobs) as store:
        s = Session(factory, store, GitHub(run, factory.repo, slug), run)
        try:
            if cmd == "queue" and not args:
                queue(s)
            elif cmd == "create" and len(args) == 1 and args[0].isdigit():
                create(s, args[0])
            elif cmd == "advance" and len(args) == 2:
                job = advance(s, sync(factory, store, store.resolve(args[0])), args[1])
                store.save(sync(factory, store, job))
                print(f"{job['id']}: {job['stage']} (round {job['round']})")
            elif cmd == "answer" and len(args) == 1:
                answer(s, store.resolve(args[0]), sys.stdin.read())
            elif cmd == "feedback" and len(args) == 1:
                feedback(s, store.resolve(args[0]), sys.stdin.read())
            elif cmd == "reject" and len(args) == 1:
                reject(s, store.resolve(args[0]), sys.stdin.read())
            elif cmd == "sync" and len(args) == 1:
                job = sync(factory, store, store.resolve(args[0]))
                store.save(job)
                reviews = " ".join(f"{k}:{v}" for k, v in job["reviews"].items())
                print(f"{job['id']}: {job['stage']} round {job['round']} gate {job['gate'] or '-'} {reviews}".rstrip())
            elif cmd == "summary":
                summary(factory, store, args)
            elif cmd == "prune" and not args:
                prune(s)
            else:
                die(f"bad arguments: {' '.join(argv)}\n\n{USAGE}")
        except Refused as e:
            die(str(e))
