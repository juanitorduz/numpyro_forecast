"""The state machine of a job: which stage may follow which, and what a move does.

Every stage change goes through `advance`, which checks the files that justify
it and refuses anything else. GitHub side effects that belong to a move
(labels, comments, the push, the draft pull request) happen here too, so the
orchestrator never improvises them. `sync` fills in the fields of a job that
are read from its files.
"""

import re
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from factorylib.context import Factory
from factorylib.cost import cost_usd
from factorylib.github import GitHub, repo_slug
from factorylib.issue import write_issue_md
from factorylib.jobs import Job, JobStore, first_line, header, section
from factorylib.shell import Refused, Run, require

TRANSITIONS = {
    "intake": {"needs-info", "rejected", "spec"},
    "needs-info": {"intake", "rejected"},
    "spec": {"build"},
    "build": {"gate", "needs-human"},
    "gate": {"review", "build", "needs-human"},
    "review": {"build", "needs-human"},
    "needs-human": {"build", "rejected"},
}
TERMINAL = {"merged", "rejected"}
# Any unfinished job can move to merged once a person has merged its PR on
# GitHub, also mid-round, and to rejected through `job reject`.
WAITING = {"needs-info", "needs-human"}
# How many model checks a pull request body shows. A body has a size limit on GitHub.
PR_CHECKS = 50

type Note = tuple[str, int, str]  # a comment to post: "issue" or "pr", its number, the text


@dataclass(frozen=True)
class Session:
    """What one run of the command line works with.

    A function takes the whole session only when it may call git or ``gh``.
    One that only reads and writes the job's files takes the store, and the
    factory when it needs the config.

    Attributes
    ----------
    factory : Factory
        The paths and the configuration.
    store : JobStore
        The job folders and their locks.
    github : GitHub
        The client for every ``gh`` call.
    run : Run
        The function that starts every git command.
    """

    factory: Factory
    store: JobStore
    github: GitHub
    run: Run


def now() -> str:
    """Return the current time in UTC, as ``job.json`` stores it.

    Returns
    -------
    str
        The time to the second, such as ``2026-01-31T09:30:00Z``.
    """
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def running(jobs: Iterable[Job]) -> list[Job]:
    """Return the jobs that hold a concurrency slot: every job not finished or waiting.

    Parameters
    ----------
    jobs : Iterable[Job]
        The jobs to choose from, normally all of them.

    Returns
    -------
    list[Job]
        The jobs in ``intake``, ``spec``, ``build``, ``gate`` or ``review``,
        whether or not an agent is working on them right now.
    """
    return [j for j in jobs if j["stage"] not in TERMINAL | WAITING]


def require_slot(factory: Factory, store: JobStore, job_id: str | None) -> None:
    """Refuse unless a concurrency slot is free.

    Parameters
    ----------
    factory : Factory
        Its config gives ``concurrency``, the number of slots.
    store : JobStore
        Lists every job, so the running ones can be counted. This locks them
        all.
    job_id : str or None
        The job that wants the slot. It does not count against itself. None
        for a job that does not exist yet.

    Raises
    ------
    Refused
        If as many other jobs are running as ``concurrency`` allows. The
        message names them.
    """
    concurrency = factory.config["concurrency"]
    busy = [j["id"] for j in running(store.all()) if j["id"] != job_id]
    require(len(busy) < concurrency,
            f"concurrency {concurrency} reached; running: {', '.join(busy)}")


def reviewers(job: Job) -> list[str]:
    """Return the names of the job's reviewers.

    Parameters
    ----------
    job : Job
        A job that intake has accepted, so that ``agents`` is set.

    Returns
    -------
    list[str]
        Names such as ``code`` and ``modeling``. Each one has a role file
        ``reviewer-<name>.md`` and writes ``review-<name>.md``.
    """
    return list(job["agents"]["reviewers"])


# ---- Sync: fields derived from files ---------------------------------------


def sync(factory: Factory, store: JobStore, job: Job) -> Job:
    """Refresh the fields of a job that are read from its files.

    It makes no git or ``gh`` call and saves nothing.

    Parameters
    ----------
    factory : Factory
        Names the checkout whose Claude Code transcripts hold the job's cost,
        and its config gives the prices.
    store : JobStore
        Finds the job's folder and the folder of its current round.
    job : Job
        The job to change in place.

    Returns
    -------
    Job
        The same job, with these fields set:

        - ``intake``, when ``intake.md`` exists: its decision, whether it
          rescoped the issue, the risk, and the surfaces in lower case with
          ``none`` left out.
        - ``gate``, once a round has started: ``PASS`` or ``FAIL`` from the
          round's ``checks.md``, or None while the gate has not run.
        - ``reviews``, once the job has reached review: per reviewer ``PASS``
          or ``CHANGES`` from the first line of its review file, ``pending``
          when there is no file, ``invalid`` when the line is no verdict.
        - ``cost_usd``.
    """
    d = store.job_dir(job["id"])
    intake = d / "intake.md"
    if intake.exists():
        h = header(intake)
        job["intake"] = {
            "decision": h.get("DECISION"),
            "rescoped": h.get("RESCOPED") == "yes",
            "risk": h.get("RISK"),
            "surfaces": [x.strip().lower() for x in h.get("SURFACES", "").split(",")
                         if x.strip() and x.strip().lower() != "none"],
        }
    if job["round"]:
        rd = store.round_dir(job)
        gate = header(rd / "checks.md").get("GATE") if (rd / "checks.md").exists() else None
        job["gate"] = gate
        if job["agents"] and job["stage"] in {"review", "merged", "needs-human"}:
            job["reviews"] = {}
            for r in reviewers(job):
                line = first_line(rd / f"review-{r}.md")
                m = re.fullmatch(r"VERDICT:\s*(PASS|CHANGES)", line or "")
                job["reviews"][r] = m.group(1) if m else ("pending" if line is None else "invalid")
    job["cost_usd"] = cost_usd(d, factory.repo, factory.config["prices_usd_per_mtok"])
    return job


# ---- Transitions -----------------------------------------------------------


def escalate(store: JobStore, job: Job, why: str) -> None:
    """Write ``decision.md`` for a job that stops without finishing its reviews.

    Parameters
    ----------
    store : JobStore
        Finds the job's folder, where the file goes.
    job : Job
        The job that stops.
    why : str
        The reason, as markdown. `advance` posts it on GitHub, so it names no
        local path.
    """
    (store.job_dir(job["id"]) / "decision.md").write_text(f"ESCALATE\n\n## Why\n{why}\n")


def git(run: Run, job: Job, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run git in the job's worktree.

    Parameters
    ----------
    run : Run
        The function that starts the command.
    job : Job
        The job whose ``worktree`` is the folder to run in. That is where the
        job's branch is checked out.
    *args : str
        The git arguments, such as ``"status", "--porcelain"``.
    check : bool, default True
        Refuse when git exits non-zero. Pass False to look at the exit code
        instead.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The finished process, with ``stdout`` and ``stderr`` as text.

    Raises
    ------
    Refused
        If the worktree folder is gone, or if `check` is true and git fails.
    """
    return run(["git", *args], cwd=job["worktree"], check=check)


def check_reviews_done(store: JobStore, job: Job) -> None:
    """Refuse unless every reviewer of the round wrote a review with a verdict.

    Parameters
    ----------
    store : JobStore
        Finds the folder of the job's current round, where the reviews are.
    job : Job
        The job, synced just before, so that ``reviews`` holds what the review
        files say.

    Raises
    ------
    Refused
        If a review file is missing, with the names of the reviewers still to
        write one, or if the first line of a review is not ``VERDICT: PASS``
        or ``VERDICT: CHANGES``.
    """
    rd = store.round_dir(job)
    missing = [r for r in reviewers(job) if not (rd / f"review-{r}.md").exists()]
    require(not missing, f"round {job['round']} is missing reviews from: {', '.join(missing)}")
    bad = [r for r, v in job["reviews"].items() if v not in {"PASS", "CHANGES"}]
    require(not bad, f"first line isn't a verdict in review-{bad[0]}.md" if bad else "")


def next_round(store: JobStore, job: Job) -> None:
    """Start the job's next round: a new round folder, no gate result, no reviews.

    Parameters
    ----------
    store : JobStore
        Finds where the round folder goes. The folder may exist already, after
        a move that was refused later and is tried again.
    job : Job
        The job to change in place.
    """
    job["round"] += 1
    store.round_dir(job).mkdir(exist_ok=True)
    job["gate"] = None
    job["reviews"] = {}


def role_reviewers(roles: Path, surfaces: list[str]) -> list[str]:
    """Pick the reviewers of a job from the surfaces intake named.

    Parameters
    ----------
    roles : Path
        The folder of the role prompts, ``factory/roles/``. A surface is valid
        when this folder has a reviewer role for it.
    surfaces : list[str]
        The surfaces from ``intake.md``, in lower case.

    Returns
    -------
    list[str]
        ``code``, which every job gets, then each surface once, in the order
        given.

    Raises
    ------
    Refused
        If a surface has no ``reviewer-<surface>.md`` in `roles`. The message
        lists the role files that exist.
    """
    names = ["code"]
    for surface in surfaces:
        if not (roles / f"reviewer-{surface}.md").exists():
            have = sorted(p.name for p in roles.glob("reviewer-*.md"))
            raise Refused(f"intake.md names surface {surface!r}, but factory/roles/reviewer-{surface}.md doesn't exist. "
                          f"Reviewer role files: {', '.join(have) or 'none'}")
        if surface not in names:
            names.append(surface)
    return names


def open_pr(s: Session, job: Job, changes: list[str]) -> None:
    """End the review rounds: write the decision, push the branch, open or update the draft PR.

    The body of the pull request is ``pr.md``. When the project has a model
    check, the checks the gate read in this round follow it, at most
    `PR_CHECKS` of them, so the numbers a person reads come from the gate.

    Parameters
    ----------
    s : Session
        Gives the job's folder, the remotes and the base branch from the
        config, the function that pushes, and the client that lists, creates
        and edits the pull request.
    job : Job
        The job, with its reviews. Its ``pr`` and ``pr_url`` are set.
    changes : list[str]
        The reviewers that still ask for changes. Empty means the decision is
        ``READY``, anything else ``ESCALATE``.

    Raises
    ------
    Refused
        If the push fails or a ``gh`` call fails. ``decision.md`` is written
        by then, and the branch may be pushed; the next try does both again.
    """
    config = s.factory.config
    d = s.store.job_dir(job["id"])
    lines = [f"- {r}: {v}, round {job['round']}" for r, v in job["reviews"].items()]
    (d / "decision.md").write_text(("ESCALATE" if changes else "READY") + "\n\n" + "\n".join(lines) + "\n")
    git(s.run, job, "push", config["push_remote"], job["branch"])
    body = (f"{'Part of' if job['intake']['rescoped'] else 'Closes'} #{job['issue']}\n\n"
            f"{(d / 'pr.md').read_text().strip()}\n")
    # Only with a command: without one the gate writes no such section, and the same heading
    # in the log part of checks.md would be text that the branch printed.
    if config.get("model_check_command"):
        checks_md = s.store.round_dir(job) / "checks.md"
        checks = (section(checks_md, "Model checks") or "").splitlines()
        more = [f"- and {len(checks) - PR_CHECKS} more"] if len(checks) > PR_CHECKS else []
        if checks:
            body += (f"\n## Model checks (gate, commit {header(checks_md)['COMMIT'][:7]})\n\n"
                     + "\n".join(checks[:PR_CHECKS] + more) + "\n")
    # Look before creating: a crash after `gh pr create` leaves a PR that job.json doesn't know.
    prs = s.github.open_prs(job["branch"])
    if prs:
        job["pr"], job["pr_url"] = prs[0]["number"], prs[0]["url"]
        s.github.edit_pr(job["pr"], body)
    else:
        h1 = re.search(r"^# (.+)$", (d / "spec.md").read_text(), re.M)
        push_slug = repo_slug(config["push_remote"], s.factory.repo, s.run)
        head = job["branch"] if push_slug == s.github.repo else f"{push_slug.split('/')[0]}:{job['branch']}"
        url = s.github.create_pr(head, config["base_branch"], h1.group(1).strip() if h1 else job["title"], body)
        job["pr"], job["pr_url"] = int(url.rstrip("/").rsplit("/", 1)[1]), url


def _merged(s: Session, job: Job) -> None:
    """Close out a job whose pull request a person merged on GitHub.

    Refuses unless the job has a pull request and GitHub reports it as merged.
    """
    labels, config = s.factory.config["labels"], s.factory.config
    require(job["pr"] and s.github.pr_state(job["pr"]) == "MERGED", "the PR isn't merged")
    if job["stage"] == "needs-human":
        s.github.label("issue", job["issue"], remove=labels["needs_human"])
    # GitHub may already have deleted the branch.
    s.run(["git", "push", config["push_remote"], "--delete", job["branch"]], cwd=s.factory.repo, check=False)


def _rejected(s: Session, job: Job) -> Note:
    """Reject a job on the operator's word, from any unfinished stage.

    Refuses unless ``rejection.md`` exists, which only `job reject` writes, and
    when the job's pull request cannot be closed, for example because a person
    merged it.

    Returns
    -------
    Note
        The comment that gives the operator's reason on the issue.
    """
    labels, config = s.factory.config["labels"], s.factory.config
    d = s.store.job_dir(job["id"])
    old = job["stage"]
    require((d / "rejection.md").exists(), "use `job reject` to reject a job")
    reason = (d / "rejection.md").read_text().split("\n", 1)[1].strip()
    if job["pr"]:
        s.github.close_pr(job["pr"])
    status = {"needs-info": labels["needs_info"], "needs-human": labels["needs_human"]}.get(old)
    s.github.label("issue", job["issue"], remove=",".join(filter(None, [labels["queue"], status])))
    s.run(["git", "push", config["push_remote"], "--delete", job["branch"]], cwd=s.factory.repo, check=False)
    return ("issue", job["issue"], f"### Factory: rejected\n\n{reason}")


def _leave_intake(s: Session, job: Job, stage: str) -> Note:
    """Act on intake's decision: accept into spec, ask for information, or reject.

    Refuses when ``intake.md`` does not carry the decision that `stage` needs,
    and on an accept when intake named a surface that has no reviewer role.

    Returns
    -------
    Note
        The comment that posts intake's text on the issue.
    """
    labels = s.factory.config["labels"]
    d = s.store.job_dir(job["id"])
    decision = header(d / "intake.md").get("DECISION") if (d / "intake.md").exists() else None
    want = {"needs-info": "NEEDS-INFO", "rejected": "REJECT", "spec": "ACCEPT"}[stage]
    require(decision == want, f"intake.md says DECISION: {decision}, not {want}")
    title = f"### Factory intake: {decision}"
    if stage == "spec":
        i = job["intake"]
        job["agents"] = {"reviewers": role_reviewers(s.factory.root / "roles", i["surfaces"])}
        title += f" (risk {i['risk']}, surfaces: {', '.join(i['surfaces']) or 'none'})"
    elif stage == "needs-info":
        s.github.label("issue", job["issue"], add=labels["needs_info"])
    else:
        s.github.label("issue", job["issue"], remove=labels["queue"])
    intake_body = "\n".join((d / "intake.md").read_text().split("\n\n", 1)[1:]).strip()
    return ("issue", job["issue"], f"{title}\n\n{intake_body}")


def _leave_needs_info(s: Session, job: Job, stage: str) -> None:
    """Send an answered job back to intake, with a fresh ``issue.md``.

    Refuses when no concurrency slot is free: a job in ``needs-info`` holds
    none, and one in ``intake`` does.
    """
    labels = s.factory.config["labels"]
    d = s.store.job_dir(job["id"])
    require_slot(s.factory, s.store, job["id"])
    write_issue_md(s.github, job["issue"], d / "issue.md")
    s.github.label("issue", job["issue"], remove=labels["needs_info"])
    # The rename comes last: a failed gh call above leaves the job as it was.
    if (d / "intake.md").exists():
        k = len(list(d.glob("intake-*.md"))) + 1
        (d / "intake.md").rename(d / f"intake-{k}.md")
    job["intake"] = None


def _leave_spec(s: Session, job: Job, stage: str) -> None:
    """Start the first round.

    Refuses while ``spec.md`` does not exist.
    """
    require((s.store.job_dir(job["id"]) / "spec.md").exists(), "spec.md doesn't exist")
    next_round(s.store, job)


def _leave_build(s: Session, job: Job, stage: str) -> None:
    """Hand a finished build to the gate, or escalate a blocked one.

    Refuses the gate unless ``build.md`` starts with ``STATUS: READY``,
    ``pr.md`` exists, the worktree is clean and the branch has commits on top
    of the base. Refuses the escalation unless ``build.md`` starts with
    ``STATUS: BLOCKED``.
    """
    d = s.store.job_dir(job["id"])
    base_ref = s.factory.base_ref
    if stage == "gate":
        status = first_line(d / "build.md")
        require(status == "STATUS: READY", f"build.md starts with {status!r}, not STATUS: READY")
        require((d / "pr.md").exists(), "pr.md doesn't exist")  # asked for here, so the builder can still write it
        require(not git(s.run, job, "status", "--porcelain").stdout.strip(), "the worktree has uncommitted changes")
        require(int(git(s.run, job, "rev-list", "--count", f"{base_ref}..HEAD").stdout) > 0,
                f"{job['branch']} has no commits on top of {base_ref}")
    else:  # → needs-human
        status = first_line(d / "build.md")
        require(status == "STATUS: BLOCKED", f"build.md starts with {status!r}, not STATUS: BLOCKED")
        escalate(s.store, job, "The builder is blocked:\n\n" + (section(d / "build.md", "Blocked") or "(no Blocked section)"))


def _leave_gate(s: Session, job: Job, stage: str) -> None:
    """Act on the gate's verdict: review, another build round, or escalate.

    Refuses unless ``checks.md`` exists and was written for the worktree's
    HEAD, and unless its verdict fits `stage`: ``PASS`` for review; ``FAIL``
    for build while rounds remain, and for needs-human in the last round.
    """
    checks = s.store.round_dir(job) / "checks.md"
    require(checks.exists(), f"run the gate first: factory/bin/gate {job['id']}")
    h = header(checks)
    require(h.get("COMMIT") == git(s.run, job, "rev-parse", "HEAD").stdout.strip(),
            "checks.md was written for another commit; run the gate again")
    if stage == "review":
        require(h.get("GATE") == "PASS", "the gate didn't pass")
        job["reviews"] = {r: "pending" for r in reviewers(job)}
    else:
        require(h.get("GATE") == "FAIL", "the gate passed")
        last = job["round"] >= job["round_limit"]
        require(last == (stage == "needs-human"),
                f"round {job['round']} of {job['round_limit']}: go to {'needs-human' if last else 'build'}")
        if last:
            escalate(s.store, job, f"The gate failed in round {job['round']}, the last allowed round.")
        else:
            next_round(s.store, job)


def _leave_review(s: Session, job: Job, stage: str) -> Note | None:
    """Act on the reviews: another build round, or the draft pull request.

    Refuses while a review is missing or has no verdict. Refuses build when
    every review passed or no round is left, and needs-human while a review
    asks for changes and rounds remain, or while ``pr.md`` does not exist.

    Returns
    -------
    Note or None
        The comment for the pull request: that it is not ready, when a review
        still asks for changes, or that all reviews pass now, when its last
        factory comment said it was not ready. None in every other case.
    """
    note: Note | None = None
    check_reviews_done(s.store, job)
    changes = [r for r, v in job["reviews"].items() if v == "CHANGES"]
    last = job["round"] >= job["round_limit"]
    if stage == "build":
        require(changes, "every review passed: go to needs-human")
        require(not last, f"round {job['round']} of {job['round_limit']}: go to needs-human")
        next_round(s.store, job)
    else:
        require(not changes or last, f"round {job['round']} of {job['round_limit']}: go to build")
        require((s.store.job_dir(job["id"]) / "pr.md").exists(), "pr.md doesn't exist")
        open_pr(s, job, changes)
        if changes:
            note = ("pr", job["pr"], f"Draft, not ready: the {', '.join(changes)} review still asks for changes.")
        elif job.get("pr_says_not_ready"):
            note = ("pr", job["pr"], "All reviews pass now.")
        job["pr_says_not_ready"] = bool(changes)
    return note


def _leave_needs_human(s: Session, job: Job, stage: str) -> None:
    """Send a job back to the builder with the operator's feedback and fresh rounds.

    Refuses unless a feedback file is newer than ``decision.md``, which only
    `job feedback` brings about.
    """
    d = s.store.job_dir(job["id"])
    newest = max(d.glob("feedback-*.md"), key=lambda p: p.stat().st_mtime, default=None)
    require(newest and newest.stat().st_mtime > (d / "decision.md").stat().st_mtime,
            "use `job feedback` to send a job back to the builder")
    job["round_limit"] = job["round"] + s.factory.config["max_rounds"]
    next_round(s.store, job)
    s.github.label("issue", job["issue"], remove=s.factory.config["labels"]["needs_human"])


# What leaving each stage does. Every function takes the session, the job and
# the stage to move to, and returns the comment to post, if any.
_LEAVE: dict[str, Callable[[Session, Job, str], Note | None]] = {
    "intake": _leave_intake,
    "needs-info": _leave_needs_info,
    "spec": _leave_spec,
    "build": _leave_build,
    "gate": _leave_gate,
    "review": _leave_review,
    "needs-human": _leave_needs_human,
}


def advance(s: Session, job: Job, stage: str) -> Job:
    """Move a job to another stage, with everything the move does on GitHub.

    Parameters
    ----------
    s : Session
        Gives the job's files, the labels, remotes and limits from the config,
        the client for the labels, comments and the pull request, and the
        function that starts git.
    job : Job
        The job, synced just before. It is changed in place and not saved.
    stage : str
        The stage to move to.

    Returns
    -------
    Job
        The same job in its new stage, for the caller to save.

    Raises
    ------
    Refused
        If the move is not legal, if the job's files do not justify it, or if
        a git or ``gh`` call fails. ``job.json`` is not written. The calls
        already made are safe to repeat and no comment has gone out, so the
        move can be tried again. Other files of the job may be written by
        then and `job` may be half changed: do not save it after a refusal.
    """
    old = job["stage"]
    require(stage in TRANSITIONS.get(old, set()) or (stage in TERMINAL and old not in TERMINAL),
            f"{job['id']}: {old} → {stage} is not a legal transition")
    # job.json sits in a folder every agent can write to, and this script
    # pushes and deletes the branch it names.
    require(job["branch"].startswith("factory/") and job["branch"] != s.factory.config["base_branch"],
            "job.json names a branch that is not a job branch")
    labels = s.factory.config["labels"]
    d = s.store.job_dir(job["id"])
    # A comment can't be repeated safely. Each move runs the calls that can be
    # (labels, PR close, push, PR create or edit) first and posts its comment
    # last, so a failed call never leaves a second comment on the next try.
    note: Note | None = None

    if stage == "merged":
        _merged(s, job)
    elif stage == "rejected" and (old != "intake" or (d / "rejection.md").exists()):
        note = _rejected(s, job)
    else:
        note = _LEAVE[old](s, job, stage)

    if stage == "needs-human":
        s.github.label("issue", job["issue"], add=labels["needs_human"])
        if old != "review":  # blocked, or the gate failed: no push, the decision goes where people already look
            body = f"### Factory: needs a human\n\n{(d / 'decision.md').read_text().split(chr(10), 1)[1].strip()}"
            note = ("pr", job["pr"], body) if job["pr"] else ("issue", job["issue"], body)

    if stage in TERMINAL and Path(job["worktree"]).exists():
        s.run(["git", "worktree", "remove", "--force", job["worktree"]], cwd=s.factory.repo)
        s.run(["git", "branch", "-D", job["branch"]], cwd=s.factory.repo, check=False)

    if note:
        s.github.comment(*note)

    job["stage"] = stage
    job["ended"] = now() if stage in TERMINAL | WAITING else None
    return job
