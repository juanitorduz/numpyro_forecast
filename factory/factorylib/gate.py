"""Decide whether a job's branch passes the repo's checks: the deterministic gate.

``factory/bin/gate`` starts `main`. The work is in three parts that can be
read one at a time: `run_child` starts one command in its own process group,
`run_steps` runs the steps that `USAGE` lists and returns one `Result`, and
`headline` and `checks_md` turn that result into text. Nothing in this module
runs at import time.
"""

import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any, NoReturn

from factorylib.context import Factory, LinkedWorktreeError, use_callers_environment
from factorylib.scope import Scope, ScopeError, matches, read_scope

USAGE = """\
The deterministic gate: does the job's branch pass the repo's checks?

Usage:
  gate <job-id>            write round-N/checks.md and checks.log; exit 0 on PASS, 1 on FAIL
  gate <job-id> --check    same steps; print the verdict and the last 40 log lines, write nothing

The gate runs these in the job's worktree, in order, under one deadline of
config.json `checks_timeout_seconds`. It stops at the first step that fails,
except that step 6 always runs.

1. Protected paths: fail when the branch adds, changes or deletes a file that
   matches `protected_paths` (fnmatch patterns, where `*` also matches `/`).
2. Test scope: read the fenced block under `## Test scope` in spec.md. A line
   holds files and the flags in `scope_flags`, each with one value. `none:` is
   refused when the branch changes a file that matches `code_patterns`.
3. The main checkout's factory/checks.sh, with FACTORY_BASE set to the base ref.
   A branch can't change the checks it is judged by.
4. Import check, for Python projects, unless `package` is null: `python` must
   import the package from the worktree.
5. `test_command` once per scope line, with the line's tokens appended. Any
   non-zero exit fails.
6. Fail when the tree is dirty, and name the files. They stay in place.

The gate never runs a full test suite."""

TAIL = 80
CHECK_TAIL = 40
IMPORT_CHECK = (
    "import importlib, os, sys\n"
    "m = importlib.import_module(sys.argv[1])\n"
    "f = os.path.realpath(getattr(m, '__file__', None) or list(m.__path__)[0])\n"
    "w = os.path.realpath(os.getcwd())\n"
    "sys.exit(0 if f.startswith(w + os.sep) else\n"
    "         sys.argv[1] + ' imports from ' + f + ', not from the worktree ' + w)\n"
)


@dataclass(frozen=True)
class Result:
    """What one run of the gate found.

    Attributes
    ----------
    job_id : str
        The job that was checked.
    round : int
        The build round of the job.
    commit : str
        The full hash of the commit that was checked.
    seconds : int
        How long the run took.
    package : str or None
        ``package`` from ``config.json``. None means the import check was
        skipped on purpose.
    protected : list[str]
        One ``<status> <path>`` entry per protected file the branch changed.
    scope : Scope
        The ``(line, tokens)`` pairs of the test scope. Empty when the scope
        is ``none:``, when it was refused, and when it was never read because
        a protected path changed.
    steps : dict[str, int | None]
        One entry per step name: the exit code of its child, or None for a
        timeout. A name that is missing did not run. Two equal scope lines
        have the same step name and share one entry, the later run.
    dirty : list[str]
        The files that ``git status`` lists after the checks.
    problems : list[str]
        Why the gate fails, in the order the steps found them. Empty on a
        pass.
    log : str
        The command and the output of every child, then one line per problem.
    """

    job_id: str
    round: int
    commit: str
    seconds: int
    package: str | None
    protected: list[str]
    scope: Scope
    steps: dict[str, int | None]
    dirty: list[str]
    problems: list[str]
    log: str

    @property
    def verdict(self) -> str:
        """``PASS`` when no step found a problem, otherwise ``FAIL``."""
        return "FAIL" if self.problems else "PASS"


def die(msg: str) -> NoReturn:
    """Print a message on stderr and exit 2: the gate could not run.

    Exit 1 means ``GATE: FAIL``, a verdict on the branch. It is also what
    Python gives an error the gate does not catch, such as a missing or broken
    ``config.json``, a missing key or a missing round folder; that case shows
    a traceback and no verdict.

    Parameters
    ----------
    msg : str
        What stopped the gate, without the ``gate:`` prefix.

    Raises
    ------
    SystemExit
        Always, with code 2.
    """
    print(f"gate: {msg}", file=sys.stderr)
    sys.exit(2)


def stop(signum: int, frame: FrameType | None) -> NoReturn:
    """Handle SIGTERM and SIGHUP: exit with 128 plus the signal number.

    Exiting, where the default action would end the process at once, lets
    `run_child` kill the group of the child that is running.

    Parameters
    ----------
    signum : int
        The signal number. The exit code is 128 plus this number, which is
        what a shell reports for a command that a signal ended.
    frame : FrameType or None
        The frame that was running. Not used.

    Raises
    ------
    SystemExit
        Always, with code ``128 + signum``.
    """
    sys.exit(128 + signum)  # unwinds through run_child(), whose finally kills the child's group


def git(worktree: str, *args: str) -> str:
    """Run git in the job's worktree, and stop the gate when it fails.

    Parameters
    ----------
    worktree : str
        The folder git runs in. When it is gone, the gate stops with a message
        that names it.
    *args : str
        The git subcommand and its arguments, without the leading ``git``. The
        message names them when git exits non-zero.

    Returns
    -------
    str
        What git printed on stdout.

    Raises
    ------
    SystemExit
        With code 2, through `die`, when git cannot be started in `worktree`
        or exits non-zero.
    """
    try:
        res = subprocess.run(["git", *args], cwd=worktree, capture_output=True, text=True)
    except OSError as e:
        die(f"cannot run git in the worktree {worktree}: {e.strerror}")
    if res.returncode != 0:
        die(f"`git {' '.join(args)}` failed: {res.stderr.strip()}")
    return res.stdout


def run_child(cmd: list[str], worktree: str, deadline: float, log: list[str],
              env: Mapping[str, str] | None = None) -> int | None:
    """Run one command in its own process group, under a deadline.

    The group is killed when the command ends, when the deadline passes, and
    when `stop` ends the gate. A harness that stops a long shell call then
    takes the tests down with it. A gate that is killed with SIGKILL gets no
    chance to do this.

    Parameters
    ----------
    cmd : list[str]
        The command. It is started without a shell.
    worktree : str
        The folder the command runs in.
    deadline : float
        The `time.monotonic` value after which the command is killed.
    log : list[str]
        Gets the command line and then everything the command printed.
    env : Mapping[str, str] or None
        The environment of the command. None, the default, inherits the
        environment of the gate's own process.

    Returns
    -------
    int or None
        The exit code, 127 when the command cannot be started, or None on a
        timeout.
    """
    log.append("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
    with tempfile.TemporaryFile() as out:
        try:
            proc = subprocess.Popen(cmd, cwd=worktree, env=env, stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:
            log.append(f"gate: cannot start: {e}\n")
            return 127
        try:
            code = proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            code = None
        finally:
            # shortcut: SIGKILL cannot be handled; a killed gate can leave the tests running.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass  # the whole group has already ended
            proc.wait()
        out.seek(0)
        log.append(out.read().decode(errors="replace") + "\n")
    return code


def run_steps(factory: Factory, job_id: str, round: int, worktree: str,
              environ: Mapping[str, str]) -> Result:
    """Run the six steps of the gate in the job's worktree.

    All children share one deadline. Steps 1 to 5 stop at the first problem,
    so a bad scope starts no test. Step 6, the dirty tree, always runs: hooks
    that rewrite files exit non-zero, and the builder needs the file names.

    Parameters
    ----------
    factory : Factory
        The factory that holds the job, its ``checks.sh`` and the config.
    job_id : str
        The job whose ``spec.md`` holds the test scope. It is also copied into
        the result.
    round : int
        The build round. It is only copied into the result, for the headline.
    worktree : str
        The folder that every git call and every child runs in.
    environ : Mapping[str, str]
        The environment that ``checks.sh`` and the import check start from,
        each with one variable added. The test command gets no environment of
        its own and inherits the one of the gate's process.

    Returns
    -------
    Result
        What the steps found. No file is written and no verdict is printed
        here.

    Raises
    ------
    SystemExit
        With code 2, through `git`, when git fails in the worktree. That path
        prints a message on stderr.
    """
    config = factory.config
    base = factory.base_ref
    test_command = shlex.split(config["test_command"])
    timeout = config["checks_timeout_seconds"]
    start = time.monotonic()
    deadline = start + timeout
    commit = git(worktree, "rev-parse", "HEAD").strip()
    # -z: git prints raw names; without it a name with a quote or a non-ASCII letter is quoted.
    parts = git(worktree, "diff", "-z", "--no-renames", "--name-status", f"{base}...HEAD").split("\0")
    changed = list(zip(parts[::2], parts[1::2], strict=False))  # parts ends with an empty string

    log: list[str] = []
    problems: list[str] = []  # why the gate fails
    steps: dict[str, int | None] = {}  # exit code, or None for a timeout, of every child that ran

    def step(name: str, cmd: list[str], env: Mapping[str, str] | None = None) -> None:
        """Run one child unless an earlier step failed, and record how it ended."""
        if problems:
            return
        code = run_child(cmd, worktree, deadline, log, env)
        steps[name] = code
        if code is None:
            problems.append(f"{name} timed out, the limit is {timeout}s for the whole gate")
        elif code != 0:
            problems.append(f"{name} failed with exit {code}")

    protected = [f"{status} {path}" for status, path in changed
                 if matches(path, config["protected_paths"])]
    if protected:
        problems.append("protected paths changed: " + ", ".join(protected))
    scope: Scope = []
    if not problems:
        try:
            scope = read_scope(factory.jobs / job_id / "spec.md", worktree, changed, config)
        except ScopeError as e:
            problems.append(f"test scope: {e}")
    step("checks.sh", ["bash", str(factory.root / "checks.sh")], {**environ, "FACTORY_BASE": base})
    if config["package"] is not None:
        # No bytecode: the import must not leave __pycache__ for the dirty-tree step to find.
        step("import check",
             [*shlex.split(config["python"]), "-c", IMPORT_CHECK, config["package"]],
             {**environ, "PYTHONDONTWRITEBYTECODE": "1"})
    for line, tokens in scope:
        step("test command on " + line, [*test_command, *tokens])
    dirty = [line[3:] for line in git(worktree, "status", "--porcelain").splitlines()]
    if dirty:
        problems.append("uncommitted files after the checks, commit or remove them: "
                        + ", ".join(dirty))

    seconds = int(time.monotonic() - start)
    log.extend(f"gate: {p}\n" for p in problems)
    return Result(job_id, round, commit, seconds, config["package"], protected, scope, steps,
                  dirty, problems, "".join(log))


def outcome(result: Result, name: str) -> str:
    """Say how the step called `name` ended: ``exit N``, ``timed out`` or ``not run``."""
    if name not in result.steps:
        return "not run"
    return "timed out" if result.steps[name] is None else f"exit {result.steps[name]}"


def last_lines(text: str, count: int) -> str:
    """Return the last `count` lines of `text`, without trailing blank lines."""
    return "\n".join(text.rstrip().splitlines()[-count:])


def headline(result: Result) -> str:
    """Write the verdict line: the verdict, the job and every problem.

    The gate prints it in both modes. With ``--check`` the last lines of the
    log follow it.

    Parameters
    ----------
    result : Result
        The run to report. Its `problems` decide the verdict and are listed in
        the order the steps found them.

    Returns
    -------
    str
        A line that starts with ``GATE: PASS`` or ``GATE: FAIL``.
    """
    return (f"GATE: {result.verdict} ({result.job_id} round {result.round}, {result.seconds}s"
            + ("; " + "; ".join(result.problems) if result.problems else "") + ")")


def checks_md(result: Result) -> str:
    """Write the text of ``round-N/checks.md``.

    The first two lines, ``GATE:`` and ``COMMIT:``, are what ``job`` reads
    before it lets a job move on from the gate.

    Parameters
    ----------
    result : Result
        The run to report. Every field is used except `job_id` and `round`,
        which the folder of the file already gives.

    Returns
    -------
    str
        The whole file: the two header lines, then the sections Summary,
        Problems, Test scope and Log.
    """
    protected, problems, scope, dirty = result.protected, result.problems, result.scope, result.dirty
    tail = last_lines(result.log, TAIL)
    summary = [
        f"Protected paths: {'changed: ' + ', '.join(protected) if protected else 'none changed'}",
        f"checks.sh: {outcome(result, 'checks.sh')}",
        "Import check: " + ("skipped, `package` is null" if result.package is None
                            else outcome(result, "import check")),
        f"Uncommitted files: {', '.join(dirty) if dirty else 'none'}",
        f"Commit {result.commit[:7]}, {result.seconds}s",
    ]
    return (
        f"GATE: {result.verdict}\nCOMMIT: {result.commit}\n\n"
        "## Summary\n" + "\n".join(f"- {s}" for s in summary) + "\n\n"
        "## Problems\n" + ("\n".join(f"- {p}" for p in problems) if problems else "None.") + "\n\n"
        "## Test scope\n"
        + ("\n".join(f"- `{line}`: {outcome(result, 'test command on ' + line)}" for line, _ in scope)
           if scope else "No tests run.")
        + f"\n\n## Log\nLast {TAIL} lines of checks.log:\n\n```\n{tail}\n```\n"
    )


def gate(factory: Factory, job_id: str, check: bool, environ: Mapping[str, str]) -> NoReturn:
    """Check one job and exit with the verdict.

    Parameters
    ----------
    factory : Factory
        Where the job store, ``checks.sh`` and the config are read from.
    job_id : str
        The folder name of the job under ``factory/jobs/``. A name that has no
        ``job.json`` is refused.
    check : bool
        True for ``--check``: print the verdict and the last lines of the log,
        and write nothing. The builder uses it before it hands over.
    environ : Mapping[str, str]
        The environment that ``checks.sh`` and the import check start from.

    Raises
    ------
    SystemExit
        With 0 on ``GATE: PASS``, 1 on ``GATE: FAIL``, and 2 when the gate
        refuses to run: no such job, a job in round 0, ``package`` still the
        placeholder, or git failing in the worktree. An error that is not
        caught, such as a missing config key or a missing round folder, is not
        a SystemExit: it ends in a traceback, which also exits 1.
    """
    job_dir = factory.jobs / job_id
    if not (job_dir / "job.json").is_file():
        die(f"no job {job_id}")
    job: dict[str, Any] = json.loads((job_dir / "job.json").read_text())
    worktree = job["worktree"]
    if job["round"] < 1:
        die(f"{job_id} hasn't started a build round")
    if factory.config["package"] == "__PACKAGE__":
        die("`package` in factory/config.json is still \"__PACKAGE__\". Set it to the import "
            "name of this project's package, or to null when there is none.")
    round_dir = job_dir / f"round-{job['round']}"
    result = run_steps(factory, job_id, job["round"], worktree, environ)
    if check:
        print(headline(result))
        print(last_lines(result.log, CHECK_TAIL))
        sys.exit(1 if result.problems else 0)
    (round_dir / "checks.log").write_text(result.log)
    (round_dir / "checks.md").write_text(checks_md(result))
    print(headline(result))
    sys.exit(1 if result.problems else 0)


def main(argv: list[str], script: Path) -> NoReturn:
    """Run the gate command line. It never returns.

    The order is fixed: take this script's own uv environment out of the way,
    load the factory, which refuses a copy in a linked worktree before the
    config is read, set the signal handlers, then read the arguments.

    Parameters
    ----------
    argv : list[str]
        The arguments after the program name.
    script : Path
        The entry point that was started, ``<repo>/factory/bin/gate``.

    Raises
    ------
    SystemExit
        Always. With 2 for a copy in a linked worktree and for arguments that
        are not ``<job-id>`` or ``<job-id> --check``, which prints `USAGE`.
        Otherwise with the code of `gate`.
    """
    use_callers_environment(os.environ, sys.prefix)
    try:
        factory = Factory.load(script)
    except LinkedWorktreeError as e:
        die(f"this copy is in a linked worktree. Run {e.main / 'factory' / 'bin' / 'gate'}")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    if len(argv) == 1 and not argv[0].startswith("-"):
        gate(factory, argv[0], check=False, environ=os.environ)
    elif len(argv) == 2 and not argv[0].startswith("-") and argv[1] == "--check":
        gate(factory, argv[0], check=True, environ=os.environ)
    else:
        die(USAGE)
