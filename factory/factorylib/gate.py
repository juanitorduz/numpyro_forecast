"""Decide whether a job's branch passes the repo's checks: the deterministic gate.

``factory/bin/gate`` starts `main`. The work is in four parts that can be
read one at a time: `run_child` starts one command in its own process group,
`read_verdict` reads what a project's model check wrote, `run_steps` runs the
steps that `USAGE` lists and returns one `Result`, and `headline` and
`checks_md` turn that result into text. Nothing in this module runs at import
time.
"""

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any, NoReturn

from factorylib.context import Factory, LinkedWorktreeError, use_callers_environment
from factorylib.scope import Scope, ScopeError, matches, read_scope

USAGE = """\
The deterministic gate: does the job's branch pass the repo's checks?

Usage:
  gate <job-id>            write round-N/checks.md and checks.log; exit 0 on PASS, 1 on FAIL
  gate <job-id> --check    same steps; print the verdict, the last 40 log lines and the
                           model checks; write nothing

The gate runs these in the job's worktree, in order, under one deadline of
config.json `checks_timeout_seconds`. It stops at the first step that fails,
except that step 7 always runs.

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
6. The model check, when `model_check_command` is set: the command runs with
   FACTORY_BASE set to the base ref and FACTORY_VERDICT set to a path that
   does not exist yet. It writes its verdict there as JSON, an object whose
   "checks" is a list of objects with "name", "required", "status" and,
   optionally, "value" and "threshold", and exits 0. The gate fails when the
   command fails, when the verdict is missing or invalid, and when a check
   with "required": true has the status "fail". The step is skipped when
   `model_check_skip` holds patterns and every changed file matches one.
7. Fail when the tree is dirty, and name the files. They stay in place.

The gate never runs a full test suite, and it computes none of the model checks itself."""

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

# Why the model check did not run on a branch. checks.md says it twice.
SKIPPED = "every changed file matches `model_check_skip`"
NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")


@dataclass(frozen=True)
class Check:
    """One check of the verdict that a project's model check wrote.

    Attributes
    ----------
    name : str
        What the project calls the check. The gate only copies it.
    required : bool
        True when a failure of this check fails the gate.
    passed : bool
        True for the status ``pass``, False for ``fail``.
    value : float or None
        The number the check measured, when the verdict gives one.
    threshold : float or None
        The number it was compared with, when the verdict gives one.
    """

    name: str
    required: bool
    passed: bool
    value: float | None
    threshold: float | None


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
    model : str
        ``off`` when no model check is configured, ``skipped`` when every
        changed file matches ``model_check_skip``, otherwise ``run``. With
        ``run``, `steps` says how the command ended.
    checks : list[Check]
        The checks of the verdict, in its order. Empty unless the command
        exited 0 and wrote a verdict the gate can use.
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
    model: str = "off"
    checks: list[Check] = field(default_factory=list)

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


def finite(value: object) -> bool:
    """Tell whether a JSON value is absent or a finite number. ``true`` is not a number."""
    # A comparison, not math.isfinite: that raises on an integer too large for a float.
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)
                             and -sys.float_info.max <= value <= sys.float_info.max)


# The fields of one check in a verdict: the key, the test of its value, and what a refusal says it must be.
FIELDS: tuple[tuple[str, Callable[[object], bool], str], ...] = (
    ("name", lambda v: isinstance(v, str) and NAME.fullmatch(v) is not None, "1 to 64 letters, digits, `_`, `.` or `-`"),
    ("required", lambda v: isinstance(v, bool), "true or false"),
    ("status", lambda v: v in ("pass", "fail"), '"pass" or "fail"'),
    ("value", finite, "a finite number"),
    ("threshold", finite, "a finite number"),
)


def read_verdict(path: Path) -> list[Check]:
    """Read the verdict a model check wrote, and refuse one the gate cannot use.

    A verdict is a JSON object whose ``checks`` is a non-empty list of
    objects. Each has ``name``, ``required`` and ``status``, and may have
    ``value`` and ``threshold``. Other keys are ignored. A refusal never
    quotes the verdict, and a name is a short run of plain characters, so
    whatever the gate copies from a verdict is safe to post on GitHub.

    Parameters
    ----------
    path : Path
        Where the command was told to write, the value of ``FACTORY_VERDICT``.

    Returns
    -------
    list[Check]
        The checks, in the order of the verdict.

    Raises
    ------
    ValueError
        With the reason: there is no file, it cannot be read as JSON, or it
        does not have the form above.
    """
    if not path.is_file():
        raise ValueError("the command wrote no verdict to $FACTORY_VERDICT")
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        raise ValueError("the verdict could not be read as JSON") from None
    items = data.get("checks") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("the verdict needs a non-empty `checks` list")
    for place, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"check {place} is not an object")
        for key, valid, must_be in FIELDS:
            if not valid(item.get(key)):
                raise ValueError(f"check {place}: `{key}` must be {must_be}")
    return [Check(c["name"], c["required"], c["status"] == "pass", c.get("value"), c.get("threshold"))
            for c in items]


def run_steps(factory: Factory, job_id: str, round: int, worktree: str,
              environ: Mapping[str, str]) -> Result:
    """Run the seven steps of the gate in the job's worktree.

    All children share one deadline. Steps 1 to 6 stop at the first problem,
    so a bad scope starts no test. Step 7, the dirty tree, always runs: hooks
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
        The environment that ``checks.sh``, the import check and the model
        check start from, each with its own variables added. The test command
        gets no environment of its own and inherits the one of the gate's
        process.

    Returns
    -------
    Result
        What the steps found. No file is written and no verdict is printed
        here.

    Raises
    ------
    SystemExit
        With code 2, through `git`, when git fails in the worktree, and
        through `die`, when a model check setting in ``config.json`` has the
        wrong type. Both print a message on stderr.
    """
    config = factory.config
    base = factory.base_ref
    test_command = shlex.split(config["test_command"])
    timeout = config["checks_timeout_seconds"]
    model_command = config.get("model_check_command")
    skip = config.get("model_check_skip") or []
    model_argv: list[str] = []
    if model_command:
        try:
            model_argv = shlex.split(model_command) if isinstance(model_command, str) else []
        except ValueError:
            pass  # a quote that never closes
        # A string for the patterns would be read letter by letter, and its `*` would match every file.
        if not (model_argv and isinstance(skip, list) and all(isinstance(pattern, str) for pattern in skip)):
            die("in factory/config.json, `model_check_command` must be a command or null "
                "and `model_check_skip` a list of patterns")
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
    model = "off"
    checks: list[Check] = []
    if model_argv and skip and all(matches(path, skip) for _, path in changed):
        model = "skipped"
        log.append(f"gate: model check skipped, {SKIPPED}\n")
    elif model_argv:
        model = "run"
        # A new folder: the verdict does not exist before the command writes it, and the folder is
        # removed afterwards. A file in it that cannot be removed is left there and does not stop the gate.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            verdict = Path(folder) / "verdict.json"
            step("model check", model_argv,
                 {**environ, "FACTORY_BASE": base, "FACTORY_VERDICT": str(verdict)})
            if steps.get("model check") == 0:
                try:
                    checks = read_verdict(verdict)
                except ValueError as e:
                    problems.append(f"model check: {e}")
        log.extend(f"gate: model check: {check_line(c)}\n" for c in checks)
        failed = [c.name for c in checks if c.required and not c.passed]
        if failed:
            problems.append("model check: required checks failed: " + ", ".join(failed))
    dirty = [line[3:] for line in git(worktree, "status", "--porcelain").splitlines()]
    if dirty:
        problems.append("uncommitted files after the checks, commit or remove them: "
                        + ", ".join(dirty))

    seconds = int(time.monotonic() - start)
    log.extend(f"gate: {p}\n" for p in problems)
    return Result(job_id, round, commit, seconds, config["package"], protected, scope, steps,
                  dirty, problems, "".join(log), model, checks)


def outcome(result: Result, name: str) -> str:
    """Say how the step called `name` ended: ``exit N``, ``timed out`` or ``not run``."""
    if name not in result.steps:
        return "not run"
    return "timed out" if result.steps[name] is None else f"exit {result.steps[name]}"


def last_lines(text: str, count: int) -> str:
    """Return the last `count` lines of `text`, without trailing blank lines."""
    return "\n".join(text.rstrip().splitlines()[-count:])


def check_line(check: Check) -> str:
    """Write one check as a line: its name, how it ended, and its numbers when it has them.

    The name is in backticks, so GitHub does not turn it into a link. A number
    keeps twelve significant digits, enough to show one that missed its
    threshold by little.
    """
    numbers = "".join(f", {label} {number:.12g}"
                      for label, number in (("value", check.value), ("threshold", check.threshold))
                      if number is not None)
    return (f"`{check.name}`: {'pass' if check.passed else 'fail'} "
            f"({'required' if check.required else 'optional'}){numbers}")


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
        Problems, Test scope and Log. With a model check configured, a line
        in the summary and the section Model checks before the log.
    """
    protected, problems, scope, dirty = result.protected, result.problems, result.scope, result.dirty
    # One more line per model check, so the checks do not push the commands' output out of the log part.
    count = TAIL + len(result.checks)
    tail = last_lines(result.log, count)
    summary = [
        f"Protected paths: {'changed: ' + ', '.join(protected) if protected else 'none changed'}",
        f"checks.sh: {outcome(result, 'checks.sh')}",
        "Import check: " + ("skipped, `package` is null" if result.package is None
                            else outcome(result, "import check")),
        f"Uncommitted files: {', '.join(dirty) if dirty else 'none'}",
        f"Commit {result.commit[:7]}, {result.seconds}s",
    ]
    model = ""
    if result.model != "off":
        skipped = result.model == "skipped"
        # After the import check, in the order the steps run.
        summary.insert(3, "Model check: " + (f"skipped, {SKIPPED}" if skipped else outcome(result, "model check")))
        lines = "\n".join(f"- {check_line(c)}" for c in result.checks) or "No verdict was read."
        model = f"## Model checks\n{f'Skipped: {SKIPPED}.' if skipped else lines}\n\n"
    return (
        f"GATE: {result.verdict}\nCOMMIT: {result.commit}\n\n"
        "## Summary\n" + "\n".join(f"- {s}" for s in summary) + "\n\n"
        "## Problems\n" + ("\n".join(f"- {p}" for p in problems) if problems else "None.") + "\n\n"
        "## Test scope\n"
        + ("\n".join(f"- `{line}`: {outcome(result, 'test command on ' + line)}" for line, _ in scope)
           if scope else "No tests run.")
        + f"\n\n{model}## Log\nLast {count} lines of checks.log:\n\n```\n{tail}\n```\n"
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
        True for ``--check``: print the verdict, the last lines of the log and
        the model checks, and write nothing. The builder uses it before it
        hands over.
    environ : Mapping[str, str]
        The environment that ``checks.sh``, the import check and the model
        check start from.

    Raises
    ------
    SystemExit
        With 0 on ``GATE: PASS``, 1 on ``GATE: FAIL``, and 2 when the gate
        refuses to run: no such job, a job in round 0, ``package`` still the
        placeholder, a model check setting of the wrong type, or git failing
        in the worktree. An error that is not caught, such as a missing config
        key or a missing round folder, is not a SystemExit: it ends in a
        traceback, which also exits 1.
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
        print(last_lines(result.log, CHECK_TAIL + len(result.checks)))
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
