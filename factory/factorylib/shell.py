"""Start a subprocess for the job code, and the refusal it raises.

Every git and ``gh`` command that ``factory/bin/job`` starts after its
start-up goes through a function with the signature of `run`. The command line
passes `run` itself; the tests pass a recorder, so they see each of these
commands and fake the ones that need a network.

The start-up is the exception, because it needs the real checkout: the
worktree guard in ``context`` starts git on its own, and ``commands.main``
looks the base repository up with `run` itself, whatever function it was
given.
"""

import subprocess
from pathlib import Path
from typing import Protocol


class Refused(Exception):
    """A step that must not go ahead.

    The message is the reason, in words the operator can act on. The command
    line prints it after ``job:`` and exits 1.
    """


class Run(Protocol):
    """The signature of `run`, for code that takes the function as an argument."""

    def __call__(self, cmd: list[str], cwd: str | Path, check: bool = True) -> subprocess.CompletedProcess[str]:
        """Run `cmd` in `cwd`; see `run`."""
        ...


def run(cmd: list[str], cwd: str | Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a command and capture its output as text.

    Parameters
    ----------
    cmd : list[str]
        The program and its arguments. No shell is involved.
    cwd : str or Path
        The folder to run in. It has no default: a git command means something
        else in the main checkout than in a job's worktree, so every caller
        says which one it wants.
    check : bool, default True
        Refuse when the command exits non-zero. Pass False for a command that
        may fail without harm, such as deleting a branch that is already gone.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The finished process, with ``stdout`` and ``stderr`` as text.

    Raises
    ------
    Refused
        If `cwd` or the program does not exist, whatever `check` says, or if
        `check` is true and the command exits non-zero.
    """
    try:
        res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    except FileNotFoundError as e:  # the worktree folder is gone, or git or gh is not installed
        raise Refused(f"`{' '.join(cmd)}` can't run: {e.filename} doesn't exist") from e
    if check and res.returncode != 0:
        raise Refused(f"`{' '.join(cmd)}` failed: {(res.stderr or res.stdout).strip()}")
    return res


def require(cond: object, msg: str) -> None:
    """Refuse unless a condition holds.

    Parameters
    ----------
    cond : object
        Anything; only its truth value is used.
    msg : str
        The reason to give when `cond` is false.

    Raises
    ------
    Refused
        If `cond` is false.
    """
    if not cond:
        raise Refused(msg)
