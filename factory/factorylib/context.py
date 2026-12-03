"""Where a factory lives, how it is configured, and whether this copy may run.

Each entry point builds one `Factory` in its ``main`` and passes it on. Nothing
in this module runs at import time.
"""

import json
import os
import subprocess
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self


class LinkedWorktreeError(Exception):
    """The copy that was started is in a linked worktree and must not run.

    A job worktree can hold its own copy of ``factory/``, with an empty job
    store. Only the main checkout's copy has the jobs.

    Parameters
    ----------
    main : Path
        The main checkout, whose copy must be used instead.
    """

    def __init__(self, main: Path) -> None:
        super().__init__(f"this copy is in a linked worktree of {main}")
        self.main = main


def main_checkout(repo: Path) -> Path | None:
    """Find the main checkout of the repository that `repo` belongs to.

    Parameters
    ----------
    repo : Path
        A checkout: the main one or a linked worktree.

    Returns
    -------
    Path or None
        The folder that holds the shared ``.git`` directory, or None when git
        cannot tell, for example outside a repository.
    """
    res = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=repo, capture_output=True, text=True,
    )
    common = res.stdout.strip()
    if res.returncode != 0 or not common:
        return None
    return Path(common).parent.resolve()


@dataclass(frozen=True)
class Factory:
    """One installed factory: its checkout and its configuration.

    Attributes
    ----------
    repo : Path
        The checkout that holds this copy of ``factory/``.
    main : Path
        The folder that holds the repository's shared ``.git``, normally the
        same as `repo`. It is another folder when `repo` is a linked worktree
        or a subfolder of the repository; `Factory.load` only allows that
        when the other folder has no ``factory/`` of its own.
    config : dict[str, Any]
        The content of ``factory/config.json``.
    """

    repo: Path
    main: Path
    config: dict[str, Any]

    @classmethod
    def load(cls, script: Path) -> Self:
        """Build the factory that an entry point belongs to.

        Parameters
        ----------
        script : Path
            The entry point that was started, ``<repo>/factory/bin/<name>``.

        Returns
        -------
        Factory
            The factory of the checkout that holds `script`.

        Raises
        ------
        LinkedWorktreeError
            If `script` is outside the main checkout and the main checkout has
            a ``factory/`` folder. That folder is the test, not the files in
            it: its ``jobs/`` subfolder is ignored by git and outlives a
            branch switch, so the folder stays once the factory has run there.
            The config is not read before this check.
        """
        repo = script.resolve().parents[2]
        main = main_checkout(repo) or repo
        if main != repo and (main / "factory").is_dir():
            raise LinkedWorktreeError(main)
        return cls(repo, main, json.loads((repo / "factory" / "config.json").read_text()))

    @property
    def root(self) -> Path:
        """The ``factory/`` folder of this checkout."""
        return self.repo / "factory"

    @property
    def jobs(self) -> Path:
        """The job store, ``factory/jobs/``."""
        return self.root / "jobs"

    @property
    def base_ref(self) -> str:
        """The remote-tracking ref every job branch starts from."""
        return f"{self.config['base_remote']}/{self.config['base_branch']}"


def use_callers_environment(environ: MutableMapping[str, str], prefix: str) -> None:
    """Take this script's own uv environment out of an environment.

    ``uv run --script`` sets ``VIRTUAL_ENV`` to the script's environment and
    puts its ``bin`` first on ``PATH``. Git hooks and the project's commands
    are children of the script and must see the caller's environment instead.
    An environment that names another virtual environment is left alone.

    Parameters
    ----------
    environ : MutableMapping[str, str]
        The environment to change in place, normally ``os.environ``.
    prefix : str
        The prefix of the running interpreter, normally ``sys.prefix``.
    """
    venv = environ.get("VIRTUAL_ENV")
    if not venv or os.path.realpath(venv) != os.path.realpath(prefix):
        return
    del environ["VIRTUAL_ENV"]
    own_bin = os.path.join(prefix, "bin")
    environ["PATH"] = os.pathsep.join(p for p in environ["PATH"].split(os.pathsep) if p != own_bin)
