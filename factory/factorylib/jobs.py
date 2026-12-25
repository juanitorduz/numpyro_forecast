"""The job store: one folder per job under ``factory/jobs/``, and how to read it.

A job is the content of ``factory/jobs/<job-id>/job.json``. The agents write
the other files of the folder; `first_line`, `header` and `section` read the
parts of those files that the state machine acts on.
"""

import fcntl
import json
import re
from pathlib import Path
from typing import Any, Self, TextIO

from factorylib.shell import Refused

type Job = dict[str, Any]  # the content of job.json


class JobStore:
    """The job folders and the locks this process holds on them.

    Loading a job takes an exclusive lock on its folder and keeps it until the
    store is closed, so two commands never change one job at the same time.
    Use the store as a context manager: leaving the block releases every lock.

    Parameters
    ----------
    root : Path
        The folder that holds the job folders, ``factory/jobs/``. It may not
        exist yet.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self._locks: dict[str, TextIO] = {}

    def __enter__(self) -> Self:
        """Return the store itself."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Release every lock by closing its file."""
        for lock in self._locks.values():
            lock.close()
        self._locks.clear()

    def job_dir(self, job_id: str) -> Path:
        """Return the folder of a job, ``<root>/<job-id>``."""
        return self.root / job_id

    def round_dir(self, job: Job, n: int | None = None) -> Path:
        """Return the folder of one round of a job.

        Parameters
        ----------
        job : Job
            The job whose folder holds the rounds. Its ``round`` is the
            default for `n`.
        n : int or None
            The round number. None means the job's current round.

        Returns
        -------
        Path
            ``<job folder>/round-<n>``.
        """
        return self.job_dir(job["id"]) / f"round-{n or job['round']}"

    def load(self, job_id: str) -> Job:
        """Read a job and lock it until the store is closed.

        Parameters
        ----------
        job_id : str
            The name of the job's folder.

        Returns
        -------
        Job
            The content of the job's ``job.json``.

        Raises
        ------
        Refused
            If the job has no ``job.json``, or its ``job.json`` does not carry
            the folder's name as its id.
        """
        path = self.job_dir(job_id) / "job.json"
        if not path.exists():
            raise Refused(f"no job {job_id}")
        if job_id not in self._locks:
            self._locks[job_id] = open(self.job_dir(job_id) / ".lock", "w")
            fcntl.flock(self._locks[job_id], fcntl.LOCK_EX)
        job = json.loads(path.read_text())
        # Every command finds a job's folder by this id, and `prune` deletes it.
        if job.get("id") != job_id:
            raise Refused(f"{job_id}: job.json names the job {job.get('id')!r}")
        return job

    def save(self, job: Job) -> None:
        """Write a job's ``job.json`` in one step.

        The text goes to a temporary file that then replaces the old one, so a
        reader such as the gate or the dashboard never sees half a file.

        Parameters
        ----------
        job : Job
            The job to write. Its ``id`` names the folder.
        """
        path = self.job_dir(job["id"]) / "job.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job, indent=2) + "\n")
        tmp.replace(path)

    def all(self) -> list[Job]:
        """Read and lock every job, in the order of the folder names.

        Returns
        -------
        list[Job]
            Every job that has a ``job.json``. A folder without one is a job
            whose creation did not finish; it is skipped.
        """
        if not self.root.exists():
            return []
        return [self.load(p.name) for p in sorted(self.root.iterdir()) if (p / "job.json").exists()]

    def resolve(self, arg: str) -> Job:
        """Find the job that a command-line argument names.

        Parameters
        ----------
        arg : str
            A job id such as ``004-dark-mode``, or an issue number such as
            ``12``.

        Returns
        -------
        Job
            The job, locked.

        Raises
        ------
        Refused
            If no job has that id or that issue number.
        """
        # Always through all(): two commands then take the job locks in the same order.
        jobs = self.all()
        if arg.isdigit():
            matches = [j for j in jobs if j["issue"] == int(arg)]
            if not matches:
                raise Refused(f"no job for issue #{arg}")
            return matches[0]
        matches = [j for j in jobs if j["id"] == arg]
        if not matches:
            raise Refused(f"no job {arg}")
        return matches[0]


def first_line(path: Path) -> str | None:
    """Return the first line of a file, stripped, or None when there is no file."""
    return path.read_text().split("\n", 1)[0].strip() if path.exists() else None


def header(path: Path) -> dict[str, str]:
    """Read the ``KEY: value`` lines at the top of an agent's file.

    Parameters
    ----------
    path : Path
        A file that exists, such as ``intake.md`` or ``checks.md``.

    Returns
    -------
    dict[str, str]
        The lines up to the first blank line. Keys are upper-cased, keys and
        values are stripped, and a value keeps any further colon.
    """
    fields = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            break
        key, _, value = line.partition(":")
        fields[key.strip().upper()] = value.strip()
    return fields


def section(path: Path, heading: str) -> str | None:
    """Return the body of a ``## heading`` section of a markdown file.

    Parameters
    ----------
    path : Path
        A file that exists.
    heading : str
        The text after ``## ``, matched exactly.

    Returns
    -------
    str or None
        The text up to the next ``## `` heading or the end of the file,
        stripped. None when the file has no such section.
    """
    m = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", path.read_text(), re.M | re.S)
    return m.group(1).strip() if m else None
