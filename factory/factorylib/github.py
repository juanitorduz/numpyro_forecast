"""Every ``gh`` call the factory makes.

``factory/bin/job`` is the only code that talks to GitHub for the factory, and
this module is where it does so: `GitHub` has one method per call. Nothing here
marks a pull request ready or merges one.
"""

import json
import re
from pathlib import Path
from typing import Any

from factorylib.shell import Refused, Run

# The first line of every comment the factory posts. It tells the factory's
# comments from the operator's own, which come from the same GitHub user.
MARKER = "<!-- factory -->"

type Issue = dict[str, Any]  # an issue as `gh issue view --json` returns it


def repo_slug(remote: str, cwd: Path, run: Run) -> str:
    """Read ``owner/repo`` from the URL of a git remote.

    Parameters
    ----------
    remote : str
        The name of the remote, such as ``origin``.
    cwd : Path
        A checkout of the repository that has the remote.
    run : Run
        The function that starts the git command.

    Returns
    -------
    str
        ``owner/repo``, for an ``https://`` URL and for a ``git@host:`` URL,
        with or without ``.git``.

    Raises
    ------
    Refused
        If the remote does not exist or its URL has no ``owner/repo`` part.
    """
    url = run(["git", "remote", "get-url", remote], cwd=cwd).stdout.strip()
    m = re.search(r"[:/]([^/:]+/[^/]+?)(?:\.git)?/?$", url)
    if not m:
        raise Refused(f"can't read owner/repo from remote {remote}: {url}")
    return m.group(1)


class GitHub:
    """The ``gh`` command line, pointed at the repository that holds the issues.

    The caller sets ``GH_REPO`` in the environment; this class only starts
    ``gh``. Every method refuses, through `run`, when its call fails.

    Parameters
    ----------
    run : Run
        The function that starts ``gh``.
    cwd : Path
        The folder to start it in, the checkout that holds the factory.
    repo : str
        ``owner/repo`` of the base remote: the repository that holds the
        issues and receives the pull requests.
    """

    def __init__(self, run: Run, cwd: Path, repo: str) -> None:
        self.run = run
        self.cwd = cwd
        self.repo = repo
        self._operator: str | None = None

    def _gh(self, *args: str) -> str:
        """Run ``gh`` with `args` and return what it printed."""
        return self.run(["gh", *args], cwd=self.cwd).stdout

    def _gh_json(self, *args: str) -> dict[str, Any]:
        """Run a ``gh`` call that prints one JSON object, and parse it."""
        return json.loads(self._gh(*args))

    def _gh_list(self, *args: str) -> list[dict[str, Any]]:
        """Run a ``gh`` call that prints a JSON list, and parse it."""
        return json.loads(self._gh(*args))

    def operator(self) -> str:
        """Return the login of the GitHub user running the factory.

        The factory's comments are this user's comments that start with
        `MARKER`.

        Returns
        -------
        str
            The login. It costs one ``gh`` call, made on the first use and
            not again for this client.
        """
        if self._operator is None:
            self._operator = self._gh("api", "user", "--jq", ".login").strip()
        return self._operator

    def fetch_issue(self, number: int | str) -> Issue:
        """Read an issue with its labels, assignees and comments.

        Parameters
        ----------
        number : int or str
            The issue number.

        Returns
        -------
        Issue
            The fields ``number``, ``title``, ``body``, ``author``, ``labels``,
            ``state``, ``url``, ``comments`` and ``assignees``.
        """
        return self._gh_json("issue", "view", str(number), "--json",
                             "number,title,body,author,labels,state,url,comments,assignees")

    def queued_issues(self, label: str) -> list[Issue]:
        """List the open issues that carry a label and are assigned to the operator.

        Parameters
        ----------
        label : str
            The queue label.

        Returns
        -------
        list[Issue]
            Up to 200 issues, each with ``number`` and ``title``.
        """
        return self._gh_list("issue", "list", "--label", label, "--assignee", "@me", "--state", "open",
                             "--limit", "200", "--json", "number,title")

    def open_issues(self) -> list[Issue]:
        """List the newest open issues, with no filter, so without GitHub's search index and its delay.

        Returns
        -------
        list[Issue]
            Up to 200 issues, newest first, each with ``number``, ``title``,
            ``url``, ``body`` and ``author``.
        """
        return self._gh_list("issue", "list", "--state", "open", "--limit", "200",
                             "--json", "number,title,url,body,author")

    def issue_state(self, number: int) -> str:
        """Return the state of an issue: ``OPEN`` or ``CLOSED``."""
        return self._gh_json("issue", "view", str(number), "--json", "state")["state"]

    def comment(self, kind: str, number: int, body: str) -> None:
        """Post a factory comment, marked with `MARKER`.

        Parameters
        ----------
        kind : str
            ``issue`` or ``pr``.
        number : int
            The number of the issue or the pull request.
        body : str
            The text, without the marker.
        """
        self._gh(kind, "comment", str(number), "--body", f"{MARKER}\n{body}")

    def reply(self, number: int, body: str) -> None:
        """Post the operator's own words on an issue, without the marker.

        Parameters
        ----------
        number : int
            The issue number.
        body : str
            The text to post as it is.
        """
        self._gh("issue", "comment", str(number), "--body", body)

    def create_issue(self, title: str, body: str) -> str:
        """Open an issue with no label and no assignee.

        Parameters
        ----------
        title : str
            The title of the issue.
        body : str
            Its description.

        Returns
        -------
        str
            The URL of the new issue, which ``gh`` prints last.
        """
        return self._gh("issue", "create", "--title", title, "--body", body).strip().splitlines()[-1]

    def edit_issue(self, number: int, title: str, body: str) -> None:
        """Replace the title and the description of an issue.

        Parameters
        ----------
        number : int
            The issue number.
        title : str
            The new title.
        body : str
            The new description.
        """
        self._gh("issue", "edit", str(number), "--title", title, "--body", body)

    def label(self, kind: str, number: int, add: str | None = None, remove: str | None = None) -> None:
        """Add or remove labels. The call is safe to repeat.

        Parameters
        ----------
        kind : str
            ``issue`` or ``pr``.
        number : int
            The number of the issue or the pull request.
        add : str or None
            Label names to add, separated by commas.
        remove : str or None
            Label names to remove, separated by commas.
        """
        args = [kind, "edit", str(number)]
        if add:
            args += ["--add-label", add]
        if remove:
            args += ["--remove-label", remove]
        self._gh(*args)

    def pr_state(self, number: int) -> str:
        """Return the state of a pull request: ``OPEN``, ``CLOSED`` or ``MERGED``."""
        return self._gh_json("pr", "view", str(number), "--json", "state")["state"]

    def open_prs(self, branch: str) -> list[dict[str, Any]]:
        """List the open pull requests whose head is a branch.

        Parameters
        ----------
        branch : str
            The name of the head branch, without an owner.

        Returns
        -------
        list[dict[str, Any]]
            One entry per pull request, with ``number`` and ``url``.
        """
        return self._gh_list("pr", "list", "--head", branch, "--state", "open", "--json", "number,url")

    def create_pr(self, head: str, base: str, title: str, body: str) -> str:
        """Open a draft pull request. It is always a draft: a person marks it ready.

        Parameters
        ----------
        head : str
            The branch to merge, as ``branch`` or as ``owner:branch`` for a
            fork.
        base : str
            The branch to merge into.
        title : str
            The title of the pull request.
        body : str
            Its description.

        Returns
        -------
        str
            The URL of the new pull request, which ``gh`` prints last.
        """
        out = self._gh("pr", "create", "--draft", "--head", head, "--base", base, "--title", title, "--body", body)
        return out.strip().splitlines()[-1]

    def edit_pr(self, number: int, body: str) -> None:
        """Replace the description of a pull request.

        Parameters
        ----------
        number : int
            The number of the pull request.
        body : str
            The new description.
        """
        self._gh("pr", "edit", str(number), "--body", body)

    def close_pr(self, number: int) -> None:
        """Close a pull request without merging it."""
        self._gh("pr", "close", str(number))
