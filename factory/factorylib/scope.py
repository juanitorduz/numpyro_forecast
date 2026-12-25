"""The test scope of a job: which tests the gate runs for a branch.

The spec of a job names its tests in a fenced block under ``## Test scope``.
The gate runs only those, never a full suite, so this module refuses every
line that could mean more than the files it names. Nothing in this module runs
at import time.
"""

import fnmatch
import os
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any

type Changed = list[tuple[str, str]]  # (status, path) for every file the branch changed
type Scope = list[tuple[str, list[str]]]  # (scope line, its tokens)


class ScopeError(Exception):
    """The test scope of a spec is missing, or holds something it may not."""


def matches(path: str, patterns: list[str]) -> bool:
    """Tell whether a path matches at least one pattern.

    The match is `fnmatch` where ``*`` also matches ``/``, in lower case on
    both sides. On a disk that ignores case, ``.Claude/`` is ``.claude/``.

    Parameters
    ----------
    path : str
        A path relative to the root of the checkout, as git prints it.
    patterns : list[str]
        The patterns, for example ``protected_paths`` from ``config.json``.

    Returns
    -------
    bool
        True when one pattern matches.
    """
    return any(fnmatch.fnmatchcase(path.lower(), pattern.lower()) for pattern in patterns)


def scope_lines(text: str) -> list[str] | None:
    """Collect the lines of the fenced block under ``## Test scope``.

    Fence lines and blank lines are skipped. Only the first fenced block of
    the section counts.

    Parameters
    ----------
    text : str
        The content of ``spec.md``.

    Returns
    -------
    list[str] or None
        The stripped lines of the block. None when the spec has no such
        section. Empty when the section has no fenced block, or an empty one.
    """
    lines: list[str] | None = None
    inside = False
    for raw in text.splitlines():
        line = raw.strip()
        if lines is None:
            if line.lower() == "## test scope":
                lines = []
        elif line.startswith("```"):
            if inside:
                break
            inside = True
        elif inside:
            if line:
                lines.append(line)
        elif line.startswith("#"):
            break  # the next section starts before any fenced block
    return lines


def line_tokens(line: str, root: str, flags: list[str]) -> list[str]:
    """Split one scope line and check every token.

    A token is an existing file inside the worktree, with an optional
    ``::node`` suffix, or a flag from `flags` followed by its one value. The
    test command gets the tokens as they are, so anything else could widen the
    run: a directory, another option, a file outside the worktree.

    Parameters
    ----------
    line : str
        One line of the fenced block.
    root : str
        The real path of the job's worktree.
    flags : list[str]
        The options a line may use besides files, ``scope_flags`` in
        ``config.json``.

    Returns
    -------
    list[str]
        The tokens of the line, unchanged.

    Raises
    ------
    ScopeError
        If the line cannot be split, holds a token that is not allowed, ends
        with a flag that has no value, or names no file.
    """
    try:
        tokens = shlex.split(line)
    except ValueError as e:
        raise ScopeError(f"cannot split `{line}`: {e}") from e
    allowed = "files" + (" and the flags " + ", ".join(flags) if flags else "")
    files, i = 0, 0
    while i < len(tokens):
        token = tokens[i]
        if token in flags:
            if i + 1 == len(tokens):
                raise ScopeError(f"`{token}` has no value in `{line}`")
            i += 2
            continue
        path = os.path.realpath(os.path.join(root, token.split("::", 1)[0]))
        if (token.startswith("-") or not os.path.isfile(path)
                or not path.startswith(root + os.sep)):
            raise ScopeError(f"`{token}` in `{line}` is not an existing file in the "
                             f"worktree; a line may hold only {allowed}")
        files += 1
        i += 1
    if not files:
        raise ScopeError(f"`{line}` names no test file")
    return tokens


def read_scope(spec: Path, worktree: str, changed: Changed, config: Mapping[str, Any]) -> Scope:
    """Read the test runs that a spec asks for.

    A first line that starts with ``none:`` means no tests. It is matched
    before any splitting, so its free text cannot be read as tokens, and it is
    refused when the branch changes code. Every other line is one run of the
    test command.

    Parameters
    ----------
    spec : Path
        The job's ``spec.md``. A missing file counts as a missing section.
    worktree : str
        The job's worktree. Every file a line names must be inside it.
    changed : Changed
        The ``(status, path)`` pairs of the files the branch changed.
    config : Mapping[str, Any]
        The content of ``config.json``. Each key is read only where it is
        needed: ``code_patterns``, the files that count as code, for a
        ``none:`` scope, and ``scope_flags``, the options a line may use
        besides files, for a scope with lines. A config may lack the other.

    Returns
    -------
    Scope
        One ``(line, tokens)`` pair per run. Empty for a ``none:`` scope.

    Raises
    ------
    ScopeError
        If the section is missing or empty, if ``none:`` is used on a branch
        that changes code or next to other lines, or if a line is refused by
        `line_tokens`. A ``none:`` that fails both ways reports the changed
        code.
    """
    lines = scope_lines(spec.read_text() if spec.exists() else "")
    if lines is None:
        raise ScopeError("spec.md has no `## Test scope` section")
    if not lines:
        raise ScopeError("the `## Test scope` section has no lines in a fenced block")
    if lines[0].startswith("none:"):
        code = [path for _, path in changed if matches(path, config["code_patterns"])]
        if code:
            raise ScopeError(f"`none:` is not allowed, the branch changes {', '.join(code)}")
        if len(lines) > 1:
            raise ScopeError("`none:` must be the only line")
        return []
    flags = config["scope_flags"]
    root = os.path.realpath(worktree)
    return [(line, line_tokens(line, root, flags)) for line in lines]
