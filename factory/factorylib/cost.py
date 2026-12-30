"""What a job cost, read from Claude Code's transcripts.

Claude Code writes each subagent's messages, with model and token usage, to
``<config>/projects/<project>/<session>/subagents/agent-<id>.jsonl``. Every
factory prompt starts with ``Job folder: <path>``, which ties a transcript to
its job across sessions.
"""

import json
import os
import re
from pathlib import Path
from typing import Any


def transcripts_dir(repo: Path) -> Path:
    """Return the folder where Claude Code keeps the transcripts of a project.

    Parameters
    ----------
    repo : Path
        The checkout the sessions were started in.

    Returns
    -------
    Path
        ``<config>/projects/<name>``. ``<config>`` is ``CLAUDE_CONFIG_DIR`` or
        ``~/.claude``. ``<name>`` is the path of `repo` with a dash in place of
        every character that is not an ASCII letter or digit. The folder may
        not exist.
    """
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))
    return config / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(repo))


def prompt_text(line: str) -> str:
    """Return the text of the prompt in the first line of a transcript.

    Parameters
    ----------
    line : str
        One JSON line with a ``message`` whose ``content`` is a string or a
        list of content blocks.

    Returns
    -------
    str
        The string, or the ``text`` of the blocks joined with spaces.
    """
    content = json.loads(line)["message"]["content"]
    if isinstance(content, str):
        return content
    return " ".join(b.get("text", "") for b in content if isinstance(b, dict))


def cost_usd(job_folder: Path, repo: Path, prices: dict[str, dict[str, float]]) -> float:
    """Add up the API-equivalent cost of every subagent that worked on a job.

    Parameters
    ----------
    job_folder : Path
        The job's folder. A transcript belongs to the job when its prompt
        names this folder.
    repo : Path
        The checkout the sessions were started in.
    prices : dict[str, dict[str, float]]
        Per model family (``opus`` for ``claude-opus-<version>``), the price of
        its newest version in US dollars per million tokens of ``input``,
        ``output``, ``cache_write_5m``, ``cache_write_1h`` and ``cache_read``.

    Returns
    -------
    float
        The cost in US dollars, rounded to cents. Each message counts once,
        with its last recorded usage.
    """
    needle = f"Job folder: {job_folder}/"
    total = 0.0
    for path in transcripts_dir(repo).glob("*/subagents/agent-*.jsonl"):
        with path.open() as f:
            first = f.readline()
            if not first or needle not in prompt_text(first):
                continue
            usage_by_message: dict[str, tuple[str, dict[str, Any]]] = {}
            for line in f:
                entry = json.loads(line)
                msg = entry.get("message")
                if entry.get("type") == "assistant" and isinstance(msg, dict) and msg.get("usage"):
                    usage_by_message[msg["id"]] = (msg["model"], msg["usage"])
        for model, u in usage_by_message.values():
            tokens = (u.get("input_tokens", 0) + u.get("output_tokens", 0)
                      + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0))
            if tokens == 0:
                continue
            # shortcut: cost counts Claude Code transcripts only; omp runs show $0.00.
            family = model.removeprefix("claude-").split("-")[0]
            if family not in prices:
                continue
            p = prices[family]
            split = u.get("cache_creation") or {}
            write_1h = split.get("ephemeral_1h_input_tokens", 0)
            write_5m = u.get("cache_creation_input_tokens", 0) - write_1h
            total += (u.get("input_tokens", 0) * p["input"]
                      + u.get("output_tokens", 0) * p["output"]
                      + write_5m * p["cache_write_5m"]
                      + write_1h * p["cache_write_1h"]
                      + u.get("cache_read_input_tokens", 0) * p["cache_read"]) / 1e6
    return round(total, 2)
