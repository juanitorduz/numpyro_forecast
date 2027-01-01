#   Copyright 2026 - 2027 Juan Camilo Orduz (juanitorduz)
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Unit tests for the example-page metadata helpers in ``scripts/build_docs.py``.

The Examples index card grid is driven by front matter that ``build_docs.py``
derives from each committed notebook: the card description comes from the
notebook-level ``description`` metadata (falling back to the intro paragraph)
and the thumbnail from the stored figure outputs (a ``thumbnail`` cell tag
falling back to the first figure). These tests pin that derivation logic.
"""

import base64
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_docs.py"

_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQAB"
    "h6FO1AAAAABJRU5ErkJggg=="
)
_PNG_B64 = base64.b64encode(_PNG_BYTES).decode("ascii")


@pytest.fixture(scope="module")
def build_docs() -> ModuleType:
    """Load ``scripts/build_docs.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("build_docs", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_docs"] = module
    spec.loader.exec_module(module)
    return module


def _markdown_cell(source: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": [source]}


def _code_cell(png: str | list[str] | None, tags: list[str] | None = None) -> dict[str, Any]:
    outputs = [] if png is None else [{"output_type": "display_data", "data": {"image/png": png}}]
    return {
        "cell_type": "code",
        "metadata": {"tags": tags} if tags is not None else {},
        "source": [],
        "outputs": outputs,
    }


class TestNotebookDescription:
    def test_metadata_key_wins(self, build_docs: ModuleType) -> None:
        notebook = {
            "metadata": {"description": "Hand-written card copy."},
            "cells": [_markdown_cell("# Title\n\nIntro sentence. More text.")],
        }
        assert build_docs.notebook_description(notebook) == "Hand-written card copy."

    def test_fallback_extracts_intro_first_sentence(self, build_docs: ModuleType) -> None:
        source = (
            "# Title with `numpyro_forecast`\n\n"
            "This ports [**a blog post**](https://example.com) to `numpyro_forecast`. "
            "Second sentence."
        )
        notebook = {"metadata": {}, "cells": [_markdown_cell(source)]}
        assert (
            build_docs.notebook_description(notebook)
            == "This ports a blog post to numpyro_forecast."
        )

    def test_empty_when_no_intro(self, build_docs: ModuleType) -> None:
        notebook = {"metadata": {}, "cells": [_markdown_cell("# Title only")]}
        assert build_docs.notebook_description(notebook) == ""


class TestExtractThumbnail:
    def test_tagged_cell_wins_over_first_image(
        self, build_docs: ModuleType, tmp_path: Path
    ) -> None:
        tagged_png = base64.b64encode(b"tagged-figure").decode("ascii")
        notebook = {
            "metadata": {},
            "cells": [
                _code_cell(_PNG_B64),
                _code_cell(tagged_png, tags=["thumbnail"]),
            ],
        }
        dest = tmp_path / "thumb.png"
        assert build_docs.extract_thumbnail(notebook, dest)
        assert dest.read_bytes() == b"tagged-figure"

    def test_fallback_to_first_image(self, build_docs: ModuleType, tmp_path: Path) -> None:
        notebook = {
            "metadata": {},
            "cells": [_code_cell(None), _code_cell(_PNG_B64), _code_cell(_PNG_B64)],
        }
        dest = tmp_path / "thumb.png"
        assert build_docs.extract_thumbnail(notebook, dest)
        assert dest.read_bytes() == _PNG_BYTES

    def test_list_payload_is_joined(self, build_docs: ModuleType, tmp_path: Path) -> None:
        mid = len(_PNG_B64) // 2
        notebook = {"metadata": {}, "cells": [_code_cell([_PNG_B64[:mid], _PNG_B64[mid:]])]}
        dest = tmp_path / "thumb.png"
        assert build_docs.extract_thumbnail(notebook, dest)
        assert dest.read_bytes() == _PNG_BYTES

    def test_nothing_written_without_figures(self, build_docs: ModuleType, tmp_path: Path) -> None:
        notebook = {"metadata": {}, "cells": [_code_cell(None), _markdown_cell("text")]}
        dest = tmp_path / "thumb.png"
        assert not build_docs.extract_thumbnail(notebook, dest)
        assert not dest.exists()


_EXAMPLES = sorted((Path(__file__).resolve().parent.parent / "docs" / "examples").glob("*.ipynb"))
_MIN_THUMBNAIL_ASPECT = 1.25


def _png_size(png: bytes) -> tuple[int, int]:
    """Return ``(width, height)`` from the IHDR chunk of a PNG."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


@pytest.mark.parametrize("path", _EXAMPLES, ids=[path.stem for path in _EXAMPLES])
def test_committed_thumbnails_are_landscape(
    build_docs: ModuleType, tmp_path: Path, path: Path
) -> None:
    """Every notebook's card thumbnail is a landscape figure, not a tall or square grid."""
    notebook = json.loads(path.read_text())
    dest = tmp_path / f"{path.stem}.png"
    assert build_docs.extract_thumbnail(notebook, dest), f"{path.name} has no figure"
    width, height = _png_size(dest.read_bytes())
    assert width / height >= _MIN_THUMBNAIL_ASPECT, (
        f"{path.name}: thumbnail is {width}x{height}; tag a single landscape panel "
        "(see 'Developing example notebooks' in AGENTS.md)"
    )


def test_wrappers_disable_the_notebook_preview_pages(
    build_docs: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wrappers set ``notebook-view: false``: no ``_src/<name>-preview.html`` copies.

    Quarto renders those copies one directory deeper than the example pages, where the
    notebooks' relative links to other examples and to the reference do not resolve.
    """
    monkeypatch.setattr(build_docs, "EXAMPLES_DIR", tmp_path)
    monkeypatch.setattr(build_docs, "PAGES_DIR", tmp_path / "example_pages")
    notebook = {"metadata": {}, "cells": [_markdown_cell("# Toy with `numpyro_forecast`")]}
    (tmp_path / "toy.ipynb").write_text(json.dumps(notebook))
    (wrapper,) = build_docs.generate_pages()
    front_matter = yaml.safe_load(wrapper.read_text().split("---\n")[1])
    assert front_matter["notebook-view"] is False
    assert front_matter["title"] == "Toy"
    assert "{{< embed _src/toy.ipynb echo=true >}}" in wrapper.read_text()


def _published_pages(root: Path) -> list[Path]:
    """Return the pages great-docs 0.18.0 publishes from a section ``dir``, relative to it.

    Every ``.qmd``, ``.md`` and ``.ipynb`` file at any depth, except ``README.md`` and paths
    with a ``_``- or ``.``-prefixed component. Check the rule again when the pin moves.
    """
    return sorted(
        path.relative_to(root)
        for path in root.rglob("*")
        if path.suffix in {".qmd", ".md", ".ipynb"}
        and path.name != "README.md"
        and not any(part.startswith(("_", ".")) for part in path.relative_to(root).parts)
    )


def test_staging_directory_publishes_one_page_per_notebook(
    build_docs: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the wrappers are pages: no raw notebook, no stale wrapper of an earlier build."""
    examples = tmp_path / "examples"
    pages = tmp_path / "example_pages"
    examples.mkdir()
    pages.mkdir()
    (pages / "old.qmd").write_text("---\ntitle: Old\n---\n")
    monkeypatch.setattr(build_docs, "EXAMPLES_DIR", examples)
    monkeypatch.setattr(build_docs, "PAGES_DIR", pages)
    for stem in ("alpha", "beta"):
        notebook = {"metadata": {}, "cells": [_markdown_cell(f"# {stem}"), _code_cell(_PNG_B64)]}
        (examples / f"{stem}.ipynb").write_text(json.dumps(notebook))
    build_docs.generate_pages()
    assert _published_pages(pages) == [Path("alpha.qmd"), Path("beta.qmd")]
    assert sorted(path.name for path in examples.iterdir()) == ["alpha.ipynb", "beta.ipynb"]


def test_examples_section_reads_the_staging_directory(build_docs: ModuleType) -> None:
    """No section ``dir`` holds a notebook, which great-docs would publish as a second page."""
    config = yaml.safe_load(build_docs.CONFIG_PATH.read_text(encoding="utf-8"))
    (examples,) = [section for section in config["sections"] if section["title"] == "Examples"]
    assert examples["dir"] == build_docs.PAGES_DIR.relative_to(build_docs.REPO_ROOT).as_posix()
    assert examples["output"] == "docs/examples"
    for section in config["sections"]:
        pages = _published_pages(build_docs.REPO_ROOT / section["dir"])
        assert not [page for page in pages if page.suffix == ".ipynb"], section["dir"]


def test_every_example_is_in_exactly_one_sidebar_group(build_docs: ModuleType) -> None:
    """great-docs reports no error for an ungrouped, repeated or missing page."""
    config = yaml.safe_load(build_docs.CONFIG_PATH.read_text(encoding="utf-8"))
    (examples,) = [section for section in config["sections"] if section["title"] == "Examples"]
    listed = [name for group in examples["sidebar_groups"] for name in group["contents"]]
    assert sorted(listed) == [f"{path.stem}.qmd" for path in _EXAMPLES], (
        "list every notebook of docs/examples/ once, as <name>.qmd, in the sidebar_groups "
        "of the Examples section in great-docs.yml"
    )


class TestNewestSemver:
    def test_max_by_numeric_tuple(self, build_docs: ModuleType) -> None:
        assert build_docs.newest_semver(["0.1.3", "0.1.10", "0.0.9"]) == "0.1.10"

    def test_non_semver_tags_ignored(self, build_docs: ModuleType) -> None:
        assert build_docs.newest_semver(["v1.0", "foo", "0.2.0", "1.0"]) == "0.2.0"

    def test_none_without_release_tags(self, build_docs: ModuleType) -> None:
        assert build_docs.newest_semver([]) is None
        assert build_docs.newest_semver(["foo", "v1.2.3"]) is None


class TestInjectVersions:
    def test_dev_first_then_pinned_release(self, build_docs: ModuleType) -> None:
        original = 'site_url: "https://example.org/proj/"\nparser: numpy\n'
        patched = yaml.safe_load(
            build_docs.inject_versions(original, "0.1.3", ".great-docs-cache/x.json")
        )
        assert patched["versions"] == [
            {"label": "dev", "tag": "dev", "prerelease": True},
            {
                "label": "0.1.3",
                "tag": "0.1.3",
                "latest": True,
                "api_snapshot": ".great-docs-cache/x.json",
            },
        ]
        assert patched["site_url"] == "https://example.org/proj/"
        assert patched["parser"] == "numpy"


class TestEnsureReleaseSnapshot:
    def test_cached_snapshot_short_circuits(
        self, build_docs: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(build_docs, "CACHE_SNAPSHOT_DIR", tmp_path)
        cached = tmp_path / "0.1.3.json"
        cached.write_text("{}", encoding="utf-8")

        def explode(*args: object, **kwargs: object) -> None:
            raise AssertionError("cached snapshots must not shell out")

        monkeypatch.setattr(build_docs.subprocess, "run", explode)
        assert build_docs.ensure_release_snapshot("0.1.3") == cached

    def test_failed_worktree_add_leaves_no_tempdir(
        self, build_docs: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`git worktree remove` cannot clean a dir the failed add never registered."""
        monkeypatch.setattr(build_docs, "CACHE_SNAPSHOT_DIR", tmp_path / "cache")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        monkeypatch.setattr(build_docs.tempfile, "mkdtemp", lambda **kwargs: str(worktree))

        def fake_run(cmd: list[str], **kwargs: object) -> None:
            if cmd[:3] == ["git", "worktree", "add"]:
                raise build_docs.subprocess.CalledProcessError(128, cmd)

        monkeypatch.setattr(build_docs.subprocess, "run", fake_run)
        with pytest.raises(build_docs.subprocess.CalledProcessError):
            build_docs.ensure_release_snapshot("0.1.3")
        assert not worktree.exists()


class TestFixAliasRedirects:
    def test_stubs_point_at_absolute_site_url(
        self, build_docs: ModuleType, tmp_path: Path
    ) -> None:
        for name in ("latest", "stable"):
            stub = tmp_path / "v" / name / "index.html"
            stub.parent.mkdir(parents=True)
            stub.write_text('<meta http-equiv="refresh" content="0; url=/">', encoding="utf-8")
        build_docs.fix_alias_redirects(tmp_path, "https://example.org/proj/")
        for name in ("latest", "stable"):
            content = (tmp_path / "v" / name / "index.html").read_text(encoding="utf-8")
            assert 'url=https://example.org/proj/"' in content
            assert 'href="https://example.org/proj/"' in content
            assert 'url=/"' not in content

    def test_missing_trailing_slash_is_added(self, build_docs: ModuleType, tmp_path: Path) -> None:
        stub = tmp_path / "v" / "stable" / "index.html"
        stub.parent.mkdir(parents=True)
        stub.write_text("placeholder", encoding="utf-8")
        build_docs.fix_alias_redirects(tmp_path, "https://example.org/proj")
        assert 'url=https://example.org/proj/"' in stub.read_text(encoding="utf-8")

    def test_missing_stubs_are_tolerated(self, build_docs: ModuleType, tmp_path: Path) -> None:
        build_docs.fix_alias_redirects(tmp_path, "https://example.org/proj/")
        assert not (tmp_path / "v").exists()


class TestWriteReferenceRedirects:
    def test_same_version_target_else_dev(self, build_docs: ModuleType, tmp_path: Path) -> None:
        """A version that renders the new page redirects inside it; a pruned release goes to dev.

        The stable root lacks the new page (its reference is pruned to the
        release snapshot), so its stub points at ``v/dev/``; ``v/dev/`` points
        at its own page; a version that still renders the old page and the
        alias stubs without a reference are left alone.
        """
        for version in (tmp_path, tmp_path / "v" / "0.4.0", tmp_path / "v" / "dev"):
            (version / "reference").mkdir(parents=True)
        (tmp_path / "v" / "stable").mkdir()
        (tmp_path / "v" / "dev" / "reference" / "names.Plate.html").write_text("new")
        (tmp_path / "v" / "0.4.0" / "reference" / "models.PlateName.html").write_text("old")

        written = build_docs.write_reference_redirects(
            tmp_path, {"models.PlateName": "names.Plate"}
        )

        root_stub = tmp_path / "reference" / "models.PlateName.html"
        dev_stub = tmp_path / "v" / "dev" / "reference" / "models.PlateName.html"
        assert written == [root_stub, dev_stub]
        assert 'url=../v/dev/reference/names.Plate.html"' in root_stub.read_text(encoding="utf-8")
        assert 'url=names.Plate.html"' in dev_stub.read_text(encoding="utf-8")
        assert (
            tmp_path / "v" / "0.4.0" / "reference" / "models.PlateName.html"
        ).read_text() == "old"
        assert not (tmp_path / "v" / "stable" / "reference").exists()

    def test_nothing_when_the_new_page_renders_nowhere(
        self, build_docs: ModuleType, tmp_path: Path
    ) -> None:
        (tmp_path / "reference").mkdir()
        assert build_docs.write_reference_redirects(tmp_path, {"a.B": "c.D"}) == []
        assert not (tmp_path / "reference" / "a.B.html").exists()


def test_moved_reference_pages_agree_with_the_reference(build_docs: ModuleType) -> None:
    """Every redirect target is a current ``reference:`` entry and no redirect source still is."""
    config = yaml.safe_load(build_docs.CONFIG_PATH.read_text(encoding="utf-8"))
    entries = {
        item if isinstance(item, str) else item["name"]
        for section in config["reference"]
        for item in section["contents"]
    }
    for old, new in build_docs.MOVED_REFERENCE_PAGES.items():
        assert new in entries, f"{old!r} redirects to {new!r}, which is not in reference:"
        assert old not in entries, f"{old!r} is in reference: again, drop its redirect"
