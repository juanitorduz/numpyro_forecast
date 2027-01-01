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
"""Tests of ``scripts/check_wheel_data.py`` and ``scripts/check_release_data.py``."""

import importlib.util
import io
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

from numpyro_forecast import datasets

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name: str) -> ModuleType:
    """Load ``scripts/<name>.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _serve_data_dir(monkeypatch: pytest.MonkeyPatch, suffix: bytes) -> ModuleType:
    """Load the release check with a download that returns the checkout's file and ``suffix``."""
    script = _load("check_release_data")

    def fake_urlopen(url: str, timeout: float) -> io.BytesIO:
        return io.BytesIO((datasets.DATA_DIR / url.rpartition("/")[2]).read_bytes() + suffix)

    monkeypatch.setattr(script.urllib.request, "urlopen", fake_urlopen)
    return script


def test_check_wheel_data_fails_only_for_a_wheel_with_a_dataset_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load("check_wheel_data")
    wheel = tmp_path / "numpyro_forecast-0.0.0-py3-none-any.whl"
    monkeypatch.setattr(sys, "argv", ["check_wheel_data.py", str(wheel)])
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("numpyro_forecast/datasets.py", "")
    assert script.main() == 0
    capsys.readouterr()
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("numpyro_forecast/data/us_inflation.csv", "")
    assert script.main() == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        f"  {wheel}: numpyro_forecast/data/us_inflation.csv"
    ]


def test_check_release_data_accepts_the_pinned_files(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _serve_data_dir(monkeypatch, b"").check_ref("0.0.0")
    urls = capsys.readouterr().out.split()
    assert [url.rpartition("/0.0.0/")[2] for url in urls] == [
        f"numpyro_forecast/data/{name}" for name in datasets.DATA_SHA256
    ]


def test_check_release_data_rejects_another_version_of_a_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(SystemExit, match="unexpected digest"):
        _serve_data_dir(monkeypatch, b"\n").check_ref("0.0.0")
