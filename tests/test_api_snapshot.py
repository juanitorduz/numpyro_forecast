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
"""Unit tests for the reference-keyed snapshot generator ``scripts/api_snapshot.py``.

The multi-version docs build prunes a release's API reference pages by matching
page stems against snapshot keys, so the generator must key symbols by the
curated ``reference:`` entry names, must distinguish "not in this package tree"
(skipped, hence pruned) from a broken environment (raise), and must emit the
snapshot schema great-docs reads. These tests pin that behavior against the
installed working tree.
"""

import importlib
import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "api_snapshot.py"


@pytest.fixture(scope="module")
def api_snapshot() -> ModuleType:
    """Load ``scripts/api_snapshot.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("api_snapshot", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["api_snapshot"] = module
    spec.loader.exec_module(module)
    return module


class TestReferenceEntries:
    def test_collects_all_sections_in_order(
        self, api_snapshot: ModuleType, tmp_path: Path
    ) -> None:
        config = tmp_path / "great-docs.yml"
        config.write_text(
            "reference:\n"
            "  - title: A\n"
            "    contents:\n"
            "      - evaluate.backtest\n"
            "      - name: evaluate.backtest_vectorized\n"
            "  - title: B\n"
            "    contents:\n"
            "      - metrics.crps_empirical\n",
            encoding="utf-8",
        )
        assert api_snapshot.reference_entries(config) == [
            "evaluate.backtest",
            "evaluate.backtest_vectorized",
            "metrics.crps_empirical",
        ]

    def test_empty_without_reference_section(
        self, api_snapshot: ModuleType, tmp_path: Path
    ) -> None:
        config = tmp_path / "great-docs.yml"
        config.write_text("parser: numpy\n", encoding="utf-8")
        assert api_snapshot.reference_entries(config) == []


class TestResolveEntry:
    def test_resolves_module_attribute(self, api_snapshot: ModuleType) -> None:
        from numpyro_forecast.evaluate import backtest

        assert api_snapshot.resolve_entry("evaluate.backtest") is backtest

    def test_dotless_entry_resolves_against_the_package_root(
        self, api_snapshot: ModuleType
    ) -> None:
        import numpyro_forecast

        assert api_snapshot.resolve_entry("backtest") is numpyro_forecast.backtest

    def test_missing_module_path_is_missing(self, api_snapshot: ModuleType) -> None:
        assert api_snapshot.resolve_entry("nonexistent.thing") is api_snapshot._MISSING

    def test_missing_attribute_is_missing(self, api_snapshot: ModuleType) -> None:
        assert api_snapshot.resolve_entry("evaluate.NotAThing") is api_snapshot._MISSING

    def test_foreign_import_error_propagates(
        self, api_snapshot: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing third-party dependency must fail loudly, not shrink the snapshot."""

        def fake_import(name: str, package: str | None = None) -> object:
            raise ModuleNotFoundError("boom", name="dynestyx")

        monkeypatch.setattr(importlib, "import_module", fake_import)
        with pytest.raises(ModuleNotFoundError, match="boom"):
            api_snapshot.resolve_entry("contrib.dynestyx.state_space")


class TestSymbolKind:
    def test_classifies_class_function_attribute(self, api_snapshot: ModuleType) -> None:
        assert api_snapshot.symbol_kind(int) == "class"
        assert api_snapshot.symbol_kind(len) == "function"
        assert api_snapshot.symbol_kind(42) == "attribute"


class TestBuildSnapshot:
    def test_symbols_keyed_by_entry_with_kind_and_bases(self, api_snapshot: ModuleType) -> None:
        entries = [
            "evaluate.BacktestResult",
            "evaluate.backtest",
            "exceptions.BacktestWindowError",
            "models.not_a_symbol",
            "gone.module.Thing",
        ]
        snapshot, skipped = api_snapshot.build_snapshot(entries, "9.9.9")
        assert snapshot["version"] == "9.9.9"
        assert snapshot["package_name"] == "numpyro_forecast"
        symbols = snapshot["symbols"]
        assert set(symbols) == {
            "evaluate.BacktestResult",
            "evaluate.backtest",
            "exceptions.BacktestWindowError",
        }
        assert symbols["evaluate.BacktestResult"]["kind"] == "class"
        assert symbols["evaluate.backtest"] == {"name": "evaluate.backtest", "kind": "function"}
        assert symbols["exceptions.BacktestWindowError"]["bases"] == [
            "NumpyroForecastError",
            "ValueError",
        ]
        assert skipped == ["models.not_a_symbol", "gone.module.Thing"]


class TestMain:
    def test_writes_snapshot_for_the_working_tree(
        self, api_snapshot: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = tmp_path / "snap.json"
        monkeypatch.setattr(sys, "argv", ["api_snapshot.py", "--output", str(output)])
        assert api_snapshot.main() == 0

        snapshot = json.loads(output.read_text(encoding="utf-8"))
        pyproject = tomllib.loads(
            (api_snapshot.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        assert snapshot["version"] == pyproject["project"]["version"]
        assert set(snapshot["symbols"]) == set(
            api_snapshot.reference_entries(api_snapshot.CONFIG_PATH)
        )
        assert all("." in name for name in snapshot["symbols"])
