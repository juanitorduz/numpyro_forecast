#   Copyright 2027 - 2027 Juan Camilo Orduz (juanitorduz)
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
"""Tests for the optional-dependency gating helpers."""

from unittest.mock import Mock

import pytest

from numpyro_forecast import optional


def test_require_missing_module_message() -> None:
    """require() on a missing module names the extra and the pip install command."""
    with pytest.raises(ImportError) as excinfo:
        optional.require("definitely_not_a_module_xyz", extra="dataframes")
    msg = str(excinfo.value)
    assert "definitely_not_a_module_xyz" in msg
    assert "pip install numpyro_forecast[dataframes]" in msg


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(
            ImportError("extension ABI mismatch", name="available_plugin"),
            id="initialization-error",
        ),
        pytest.param(
            ModuleNotFoundError("No module named 'inner_dep'", name="inner_dep"),
            id="missing-transitive-dependency",
        ),
        pytest.param(ModuleNotFoundError("module lookup failed", name=None), id="no-name"),
    ],
)
def test_require_preserves_import_error_from_installed_module(
    monkeypatch: pytest.MonkeyPatch, failure: ImportError
) -> None:
    """require() re-raises an import error that does not say the requested module is absent."""
    monkeypatch.setattr(optional.importlib, "import_module", Mock(side_effect=failure))

    with pytest.raises(ImportError) as excinfo:
        optional.require("available_plugin", extra="demo")

    assert excinfo.value is failure


def test_require_missing_parent_package_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """require() reports the extra when a requested submodule's parent is missing."""
    failure = ModuleNotFoundError("No module named 'pkg'", name="pkg")
    monkeypatch.setattr(optional.importlib, "import_module", Mock(side_effect=failure))

    with pytest.raises(ImportError) as excinfo:
        optional.require("pkg.sub", extra="demo")

    assert "pip install numpyro_forecast[demo]" in str(excinfo.value)


def test_api_canary_missing_attr_message() -> None:
    """_api_canary on a real module with a fabricated attr raises a drift error."""
    with pytest.raises(AttributeError) as excinfo:
        optional._api_canary("math", ["definitely_not_an_attr"])
    msg = str(excinfo.value)
    assert "math" in msg
    assert "definitely_not_an_attr" in msg
    assert "drifted" in msg
