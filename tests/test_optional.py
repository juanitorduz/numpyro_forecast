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
