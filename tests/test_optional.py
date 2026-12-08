"""Tests for the optional-dependency gating helpers."""

from unittest.mock import Mock

import pytest

from numpyro_forecast import optional


def test_require_missing_module_message() -> None:
    """require() on a missing module names the extra and the pip install command."""
    with pytest.raises(ImportError) as excinfo:
        optional.require("definitely_not_a_module_xyz", extra="blackjax")
    msg = str(excinfo.value)
    assert "blackjax" in msg
    assert "pip install numpyro_forecast[blackjax]" in msg


def test_require_preserves_import_error_from_installed_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """require() preserves an ImportError raised while an installed module initializes."""
    failure = ImportError("extension ABI mismatch")
    monkeypatch.setattr(optional.importlib, "import_module", Mock(side_effect=failure))

    with pytest.raises(ImportError, match="extension ABI mismatch") as excinfo:
        optional.require("available_plugin", extra="demo")

    assert excinfo.value is failure


def test_require_preserves_missing_transitive_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """require() preserves a missing dependency imported by the requested module."""
    failure = ModuleNotFoundError("No module named 'inner_dep'", name="inner_dep")
    monkeypatch.setattr(optional.importlib, "import_module", Mock(side_effect=failure))

    with pytest.raises(ModuleNotFoundError, match="inner_dep") as excinfo:
        optional.require("available_plugin", extra="demo")

    assert excinfo.value is failure


def test_require_preserves_module_not_found_error_without_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """require() preserves a ModuleNotFoundError without a structured name."""
    failure = ModuleNotFoundError("module lookup failed", name=None)
    monkeypatch.setattr(optional.importlib, "import_module", Mock(side_effect=failure))

    with pytest.raises(ModuleNotFoundError, match="module lookup failed") as excinfo:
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
