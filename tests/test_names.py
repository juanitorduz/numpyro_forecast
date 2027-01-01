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
"""Tests of ``numpyro_forecast.names``: the contract of the constants and the no-literal guard."""

import ast
from pathlib import Path

import jax.numpy as jnp
import pytest
from jaxtyping import TypeCheckError

from numpyro_forecast import names
from numpyro_forecast.names import (
    FUTURE_SUFFIX,
    DataLocation,
    Dim,
    Plate,
    Site,
    Var,
    future_site,
)
from numpyro_forecast.validation import require_time_axis

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "numpyro_forecast"
ALLOWED_LITERALS: dict[str, frozenset[str]] = {
    "numpyro_forecast/validation.py": frozenset({"covariates"}),
    "numpyro_forecast/models.py": frozenset({"covariates"}),
    "numpyro_forecast/evaluate.py": frozenset({"covariates"}),
    "numpyro_forecast/predictive.py": frozenset({"covariates"}),
}
"""Literals that equal a names value but are not that name, per file relative to the root.

An entry exempts every occurrence of the value in that file, so it only suits
a file where the value never means the library name. ``"covariates"`` is an
option of the ``Literal["data", "covariates"]`` hint of ``require_time_axis``
(the name of the array it checks, which selects the error hint), passed by its
callers and compared in ``validation.py``; ``ty`` rejects a misspelled call.
The value is not the DataTree variable ``Var.COVARIATES``, which only
``convert.py`` writes and reads. Prefer a rewrite that leaves no bare constant
(a driver label is ``fn.__name__``, a prose placeholder sits inside a longer
string); extend this docstring with the reason for every entry.
"""

STACKING_FILES: frozenset[str] = frozenset(
    {"numpyro_forecast/stacking.py", "numpyro_forecast/labeled.py"}
)
"""The only files where the values of ``names.Stacking`` are checked.

These values are everyday words (``"a"``, ``"model"``, ``"sample"``, ``"step"``), and only
these two files create and read the stacking Datasets. In every other file such a
literal means something else: the NumPyro message type ``"sample"``, the file mode
``"a"``, a column ``"t1"``.
"""


def test_future_site_appends_the_suffix() -> None:
    assert future_site("drift") == "drift_future"
    assert future_site(Site.OBS) == "obs_future"
    assert FUTURE_SUFFIX == "_future"


def test_shared_values_are_separate_constants() -> None:
    """The tree names its variable after the site and its time dim after the plate."""
    assert Site.OBS == Var.OBS
    assert Plate.TIME == Dim.TIME
    assert type(Site.OBS) is str
    assert type(Plate.TIME) is str


def test_data_location_url_is_the_raw_file_url_of_the_repository() -> None:
    """A released wheel downloads its dataset files from this URL."""
    assert DataLocation.URL.format(ref="0.5.1", name="us_inflation.csv") == (
        "https://raw.githubusercontent.com/juanitorduz/numpyro_forecast/"
        "0.5.1/numpyro_forecast/data/us_inflation.csv"
    )


def _library_names(*, stacking: bool = True) -> set[str]:
    values: set[str] = {names.future_site(names.Site.OBS)}
    for key, value in vars(names).items():
        if key.startswith("_") or (value is names.Stacking and not stacking):
            continue
        if isinstance(value, str):
            values.add(value)
        elif isinstance(value, type) and value.__module__ == names.__name__:
            values.update(v for k, v in vars(value).items() if not k.startswith("_"))
    return values


def test_library_names_track_the_names_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """A class or ``str`` constant added to ``names`` is guarded without a test edit."""
    inside = type("Inside", (), {"__module__": names.__name__, "VALUE": "inside_value"})
    outside = type("Outside", (), {"VALUE": "outside_value"})
    monkeypatch.setattr(names, "Inside", inside, raising=False)
    monkeypatch.setattr(names, "CONSTANT", "constant_value", raising=False)
    monkeypatch.setattr(names, "_PRIVATE", "private_value", raising=False)
    monkeypatch.setattr(names, "Outside", outside, raising=False)
    values = _library_names()
    assert {"inside_value", "constant_value"} <= values
    assert not {"private_value", "outside_value"} & values


def _is_all(target: ast.expr) -> bool:
    return isinstance(target, ast.Name) and target.id == "__all__"


def _is_literal_hint(node: ast.expr) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr == "Literal"
    return isinstance(node, ast.Name) and node.id == "Literal"


def _exempt_constants(tree: ast.Module) -> set[int]:
    """Return the ids of the docstrings, ``__all__`` entries and ``Literal[...]`` option values."""
    exempt: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in node.body:
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                    exempt.add(id(stmt.value))
        all_value: ast.expr | None = None
        if isinstance(node, ast.Assign) and any(map(_is_all, node.targets)):
            all_value = node.value
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and _is_all(node.target):
            all_value = node.value
        if all_value is not None:
            exempt.update(id(n) for n in ast.walk(all_value) if isinstance(n, ast.Constant))
        if isinstance(node, ast.Subscript) and _is_literal_hint(node.value):
            exempt.update(id(n) for n in ast.walk(node.slice) if isinstance(n, ast.Constant))
    return exempt


def _spells(value: str, values: set[str]) -> bool:
    """Whether ``value`` is a library name or a ``/``-joined DataTree path of them."""
    return value in values or ("/" in value and all(part in values for part in value.split("/")))


def _name_literals(path: Path, values: set[str]) -> list[str]:
    """Return ``path:line: value`` for each bare string constant in ``path`` that is a name."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    exempt = _exempt_constants(tree)
    allowed = ALLOWED_LITERALS.get(path.relative_to(ROOT).as_posix(), frozenset())
    return [
        f"{path.relative_to(ROOT)}:{node.lineno}: {node.value!r}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _spells(node.value, values)
        and node.value not in allowed
        and id(node) not in exempt
    ]


def test_package_code_spells_no_library_name_literal() -> None:
    """Package and script code reads library-owned names from ``names``, never as literals.

    The walk covers f-string parts and ``"group/variable"`` tree paths too
    (``f"{name}_future"`` is caught) and skips docstrings, attribute docstrings,
    ``__all__`` and the option values of a ``Literal[...]`` hint. Tests, notebooks and
    the README keep the literals on purpose: they pin the values (see
    "Conventions" in ``AGENTS.md``).
    """
    values, outside_stacking = _library_names(), _library_names(stacking=False)
    assert names.Stacking.MODEL in values - outside_stacking
    module = Path(names.__file__).resolve()
    paths = sorted(
        p
        for p in [*PACKAGE.rglob("*.py"), *(ROOT / "scripts").rglob("*.py")]
        if p.resolve() != module
    )
    assert paths
    found = [
        hit
        for path in paths
        for hit in _name_literals(
            path,
            values if path.relative_to(ROOT).as_posix() in STACKING_FILES else outside_stacking,
        )
    ]
    assert not found, "library names spelled as literals (import them from names):\n" + "\n".join(
        found
    )


def test_require_time_axis_rejects_an_unknown_name() -> None:
    """A misspelled array name is a type error, never the observation-axis hint."""
    with pytest.raises(TypeCheckError):
        require_time_axis("covariate", jnp.zeros((3, 1)))  # ty: ignore[invalid-argument-type]
