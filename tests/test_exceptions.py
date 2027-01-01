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
"""Tests for the package exception hierarchy."""

import pytest

from numpyro_forecast.exceptions import (
    BacktestWindowError,
    CovariateDimsError,
    DeviceMemoryError,
    DevicePlatformError,
    HostMemoryKindError,
    MVNLayoutError,
    NumpyroForecastError,
    VectorizedMetricError,
)


@pytest.mark.parametrize(
    ("exc_cls", "builtin"),
    [
        (BacktestWindowError, ValueError),
        (VectorizedMetricError, TypeError),
        (CovariateDimsError, ValueError),
        (MVNLayoutError, NotImplementedError),
        (DeviceMemoryError, RuntimeError),
        (HostMemoryKindError, RuntimeError),
        (DevicePlatformError, ValueError),
    ],
)
def test_exception_subclasses_base_and_builtin(
    exc_cls: type[NumpyroForecastError], builtin: type[Exception]
) -> None:
    """Each exception is catchable as the package base and as its historical builtin."""
    assert issubclass(exc_cls, NumpyroForecastError)
    assert issubclass(exc_cls, builtin)


@pytest.mark.parametrize(
    "exc_cls",
    [
        VectorizedMetricError,
        MVNLayoutError,
    ],
)
def test_default_message_classes_instantiate_bare(
    exc_cls: type[NumpyroForecastError],
) -> None:
    """Classes with a default message carry it when constructed without arguments."""
    assert exc_cls.default_message
    assert str(exc_cls()) == exc_cls.default_message
    assert str(exc_cls("override")) == "override"
