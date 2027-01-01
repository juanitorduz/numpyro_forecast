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
"""Tests for the distribution-surgery dispatchers and the elementwise registry."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from conftest import normal_log_pdf
from jax import random
from numpyro.handlers import seed, trace

from numpyro_forecast import surgery
from numpyro_forecast.models import Horizon, predict
from numpyro_forecast.surgery import (
    _ELEMENTWISE_FAMILIES,
    cell_log_prob,
    prefix_condition,
    register_elementwise,
    shift_loc,
    slice_time,
)
from numpyro_forecast.typing import Array


@pytest.fixture
def restore_elementwise_registry():
    """Snapshot and restore the module-global elementwise registry sets.

    Tests that register throwaway families must not leak them into the
    process-wide registry (which other tests inspect).
    """
    families = set(surgery._ELEMENTWISE_FAMILIES)
    checked = set(surgery._ELEMENTWISE_CHECKED)
    try:
        yield
    finally:
        surgery._ELEMENTWISE_FAMILIES.clear()
        surgery._ELEMENTWISE_FAMILIES.update(families)
        surgery._ELEMENTWISE_CHECKED.clear()
        surgery._ELEMENTWISE_CHECKED.update(checked)


def test_shift_loc_normal() -> None:
    noise = dist.Normal(loc=jnp.zeros((5, 1)), scale=2.0)
    prediction = jnp.arange(5.0)[:, None]
    shifted = shift_loc(noise, prediction)
    assert isinstance(shifted, dist.Normal)
    assert jnp.allclose(shifted.mean, prediction)
    assert jnp.allclose(jnp.broadcast_to(shifted.scale, (5, 1)), 2.0)


def test_shift_loc_student_t_keeps_df() -> None:
    noise = dist.StudentT(df=4.0, loc=jnp.zeros((3, 1)), scale=1.0)
    shifted = shift_loc(noise, jnp.ones((3, 1)))
    assert isinstance(shifted, dist.StudentT)
    assert jnp.allclose(shifted.df, 4.0)
    assert jnp.allclose(shifted.loc, 1.0)


def test_shift_loc_unsupported_raises() -> None:
    with pytest.raises(NotImplementedError, match="shift_loc"):
        shift_loc(dist.Poisson(rate=1.0), jnp.zeros(()))


def test_shift_loc_independent_shifts_base() -> None:
    base = dist.Normal(loc=jnp.zeros((4, 2)), scale=1.0)
    noise = dist.Independent(base, reinterpreted_batch_ndims=1)
    prediction = jnp.arange(8.0).reshape(4, 2)
    shifted = shift_loc(noise, prediction)
    assert isinstance(shifted, dist.Independent)
    assert shifted.reinterpreted_batch_ndims == 1
    assert isinstance(shifted.base_dist, dist.Normal)
    assert jnp.allclose(shifted.base_dist.loc, prediction)


def test_slice_time_prefix_and_suffix() -> None:
    loc = jnp.arange(6.0)[:, None]
    d = dist.Normal(loc=loc, scale=1.0)
    prefix = slice_time(d, slice(None, 4))
    suffix = slice_time(d, slice(4, None))
    assert isinstance(prefix, dist.Normal)
    assert isinstance(suffix, dist.Normal)
    assert prefix.batch_shape == (4, 1)
    assert suffix.batch_shape == (2, 1)
    assert jnp.allclose(prefix.loc, loc[:4])
    assert jnp.allclose(suffix.loc, loc[4:])


def test_slice_time_independent_slices_base() -> None:
    loc = jnp.arange(6.0)[:, None]
    noise = dist.Independent(dist.Normal(loc=loc, scale=1.0), reinterpreted_batch_ndims=1)
    sliced = slice_time(noise, slice(None, 4))
    assert isinstance(sliced, dist.Independent)
    assert sliced.reinterpreted_batch_ndims == 1
    assert isinstance(sliced.base_dist, dist.Normal)
    assert sliced.base_dist.batch_shape == (4, 1)
    assert jnp.allclose(sliced.base_dist.loc, loc[:4])


def test_slice_time_mvn_batched_layout_supported() -> None:
    """A ``(*batch, time)`` MVN (obs == 1) slices along the time (event) axis.

    Regression for W1.2: a batched loc such as ``(5, time)`` used to be rejected;
    the time step count is now read from the covariance, so batched surgery works.
    """
    mvn = dist.MultivariateNormal(
        loc=jnp.zeros((5, 4)), covariance_matrix=jnp.broadcast_to(jnp.eye(4), (5, 4, 4))
    )
    sliced = slice_time(mvn, slice(None, 2))
    assert isinstance(sliced, dist.MultivariateNormal)
    assert sliced.loc.shape == (5, 2)


def test_prefix_condition_iid_returns_future_slice() -> None:
    loc = jnp.arange(6.0)[:, None]
    d = dist.Normal(loc=loc, scale=1.0)
    data = jnp.zeros((4, 1))
    future = prefix_condition(d, data)
    assert isinstance(future, dist.Normal)
    assert future.batch_shape == (2, 1)
    assert jnp.allclose(future.loc, loc[4:])


@pytest.mark.parametrize("event_ndims", [1, 2])
def test_prefix_condition_independent_elementwise_is_future_slice(event_ndims: int) -> None:
    """An ``Independent`` over an elementwise base still reduces to the horizon slice."""
    loc = jnp.arange(12.0).reshape(6, 2)
    noise = dist.Normal(loc=loc, scale=1.0).to_event(event_ndims)
    future = prefix_condition(noise, jnp.zeros((4, 2)))
    assert isinstance(future, dist.Independent)
    assert future.reinterpreted_batch_ndims == event_ndims
    assert jnp.allclose(future.mean, loc[4:])


_PREFIX_CONDITION_FAMILIES = [
    pytest.param(lambda: dist.Normal(jnp.zeros((3, 1)), 1.0), (0, 1), id="normal"),
    pytest.param(
        lambda: dist.Normal(jnp.zeros((3, 1)), 1.0).to_event(1), (0, 1), id="independent"
    ),
    pytest.param(
        lambda: dist.Normal(jnp.zeros((3, 1)), 1.0).mask(jnp.ones((3, 1), dtype=bool)),
        (0, 1),
        id="masked",
    ),
    pytest.param(
        lambda: dist.TruncatedNormal(jnp.zeros((3, 1)), 1.0, low=-1.0), (0, 1), id="truncated"
    ),
    pytest.param(
        lambda: dist.Normal(jnp.zeros((1, 1)), 1.0).expand((3, 1)), (0, 1), id="expanded"
    ),
    pytest.param(lambda: dist.MultivariateNormal(jnp.zeros(3), jnp.eye(3)), (0,), id="mvn"),
    pytest.param(
        lambda: shift_loc(dist.MultivariateNormal(jnp.zeros(3), jnp.eye(3)), jnp.zeros((3, 1))),
        (0, 1),
        id="mvn-with-obs-axis",
    ),
]
"""Three-step distributions of every ``prefix_condition()`` path and their empty suffix shape."""


@pytest.mark.parametrize(
    "factory", [pytest.param(p.values[0], id=p.id) for p in _PREFIX_CONDITION_FAMILIES]
)
def test_prefix_condition_rejects_prefix_longer_than_distribution(
    factory: Callable[[], dist.Distribution],
) -> None:
    message = (
        "prefix_condition got a data prefix of 5 time steps, longer than the 3 time steps "
        "of the distribution"
    )
    with pytest.raises(ValueError, match=message):
        prefix_condition(factory(), jnp.zeros((5, 1)))


@pytest.mark.parametrize(("factory", "expected_shape"), _PREFIX_CONDITION_FAMILIES)
def test_prefix_condition_equal_length_returns_zero_step_suffix(
    factory: Callable[[], dist.Distribution], expected_shape: tuple[int, ...]
) -> None:
    future = prefix_condition(factory(), jnp.zeros((3, 1)))
    assert future.mean.shape == expected_shape


_SHIFT_LOC_FAMILIES = [
    (dist.Normal, {"loc": jnp.zeros((5, 1)), "scale": jnp.ones((5, 1))}),
    (
        dist.StudentT,
        {"df": jnp.full((5, 1), 4.0), "loc": jnp.zeros((5, 1)), "scale": jnp.ones((5, 1))},
    ),
    (dist.Laplace, {"loc": jnp.zeros((5, 1)), "scale": jnp.ones((5, 1))}),
    (dist.Cauchy, {"loc": jnp.zeros((5, 1)), "scale": jnp.ones((5, 1))}),
    (dist.Gumbel, {"loc": jnp.zeros((5, 1)), "scale": jnp.ones((5, 1))}),
    (
        dist.AsymmetricLaplace,
        {"loc": jnp.zeros((5, 1)), "scale": jnp.ones((5, 1)), "asymmetry": jnp.ones((5, 1))},
    ),
]


@pytest.mark.parametrize("cls, kwargs", _SHIFT_LOC_FAMILIES)
def test_shift_loc_adds_location(cls, kwargs) -> None:
    prediction = jnp.arange(5.0)[:, None]
    shifted = shift_loc(cls(**kwargs), prediction)
    assert isinstance(shifted, cls)
    assert jnp.allclose(shifted.loc, prediction)


def test_shift_loc_independent_laplace() -> None:
    base = dist.Laplace(loc=jnp.zeros((4, 2)), scale=1.0)
    noise = dist.Independent(base, reinterpreted_batch_ndims=1)
    prediction = jnp.arange(8.0).reshape(4, 2)
    shifted = shift_loc(noise, prediction)
    assert isinstance(shifted, dist.Independent)
    assert isinstance(shifted.base_dist, dist.Laplace)
    assert jnp.allclose(shifted.base_dist.loc, prediction)


_ELEMENTWISE_INSTANCES = [
    dist.Normal(loc=jnp.arange(6.0)[:, None], scale=1.0),
    dist.StudentT(df=4.0, loc=jnp.arange(6.0)[:, None], scale=1.0),
    dist.Laplace(loc=jnp.arange(6.0)[:, None], scale=1.0),
    dist.Cauchy(loc=jnp.arange(6.0)[:, None], scale=1.0),
    dist.Gumbel(loc=jnp.arange(6.0)[:, None], scale=1.0),
    dist.Poisson(rate=jnp.arange(1.0, 7.0)[:, None]),
    dist.NegativeBinomial2(mean=jnp.arange(1.0, 7.0)[:, None], concentration=2.0),
    dist.Bernoulli(logits=jnp.arange(6.0)[:, None]),
    dist.Bernoulli(probs=jnp.linspace(0.1, 0.9, 6)[:, None]),
    dist.Binomial(total_count=3, logits=jnp.arange(6.0)[:, None]),
    dist.Binomial(total_count=3, probs=jnp.linspace(0.1, 0.9, 6)[:, None]),
    dist.GammaPoisson(concentration=jnp.arange(1.0, 7.0)[:, None], rate=2.0),
    dist.ZeroInflatedPoisson(gate=0.2, rate=jnp.arange(1.0, 7.0)[:, None]),
    dist.Gamma(concentration=jnp.arange(1.0, 7.0)[:, None], rate=2.0),
    dist.LogNormal(loc=jnp.arange(6.0)[:, None], scale=1.0),
]


@pytest.mark.parametrize("noise", _ELEMENTWISE_INSTANCES)
def test_slice_time_matches_manual_param_slice(noise) -> None:
    sliced = slice_time(noise, slice(2, 5))
    assert type(sliced) is type(noise)
    assert sliced.batch_shape == (3, 1)
    for name in type(noise).arg_constraints:
        expected = jnp.broadcast_to(getattr(noise, name), (6, 1))[2:5, :]
        assert jnp.allclose(getattr(sliced, name), expected)


def test_poisson_prefix_condition_is_future_marginal() -> None:
    rate = jnp.arange(1.0, 7.0)[:, None]
    d = dist.Poisson(rate=rate)
    data = jnp.zeros((4, 1))
    future = prefix_condition(d, data)
    assert isinstance(future, dist.Poisson)
    assert future.batch_shape == (2, 1)
    assert jnp.allclose(future.rate, rate[4:])


@pytest.mark.parametrize(
    "noise",
    [
        pytest.param(
            dist.TruncatedNormal(
                jnp.arange(6.0)[:, None],
                1.0,
                low=jnp.arange(6.0)[:, None] - 2.0,
            ),
            id="left-truncated",
        ),
        pytest.param(
            dist.TruncatedNormal(
                jnp.arange(6.0)[:, None],
                1.0,
                high=jnp.arange(6.0)[:, None] + 2.0,
            ),
            id="right-truncated",
        ),
        pytest.param(
            dist.TruncatedNormal(
                jnp.arange(6.0)[:, None],
                1.0,
                low=jnp.arange(6.0)[:, None] - 2.0,
                high=jnp.arange(6.0)[:, None] + 2.0,
            ),
            id="two-sided-truncated",
        ),
    ],
)
def test_truncated_slice_and_prefix_match_manual_distribution(
    noise: dist.LeftTruncatedDistribution
    | dist.RightTruncatedDistribution
    | dist.TwoSidedTruncatedDistribution,
) -> None:
    """Truncation bounds and the base distribution follow the time slice."""
    sliced = slice_time(noise, slice(2, 5))
    future = prefix_condition(noise, jnp.zeros((2, 1)))
    expected_bounds: dict[str, Any] = {
        name: jnp.broadcast_to(getattr(noise, name), noise.batch_shape)[2:5]
        for name in type(noise).arg_constraints
    }
    expected_loc = jnp.broadcast_to(noise.base_dist.loc, noise.batch_shape)[2:5]
    expected_scale = jnp.broadcast_to(noise.base_dist.scale, noise.batch_shape)[2:5]
    expected = type(noise)(
        dist.Normal(expected_loc, expected_scale),
        **expected_bounds,
    )
    values = jnp.arange(2.0, 5.0)[:, None]
    assert type(sliced) is type(noise)
    assert isinstance(
        sliced,
        dist.LeftTruncatedDistribution
        | dist.RightTruncatedDistribution
        | dist.TwoSidedTruncatedDistribution,
    )
    sliced_base = cast("dist.Normal", sliced.base_dist)
    assert jnp.allclose(sliced_base.loc, expected_loc)
    for name, bound in expected_bounds.items():
        assert jnp.allclose(getattr(sliced, name), bound)
    assert jnp.allclose(sliced.log_prob(values), expected.log_prob(values))
    expected_future = slice_time(noise, slice(2, None))
    future_values = jnp.arange(2.0, 6.0)[:, None]
    assert jnp.allclose(future.log_prob(future_values), expected_future.log_prob(future_values))


def test_shift_loc_truncated_shifts_base_and_bounds() -> None:
    """``data - loc`` follows the truncated noise, so the bounds move with the base."""
    noise = dist.TruncatedNormal(0.0, 1.0, low=0.0, high=2.0)
    prediction = jnp.arange(4.0)[:, None]
    shifted = shift_loc(noise, prediction)
    assert isinstance(shifted, dist.TwoSidedTruncatedDistribution)
    assert jnp.allclose(cast("dist.Normal", shifted.base_dist).loc, prediction)
    assert jnp.allclose(shifted.low, prediction)
    assert jnp.allclose(shifted.high, prediction + 2.0)
    data = prediction + 0.5
    assert jnp.allclose(shifted.log_prob(data), noise.log_prob(data - prediction))


@pytest.mark.parametrize("mask", [False, jnp.array(True)], ids=["python-bool", "scalar-array"])
def test_masked_slice_handles_scalar_masks(mask: bool | Array) -> None:
    noise = dist.MaskedDistribution(dist.Normal(jnp.arange(6.0)[:, None], 1.0), mask)
    sliced = slice_time(noise, slice(2, 5))
    future = prefix_condition(noise, jnp.zeros((2, 1)))
    values = jnp.arange(2.0, 5.0)[:, None]
    expected_mask = mask if isinstance(mask, bool) else jnp.broadcast_to(mask, (3, 1))
    expected = dist.MaskedDistribution(dist.Normal(values, jnp.ones((3, 1))), expected_mask)
    assert isinstance(sliced, dist.MaskedDistribution)
    sliced_base = cast("dist.Normal", sliced.base_dist)
    assert jnp.allclose(sliced_base.loc, values)
    assert jnp.array_equal(sliced._mask, expected_mask)
    assert jnp.allclose(sliced.log_prob(values), expected.log_prob(values))
    future_values = jnp.arange(2.0, 6.0)[:, None]
    expected_future = slice_time(noise, slice(2, None))
    assert jnp.allclose(future.log_prob(future_values), expected_future.log_prob(future_values))


def test_masked_slice_broadcasts_a_short_mask() -> None:
    mask = jnp.array([[True], [False], [True], [False], [True], [False]])
    noise = dist.Normal(jnp.zeros((2, 6, 1)), 1.0).mask(mask)
    sliced = slice_time(noise, slice(1, 4))
    assert isinstance(sliced, dist.MaskedDistribution)
    assert sliced.batch_shape == (2, 3, 1)
    assert jnp.array_equal(sliced._mask, jnp.broadcast_to(mask, (2, 6, 1))[:, 1:4])


def test_shift_loc_masked_shifts_base_and_keeps_mask() -> None:
    mask = jnp.array([[True], [False], [True]])
    noise = dist.Normal(jnp.zeros((3, 1)), 1.0).mask(mask)
    shifted = shift_loc(noise, jnp.arange(3.0)[:, None])
    assert isinstance(shifted, dist.MaskedDistribution)
    shifted_base = cast("dist.Normal", shifted.base_dist)
    assert jnp.allclose(shifted_base.loc, jnp.arange(3.0)[:, None])
    assert jnp.array_equal(shifted._mask, mask)


def test_nested_masked_truncated_distribution_slices_recursively() -> None:
    bounds = jnp.arange(6.0)[:, None] - 1.0
    mask = jnp.arange(6)[:, None] % 2 == 0
    noise = dist.TruncatedNormal(jnp.arange(6.0)[:, None], 1.0, low=bounds).mask(mask)
    sliced = slice_time(noise, slice(2, 5))
    assert isinstance(sliced, dist.MaskedDistribution)
    assert isinstance(sliced.base_dist, dist.LeftTruncatedDistribution)
    assert jnp.array_equal(sliced._mask, mask[2:5])
    truncated = sliced.base_dist
    assert jnp.allclose(truncated.low, bounds[2:5])
    truncated_base = cast("dist.Normal", truncated.base_dist)
    assert jnp.allclose(truncated_base.loc, jnp.arange(2.0, 5.0)[:, None])


def test_masked_mvn_rejects_event_shaped_time_axis_clearly() -> None:
    noise = dist.MaskedDistribution(dist.MultivariateNormal(jnp.zeros(4), jnp.eye(4)), True)
    with pytest.raises(NotImplementedError, match="batch axis -2"):
        slice_time(noise, slice(2, None))


def test_shift_loc_expanded_broadcasts_expanded_and_shifted_shapes() -> None:
    noise = dist.Normal(0.0, 0.5).expand((3,))
    prediction = jnp.arange(12.0).reshape(4, 3)
    shifted = shift_loc(noise, prediction)
    assert isinstance(shifted, dist.Normal)
    assert shifted.batch_shape == (4, 3)
    assert jnp.allclose(shifted.loc, prediction)
    assert jnp.allclose(shifted.scale, 0.5)


def test_slice_time_expanded_slices_nonbroadcast_base_time_axis() -> None:
    base = dist.Normal(jnp.arange(6.0)[:, None], 1.0)
    noise = base.expand((2, 6, 1))
    sliced = slice_time(noise, slice(1, 4))
    assert isinstance(sliced, dist.ExpandedDistribution)
    assert sliced.batch_shape == (2, 3, 1)
    assert sliced.base_dist.batch_shape == (3, 1)
    sliced_base = cast("dist.Normal", sliced.base_dist)
    assert jnp.allclose(sliced_base.loc, jnp.arange(6.0)[1:4, None])


def test_slice_time_expanded_keeps_broadcast_base_time_axis() -> None:
    base = dist.Normal(jnp.zeros((1, 3)), 1.0)
    noise = base.expand((6, 3))
    sliced = slice_time(noise, slice(2, 5))
    assert isinstance(sliced, dist.ExpandedDistribution)
    assert sliced.batch_shape == (3, 3)
    assert sliced.base_dist.batch_shape == (1, 3)
    assert jnp.allclose(sliced.mean, 0.0)


def test_expanded_event_shaped_base_without_time_axis_is_rejected() -> None:
    noise = dist.ExpandedDistribution(dist.MultivariateNormal(jnp.zeros(3), jnp.eye(3)), (6, 1))
    with pytest.raises(NotImplementedError, match="is not supported"):
        slice_time(noise, slice(2, 5))
    with pytest.raises(NotImplementedError, match="is not supported"):
        prefix_condition(noise, jnp.zeros((2, 3)))


def test_expanded_unregistered_base_without_time_axis_is_reused() -> None:
    """Expanding a base without a time axis gives independent copies over time."""
    base = dist.Exponential(jnp.arange(1.0, 4.0)[None, :])
    noise = base.expand((6, 3))
    sliced = slice_time(noise, slice(2, 5))
    future = prefix_condition(noise, jnp.zeros((4, 3)))
    assert isinstance(sliced, dist.ExpandedDistribution)
    assert sliced.batch_shape == (3, 3)
    assert sliced.base_dist is base
    assert future.batch_shape == (2, 3)


@pytest.mark.parametrize("base_time", [1, 6])
def test_prefix_condition_expanded_obeys_base_time_axis_guard(base_time: int) -> None:
    base = dist.Normal(jnp.arange(float(base_time))[:, None], 1.0)
    noise = dist.ExpandedDistribution(base, (6, 1))
    future = prefix_condition(noise, jnp.zeros((4, 1)))
    assert future.batch_shape == (2, 1)
    if base_time == 1:
        assert isinstance(future, dist.ExpandedDistribution)
        assert future.base_dist.batch_shape == (1, 1)
        assert jnp.allclose(future.mean, 0.0)
    else:
        assert isinstance(future, dist.Normal)
        assert future.batch_shape == (2, 1)
        assert jnp.allclose(future.mean, jnp.arange(4.0, 6.0)[:, None])


def test_independent_expanded_distribution_slices_recursively() -> None:
    base = dist.Normal(jnp.arange(6.0)[:, None], 1.0).expand((2, 6, 1))
    noise = dist.Independent(base, 1)
    sliced = slice_time(noise, slice(3, None))
    assert isinstance(sliced, dist.Independent)
    assert sliced.base_dist.batch_shape == (2, 3, 1)
    assert jnp.allclose(sliced.base_dist.mean, jnp.arange(3.0, 6.0)[None, :, None])


_COUNTS = jnp.ones((8, 1), dtype=jnp.int32)


@pytest.mark.parametrize(
    ("obs_dist", "data"),
    [
        pytest.param(lambda eta: dist.Bernoulli(logits=eta), _COUNTS, id="bernoulli-logits"),
        pytest.param(
            lambda eta: dist.Bernoulli(probs=jax.nn.sigmoid(eta)), _COUNTS, id="bernoulli-probs"
        ),
        pytest.param(lambda eta: dist.Binomial(3, logits=eta), _COUNTS, id="binomial-logits"),
        pytest.param(
            lambda eta: dist.Binomial(3, probs=jax.nn.sigmoid(eta)), _COUNTS, id="binomial-probs"
        ),
        pytest.param(
            lambda eta: dist.GammaPoisson(jnp.exp(eta), 1.0), _COUNTS, id="gamma-poisson"
        ),
        pytest.param(lambda eta: dist.ZeroInflatedPoisson(0.2, jnp.exp(eta)), _COUNTS, id="zip"),
        pytest.param(lambda eta: dist.Gamma(jnp.exp(eta), 1.0), jnp.ones((8, 1)), id="gamma"),
        pytest.param(lambda eta: dist.LogNormal(eta, 1.0), jnp.ones((8, 1)), id="log-normal"),
        pytest.param(
            lambda eta: dist.TruncatedNormal(eta, 1.0, low=0.0),
            jnp.ones((8, 1)),
            id="left-truncated",
        ),
        pytest.param(
            lambda eta: dist.TruncatedNormal(eta, 1.0, high=0.0),
            -jnp.ones((8, 1)),
            id="right-truncated",
        ),
        pytest.param(
            lambda eta: dist.TruncatedNormal(eta, 1.0, low=-2.0, high=2.0),
            jnp.zeros((8, 1)),
            id="two-sided-truncated",
        ),
        pytest.param(
            lambda mu: dist.TruncatedNormal(0.0, 1.0, low=mu),
            jnp.ones((8, 1)),
            id="truncated-scalar-base",
        ),
        pytest.param(
            lambda eta: dist.Normal(eta, 1.0).mask(jnp.arange(10)[:, None] != 3),
            jnp.zeros((8, 1)),
            id="masked",
        ),
        pytest.param(
            dist.Normal(0.0, 0.5).expand((3,)), jnp.zeros((8, 3)), id="expanded-noise-panel"
        ),
    ],
)
def test_predict_forecasts_supported_observation_distributions(
    obs_dist: dist.Distribution | Callable[[Array], dist.Distribution], data: Array
) -> None:
    width = data.shape[-1]

    def model(covariates: Array, data: Array | None = None) -> None:
        h = Horizon.from_data(covariates, data)
        predict(h, obs_dist, jnp.zeros((h.duration, width)))

    tr = trace(seed(model, random.PRNGKey(0))).get_trace(jnp.empty((10, 0)), data)
    assert tr["obs_future"]["value"].shape == (2, width)


def test_slice_time_dirichlet_actionable_error() -> None:
    d = dist.Dirichlet(concentration=jnp.ones((5, 3)))
    with pytest.raises(NotImplementedError, match="register_elementwise"):
        slice_time(d, slice(None, 3))


def test_register_elementwise_decorator_and_slice(restore_elementwise_registry) -> None:
    @register_elementwise
    class _MyExponential(dist.Exponential):
        pass

    assert _MyExponential in _ELEMENTWISE_FAMILIES
    d = _MyExponential(rate=jnp.arange(1.0, 7.0)[:, None])
    sliced = slice_time(d, slice(1, 4))
    assert isinstance(sliced, _MyExponential)
    assert sliced.batch_shape == (3, 1)


def test_elementwise_membership_is_not_inherited() -> None:
    class _SubNormal(dist.Normal):
        pass

    assert _SubNormal not in _ELEMENTWISE_FAMILIES
    with pytest.raises(NotImplementedError, match="register_elementwise"):
        slice_time(_SubNormal(loc=jnp.zeros((5, 1)), scale=1.0), slice(None, 3))


def test_register_structural_fake_fails_check(restore_elementwise_registry) -> None:
    """The generic elementwise path rejects a mis-declared family.

    ``_VectorFamily`` is a *direct* ``Distribution`` subclass, so ``slice_time``
    dispatches to the generic elementwise handler (not a dedicated one). Its
    non-empty ``event_shape`` makes ``_check_elementwise`` reject it rather than
    silently produce a wrong slice.
    """

    @register_elementwise
    class _VectorFamily(dist.Distribution):
        def __init__(self, loc: jnp.ndarray) -> None:
            self.loc = loc
            super().__init__(batch_shape=jnp.shape(loc)[:-1], event_shape=jnp.shape(loc)[-1:])

    d = _VectorFamily(jnp.zeros((5, 2)))
    with pytest.raises(NotImplementedError, match="event_shape"):
        slice_time(d, slice(None, 3))


def test_mvn_subclass_dispatches_to_mvn_handler() -> None:
    """A ``MultivariateNormal`` subclass routes to the dedicated MVN handler (MRO).

    ``singledispatch`` picks the ``MultivariateNormal`` ``slice_time`` handler for
    any subclass, regardless of the elementwise registry, so the time (event) axis
    is sliced correctly instead of falling to the generic elementwise path.
    """

    class _MyMVN(dist.MultivariateNormal):
        pass

    d = _MyMVN(
        loc=jnp.zeros((5, 3)),
        covariance_matrix=jnp.broadcast_to(jnp.eye(3), (5, 3, 3)),
    )
    sliced = slice_time(d, slice(None, 2))
    assert isinstance(sliced, dist.MultivariateNormal)
    assert sliced.loc.shape == (5, 2)


_REPO_ROOT = Path(__file__).resolve().parent.parent

_LOCATION_STATISTIC: dict[type[dist.Distribution], str] = {
    dist.Normal: "mean",
    dist.StudentT: "mean",
    dist.Laplace: "mean",
    dist.Cauchy: "mode",
    dist.Gumbel: "mode",
    dist.AsymmetricLaplace: "mode",
}
"""The statistic that ``loc`` is after `shift_loc()` of a ``loc = 0`` noise instance."""

_LOC_ZERO_NOISE: list[dist.Distribution] = [
    dist.Normal(0.0, 2.0),
    dist.StudentT(4.0, 0.0, 2.0),
    dist.Laplace(0.0, 2.0),
    dist.Cauchy(0.0, 2.0),
    dist.Gumbel(0.0, 2.0),
    dist.AsymmetricLaplace(0.0, 1.0, 3.0),
]


def _docstring_bullets(doc: str) -> list[str]:
    """Return the ``- ...`` bullet items of a docstring, continuation lines joined."""
    bullets: list[list[str]] = []
    current: list[str] | None = None
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            current = [stripped[2:]]
            bullets.append(current)
        elif not stripped:
            current = None
        elif current is not None:
            current.append(stripped)
    return [" ".join(bullet) for bullet in bullets]


def test_location_statistic_table_covers_every_shift_loc_family() -> None:
    assert set(_LOCATION_STATISTIC) == set(surgery._SHIFT_LOC_FAMILIES)
    assert {type(noise) for noise in _LOC_ZERO_NOISE} == set(surgery._SHIFT_LOC_FAMILIES)


@pytest.mark.parametrize("noise", _LOC_ZERO_NOISE, ids=lambda d: type(d).__name__)
def test_shift_loc_puts_the_documented_statistic_at_the_predictor(
    noise: dist.Distribution,
) -> None:
    """``shift_loc`` of a ``loc = 0`` noise puts its mean or its mode at the predictor.

    ``Gumbel`` and ``AsymmetricLaplace`` with ``loc = 0`` do not have mean zero,
    so the predictor is their mode and the mean is offset by the documented
    amount; ``Cauchy`` has no mean.
    """
    prediction = jnp.full((3, 1), 5.0)
    shifted = shift_loc(noise, prediction)
    statistic = _LOCATION_STATISTIC[type(noise)]
    if statistic == "mean":
        assert jnp.allclose(shifted.mean, prediction, atol=1e-5)
    else:
        eps = 1e-2
        at_loc = jnp.asarray(shifted.log_prob(prediction))
        assert bool(jnp.all(at_loc > jnp.asarray(shifted.log_prob(prediction - eps))))
        assert bool(jnp.all(at_loc > jnp.asarray(shifted.log_prob(prediction + eps))))
    if isinstance(noise, dist.Gumbel):
        offset = np.euler_gamma * 2.0
        assert jnp.allclose(shifted.mean, prediction + offset, atol=1e-5)
    if isinstance(noise, dist.AsymmetricLaplace):
        offset = 1.0 * (1.0 / 3.0 - 3.0)
        assert jnp.allclose(shifted.mean, prediction + offset, atol=1e-5)


@pytest.mark.parametrize("family", surgery._SHIFT_LOC_FAMILIES, ids=lambda cls: cls.__name__)
def test_shift_loc_docstring_states_what_loc_is_per_family(
    family: type[dist.Distribution],
) -> None:
    """The ``shift_loc`` docstring has one bullet per family that names its statistic.

    Regression for #180: the docs called every registered family
    "zero-centered", so a reader took the predictor as the mean also for
    ``Gumbel`` and ``AsymmetricLaplace``, whose mean is offset from ``loc``.
    """
    doc = shift_loc.__doc__
    assert doc is not None
    bullets = [b for b in _docstring_bullets(doc) if f"``{family.__name__}``" in b]
    assert len(bullets) == 1, (family.__name__, bullets)
    assert re.search(rf"\b{_LOCATION_STATISTIC[family]}\b", bullets[0]), bullets[0]


def test_skill_block_states_the_predictor_is_not_always_the_mean() -> None:
    """The ``skill:`` gotchas tell agents that Gumbel and AsymmetricLaplace need centering."""
    yaml = pytest.importorskip("yaml")
    config = yaml.safe_load((_REPO_ROOT / "great-docs.yml").read_text(encoding="utf-8"))
    gotchas = [g for g in config["skill"]["gotchas"] if "Gumbel" in g]
    assert len(gotchas) == 1, gotchas
    assert "AsymmetricLaplace" in gotchas[0]
    assert "mode" in gotchas[0]


def test_truncated_with_time_varying_bounds_and_scalar_base() -> None:
    """A scalar base is broadcast to the bounds' batch shape before slicing."""
    low = jnp.arange(6.0)[:, None]
    noise = dist.TruncatedNormal(0.0, 1.0, low=low)
    sliced = slice_time(noise, slice(2, 5))
    future = prefix_condition(noise, jnp.zeros((4, 1)))
    assert isinstance(sliced, dist.LeftTruncatedDistribution)
    assert isinstance(future, dist.LeftTruncatedDistribution)
    assert sliced.batch_shape == (3, 1)
    assert jnp.allclose(sliced.low, low[2:5])
    assert jnp.allclose(future.low, low[4:])
    values = low[2:5] + 0.5
    expected = dist.TruncatedNormal(jnp.zeros((3, 1)), 1.0, low=low[2:5])
    assert jnp.allclose(sliced.log_prob(values), expected.log_prob(values))


@pytest.mark.parametrize(
    "noise",
    [
        pytest.param(
            dist.MultivariateNormal(jnp.zeros((2, 6, 3)), jnp.eye(3)).mask(jnp.ones((2, 6), bool)),
            id="masked-mvn",
        ),
        pytest.param(
            dist.Normal(jnp.zeros((2, 6, 3)), 1.0).to_event(1).mask(jnp.ones((2, 6), bool)),
            id="masked-independent",
        ),
    ],
)
def test_masked_event_shaped_base_is_rejected(noise: dist.Distribution) -> None:
    with pytest.raises(NotImplementedError, match="empty event shape"):
        slice_time(noise, slice(1, 4))
    with pytest.raises(NotImplementedError, match="empty event shape"):
        prefix_condition(noise, jnp.zeros((2, 3, 3)))


def test_expanded_mvn_noise_is_rejected_clearly() -> None:
    noise = dist.MultivariateNormal(jnp.zeros(6), jnp.eye(6)).expand((2,))
    shifted = shift_loc(noise, jnp.zeros((6, 1)))
    with pytest.raises(NotImplementedError, match="is not supported"):
        slice_time(shifted, slice(1, 4))


def test_masked_base_without_batch_time_axis_is_rejected() -> None:
    noise = dist.Normal(jnp.zeros(6), 1.0).mask(jnp.ones(6, bool))
    with pytest.raises(NotImplementedError, match="time at batch axis -2"):
        slice_time(noise, slice(1, 4))
    with pytest.raises(NotImplementedError, match="time at batch axis -2"):
        prefix_condition(noise, jnp.zeros((2, 1)))


def test_expanded_event_shaped_base_with_time_axis_is_rejected() -> None:
    base = dist.MultivariateNormal(jnp.zeros((6, 1, 3)), jnp.eye(3))
    noise = dist.ExpandedDistribution(base, (6, 2))
    with pytest.raises(NotImplementedError, match="is not supported"):
        slice_time(noise, slice(1, 4))
    with pytest.raises(NotImplementedError, match="is not supported"):
        prefix_condition(noise, jnp.zeros((2, 3)))


_FUTURE = 4


class TestCellLogProb:
    """`cell_log_prob()`."""

    @pytest.mark.parametrize(
        "wrap",
        [
            lambda d: d.to_event(1),
            lambda d: d.expand((3, _FUTURE, 2)),
            lambda d: d.mask(jnp.arange(_FUTURE)[:, None] != 1),
            lambda d: d.mask(False).expand((3, _FUTURE, 2)).to_event(2),
        ],
        ids=["independent", "expanded", "masked", "nested"],
    )
    def test_wrapper_equals_the_base_family(
        self,
        wrap: Callable[[dist.Distribution], dist.Distribution],
    ) -> None:
        base = dist.StudentT(5.0, jnp.linspace(-1.0, 1.0, _FUTURE * 2).reshape(_FUTURE, 2), 0.7)
        wrapped = wrap(base)
        value = random.normal(random.PRNGKey(0), wrapped.shape())
        got = cell_log_prob(wrapped, value)
        assert got.shape == value.shape
        np.testing.assert_array_equal(got, base.log_prob(value))

    @pytest.mark.parametrize("plate", [(), (2,)], ids=["bare", "plate"])
    @pytest.mark.parametrize("layout", ["series", "time"])
    def test_normal_event_is_the_marginal_of_each_cell(
        self, layout: str, plate: tuple[int, ...]
    ) -> None:
        with jax.enable_x64(True):
            size = 3 if layout == "series" else _FUTURE
            factor = random.normal(random.PRNGKey(0), (size, size))
            cov = factor @ factor.T + jnp.eye(size)
            if layout == "series":
                mean = random.normal(random.PRNGKey(1), (_FUTURE, 3))
                variance = jnp.diag(cov)
                fn = dist.MultivariateNormal(mean, covariance_matrix=cov)
            else:
                mean = random.normal(random.PRNGKey(1), (_FUTURE, 1))
                variance = jnp.diag(cov)[:, None]
                fn = shift_loc(dist.MultivariateNormal(jnp.zeros(_FUTURE), cov), mean)
                assert fn.event_shape == (_FUTURE, 1)
            fn = fn.expand((*plate, *fn.batch_shape))
            value = random.normal(random.PRNGKey(2), fn.shape())
            got = cell_log_prob(fn, value)
        assert got.shape == (*plate, _FUTURE, size if layout == "series" else 1)
        expected = normal_log_pdf(np.asarray(value), np.asarray(mean), np.asarray(variance))
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    def test_low_rank_normal_is_the_marginal_of_each_cell(self) -> None:
        with jax.enable_x64(True):
            fn = dist.LowRankMultivariateNormal(
                random.normal(random.PRNGKey(0), (_FUTURE, 3)),
                random.normal(random.PRNGKey(1), (3, 2)),
                jnp.array([0.5, 1.0, 2.0]),
            )
            value = random.normal(random.PRNGKey(2), fn.shape())
            got = cell_log_prob(fn, value)
            expected = dist.Normal(fn.mean, jnp.sqrt(fn.variance)).log_prob(value)
        assert got.shape == (_FUTURE, 3)
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    def test_rejects_a_multivariate_student_t(self) -> None:
        fn = dist.MultivariateStudentT(4.0, jnp.zeros((_FUTURE, 3)), jnp.eye(3))
        with pytest.raises(ValueError, match=r"MultivariateStudentT with event shape \(3,\)"):
            cell_log_prob(fn, jnp.zeros((_FUTURE, 3)))

    @pytest.mark.parametrize(
        "make_fn",
        [lambda: dist.TruncatedNormal(0.0, 1.0, low=0.0), lambda: dist.Gamma(2.0, 1.0)],
        ids=["truncated", "gamma"],
    )
    def test_outside_the_support_is_minus_inf(
        self,
        make_fn: Callable[[], dist.Distribution],
    ) -> None:
        value = jnp.ones((_FUTURE, 1)).at[1, 0].set(-1.0)
        with numpyro.validation_enabled(False):
            fn = make_fn()
            assert jnp.asarray(fn.log_prob(value))[1, 0] != -jnp.inf
            got = cell_log_prob(fn, value)
        assert got[1, 0] == -jnp.inf
        assert bool(jnp.all(jnp.isfinite(jnp.delete(got, 1, axis=0))))
