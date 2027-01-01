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
"""Tests for producing draws (``numpyro_forecast.predictive``) and the offload helpers."""

import os
import subprocess
import sys
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from unittest import mock

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from conftest import (
    assert_host_resident,
    assert_numpy_host,
    assert_pinned_host_resident,
    commit_host,
    empty_covariates,
    fail_devices_for,
    identity_mean,
    keep_carry,
    normal_log_pdf,
    nuts_samples,
    poisson_model,
    rw_model,
    svi_guide_params,
)
from jax import random
from jax.typing import ArrayLike
from numpyro.contrib.module import eqx_module, random_eqx_module
from numpyro.distributions.transforms import HaarTransform
from numpyro.handlers import substitute
from numpyro.infer import MCMC, NUTS, SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoDelta, AutoNormal
from numpyro.infer.reparam import LocScaleReparam

import numpyro_forecast
from numpyro_forecast.evaluate import backtest
from numpyro_forecast.exceptions import (
    DeviceMemoryError,
    DevicePlatformError,
    HostMemoryKindError,
    MissingPosteriorSiteWarning,
)
from numpyro_forecast.models import Horizon, innovations, markov_series, predict, ssoe
from numpyro_forecast.offload import (
    WARNING_SKIP_PREFIXES,
    _host_memory_kind,
    _host_sharding,
    _is_cpu_committed,
    _is_host_resident,
    _memory_budget_line,
    chunk_indices,
    device_view,
    draw_chunked,
    leaf_view,
    oom_advice,
    resolve_device,
    stitch_chunks,
    transfer,
)
from numpyro_forecast.predictive import (
    _chunked_draws,
    _sample_axis_size,
    draw_posterior,
    forecast,
    forecast_log_density,
    log_predictive_density,
    predict_in_sample,
)
from numpyro_forecast.reparam import time_reparam
from numpyro_forecast.typing import Array, ForecastModel
from numpyro_forecast.var import var_step


def _fit_data(
    t: int = 30, num_steps: int = 40
) -> tuple[ForecastModel, Array, AutoNormal, dict[str, Array]]:
    model = rw_model
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (t, 1)), axis=-2)
    guide, params = svi_guide_params(t, num_steps=num_steps)
    return model, data, guide, params


def test_forecast_accepts_raw_mcmc_get_samples() -> None:
    """Raw ``MCMC(kernel(model)).get_samples()`` forecasts, with no fit-wrapper.

    Moved from ``test_kernels.py`` (roadmap §3): proves that plain NumPyro MCMC
    output flows straight into `forecast()`, the compatibility invariant that
    matters now that there is no fit-wrapper between them.
    """
    data = jnp.zeros((15, 1))
    covariates = empty_covariates(15)
    mcmc = MCMC(NUTS(rw_model), num_warmup=10, num_samples=10, progress_bar=False)
    mcmc.run(random.PRNGKey(0), covariates, data)
    samples = mcmc.get_samples()
    fc = forecast(random.PRNGKey(2), rw_model, samples, data, empty_covariates(18))
    assert fc.shape == (10, 3, 1)
    assert jnp.all(jnp.isfinite(fc))


def test_forecast_shape_and_finite() -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    fc = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36))
    assert fc.shape == (10, 6, 1)
    assert bool(jnp.all(jnp.isfinite(fc)))


def test_forecast_batched_shape_and_finite() -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    fc = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3)
    assert fc.shape == (10, 6, 1)
    assert bool(jnp.all(jnp.isfinite(fc)))


def test_forecast_parallel_matches_serial() -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    serial = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), parallel=False)
    vmapped = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), parallel=True)
    assert vmapped.shape == serial.shape == (10, 6, 1)
    assert jnp.allclose(vmapped, serial, atol=1e-4)


def test_forecast_parallel_matches_serial_batched() -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    serial = forecast(
        random.PRNGKey(3), model, post, data, empty_covariates(36), parallel=False, batch_size=3
    )
    vmapped = forecast(
        random.PRNGKey(3), model, post, data, empty_covariates(36), parallel=True, batch_size=3
    )
    assert jnp.allclose(vmapped, serial, atol=1e-4)


def test_forecast_rejects_covariates_not_longer() -> None:
    model, data, guide, params = _fit_data(num_steps=20)
    post = draw_posterior(random.PRNGKey(2), guide, params, 5)
    with pytest.raises(ValueError, match="covariates must extend beyond data"):
        forecast(random.PRNGKey(3), model, post, data, empty_covariates(30))


def test_forecast_rejects_covariates_without_time_axis() -> None:
    post = {"level": jnp.zeros(4), "drift": jnp.zeros((4, 6, 1))}
    with pytest.raises(
        ValueError, match=r"covariates must have time at axis -2.*got shape \(8,\)"
    ):
        forecast(random.PRNGKey(3), rw_model, post, jnp.zeros((6, 1)), jnp.arange(8.0))


def test_forecast_rejects_data_without_observations() -> None:
    """A cold-start series with no observations names the cause, not the empty plate."""
    post = {"level": jnp.zeros(4), "drift": jnp.zeros((4, 0, 1))}
    with pytest.raises(ValueError, match="data has no observed time steps"):
        forecast(random.PRNGKey(3), rw_model, post, jnp.zeros((0, 1)), empty_covariates(8))


@pytest.mark.parametrize("level", [jnp.array(0.0), 0.0])
def test_forecast_rejects_posterior_leaf_without_sample_axis(level: ArrayLike) -> None:
    post = {"level": level, "drift": jnp.zeros((4, 6, 1))}
    with pytest.raises(ValueError, match=r"posterior sites \['level'\] have no sample axis"):
        forecast(random.PRNGKey(3), rw_model, post, jnp.zeros((6, 1)), empty_covariates(8))


def _handwritten_rw_model(covariates: Array, data: Array | None = None) -> None:
    """A random walk that registers its own ``"obs"`` and ``"forecast"`` sites, no `predict()`."""
    h = Horizon.from_data(covariates, data)
    level = jnp.cumsum(innovations(h, "drift", dist.Normal(0.0, 0.1)), axis=-2)
    numpyro.sample("obs", dist.Normal(level[..., : h.t_obs, :], 0.1), obs=data)
    if h.future > 0:
        numpyro.deterministic("forecast", level[..., h.t_obs :, :])


@pytest.mark.parametrize(
    ("driver", "model", "posterior", "match"),
    [
        pytest.param(
            "forecast",
            rw_model,
            {"drift": jnp.zeros((4, 3, 1))},
            r"site 'drift' to have 5 time steps at axis -2 \(the size of the 'time' plate\), "
            r"but its value has shape \(3, 1\)\. The usual cause is a posterior drawn for a "
            r"different training length",
            id="short-posterior",
        ),
        pytest.param(
            "predict_in_sample",
            _handwritten_rw_model,
            {"drift": jnp.zeros((4, 7, 1))},
            r"site 'drift' to have 5 time steps .* has shape \(7, 1\)",
            id="long-posterior-hidden-by-sliced-obs",
        ),
        pytest.param(
            "forecast",
            time_reparam(rw_model, "haar"),
            {"drift_haar": jnp.zeros((4, 7, 1))},
            r"site 'drift' to have 5 time steps .* has shape \(7, 1\)",
            id="time-reparam",
        ),
        pytest.param(
            "predict_in_sample",
            rw_model,
            {"drift": jnp.zeros((4, 5))},
            r"the value of site 'drift' to have at least 2 axes, with time at axis -2 .* "
            r"has shape \(5,\)\. A univariate series keeps a size-1 observation axis",
            id="squeezed-posterior-leaf",
        ),
    ],
)
def test_innovations_rejects_posterior_fit_on_another_window(
    driver: str, model: ForecastModel, posterior: Mapping[str, Array], match: str
) -> None:
    """Issue #168: a posterior value of another length raises at the `innovations()` site.

    NumPyro substitutes the value without checking it against the time plate,
    so a posterior fit on a shorter window used to shorten the forecast, and a
    longer one went unnoticed by `predict_in_sample()` when the model sliced
    its own ``"obs"`` site to the covariates.
    """
    with pytest.raises(ValueError, match=rf"^innovations expects {match}"):
        _run_driver(driver, model, posterior, None)


def test_innovations_rejects_a_horizon_value_of_another_length() -> None:
    """A plain ``Predictive`` call reaches the check of a substituted ``_future`` value.

    The drivers reject a posterior that holds a horizon site before the model
    runs (issue #161), so only a direct NumPyro call gets this far.
    """
    posterior = {"drift": jnp.zeros((4, 5, 1)), "drift_future": jnp.zeros((4, 6, 1))}
    predictive = Predictive(rw_model, posterior_samples=posterior)
    with pytest.raises(
        ValueError,
        match=(
            r"^innovations expects site 'drift_future' to have 3 time steps .* 'time_future' "
            r"plate.* has shape \(6, 1\)\. The usual cause is a posterior that holds the "
            r"forecast-horizon site"
        ),
    ):
        predictive(random.PRNGKey(0), empty_covariates(8), jnp.zeros((5, 1)))


def _plate_rw_model(covariates: Array, data: Array | None = None) -> None:
    """A random walk whose time latents are plain plate sites, not `innovations()` sites."""
    h = Horizon.from_data(covariates, data)
    with numpyro.plate("steps", h.t_obs, dim=-2):
        drift = jnp.asarray(numpyro.sample("drift", dist.Normal(0.0, 0.1)))
    if h.future > 0:
        with numpyro.plate("steps_future", h.future, dim=-2):
            drift_future = jnp.asarray(numpyro.sample("drift_future", dist.Normal(0.0, 0.1)))
        drift = jnp.concatenate([drift, drift_future], axis=-2)
    predict(h, dist.Normal(0.0, 0.1), jnp.cumsum(drift, axis=-2))


@pytest.mark.parametrize(
    ("posterior_rows", "batch_size"),
    [(3, None), (7, 3)],
    ids=["short-posterior", "long-posterior-chunked"],
)
def test_forecast_rejects_draws_of_another_length(
    posterior_rows: int, batch_size: int | None
) -> None:
    """Issue #168: forecast draws must have one step per covariate row past ``data``.

    A time latent outside `innovations()` takes the posterior's length, so a
    posterior fit on 3 (or 7) steps used to return 1 (or 5) forecast steps
    for 5 observed steps and a 3-step horizon, without an error.
    """
    posterior = {"drift": jnp.zeros((4, posterior_rows, 1))}
    got = posterior_rows + 3 - 5
    with pytest.raises(
        ValueError,
        match=(
            r"^forecast expects the model's 'forecast' site to have 3 time steps at axis -2 "
            r"\(covariates\.shape\[-2\] - data\.shape\[-2\]\), but it has shape "
            rf"\({got}, 1\) per draw\. .*they must have 5 rows"
        ),
    ):
        _run_driver("forecast", _plate_rw_model, posterior, batch_size)


def test_forecast_names_a_posterior_shorter_than_the_observed_data() -> None:
    """A posterior too short to cover ``data`` fails in `predict()`, which names the cause.

    A time latent outside `innovations()` takes the posterior's length: a
    posterior fit on 1 step gives a 4-row predictor (1 step plus the 3-step
    horizon) for 5 observed steps. That distribution does not broadcast against
    the data, so `predict()` raises before `forecast()` checks the draws, and
    its message must name the posterior, as the driver message of issue #168
    does.
    """
    with pytest.raises(
        ValueError,
        match=(
            r"^predict expects .*A posterior drawn for a different training length also causes "
            r"this when its time latents are not innovations\(\) sites: they must have 5 rows"
        ),
    ):
        _run_driver("forecast", _plate_rw_model, {"drift": jnp.zeros((4, 1, 1))}, None)


def test_predict_in_sample_rejects_draws_of_another_length() -> None:
    """Issue #168: the ``obs`` draws must span the covariates, not the posterior's rows."""
    with pytest.raises(
        ValueError,
        match=(
            r"^predict_in_sample expects the model's 'obs' site to have 5 time steps at axis -2 "
            r"\(one per row of the in-sample covariates\), but it has shape \(3, 1\) per draw\. "
            r".*they must have 5 rows"
        ),
    ):
        _run_driver("predict_in_sample", _plate_rw_model, {"drift": jnp.zeros((4, 3, 1))}, None)


def _squeezed_forecast_model(covariates: Array, data: Array | None = None) -> None:
    """A model whose ``"forecast"`` site drops the observation axis: ``(future,)`` per draw."""
    h = Horizon.from_data(covariates, data)
    loc = numpyro.sample("loc", dist.Normal(0.0, 1.0))
    numpyro.deterministic("forecast", jnp.full((h.future,), loc))


def test_forecast_rejects_site_without_observation_axis() -> None:
    """A ``(future,)`` site raises a layout error; its only axis is not read as time at ``-2``."""
    with pytest.raises(
        ValueError,
        match=r"^forecast expects each draw .* has shape \(3,\) per draw\. A univariate series",
    ):
        _run_driver("forecast", _squeezed_forecast_model, {"loc": jnp.zeros(4)}, None)


def test_predict_in_sample_shape_and_finite() -> None:
    model, _data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    obs = predict_in_sample(random.PRNGKey(3), model, post, empty_covariates(30))
    assert obs.shape == (10, 30, 1)
    assert bool(jnp.all(jnp.isfinite(obs)))


def test_predict_in_sample_batched_matches_unbatched_shape() -> None:
    model, _data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    full = predict_in_sample(random.PRNGKey(3), model, post, empty_covariates(30))
    batched = predict_in_sample(random.PRNGKey(3), model, post, empty_covariates(30), batch_size=3)
    assert batched.shape == full.shape == (10, 30, 1)
    assert bool(jnp.all(jnp.isfinite(batched)))


def test_predict_in_sample_parallel_matches_serial() -> None:
    model, _data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    serial = predict_in_sample(
        random.PRNGKey(3), model, post, empty_covariates(30), parallel=False
    )
    vmapped = predict_in_sample(
        random.PRNGKey(3), model, post, empty_covariates(30), parallel=True
    )
    assert vmapped.shape == serial.shape == (10, 30, 1)
    assert jnp.allclose(vmapped, serial, atol=1e-4)


def test_sample_axis_size_rejects_empty() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _sample_axis_size({})


def test_sample_axis_size_rejects_zero_draws() -> None:
    with pytest.raises(ValueError, match=r"^posterior leaves must contain at least one draw"):
        _sample_axis_size({"a": jnp.zeros((0, 1)), "b": jnp.zeros((0, 3))})


def test_sample_axis_size_rejects_ragged_sample_axis() -> None:
    posterior = {"a": jnp.zeros((5, 1)), "b": jnp.zeros((6, 1))}
    with pytest.raises(ValueError, match="disagree on the sample axis"):
        _sample_axis_size(posterior)


def test_forecast_rejects_zero_draw_posterior() -> None:
    posterior = {"drift": jnp.zeros((0, 5, 1))}
    with pytest.raises(ValueError, match=r"^posterior leaves must contain at least one draw"):
        forecast(random.PRNGKey(0), rw_model, posterior, jnp.zeros((5, 1)), empty_covariates(8))


def test_predict_in_sample_rejects_zero_draw_posterior() -> None:
    posterior = {"drift": jnp.zeros((0, 5, 1))}
    with pytest.raises(ValueError, match=r"^posterior leaves must contain at least one draw"):
        predict_in_sample(random.PRNGKey(0), rw_model, posterior, empty_covariates(5))


def test_sample_axis_size_rejects_leaves_without_sample_axis() -> None:
    posterior = {"a": jnp.zeros(()), "b": jnp.zeros((5, 1)), "c": np.zeros(())}
    with pytest.raises(ValueError, match=r"posterior sites \['a', 'c'\] have no sample axis"):
        _sample_axis_size(posterior)


def test_sample_axis_size_returns_shared_length() -> None:
    posterior = {"a": jnp.zeros((5, 1)), "b": jnp.zeros((5, 3))}
    assert _sample_axis_size(posterior) == 5


def test_chunk_indices_rejects_non_positive_batch() -> None:
    with pytest.raises(ValueError, match="batch_size must be positive"):
        chunk_indices(5, 0)


def test_chunk_indices_wraps_final_block() -> None:
    blocks = chunk_indices(10, 4)
    assert [tuple(int(i) for i in block) for block in blocks] == [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (8, 9, 0, 1),
    ]


def test_chunk_indices_no_wrap_when_exact_multiple() -> None:
    blocks = chunk_indices(8, 4)
    assert [tuple(int(i) for i in block) for block in blocks] == [(0, 1, 2, 3), (4, 5, 6, 7)]


def test_chunked_draws_splits_wraps_and_truncates() -> None:
    """The chunk driver feeds fixed-size wrapped chunks, distinct subkeys, and truncates."""
    calls: list[tuple[Array, Array]] = []

    def predict_fn(key: Array, post: Mapping[str, "Array | np.ndarray"]) -> Array:
        calls.append((key, jnp.asarray(post["x"])))
        return jnp.asarray(post["x"]) * 2.0

    posterior = {"x": jnp.arange(10.0)[:, None]}
    out = _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4)
    assert out.shape == (10, 1)
    assert jnp.allclose(out, posterior["x"] * 2.0)
    assert [chunk.shape for _, chunk in calls] == [(4, 1), (4, 1), (4, 1)]
    assert jnp.array_equal(calls[-1][1][:, 0], jnp.array([8.0, 9.0, 0.0, 1.0]))
    keys = [key for key, _ in calls] + [random.PRNGKey(0)]
    raw = [tuple(int(x) for x in jnp.ravel(random.key_data(k))) for k in keys]
    assert len(set(raw)) == len(raw)


@pytest.mark.parametrize("batch_size", [None, 10, 64])
def test_chunked_draws_unchunked_passthrough(batch_size: int | None) -> None:
    """batch_size None or >= the sample count calls predict_fn once with the parent key."""
    calls: list[Array] = []

    def predict_fn(key: Array, post: Mapping[str, "Array | np.ndarray"]) -> Array:
        calls.append(key)
        return jnp.asarray(post["x"])

    posterior = {"x": jnp.arange(10.0)[:, None]}
    parent = random.PRNGKey(0)
    out = _chunked_draws(parent, predict_fn, posterior, batch_size)
    assert out.shape == (10, 1)
    assert len(calls) == 1
    assert jnp.array_equal(random.key_data(calls[0]), random.key_data(parent))


@pytest.mark.parametrize("num_samples", [1, 3, 4, 5, 12])
def test_forecast_chunked_shapes_and_finite(num_samples: int) -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, num_samples)
    fc = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=4)
    assert fc.shape == (num_samples, 6, 1)
    assert bool(jnp.all(jnp.isfinite(fc)))


def test_forecast_chunked_close_to_unchunked() -> None:
    model, data, guide, params = _fit_data()
    n = 400
    post = draw_posterior(random.PRNGKey(2), guide, params, n)
    chunked = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=8)
    unchunked = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36))
    assert chunked.shape == unchunked.shape == (n, 6, 1)
    standard_error = unchunked.std(axis=0) / jnp.sqrt(n)
    assert jnp.all(
        jnp.abs(chunked.mean(axis=0) - unchunked.mean(axis=0)) < 8.0 * standard_error + 0.05
    )


def test_single_compile_while_chunking(count_compilations) -> None:
    """Invariant I3: one compile per `forecast()` call, whatever the chunk count.

    The wrapped index blocks make every chunk share the ``(batch_size, future,
    obs)`` shape, so the predictive a call builds compiles a single variant and
    is reused for every chunk. Nothing is cached across calls (issue #167), so
    after a warm-up sweep (which compiles the eager gather, split and stitch
    helpers once) every call costs exactly one compilation: the sweep below
    runs 2, 2 and 3 chunks.
    """
    model, data, guide, params = _fit_data()
    covariates = empty_covariates(36)
    posteriors = [draw_posterior(random.PRNGKey(2), guide, params, n) for n in (5, 8, 12)]
    jax.block_until_ready(posteriors)

    def _sweep() -> list[int]:
        counts = []
        for post in posteriors:
            with count_compilations() as tally:
                jax.block_until_ready(
                    forecast(random.PRNGKey(3), model, post, data, covariates, batch_size=4)
                )
            counts.append(tally.count)
        return counts

    _sweep()
    assert _sweep() == [1, 1, 1]


def _offset_level_model(settings: dict[str, float]) -> ForecastModel:
    """Build a constant-level model whose mean reads ``settings["offset"]`` at trace time."""

    def model(covariates: Array, data: Array | None = None) -> None:
        h = Horizon.from_data(covariates, data)
        level = jnp.asarray(numpyro.sample("level", dist.Normal(0.0, 1.0)))
        mean = jnp.full((h.duration, 1), level + settings["offset"])
        predict(h, dist.Normal(0.0, 0.01), mean)

    return model


@dataclass
class _ScaledLevelModel:
    """A callable model object; ``@dataclass`` sets ``__hash__ = None``, so it is unhashable."""

    scale: float = 0.01

    def __call__(self, covariates: Array, data: Array | None = None) -> None:
        h = Horizon.from_data(covariates, data)
        level = jnp.asarray(numpyro.sample("level", dist.Normal(0.0, 1.0)))
        predict(h, dist.Normal(0.0, self.scale), jnp.full((h.duration, 1), level))


def _run_driver(
    driver: str, model: ForecastModel, posterior: Mapping[str, Array], batch_size: int | None
) -> Array | np.ndarray:
    """Call `forecast()` (5 observed steps, 3 future) or `predict_in_sample()` (5 steps)."""
    data, covariates = jnp.zeros((5, 1)), empty_covariates(8)
    if driver == "forecast":
        return forecast(
            random.PRNGKey(0), model, posterior, data, covariates, batch_size=batch_size
        )
    return predict_in_sample(
        random.PRNGKey(0), model, posterior, covariates[:5], batch_size=batch_size
    )


@pytest.mark.parametrize("batch_size", [None, 3])
@pytest.mark.parametrize("driver", ["forecast", "predict_in_sample"])
def test_drivers_read_mutable_model_state_at_call_time(
    driver: str, batch_size: int | None
) -> None:
    """Issue #167: a value the model reads is not frozen by an earlier driver call.

    The model reads a mutable mapping (the same mechanism as a notebook global).
    The second call has the same model object and the same shapes, so a
    cross-call compile cache keyed on the model would replay the first program.
    """
    settings = {"offset": 0.0}
    model = _offset_level_model(settings)
    posterior = {"level": jnp.zeros(4)}
    before = _run_driver(driver, model, posterior, batch_size)
    settings["offset"] = 100.0
    after = _run_driver(driver, model, posterior, batch_size)
    assert np.allclose(np.asarray(after) - np.asarray(before), 100.0, atol=1e-3)


@pytest.mark.parametrize("batch_size", [None, 3])
@pytest.mark.parametrize("driver", ["forecast", "predict_in_sample"])
def test_drivers_accept_unhashable_callable_models(driver: str, batch_size: int | None) -> None:
    """Issue #167: a callable model need not be hashable (a plain ``@dataclass``)."""
    model = _ScaledLevelModel()
    with pytest.raises(TypeError, match="unhashable"):
        hash(model)
    posterior = {"level": jnp.linspace(-1.0, 1.0, 4)}
    draws = _run_driver(driver, model, posterior, batch_size)
    site = "forecast" if driver == "forecast" else "obs"
    reference = _run_driver(driver, _offset_level_model({"offset": 0.0}), posterior, batch_size)
    assert draws.shape == reference.shape == (4, 3 if site == "forecast" else 5, 1)
    assert np.allclose(np.asarray(draws), np.asarray(reference), atol=1e-6)
    plain = Predictive(model, posterior, return_sites=[site])
    args = (
        (empty_covariates(8), jnp.zeros((5, 1))) if site == "forecast" else (empty_covariates(5),)
    )
    if batch_size is None:
        assert np.allclose(np.asarray(draws), plain(random.PRNGKey(0), *args)[site], atol=1e-5)


def test_handlers_around_a_driver_call_apply_after_an_earlier_compile() -> None:
    """A handler around `forecast()` is honored even if the same model compiled without it.

    The predictive is compiled per call, so it never replays a trace compiled
    under different (or no) effect handlers. This is what lets
    ``numpyro.handlers`` and dynestyx's ``Filter``/``Smoother``/``Simulator``
    wrap a driver call (`numpyro_forecast.contrib.dynestyx`).
    """
    model, data, guide, params = _fit_data()
    covariates = empty_covariates(36)
    post = draw_posterior(random.PRNGKey(2), guide, params, 8)
    plain = forecast(random.PRNGKey(3), model, post, data, covariates)
    shift = {"drift_future": jnp.full((covariates.shape[-2] - data.shape[-2], 1), 100.0)}
    with numpyro.handlers.substitute(data=shift):
        shifted = forecast(random.PRNGKey(3), model, post, data, covariates)
    assert float(shifted.mean()) > float(plain.mean()) + 50.0


def _rw_decentered_model(covariates: Array, data: Array | None = None) -> None:
    """``rw_model`` with a decentered drift: the horizon adds ``drift_future_decentered``."""
    h = Horizon.from_data(covariates, data)
    drift_scale = numpyro.sample("drift_scale", dist.LogNormal(-1.0, 1.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-1.0, 1.0))
    drift = innovations(h, "drift", dist.Normal(0.0, drift_scale), reparam=LocScaleReparam(0))
    predict(h, dist.Normal(0.0, sigma), jnp.cumsum(drift, axis=-2))


@pytest.mark.parametrize("driver", ["forecast", "predict_in_sample"])
def test_drivers_reject_the_output_of_a_predictive_call_over_a_horizon(driver: str) -> None:
    """Issue #161: a posterior that holds horizon sites raises instead of pinning the draws.

    ``Predictive`` substitutes every posterior sample site by name. Merged into
    the posterior, its output over a horizon pinned the future path of
    `forecast()` to the stale ``drift_future_decentered`` (the auxiliary of the
    decentered horizon drift) and the forecast to ``obs_future``, and its
    ``obs`` (the observed data) pinned every draw of `predict_in_sample()`, with
    no error. ``drift_future`` and ``forecast`` are deterministic and only mark
    the mistake.
    """
    posterior = {
        "drift_scale": jnp.ones(4),
        "sigma": jnp.full(4, 0.05),
        "drift_decentered": jnp.zeros((4, 5, 1)),
    }
    over_horizon = Predictive(_rw_decentered_model, posterior_samples=posterior)(
        random.PRNGKey(1), empty_covariates(8), jnp.zeros((5, 1))
    )
    with pytest.raises(
        ValueError,
        match=r"\['drift_future', 'drift_future_decentered', 'forecast', 'obs_future'\]",
    ):
        _run_driver(driver, _rw_decentered_model, {**posterior, **over_horizon}, None)


def _always_registered_horizon_model(covariates: Array, data: Array | None = None) -> None:
    """A level model that registers its horizon sites on every call, also while training.

    The level is named ``beta_futures`` (the weight of a futures price, say):
    an in-sample site whose name contains ``_future``.
    """
    h = Horizon.from_data(covariates, data)
    level = jnp.asarray(numpyro.sample("beta_futures", dist.Normal(0.0, 1.0)))
    shock = numpyro.sample("shock_future", dist.Normal(0.0, 1.0).expand([h.future, 1]).to_event(2))
    numpyro.sample("obs", dist.Normal(jnp.full((h.t_obs, 1), level), 0.1).to_event(2), obs=data)
    numpyro.deterministic("forecast", level + jnp.asarray(shock))


def test_drivers_drop_the_empty_horizon_keys_of_a_training_posterior() -> None:
    """Issue #161: a training posterior passes, with its empty horizon keys dropped.

    A site that the model registers on every call lands in the training
    posterior with a size-0 time axis (MCMC also keeps deterministic sites).
    Such a key holds nothing to pin, so the drivers drop it and draw the site
    from the prior, as for a posterior without it. Substituted, the empty
    ``shock_future`` gave the ``"forecast"`` site no steps (a misleading
    training-length error) and shifted the in-sample draws. An in-sample name
    that only contains ``_future`` (``beta_futures``) is no horizon site.
    """
    mcmc = MCMC(
        NUTS(_always_registered_horizon_model), num_warmup=5, num_samples=4, progress_bar=False
    )
    mcmc.run(random.PRNGKey(0), empty_covariates(5), jnp.zeros((5, 1)))
    posterior = mcmc.get_samples()
    assert {name: leaf.shape for name, leaf in posterior.items()} == {
        "beta_futures": (4,),
        "shock_future": (4, 0, 1),
        "forecast": (4, 0, 1),
    }
    without_empty = {"beta_futures": posterior["beta_futures"]}
    for driver in ("forecast", "predict_in_sample"):
        draws = _run_driver(driver, _always_registered_horizon_model, posterior, None)
        reference = _run_driver(driver, _always_registered_horizon_model, without_empty, None)
        assert np.array_equal(np.asarray(draws), np.asarray(reference))


def test_predict_in_sample_ignores_an_obs_key_in_the_posterior() -> None:
    """Issue #260: an ``"obs"`` key in the posterior does not pin the in-sample draws.

    ``Predictive`` substitutes every posterior sample site by name. The ``"obs"``
    output of a ``Predictive`` call with ``data``, merged into the posterior,
    made every draw equal to the observed data. The driver now draws ``"obs"``
    from the posterior latents as if the key were absent.
    """
    t = 6
    covariates = empty_covariates(t)
    data = 0.1 * random.normal(random.PRNGKey(0), (t, 1))
    posterior = {
        "drift_scale": jnp.ones(4),
        "sigma": jnp.full(4, 0.05),
        "drift": jnp.zeros((4, t, 1)),
    }
    observed = Predictive(rw_model, posterior_samples=posterior)(
        random.PRNGKey(1), covariates, data
    )
    assert set(observed) == {"obs"}
    draws = predict_in_sample(random.PRNGKey(2), rw_model, {**posterior, **observed}, covariates)
    reference = predict_in_sample(random.PRNGKey(2), rw_model, posterior, covariates)
    assert np.array_equal(np.asarray(draws), np.asarray(reference))
    assert not np.allclose(np.asarray(draws), np.asarray(data))


def test_predict_in_sample_rejects_a_posterior_that_holds_only_obs() -> None:
    """The output of a ``Predictive`` call with ``data``, passed alone, names the dropped key."""
    observed = {"obs": jnp.zeros((4, 6, 1))}
    with pytest.raises(ValueError, match=r"posterior holds only the 'obs' site"):
        predict_in_sample(random.PRNGKey(0), rw_model, observed, empty_covariates(6))


def _shared_level_model(covariates: Array, data: Array | None = None) -> None:
    """A level shared by every series, with a ``(duration, 1)`` predictor and no series plate."""
    h = Horizon.from_data(covariates, data)
    level = numpyro.sample("level", dist.Normal(0.0, 1.0))
    predict(h, dist.Normal(0.0, 1.0), jnp.full((h.duration, 1), level))


def _shared_level_plate_model(covariates: Array, data: Array | None = None) -> None:
    """`_shared_level_model` with `predict()` inside a size-3 series plate at ``dim=-1``."""
    h = Horizon.from_data(covariates, data)
    level = numpyro.sample("level", dist.Normal(0.0, 1.0))
    with numpyro.plate("series", 3, dim=-1):
        predict(h, dist.Normal(0.0, 1.0), jnp.full((h.duration, 1), level))


@pytest.mark.parametrize(
    ("data_shape", "expected"),
    [((5, 3), r"\(2, 3\)"), ((2, 5, 1), r"\(2, 2, 1\)")],
    ids=["series", "batch"],
)
def test_forecast_rejects_a_predictor_shared_across_series_without_a_plate(
    data_shape: tuple[int, ...], expected: str
) -> None:
    """Issue #259: a ``(duration, 1)`` predictor over wider data raises.

    The ``"obs"`` density broadcasts the predictor over every series, so the
    fit scores each series, but ``"obs_future"`` was drawn without the series
    axis (or the batch axes): the forecast had one column, shared by every
    series, and no error.
    """
    with pytest.raises(
        ValueError, match=rf"end in the axes {expected} per draw.* but it has shape \(2, 1\)"
    ):
        forecast(
            random.PRNGKey(0),
            _shared_level_model,
            {"level": jnp.zeros(4)},
            jnp.zeros(data_shape),
            empty_covariates(7),
        )


def test_forecast_draws_each_series_of_a_shared_predictor_inside_a_plate() -> None:
    """Inside a size-3 series plate the shared predictor forecasts three independent series."""
    draws = forecast(
        random.PRNGKey(0),
        _shared_level_plate_model,
        {"level": jnp.zeros(4)},
        jnp.zeros((5, 3)),
        empty_covariates(7),
    )
    assert draws.shape == (4, 2, 3)
    assert not np.allclose(np.asarray(draws[..., 0]), np.asarray(draws[..., 1]))


def _cpu() -> jax.Device:
    return jax.devices("cpu")[0]


def test_resolve_device_none_passthrough() -> None:
    assert resolve_device(None) is None


def test_resolve_device_accepts_platform_string_and_device() -> None:
    cpu = _cpu()
    assert resolve_device("cpu") == cpu
    assert resolve_device(cpu) is cpu


def test_chunked_draws_device_commits_result() -> None:
    """With ``device`` set the stitched draws are committed there, values unchanged."""

    def predict_fn(key: Array, post: Mapping[str, "Array | np.ndarray"]) -> Array:
        return jnp.asarray(post["x"]) * 2.0

    posterior = {"x": jnp.arange(10.0)[:, None]}
    plain = _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4)
    committed = _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4, _cpu())
    assert isinstance(committed, jax.Array)
    assert committed.devices() == {_cpu()}
    assert jnp.array_equal(plain, committed)


def test_chunked_draws_transfers_each_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Memory contract: every chunk is committed to the device, not just the result.

    CPU CI cannot observe accelerator memory, so the per-chunk ``device_put``
    calls are the testable proxy for "each chunk leaves the accelerator before
    the next is drawn".
    """
    transfers: list[tuple[int, ...]] = []
    real_device_put = jax.device_put

    def spy_device_put(x: Array, device: jax.Device) -> Array:
        transfers.append(tuple(x.shape))
        return real_device_put(x, device)

    monkeypatch.setattr(jax, "device_put", spy_device_put)
    posterior = {"x": jnp.arange(10.0)[:, None]}
    _chunked_draws(
        random.PRNGKey(0), lambda _key, post: jnp.asarray(post["x"]), posterior, 4, _cpu()
    )
    assert transfers == [(4, 1), (4, 1), (4, 1), (10, 1)]


def test_forecast_device_bitwise_matches_no_device() -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    plain = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3)
    hosted = forecast(
        random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3, device="cpu"
    )
    assert isinstance(hosted, jax.Array)
    assert hosted.devices() == {_cpu()}
    assert jnp.array_equal(plain, hosted)


def test_predict_in_sample_device_bitwise_matches_no_device() -> None:
    model, _data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    plain = predict_in_sample(random.PRNGKey(3), model, post, empty_covariates(30), batch_size=4)
    hosted = predict_in_sample(
        random.PRNGKey(3), model, post, empty_covariates(30), batch_size=4, device="cpu"
    )
    assert isinstance(hosted, jax.Array)
    assert hosted.devices() == {_cpu()}
    assert jnp.array_equal(plain, hosted)


def test_forecast_device_string_alias() -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    by_string = forecast(
        random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3, device="cpu"
    )
    by_device = forecast(
        random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3, device=_cpu()
    )
    assert jnp.array_equal(by_string, by_device)
    assert isinstance(by_string, jax.Array)
    assert isinstance(by_device, jax.Array)
    assert by_string.devices() == by_device.devices() == {_cpu()}


def test_forecast_unchunked_device_commits_result() -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    plain = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36))
    hosted = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), device="cpu")
    assert isinstance(hosted, jax.Array)
    assert hosted.devices() == {_cpu()}
    assert jnp.array_equal(plain, hosted)


@pytest.mark.parametrize("device", ["cpu", "host"])
def test_single_compile_while_chunking_with_device(count_compilations, device: str) -> None:
    """Off-accelerator transfers keep the one-compile-per-call invariant."""
    model, data, guide, params = _fit_data()
    covariates = empty_covariates(36)
    posteriors = [draw_posterior(random.PRNGKey(2), guide, params, n) for n in (5, 8, 12)]
    jax.block_until_ready(posteriors)

    def _sweep() -> list[int]:
        counts = []
        for post in posteriors:
            with count_compilations() as tally:
                jax.block_until_ready(
                    forecast(
                        random.PRNGKey(3),
                        model,
                        post,
                        data,
                        covariates,
                        batch_size=4,
                        device=device,
                    )
                )
            counts.append(tally.count)
        return counts

    _sweep()
    assert _sweep() == [1, 1, 1]


@pytest.mark.parametrize("device", ["host", "cpu"])
def test_resolve_device_host_resolves_to_the_cpu_device(device: str) -> None:
    """``"host"`` (and ``"cpu"``) resolve to the CPU backend device when it exists.

    That device is pageable host memory: it has no pinned-pool cap, which is
    what makes ``device="host"`` viable for a 50K-series posterior on a GPU host.
    """
    assert resolve_device(device) == jax.devices("cpu")[0]


_FALLBACK_WARNING = r"falls back to device='host'.*NumPy.*set_platform\('cuda,cpu'\)"


def test_resolve_device_host_without_cpu_backend_is_numpy_and_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a CPU backend ``"host"`` is the backend-free NumPy path, with no warning.

    ``numpyro.set_platform("cuda")`` sets ``jax_platforms`` and leaves the CPU
    backend uninitialized. A CUDA client offers no pageable ``jax.Array``
    container, so ``"host"`` copies each chunk with ``jax.device_get`` instead
    (PR #65): fully functional, no pinned-pool cap, hence nothing to warn about.
    """
    monkeypatch.setattr(jax, "devices", fail_devices_for("cpu"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolved = resolve_device("host")
    assert resolved == "numpy"
    assert isinstance(transfer(jnp.arange(4.0), resolved), np.ndarray)


def test_resolve_device_cpu_without_cpu_backend_falls_back_to_numpy_with_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit ``"cpu"`` request that cannot be honored warns and takes the NumPy path."""
    monkeypatch.setattr(jax, "devices", fail_devices_for("cpu"))
    with pytest.warns(UserWarning, match=_FALLBACK_WARNING):
        resolved = resolve_device("cpu")
    assert resolved == "numpy"


@pytest.mark.parametrize("sentinel", ["pinned_host", "numpy"])
def test_resolved_sentinels_pass_through_silently(sentinel: str) -> None:
    """Resolved sentinels (also explicit requests) are idempotent and never warn.

    ``to_datatree`` resolves once and hands the result to both predictive
    drivers, which resolve again; a non-idempotent sentinel would re-warn or
    re-resolve differently.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_device(sentinel) == sentinel


def test_is_host_resident_predicate(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_is_host_resident`` is the one switch behind ``leaf_view``/``device_view``.

    A pinned leaf is host-resident on every backend. A CPU-committed leaf is
    host-resident only when the default backend is an accelerator: on a
    CPU-only machine every array lives on a CPU device, and staging them would
    be pure overhead. An uncommitted leaf is never host-resident.
    """
    x = jnp.arange(6.0).reshape(3, 2)
    pinned = commit_host(x, "pinned")
    on_cpu = commit_host(x, "cpu")

    assert _is_cpu_committed(on_cpu)
    assert not _is_cpu_committed(x)
    assert _is_host_resident(pinned)
    assert not _is_host_resident(on_cpu)
    assert not _is_host_resident(x)

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert _is_host_resident(pinned)
    assert _is_host_resident(on_cpu)
    assert not _is_host_resident(x)


def test_leaf_view_stages_cpu_committed_leaves_as_numpy_under_accelerator_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On an accelerator host a CPU-committed posterior must be gathered in NumPy.

    Indexing a CPU-committed leaf with an uncommitted index array runs the
    gather on the CPU and returns a CPU-committed chunk, which would then drag
    the jitted predictive onto the CPU; a NumPy chunk is placed on the default
    device instead. The view must share the buffer (no copy of a 14 GiB site).
    """
    x = jnp.arange(6.0).reshape(3, 2)
    on_cpu = commit_host(x, "cpu")
    assert leaf_view(on_cpu) is on_cpu

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    viewed = leaf_view(on_cpu)
    assert isinstance(viewed, np.ndarray)
    assert np.array_equal(viewed, np.asarray(x))
    assert viewed.__array_interface__["data"][0] == on_cpu.unsafe_buffer_pointer()


def test_device_view_returns_uncommitted_copy_for_cpu_committed_leaf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CPU-committed metric operand comes back as an *uncommitted* default-device array.

    Uncommitted is deliberate: it follows ``jax.default_device`` and whichever
    other operand is committed, whereas committing to ``jax.devices()[0]`` would
    raise against a truth committed to another accelerator.
    """
    x = jnp.arange(6.0).reshape(3, 2)
    on_cpu = commit_host(x, "cpu")
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")

    viewed = device_view(on_cpu)
    assert isinstance(viewed, jax.Array)
    assert not viewed.committed
    assert jnp.array_equal(viewed, x)


@pytest.mark.parametrize(
    "chunk_shape", [(8,), (4_096, 32)], ids=["scalar-site-96-bytes", "half-MiB-chunks"]
)
def test_stitch_chunks_on_cpu_committed_chunks_is_zero_copy_and_stays_on_cpu(
    chunk_shape: tuple[int, ...],
) -> None:
    """Stitching CPU-committed chunks stays on the CPU device and shares the staged buffer.

    The host peak is chunks plus one stitched copy; a silent alignment-triggered
    copy in the final ``device_put`` would double it, so the result must alias
    the NumPy staging array. jax's CPU client aliases a NumPy buffer only when
    it is 64-byte aligned, which neither small malloc blocks (a scalar site's
    draws) nor glibc's mmap'd large blocks guarantee, so the staging buffer
    must be allocated aligned rather than left to the allocator. ``chunks`` is
    cleared so the per-chunk buffers can be released before the next site is
    stitched.
    """
    cpu = jax.devices("cpu")[0]
    rows = chunk_shape[0]
    num_samples = 3 * rows - 2
    chunks: list[Array | np.ndarray] = [
        commit_host(jnp.arange(float(np.prod(chunk_shape))).reshape(chunk_shape) + 10.0 * i, "cpu")
        for i in range(3)
    ]
    expected = np.concatenate([np.asarray(c) for c in chunks], axis=0)[:num_samples]
    staged: list[np.ndarray] = []
    real_device_put = jax.device_put

    def spy_device_put(x: object, device: object = None, **kwargs: object) -> Array:
        if isinstance(x, np.ndarray):
            staged.append(x)
        return real_device_put(x, device, **kwargs)

    with mock.patch.object(jax, "device_put", spy_device_put):
        stitched = stitch_chunks(chunks, num_samples, cpu)

    assert isinstance(stitched, jax.Array)
    assert stitched.committed
    assert stitched.devices() == {cpu}
    assert stitched.shape == (num_samples, *chunk_shape[1:])
    assert np.array_equal(np.asarray(stitched), expected)
    assert chunks == []
    assert len(staged) == 1
    assert staged[0].ctypes.data % 64 == 0
    assert stitched.unsafe_buffer_pointer() == staged[0].ctypes.data


def test_oom_advice_names_pinned_pool_for_host_memory_errors() -> None:
    """A pinned-pool OOM must not be reported as an accelerator OOM.

    Only an explicit ``device="pinned_host"`` (or the caller's own pinned
    arrays) uses that pool, so the host branch names the cap, points at
    ``device="host"`` (pageable memory), and skips the device budget line.
    """
    msg = (
        "RESOURCE_EXHAUSTED: Out of host memory while trying to allocate 15200000000 bytes "
        "with allocator xla_gpu_host_bfc on device 0."
    )
    with pytest.raises(DeviceMemoryError) as excinfo:
        with oom_advice("posterior drawing", 250):
            raise RuntimeError(msg)
    text = str(excinfo.value)
    assert "pinned host memory" in text
    assert "XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB" in text
    assert "device='host'" in text
    assert "set_platform" not in text
    assert "batch_size (currently 250)" in text
    assert "device memory budget" not in text
    assert "RESOURCE_EXHAUSTED" in str(excinfo.value.__cause__)


def test_host_committed_mixing_semantics() -> None:
    """Pin the documented mixing rule for CPU-committed results on CPU-only CI.

    Mixed with an *uncommitted* array an op runs on the committed CPU device
    and returns a CPU-committed array; mixed with an array committed to another
    device it raises. Two forced host devices stand in for CPU plus accelerator.
    """
    script = """
import jax, jax.numpy as jnp
d0, d1 = jax.devices("cpu")[:2]
a = jax.device_put(jnp.arange(3.0), d0)
mixed = a + jnp.arange(3.0)
assert mixed.committed and mixed.devices() == {d0}, (mixed.committed, mixed.devices())
b = jax.device_put(jnp.arange(3.0), d1)
try:
    a + b
except ValueError:
    print("RAISED")
else:
    print("NO_RAISE")
"""
    result = subprocess.run(  # noqa: S603 - our own interpreter and script, no user input
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env={"XLA_FLAGS": "--xla_force_host_platform_device_count=2", "PATH": ""},
    )
    assert result.stdout.strip() == "RAISED"


def test_resolve_device_missing_platform_raises_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jax, "devices", fail_devices_for("tpu"))
    with pytest.raises(DevicePlatformError, match="platform 'tpu' is not initialized"):
        resolve_device("tpu")


def test_host_memory_kind_prefers_pinned_host() -> None:
    """The CPU backend exposes ``"pinned_host"``, which must win over ``"unpinned_host"``."""
    assert _host_memory_kind(jax.devices()[0]) == "pinned_host"


class _DeviceOnlyMemory:
    """A memory stand-in reporting the ``"device"`` kind."""

    kind = "device"


def test_host_memory_kind_raises_without_a_host_kind() -> None:
    """A device that addresses no host memory kind must raise, not silently degrade.

    ``jax.Device`` is a C-extension (nanobind) type with no Python-accessible
    constructor, so the stub is a ``MagicMock(spec=...)`` rather than a
    subclass: ``spec`` makes ``isinstance(stub, jax.Device)`` true, which is
    what the beartype-checked ``device: jax.Device`` parameter requires. Each
    call builds a fresh mock (a distinct, freshly hashed object) so
    ``_host_memory_kind``'s ``lru_cache`` cannot serve a stale answer cached
    under another test's device.
    """
    stub_device = mock.MagicMock(spec=jax.devices()[0])
    stub_device.addressable_memories.return_value = [_DeviceOnlyMemory()]

    with pytest.raises(HostMemoryKindError, match="exposes no host memory kind"):
        _host_memory_kind(stub_device)


def test_leaf_view_stages_pinned_leaves_as_numpy() -> None:
    """``leaf_view`` is the host-gather switch: a pinned (fallback) leaf becomes NumPy.

    A device-resident array must come back as the *same object* (no copy, no
    round-trip), a host-committed one as ``np.ndarray`` so downstream indexing
    gathers on the host instead of pulling the whole leaf into device memory,
    and a NumPy input must pass straight through.
    """
    x = jnp.arange(6.0).reshape(3, 2)
    hosted = jax.device_put(x, _host_sharding(x))

    assert leaf_view(x) is x
    viewed = leaf_view(hosted)
    assert isinstance(viewed, np.ndarray)
    assert np.array_equal(viewed, np.asarray(x))
    assert isinstance(leaf_view(np.asarray(x)), np.ndarray)


def test_leaf_view_passes_tracers_through() -> None:
    """A tracer has no ``sharding``; ``leaf_view`` must not reach for one.

    Without the passthrough this raises ``AttributeError`` under ``vmap``,
    which would mask the actionable ``VectorizedMetricError`` that
    ``backtest_vectorized`` raises for host-staging metrics.
    """
    seen: list[bool] = []

    def probe(row: Array) -> Array:
        viewed = leaf_view(row)
        seen.append(viewed is row)
        return jnp.sum(jnp.asarray(viewed))

    out = jax.vmap(probe)(jnp.ones((3, 4)))
    assert seen == [True]
    assert np.array_equal(np.asarray(out), np.full((3,), 4.0))


def test_device_view_moves_host_committed_leaves_to_device_memory() -> None:
    """``device_view`` is the metric-kernel-safe counterpart to ``leaf_view``.

    A host-committed leaf must come back as a device-resident ``jax.Array``
    with the same values (so a fused metric kernel never mixes memory kinds),
    a device-resident leaf must come back unchanged in value, and a NumPy
    input must come back as a jax ``Array``.
    """
    x = jnp.arange(6.0).reshape(3, 2)
    hosted = jax.device_put(x, _host_sharding(x))

    viewed = device_view(hosted)
    assert isinstance(viewed, jax.Array)
    assert viewed.sharding.memory_kind == "device"
    assert jnp.array_equal(viewed, x)

    same = device_view(x)
    assert isinstance(same, jax.Array)
    assert jnp.array_equal(same, x)

    from_numpy = device_view(np.asarray(x))
    assert isinstance(from_numpy, jax.Array)
    assert jnp.array_equal(from_numpy, x)


@pytest.mark.parametrize("error", [ValueError, NotImplementedError])
def test_device_view_falls_back_to_numpy_when_device_put_rejects_pinned(
    error: type[Exception],
) -> None:
    """A pinned leaf whose ``device_put`` back to device memory fails is staged via NumPy.

    Some backends reject a memory-kind move outright; the fallback copies the
    leaf through its zero-copy NumPy view onto the default device, so the
    metric kernel still receives a device-resident ``jax.Array`` with the same
    values.
    """
    x = jnp.arange(6.0).reshape(3, 2)
    hosted = jax.device_put(x, _host_sharding(x))

    with mock.patch.object(jax, "device_put", side_effect=error("no memory-kind move")):
        viewed = device_view(hosted)

    assert isinstance(viewed, jax.Array)
    assert viewed.sharding.memory_kind == "device"
    assert not _is_host_resident(viewed)
    assert jnp.array_equal(viewed, x)


def test_memory_budget_line_formats_stats_in_gib() -> None:
    """A backend with memory statistics reports the three budget figures in GiB.

    The CPU backend's ``memory_stats()`` returns ``None``, so the formatted
    branch only runs against a stub device here.
    """
    stub_device = mock.MagicMock(spec=jax.devices()[0])
    stub_device.memory_stats.return_value = {
        "bytes_limit": 2**30,
        "bytes_in_use": 2**29,
        "peak_bytes_in_use": 3 * 2**28,
    }
    with mock.patch.object(jax, "local_devices", return_value=[stub_device]):
        line = _memory_budget_line()
    assert line == (
        "device memory budget: bytes_limit=1.00 GiB, bytes_in_use=0.50 GiB, "
        "peak_bytes_in_use=0.75 GiB"
    )


def test_memory_budget_line_swallows_memory_stats_errors() -> None:
    """A failing ``memory_stats()`` degrades to the placeholder: diagnostics never mask the OOM."""
    stub_device = mock.MagicMock(spec=jax.devices()[0])
    stub_device.memory_stats.side_effect = RuntimeError("no stats")
    with mock.patch.object(jax, "local_devices", return_value=[stub_device]):
        line = _memory_budget_line()
    assert line == "device memory statistics are unavailable on this backend"


def test_device_view_passes_tracers_through() -> None:
    """A tracer has no ``sharding``; ``device_view`` must not reach for one."""
    seen: list[bool] = []

    def probe(row: Array) -> Array:
        viewed = device_view(row)
        seen.append(viewed is row)
        return jnp.sum(jnp.asarray(viewed))

    out = jax.vmap(probe)(jnp.ones((3, 4)))
    assert seen == [True]
    assert np.array_equal(np.asarray(out), np.full((3,), 4.0))


def test_chunked_draws_gathers_pinned_posterior_chunks_on_the_host() -> None:
    """A pinned (fallback) posterior must be indexed as NumPy, not as a jax Array.

    Indexing a pinned ``jax.Array`` with a device-resident index array raises
    (``memory_space of all inputs ... must be the same``), so ``_chunked_draws``
    stages every leaf through ``leaf_view`` first, which keeps the gather on
    the host. Spying on the chunks actually handed to ``predict_fn`` is what
    pins that: drop the ``leaf_view`` call and these leaves come back as
    ``jax.Array``.
    """
    chunk_types: list[type] = []

    def predict_fn(key: Array, post: Mapping[str, "Array | np.ndarray"]) -> Array:
        chunk_types.append(type(post["x"]))
        return jnp.asarray(post["x"]) * 2.0

    posterior = {"x": commit_host(jnp.arange(10.0)[:, None], "pinned")}

    _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4)
    assert len(chunk_types) == 3
    assert all(issubclass(t, np.ndarray) for t in chunk_types), chunk_types

    chunk_types.clear()
    _chunked_draws(random.PRNGKey(0), predict_fn, posterior, None)
    assert [issubclass(t, np.ndarray) for t in chunk_types] == [True]


def test_chunked_draws_gathers_cpu_committed_posterior_on_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On an accelerator host a CPU-committed posterior is gathered in NumPy too.

    Without the staging the gather (committed leaf, uncommitted index) and then
    the jitted predictive would silently run on the CPU.
    """
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    chunk_types: list[type] = []

    def predict_fn(key: Array, post: Mapping[str, "Array | np.ndarray"]) -> Array:
        chunk_types.append(type(post["x"]))
        return jnp.asarray(post["x"]) * 2.0

    posterior = {"x": commit_host(jnp.arange(10.0)[:, None], "cpu")}
    _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4)
    assert len(chunk_types) == 3
    assert all(issubclass(t, np.ndarray) for t in chunk_types), chunk_types


def test_chunked_draws_cpu_device_is_host_resident_and_matches_values() -> None:
    """The resolved host target changes only where draws live, never what they are.

    ``_chunked_draws`` takes the *resolved* device (``forecast`` and
    ``predict_in_sample`` resolve ``"host"`` first), so the CPU device is passed
    directly. Ten samples in chunks of four also exercises the overdraw slice:
    the third chunk wraps around, and the stitched result must be cut back to
    ten rows that match the ``device=None`` result element for element.
    """

    def predict_fn(key: Array, post: Mapping[str, "Array | np.ndarray"]) -> Array:
        return jnp.asarray(post["x"]) * 2.0

    posterior = {"x": jnp.arange(10.0)[:, None]}
    plain = _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4)
    hosted = _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4, jax.devices("cpu")[0])
    assert_host_resident(hosted)
    assert hosted.shape == (10, 1)
    assert np.array_equal(np.asarray(plain), np.asarray(hosted))


def test_chunked_draws_numpy_sentinel_returns_numpy_and_matches_values() -> None:
    """The resolved ``"numpy"`` sentinel inside ``_chunked_draws`` is the backend-free path."""

    def predict_fn(key: Array, post: Mapping[str, "Array | np.ndarray"]) -> Array:
        return jnp.asarray(post["x"]) * 2.0

    posterior = {"x": jnp.arange(10.0)[:, None]}
    plain = _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4)
    hosted = _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4, "numpy")
    assert isinstance(hosted, np.ndarray)
    assert hosted.shape == (10, 1)
    assert np.array_equal(np.asarray(plain), hosted)


def test_chunked_draws_numpy_transfers_each_chunk_via_device_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memory contract of the NumPy path: one ``device_get`` per chunk, nothing pinned."""
    gets: list[tuple[int, ...]] = []
    puts: list[object] = []
    real_device_get = jax.device_get
    real_device_put = jax.device_put

    def spy_device_get(x: Array) -> np.ndarray:
        gets.append(tuple(np.shape(x)))
        return real_device_get(x)

    def spy_device_put(x: Array, device: object = None, **kwargs: object) -> Array:
        puts.append(device)
        return real_device_put(x, device, **kwargs)

    monkeypatch.setattr(jax, "device_get", spy_device_get)
    monkeypatch.setattr(jax, "device_put", spy_device_put)
    posterior = {"x": jnp.arange(10.0)[:, None]}
    _chunked_draws(
        random.PRNGKey(0), lambda _key, post: jnp.asarray(post["x"]), posterior, 4, "numpy"
    )
    assert gets == [(4, 1), (4, 1), (4, 1)]
    assert not any(_is_cpu_target(d) or _is_pinned_target(d) for d in puts)


def test_chunked_draws_pinned_sentinel_is_pinned_and_matches_values() -> None:
    """The resolved ``"pinned_host"`` sentinel inside ``_chunked_draws`` is the pinned fallback."""

    def predict_fn(key: Array, post: Mapping[str, "Array | np.ndarray"]) -> Array:
        return jnp.asarray(post["x"]) * 2.0

    posterior = {"x": jnp.arange(10.0)[:, None]}
    plain = _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4)
    hosted = _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4, "pinned_host")
    assert_pinned_host_resident(hosted)
    assert hosted.shape == (10, 1)
    assert np.array_equal(np.asarray(plain), np.asarray(hosted))


def _is_cpu_target(device: object) -> bool:
    """Whether a ``jax.device_put`` target is the CPU device or a sharding on it."""
    if isinstance(device, jax.Device):
        return device.platform == "cpu"
    if isinstance(device, jax.sharding.SingleDeviceSharding):
        return all(d.platform == "cpu" for d in device.device_set)
    return False


def _is_pinned_target(device: object) -> bool:
    """Whether a ``jax.device_put`` target is a pinned/unpinned host memory sharding."""
    return isinstance(device, jax.sharding.SingleDeviceSharding) and device.memory_kind in (
        "pinned_host",
        "unpinned_host",
    )


@pytest.mark.parametrize(
    ("device", "is_target"),
    [
        pytest.param("cpu_device", _is_cpu_target, id="cpu-device"),
        pytest.param("pinned_host", _is_pinned_target, id="pinned-sentinel"),
    ],
)
def test_chunked_draws_host_transfers_each_chunk(
    monkeypatch: pytest.MonkeyPatch, device: str, is_target: Callable[[object], bool]
) -> None:
    """Memory contract of both host paths: every chunk is moved off the accelerator as drawn."""
    transfers: list[tuple[int, ...]] = []
    real_device_put = jax.device_put
    target: jax.Device | str = jax.devices("cpu")[0] if device == "cpu_device" else device

    def spy_device_put(x: Array, device: object = None, **kwargs: object) -> Array:
        if is_target(device):
            transfers.append(tuple(np.shape(x)))
        return real_device_put(x, device, **kwargs)

    monkeypatch.setattr(jax, "device_put", spy_device_put)
    posterior = {"x": jnp.arange(10.0)[:, None]}
    _chunked_draws(
        random.PRNGKey(0),
        lambda _key, post: jnp.asarray(post["x"]),
        posterior,
        4,
        target,
    )
    assert transfers == [(4, 1), (4, 1), (4, 1), (10, 1)]


def test_draw_chunked_host_is_host_resident_and_matches_values() -> None:
    """The shared draw driver's host path: same values, host memory, correct overdraw cut.

    ``draw_chunked`` is the loop behind ``draw_posterior``, so its host contract
    is asserted directly on a deterministic ``draw_fn``: for one
    ``(rng_key, batch_size)``, ``device="host"`` must reproduce the
    ``device=None`` draws bit for bit while every leaf ends up committed to host
    memory. Seven samples in chunks of three overdraw by two rows, which the
    final slice must discard.
    """

    def draw_fn(key: Array, n: int) -> dict[str, Array]:
        return {"a": random.normal(key, (n, 2)), "b": random.uniform(key, (n,))}

    key = random.PRNGKey(11)
    plain = draw_chunked(key, draw_fn, 7, batch_size=3, device=None, stage="test drawing")
    hosted = draw_chunked(key, draw_fn, 7, batch_size=3, device="host", stage="test drawing")

    assert_host_resident(hosted)
    assert set(hosted) == {"a", "b"}
    assert hosted["a"].shape == (7, 2)
    assert hosted["b"].shape == (7,)
    for name, leaf in plain.items():
        assert np.array_equal(np.asarray(leaf), np.asarray(hosted[name]))


def test_forecast_host_bitwise_matches_cpu_and_default() -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    plain = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3)
    cpu = forecast(
        random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3, device="cpu"
    )
    hosted = forecast(
        random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3, device="host"
    )
    assert_host_resident(hosted)
    assert np.array_equal(np.asarray(plain), np.asarray(hosted))
    assert np.array_equal(np.asarray(cpu), np.asarray(hosted))


def test_predict_in_sample_host_bitwise_matches_default() -> None:
    model, _data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    plain = predict_in_sample(random.PRNGKey(3), model, post, empty_covariates(30), batch_size=4)
    hosted = predict_in_sample(
        random.PRNGKey(3), model, post, empty_covariates(30), batch_size=4, device="host"
    )
    assert_host_resident(hosted)
    assert np.array_equal(np.asarray(plain), np.asarray(hosted))


def test_draw_chunked_numpy_returns_numpy_and_matches_values() -> None:
    """The shared draw driver's NumPy path: same values, NumPy leaves, correct overdraw cut."""

    def draw_fn(key: Array, n: int) -> dict[str, Array]:
        return {"a": random.normal(key, (n, 2)), "b": random.uniform(key, (n,))}

    key = random.PRNGKey(11)
    plain = draw_chunked(key, draw_fn, 7, batch_size=3, device=None, stage="test drawing")
    hosted = draw_chunked(key, draw_fn, 7, batch_size=3, device="numpy", stage="test drawing")
    assert_numpy_host(hosted)
    assert hosted["a"].shape == (7, 2)
    assert hosted["b"].shape == (7,)
    for name, leaf in plain.items():
        assert np.array_equal(np.asarray(leaf), hosted[name])


def test_draw_posterior_host_without_cpu_backend_is_numpy_and_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public backend-free contract: no CPU backend means NumPy leaves, no warning, same draws."""
    _model, _data, guide, params = _fit_data()
    plain = draw_posterior(random.PRNGKey(2), guide, params, 10, batch_size=4)

    monkeypatch.setattr(jax, "devices", fail_devices_for("cpu"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hosted = draw_posterior(random.PRNGKey(2), guide, params, 10, batch_size=4, device="host")
    assert_numpy_host(hosted)
    for name, leaf in plain.items():
        assert np.array_equal(np.asarray(leaf), hosted[name])


def test_forecast_host_without_cpu_backend_returns_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    plain = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3)
    monkeypatch.setattr(jax, "devices", fail_devices_for("cpu"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hosted = forecast(
            random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3, device="host"
        )
    assert isinstance(hosted, np.ndarray)
    assert np.array_equal(np.asarray(plain), hosted)


def test_predict_in_sample_host_without_cpu_backend_returns_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    plain = predict_in_sample(random.PRNGKey(3), model, post, empty_covariates(30), batch_size=4)
    monkeypatch.setattr(jax, "devices", fail_devices_for("cpu"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hosted = predict_in_sample(
            random.PRNGKey(3), model, post, empty_covariates(30), batch_size=4, device="host"
        )
    assert isinstance(hosted, np.ndarray)
    assert np.array_equal(np.asarray(plain), hosted)


def test_forecast_explicit_pinned_host_stays_pinned() -> None:
    """``device="pinned_host"`` is the only way onto the pinned pool, and it is honored."""
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    plain = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3)
    pinned = forecast(
        random.PRNGKey(3),
        model,
        post,
        data,
        empty_covariates(36),
        batch_size=3,
        device="pinned_host",
    )
    assert_pinned_host_resident(pinned)
    assert np.array_equal(np.asarray(plain), np.asarray(pinned))


def test_forecast_explicit_numpy_device_returns_numpy() -> None:
    """``device="numpy"`` forces the backend-free NumPy path even with a CPU backend present."""
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    plain = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3)
    hosted = forecast(
        random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3, device="numpy"
    )
    assert isinstance(hosted, np.ndarray)
    assert np.array_equal(np.asarray(plain), hosted)


def test_cpu_fallback_warning_attributes_to_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ``"cpu"`` fallback warning points at user code, not at the jaxtyping wrappers.

    Every package function is wrapped by the jaxtyping import hook, so a plain
    ``stacklevel`` lands in ``jaxtyping/_decorator.py`` and Python's per-location
    deduplication never fires; the warning must skip the package and the
    wrapper frames so it is attributed to (and deduplicated per) the call site.
    """
    _model, _data, guide, params = _fit_data()
    monkeypatch.setattr(jax, "devices", fail_devices_for("cpu"))
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        hosted = draw_posterior(random.PRNGKey(2), guide, params, 10, batch_size=4, device="cpu")
    matching = [r for r in records if "falls back to device='host'" in str(r.message)]
    assert [r.filename for r in matching] == [__file__]
    assert_numpy_host(hosted)
    assert WARNING_SKIP_PREFIXES[0] == os.path.dirname(numpyro_forecast.__file__)


def _ssoe_level_model(covariates: Array, data: Array | None = None) -> None:
    """A constant-level `ssoe()` model, so a driver call traces ``ssoe``'s nested scan bodies."""
    h = Horizon.from_data(covariates, data)
    sigma = jnp.asarray(numpyro.sample("sigma", dist.HalfNormal(1.0)))
    y = jnp.zeros((h.t_obs, 1)) if data is None else data
    r = ssoe(h, "eps", y, jnp.zeros(1), identity_mean, keep_carry, dist.Normal(0.0, sigma))
    numpyro.sample("obs", dist.Normal(r.mu, sigma), obs=data)
    if h.future > 0:
        numpyro.deterministic("forecast", r.y_future)


@pytest.mark.parametrize(
    "driver", ["draw_posterior", "forecast", "predict_in_sample", "forecast_ssoe"]
)
def test_drivers_keep_warning_deduplication(driver: str) -> None:
    """A driver call between two warnings from one line does not show the second (issue #235).

    Under the ``"default"`` filter Python shows a warning once per location. beartype
    enters ``warnings.catch_warnings()`` while it decorates a function, which invalidates
    every warning registry, so a nested function that the import hook decorates on
    each driver call made the next warning from the same line show again. The cases
    cover the closures of `draw_posterior()`, of `forecast()` and `predict_in_sample()`,
    and of a model building block that every driver call traces.
    """
    t, future = 6, 2
    covariates = empty_covariates(t + future)
    data = jnp.zeros((t, 1))
    posterior = {"sigma": jnp.ones(2)}
    call: Callable[[Array], object]
    if driver == "draw_posterior":
        guide, params = svi_guide_params(t, num_steps=2)
        call = partial(draw_posterior, guide=guide, params=params, num_samples=2)
    elif driver == "predict_in_sample":
        call = partial(
            predict_in_sample, model=rw_model, posterior=posterior, covariates=covariates[:t]
        )
    else:
        model = _ssoe_level_model if driver == "forecast_ssoe" else rw_model
        call = partial(
            forecast, model=model, posterior=posterior, data=data, covariates=covariates
        )
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("default")
        for i in range(2):
            warnings.warn("data looks stale", UserWarning, stacklevel=1)
            call(random.PRNGKey(i))
    assert [str(r.message) for r in records].count("data looks stale") == 1


def test_predictive_oom_reports_batch_size() -> None:
    """A device OOM in the predictive chunk loop is re-raised with the lever."""

    def predict_fn(key: Array, post: Mapping[str, "Array | np.ndarray"]) -> Array:
        msg = "RESOURCE_EXHAUSTED: Out of memory while trying to allocate 3800000000 bytes."
        raise RuntimeError(msg)

    posterior = {"x": jnp.arange(10.0)[:, None]}
    with pytest.raises(
        DeviceMemoryError, match=r"predictive sampling.*lower batch_size \(currently 4\)"
    ) as excinfo:
        _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4)
    assert "RESOURCE_EXHAUSTED" in str(excinfo.value.__cause__)


def test_predictive_non_oom_errors_propagate_unchanged() -> None:
    def predict_fn(key: Array, post: Mapping[str, "Array | np.ndarray"]) -> Array:
        msg = "boom"
        raise ValueError(msg)

    posterior = {"x": jnp.arange(10.0)[:, None]}
    with pytest.raises(ValueError, match="boom"):
        _chunked_draws(random.PRNGKey(0), predict_fn, posterior, 4)


def test_forecast_numpy_posterior_bitwise_matches_jax() -> None:
    """A host-offloaded (NumPy) posterior streams back through the same draws."""
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    post_np = {name: np.asarray(leaf) for name, leaf in post.items()}
    from_jax = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), batch_size=3)
    from_np = forecast(random.PRNGKey(3), model, post_np, data, empty_covariates(36), batch_size=3)
    assert np.array_equal(np.asarray(from_jax), np.asarray(from_np))


def test_predict_in_sample_numpy_posterior_bitwise_matches_jax() -> None:
    model, _data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    post_np = {name: np.asarray(leaf) for name, leaf in post.items()}
    from_jax = predict_in_sample(
        random.PRNGKey(3), model, post, empty_covariates(30), batch_size=4
    )
    from_np = predict_in_sample(
        random.PRNGKey(3), model, post_np, empty_covariates(30), batch_size=4
    )
    assert np.array_equal(np.asarray(from_jax), np.asarray(from_np))


def test_forecast_unchunked_host_is_host_resident() -> None:
    model, data, guide, params = _fit_data()
    post = draw_posterior(random.PRNGKey(2), guide, params, 10)
    plain = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36))
    hosted = forecast(random.PRNGKey(3), model, post, data, empty_covariates(36), device="host")
    assert_host_resident(hosted)
    assert np.array_equal(np.asarray(plain), np.asarray(hosted))


def _conjugate_level_model(covariates: Array, data: Array | None = None) -> None:
    """The issue #382 model: one constant level observed with noise, both on the data scale."""
    h = Horizon.from_data(covariates, data)
    level = jnp.asarray(numpyro.sample("level", dist.Normal(0.0, 100.0)))
    sigma = jnp.asarray(numpyro.sample("sigma", dist.HalfNormal(1.0)))
    predict(h, dist.Normal(0.0, sigma), jnp.full((h.duration, 1), level))


_LEVEL, _NOISE, _T_OBS, _HORIZON, _DRAWS = 50.0, 0.1, 60, 10, 2_000


def _conjugate_posterior() -> tuple[dict[str, Array], Array, Array]:
    """The closed-form posterior of `_conjugate_level_model` at a known noise scale.

    Under a flat prior on the level and ``sigma`` fixed at the simulated noise
    scale, the posterior of the level is ``Normal(mean(y), sigma / sqrt(t))``,
    so the forecast mean and standard deviation are exact references.
    """
    y = _LEVEL + _NOISE * random.normal(random.PRNGKey(0), (_T_OBS, 1))
    level = float(y.mean()) + (_NOISE / np.sqrt(_T_OBS)) * random.normal(
        random.PRNGKey(1), (_DRAWS,)
    )
    posterior = {"level": level, "sigma": jnp.full(_DRAWS, _NOISE)}
    return posterior, y, empty_covariates(_T_OBS + _HORIZON)


def _run_conjugate_driver(
    driver: str,
    posterior: Mapping[str, Array],
    y: Array,
    covariates: Array,
    *,
    strict: bool,
    model: ForecastModel = _conjugate_level_model,
) -> Array | np.ndarray:
    """Call one driver on `_conjugate_level_model` with the same key and ``strict``."""
    if driver == "forecast":
        return forecast(random.PRNGKey(2), model, posterior, y, covariates, strict=strict)
    return predict_in_sample(
        random.PRNGKey(2), model, posterior, covariates[:_T_OBS], strict=strict
    )


def test_missing_site_leaves_prior_draws_that_look_plausible() -> None:
    """Issue #382: the renamed key costs the fit, and only the warning says so.

    The complete posterior reproduces the conjugate forecast law exactly. With
    ``level`` renamed, the driver substitutes ``sigma`` alone, draws the level
    from its ``Normal(0, 100)`` prior and returns finite draws of the right
    shape: nothing but the warning distinguishes them from a fitted forecast.
    """
    posterior, y, covariates = _conjugate_posterior()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        draws = forecast(random.PRNGKey(2), _conjugate_level_model, posterior, y, covariates)
    expected_sd = np.sqrt(_NOISE**2 + (_NOISE / np.sqrt(_T_OBS)) ** 2)
    assert draws.shape == (_DRAWS, _HORIZON, 1)
    assert abs(float(y.mean()) - _LEVEL) < 0.06
    assert abs(float(draws.mean()) - float(y.mean())) < 0.01
    assert abs(float(draws.std()) - expected_sd) < 0.1 * expected_sd

    renamed = {"lvl": posterior["level"], "sigma": posterior["sigma"]}
    with pytest.warns(UserWarning, match=r"\['level'\]") as records:
        prior_draws = forecast(random.PRNGKey(2), _conjugate_level_model, renamed, y, covariates)
    assert len(records) == 1
    assert prior_draws.shape == draws.shape
    assert float(prior_draws.std()) > 50.0


@pytest.mark.parametrize("driver", ["forecast", "predict_in_sample"])
def test_missing_site_warning_and_strict_error_share_one_text(driver: str) -> None:
    """Both drivers warn by default and raise the same text with ``strict=True``."""
    posterior, y, covariates = _conjugate_posterior()
    renamed = {"lvl": posterior["level"], "sigma": posterior["sigma"]}
    with pytest.warns(UserWarning) as records:
        _run_conjugate_driver(driver, renamed, y, covariates, strict=False)
    with pytest.raises(ValueError) as excinfo:
        _run_conjugate_driver(driver, renamed, y, covariates, strict=True)
    assert str(excinfo.value) == str(records[0].message)
    assert "'level'" in str(excinfo.value)


@pytest.mark.parametrize("handler", [numpyro.handlers.substitute, numpyro.handlers.condition])
@pytest.mark.parametrize("driver", ["forecast", "predict_in_sample"])
def test_missing_site_set_by_a_handler_inside_the_model_is_not_reported(
    driver: str, handler: Callable[..., ForecastModel]
) -> None:
    """A scenario that fixes ``sigma`` in the model draws nothing from the prior of ``sigma``."""
    posterior, y, covariates = _conjugate_posterior()
    model = handler(_conjugate_level_model, data={"sigma": jnp.asarray(_NOISE)})
    level_only = {"level": posterior["level"]}
    draws = _run_conjugate_driver(driver, level_only, y, covariates, strict=True, model=model)
    assert float(draws.std()) == pytest.approx(0.1008, rel=0.1)


@pytest.mark.parametrize("driver", ["forecast", "predict_in_sample"])
def test_missing_site_set_by_condition_around_the_call_is_not_reported(driver: str) -> None:
    """``condition`` is the handler the message names for a site set around a driver call."""
    posterior, y, covariates = _conjugate_posterior()
    level_only = {"level": posterior["level"]}
    with numpyro.handlers.condition(data={"sigma": jnp.asarray(_NOISE)}):
        draws = _run_conjugate_driver(driver, level_only, y, covariates, strict=True)
    assert float(draws.std()) == pytest.approx(0.1008, rel=0.1)


def _two_likelihood_model(*, from_data: bool) -> ForecastModel:
    """A model whose second likelihood ``flag`` is observed from ``data`` or the covariates."""

    def model(covariates: Array, data: Array | None = None) -> None:
        h = Horizon.from_data(covariates, data)
        rate = numpyro.sample("rate", dist.Beta(1.0, 1.0))
        flag = data if from_data else covariates[: h.t_obs]
        numpyro.sample("flag", dist.Bernoulli(rate).expand((h.t_obs, 1)).to_event(2), obs=flag)
        predict(h, dist.Normal(0.0, 1.0), jnp.zeros((h.duration, 1)))

    return model


def test_missing_site_reports_a_second_likelihood_only_when_it_reads_data() -> None:
    """The in-sample call passes no data: a likelihood fed from the covariates stays observed."""
    posterior, covariates = {"rate": jnp.full(4, 0.5)}, jnp.ones((6, 1))
    from_covariates = _two_likelihood_model(from_data=False)
    predict_in_sample(random.PRNGKey(0), from_covariates, posterior, covariates, strict=True)
    with pytest.warns(MissingPosteriorSiteWarning, match=r"\['flag'\]"):
        predict_in_sample(
            random.PRNGKey(0), _two_likelihood_model(from_data=True), posterior, covariates
        )


def _drift_component(covariates: Array, data: Array | None = None) -> Array:
    """A latent random-walk level, the block a scoped model puts behind its prefix."""
    h = Horizon.from_data(covariates, data)
    return jnp.cumsum(innovations(h, "drift", dist.Normal(0.0, 0.1)), axis=-2)


def _scoped_level_model(covariates: Array, data: Array | None = None) -> None:
    """`_drift_component()` scoped with ``divider="_"``, so the site is ``trend_drift``."""
    h = Horizon.from_data(covariates, data)
    level = numpyro.handlers.scope(_drift_component, prefix="trend", divider="_")(covariates, data)
    predict(h, dist.Normal(0.0, 0.1), level)


def _ar1_transition(carry: Array, _: Array | None) -> dist.Distribution:
    return dist.Normal(0.9 * carry, 0.1)


def _markov_level_model(covariates: Array, data: Array | None = None) -> None:
    """An AR(1) latent from `markov_series()`, whose site lives inside a scan."""
    h = Horizon.from_data(covariates, data)
    z = markov_series(h, "z", jnp.zeros((1,)), _ar1_transition)
    predict(h, dist.Normal(0.0, 0.1), z)


_VALID_T = 6

_VALID_MODELS = [
    "nuts",
    "svi_auto_normal",
    "svi_auto_delta",
    "time_reparam_haar",
    "time_reparam_dct",
    "loc_scale_reparam",
    "scope_divider",
    "markov_series",
    "ssoe",
]


def _fitted_case(case: str) -> tuple[ForecastModel, Mapping[str, ArrayLike]]:
    """Return a model and the posterior of a short real fit of it (4 draws)."""
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_VALID_T, 1)), axis=-2)
    if case == "nuts":
        return rw_model, nuts_samples(_VALID_T, num_warmup=5, num_samples=4)
    model = {
        "svi_auto_normal": rw_model,
        "svi_auto_delta": rw_model,
        "time_reparam_haar": time_reparam(rw_model, "haar"),
        "time_reparam_dct": time_reparam(rw_model, "dct"),
        "loc_scale_reparam": _rw_decentered_model,
        "scope_divider": _scoped_level_model,
        "markov_series": _markov_level_model,
        "ssoe": _ssoe_level_model,
    }[case]
    guide = AutoDelta(model) if case == "svi_auto_delta" else AutoNormal(model)
    svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    result = svi.run(random.PRNGKey(1), 20, empty_covariates(_VALID_T), data, progress_bar=False)
    return model, draw_posterior(random.PRNGKey(2), guide, result.params, 4)


@pytest.mark.parametrize("case", _VALID_MODELS)
@pytest.mark.parametrize("driver", ["forecast", "predict_in_sample"])
def test_missing_site_is_not_reported_for_a_fitted_posterior(driver: str, case: str) -> None:
    """A posterior of a real fit covers every latent site of the model it was fit with.

    The reparameterized cases are the ones a name check can get wrong: the
    auxiliary ``drift_haar``/``drift_dct``/``drift_decentered`` site holds the
    draws while ``drift`` itself is deterministic, a scoped site carries its
    prefix, and the `markov_series()` and `ssoe()` sites live inside a scan.
    """
    model, posterior = _fitted_case(case)
    covariates = empty_covariates(_VALID_T + 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if driver == "forecast":
            forecast(random.PRNGKey(3), model, posterior, jnp.zeros((_VALID_T, 1)), covariates)
        else:
            predict_in_sample(random.PRNGKey(3), model, posterior, covariates[:_VALID_T])


def test_missing_site_is_not_reported_for_extra_posterior_keys() -> None:
    """Issue #277: an extra key is legitimate, and the check never reads one."""
    model, posterior = _fitted_case("svi_auto_normal")
    extended = {
        **posterior,
        "_auto_latent": jnp.zeros((4, 3)),
        "trend_slope": jnp.zeros((4, 1)),
    }
    covariates = empty_covariates(_VALID_T + 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forecast(random.PRNGKey(3), model, extended, jnp.zeros((_VALID_T, 1)), covariates)
        predict_in_sample(random.PRNGKey(3), model, extended, covariates[:_VALID_T])


def test_missing_site_partial_posterior_warns_and_keeps_its_draws() -> None:
    """A partial posterior is a legitimate use: it warns and draws the same latent path.

    ``predict_in_sample()`` with only the global sites draws the latent path
    from the prior on purpose. The check changes nothing: the draws equal those
    of a plain ``Predictive`` call, which has no check, with the same key.
    """
    covariates = empty_covariates(6)
    posterior = {"drift_scale": jnp.ones(4), "sigma": jnp.full(4, 0.1)}
    with pytest.warns(MissingPosteriorSiteWarning, match=r"\['drift'\]"):
        draws = predict_in_sample(random.PRNGKey(3), rw_model, posterior, covariates)
    plain = Predictive(rw_model, posterior, return_sites=["obs"])(random.PRNGKey(3), covariates)
    assert np.allclose(np.asarray(draws), plain["obs"], atol=1e-5)


def test_missing_site_check_adds_no_compilation(count_compilations) -> None:
    """The check traces abstractly, so a chunked call still compiles exactly once."""
    posterior = {"sigma": jnp.full(12, 0.1)}
    data, covariates = jnp.zeros((5, 1)), empty_covariates(8)

    def _run() -> int:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with count_compilations() as tally:
                jax.block_until_ready(
                    forecast(
                        random.PRNGKey(3), rw_model, posterior, data, covariates, batch_size=4
                    )
                )
        return tally.count

    _run()
    assert _run() == 1


def test_missing_site_is_reported_once_per_call_not_once_per_chunk() -> None:
    """The check runs before the chunk loop, so four chunks still report once."""
    posterior = {"sigma": jnp.full(4, 0.1)}
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        forecast(
            random.PRNGKey(3),
            rw_model,
            posterior,
            jnp.zeros((5, 1)),
            empty_covariates(8),
            batch_size=1,
        )
    assert len([r for r in records if "have no posterior key" in str(r.message)]) == 1


def test_missing_site_is_reported_once_over_the_windows_of_a_backtest() -> None:
    """Issue #235: neither the fit nor the driver of a window revives the shown warning."""

    def forecast_fn(
        rng_key: Array,
        model: ForecastModel,
        train_data: Array,
        train_covariates: Array,
        test_covariates: Array,
        num_samples: int,
        *,
        batch_size: int | None = None,
    ) -> Array:
        guide = AutoNormal(model)
        svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
        result = svi.run(rng_key, 5, train_covariates, train_data, progress_bar=False)
        posterior = dict(draw_posterior(rng_key, guide, result.params, num_samples))
        del posterior["sigma"]
        return jnp.asarray(
            forecast(rng_key, model, posterior, train_data, test_covariates, batch_size=batch_size)
        )

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("default")
        results = backtest(
            random.PRNGKey(0),
            lambda: rw_model,
            jnp.zeros((10, 1)),
            empty_covariates(10),
            forecast_fn=forecast_fn,
            min_train_window=6,
            test_window=2,
            stride=2,
            num_samples=4,
        )
    assert len(results) == 2
    assert len([r for r in records if "have no posterior key" in str(r.message)]) == 1


def test_missing_site_is_reported_once_under_the_callers_jit() -> None:
    """Inside a caller's ``jax.jit`` the check runs at trace time, so only the first call reports."""
    data, covariates = jnp.zeros((5, 1)), empty_covariates(8)
    jitted = jax.jit(lambda key, post: forecast(key, rw_model, post, data, covariates))
    posterior = {"sigma": jnp.full(4, 0.1)}
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        for seed in (3, 4):
            jax.block_until_ready(jitted(random.PRNGKey(seed), posterior))
    assert len([r for r in records if "have no posterior key" in str(r.message)]) == 1


def test_missing_site_strict_raises_at_trace_time_under_the_callers_jit() -> None:
    """``strict=True`` raises while the jitted function is traced, before any draw."""
    data, covariates = jnp.zeros((5, 1)), empty_covariates(8)
    jitted = jax.jit(
        lambda key, post: forecast(key, rw_model, post, data, covariates, strict=True)
    )
    with pytest.raises(ValueError, match="have no posterior key"):
        jitted(random.PRNGKey(3), {"sigma": jnp.full(4, 0.1)})


_PARAM_LEVEL, _PARAM_SCALE, _PARAM_T_OBS, _PARAM_DRAWS = 5.0, 0.01, 4, 8
_PARAM_POSTERIOR = {"scale": jnp.full(_PARAM_DRAWS, _PARAM_SCALE)}
_ZERO_NETWORK = jax.tree.map(jnp.zeros_like, eqx.nn.Linear(1, 1, key=random.key(0)))
_FITTED_NETWORK = eqx.tree_at(
    lambda net: (net.weight, net.bias), _ZERO_NETWORK, (jnp.full((1, 1), 2.0), jnp.full(1, 3.0))
)


def _predict_with_scale(h: Horizon, prediction: Array) -> None:
    """Add noise with the latent ``scale``, the one sample site of a `TestModelParams` model."""
    scale = jnp.asarray(numpyro.sample("scale", dist.LogNormal(0.0, 1.0)))
    predict(h, dist.Normal(0.0, scale), prediction)


def _level_param_model(covariates: Array, data: Array | None = None) -> None:
    """The issue #404 model: SVI fits the level as a parameter that starts at zero."""
    h = Horizon.from_data(covariates, data)
    level = jnp.asarray(numpyro.param("level", 0.0))
    _predict_with_scale(h, jnp.full((h.duration, 1), level))


def _network_model(covariates: Array, data: Array | None = None) -> None:
    """A regression through an equinox layer whose weights SVI fits as one pytree parameter.

    The model records its weights under the names that `_random_network_model`
    gives to weights with a prior, and the check must tell the two apart.
    """
    h = Horizon.from_data(covariates, data)
    network = eqx_module("net", _ZERO_NETWORK)
    numpyro.deterministic("net_weight", network.weight[0, 0])
    numpyro.deterministic("net_bias", network.bias[0])
    _predict_with_scale(h, jax.vmap(network)(covariates))


def _random_network_model(
    covariates: Array,
    data: Array | None = None,
    *,
    prior: dist.Distribution | Mapping[str, dist.Distribution],
    divider: str = "/",
) -> None:
    """`_network_model` with a prior on the weights."""
    h = Horizon.from_data(covariates, data)
    network = random_eqx_module("net", _ZERO_NETWORK, prior, scope_divider=divider)
    _predict_with_scale(h, jax.vmap(network)(covariates))


def _learned_centering_model(covariates: Array, data: Array | None = None) -> None:
    """Innovations under ``LocScaleReparam()``, which adds one parameter per site it meets."""
    h = Horizon.from_data(covariates, data)
    drift = innovations(h, "drift", dist.Normal(0.0, 1.0), reparam=LocScaleReparam())
    _predict_with_scale(h, drift)


class TestModelParams:
    """The drivers and the ``numpyro.param`` sites of a model (issue #404).

    Every fitted model predicts `_PARAM_LEVEL` with almost no noise, and every
    unfitted one predicts zero.
    """

    @staticmethod
    def _run(
        driver: str,
        model: ForecastModel,
        posterior: Mapping[str, ArrayLike] = _PARAM_POSTERIOR,
        *,
        strict: bool = True,
    ) -> Array | np.ndarray:
        key, data = random.key(0), jnp.full((_PARAM_T_OBS, 1), _PARAM_LEVEL)
        covariates = jnp.ones((_PARAM_T_OBS + 2, 1))
        if driver == "forecast":
            return forecast(key, model, posterior, data, covariates, strict=strict)
        if driver == "predict_in_sample":
            return predict_in_sample(
                key, model, posterior, covariates[:_PARAM_T_OBS], strict=strict
            )
        return forecast_log_density(
            key, model, posterior, data, covariates, data[:2], strict=strict
        )

    @pytest.mark.parametrize(
        ("model", "site"),
        [(_level_param_model, "level"), (_network_model, "net$params")],
        ids=["array", "network"],
    )
    @pytest.mark.parametrize("driver", ["forecast", "predict_in_sample", "forecast_log_density"])
    def test_initial_value_is_reported(self, driver: str, model: ForecastModel, site: str) -> None:
        """The draws come from the initial value, so the warning is the only sign of the error."""
        with pytest.warns(MissingPosteriorSiteWarning) as records:
            self._run(driver, model, strict=False)
        with pytest.raises(ValueError) as excinfo:
            self._run(driver, model)
        assert [str(record.message) for record in records] == [str(excinfo.value)]
        assert f"numpyro.param sites ['{site}']" in str(excinfo.value)

    @pytest.mark.parametrize(
        ("model", "posterior"),
        [
            (
                substitute(_level_param_model, data={"level": jnp.array(_PARAM_LEVEL)}),
                _PARAM_POSTERIOR,
            ),
            (
                _level_param_model,
                {**_PARAM_POSTERIOR, "level": jnp.full(_PARAM_DRAWS, _PARAM_LEVEL)},
            ),
            (substitute(_network_model, data={"net$params": _FITTED_NETWORK}), _PARAM_POSTERIOR),
        ],
        ids=["substitute-array", "posterior-key", "substitute-network"],
    )
    @pytest.mark.parametrize(
        ("driver", "expected"),
        [
            ("forecast", _PARAM_LEVEL),
            ("predict_in_sample", _PARAM_LEVEL),
            (
                "forecast_log_density",
                float(dist.Normal(_PARAM_LEVEL, _PARAM_SCALE).log_prob(_PARAM_LEVEL)),
            ),
        ],
    )
    def test_fitted_value_is_used(
        self,
        driver: str,
        expected: float,
        model: ForecastModel,
        posterior: Mapping[str, ArrayLike],
    ) -> None:
        """Both ways to pass the fitted value reach the draws, and ``strict=True`` accepts them."""
        np.testing.assert_allclose(self._run(driver, model, posterior), expected, atol=0.1)

    def test_one_report_names_latent_sites_and_params(self) -> None:
        with pytest.raises(ValueError, match=r"\['scale'\] of the model.*param sites \['level'\]"):
            self._run("forecast", _level_param_model, {"other": jnp.zeros(_PARAM_DRAWS)})

    @pytest.mark.parametrize("divider", ["/", "_"])
    def test_network_with_a_prior_on_every_weight_is_not_reported(self, divider: str) -> None:
        """The priors replace the initial weights, so ``net$params`` has no effect."""
        model = partial(_random_network_model, prior=dist.Normal(0.0, 1.0), divider=divider)
        posterior = {
            **_PARAM_POSTERIOR,
            f"net{divider}weight": jnp.full((_PARAM_DRAWS, 1, 1), 2.0),
            f"net{divider}bias": jnp.full((_PARAM_DRAWS, 1), 3.0),
        }
        draws = self._run("forecast", model, posterior)
        np.testing.assert_allclose(draws, _PARAM_LEVEL, atol=0.1)

    def test_network_with_a_prior_on_some_weights_is_reported(self) -> None:
        """Without a prior, the bias keeps its initial value."""
        model = partial(_random_network_model, prior={"weight": dist.Normal(0.0, 1.0)})
        posterior = {**_PARAM_POSTERIOR, "net/weight": jnp.full((_PARAM_DRAWS, 1, 1), 2.0)}
        with pytest.raises(ValueError, match=r"param sites \['net\$params'\]"):
            self._run("forecast", model, posterior)

    def test_param_of_a_horizon_site_is_not_reported(self) -> None:
        """``drift_future_centered`` exists in a forecast only, so no fit has a value for it."""
        posterior = {
            **_PARAM_POSTERIOR,
            "drift_decentered": jnp.zeros((_PARAM_DRAWS, _PARAM_T_OBS, 1)),
        }
        with pytest.raises(ValueError, match=r"param sites \['drift_centered'\]"):
            self._run("forecast", _learned_centering_model, posterior)


_DENSITY_T_OBS, _DENSITY_FUTURE, _DENSITY_SAMPLES, _DENSITY_PATHS = 12, 4, 64, 20_000
_VAR_PHI = jnp.array([[0.5, 0.2], [-0.1, 0.4]])
_VAR_SCALE_TRIL = jnp.array([[0.8, 0.0], [0.3, 0.6]])
_RW_DRIFT_SCALE = 0.5
_RW_DRIFT = jnp.full((_DENSITY_T_OBS, 1), 0.1)


def mean_model(covariates: Array, data: Array | None = None) -> None:
    """Constant mean with normal noise: no future latents, so every cell is closed form."""
    h = Horizon.from_data(covariates, data)
    bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(0.0, 1.0))
    predict(h, dist.Normal(0.0, sigma), jnp.broadcast_to(bias, (h.duration, 1)))


def deterministic_mean_model(covariates: Array, data: Array | None = None) -> None:
    """`mean_model` that reads its predictor back from a full-horizon deterministic site."""
    h = Horizon.from_data(covariates, data)
    bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(0.0, 1.0))
    mean = numpyro.deterministic("mean", jnp.broadcast_to(bias, (h.duration, 1)))
    predict(h, dist.Normal(0.0, sigma), jnp.asarray(mean))


def series_model(covariates: Array, data: Array | None = None) -> None:
    """Three constant-mean series under a series plate at ``dim=-3``."""
    h = Horizon.from_data(covariates, data)
    with numpyro.plate("series", 3, dim=-3):
        bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    predict(h, dist.Normal(0.0, 1.0), jnp.broadcast_to(bias, (3, h.duration, 1)))


def shared_level_model(covariates: Array, data: Array | None = None) -> None:
    """A ``(duration, 1)`` predictor shared by every series, with no series plate."""
    h = Horizon.from_data(covariates, data)
    level = numpyro.sample("level", dist.Normal(0.0, 1.0))
    predict(h, dist.Normal(0.0, 1.0), jnp.broadcast_to(level, (h.duration, 1)))


def bernoulli_model(covariates: Array, data: Array | None = None) -> None:
    """Constant logit with a Bernoulli link, which accepts bool data."""
    h = Horizon.from_data(covariates, data)
    logit = numpyro.sample("logit", dist.Normal(0.0, 1.0))
    predict(h, lambda eta: dist.Bernoulli(logits=eta), jnp.broadcast_to(logit, (h.duration, 1)))


def mvn_model(covariates: Array, data: Array | None = None) -> None:
    """Zero mean with normal noise correlated over time."""
    h = Horizon.from_data(covariates, data)
    rho = numpyro.sample("rho", dist.Uniform(0.0, 0.9))
    idx = jnp.arange(h.duration)
    cov = rho ** jnp.abs(idx[:, None] - idx[None, :])
    predict(h, dist.MultivariateNormal(jnp.zeros(h.duration), cov), jnp.zeros((h.duration, 1)))


def ar1_model(
    covariates: Array,
    data: Array | None = None,
    *,
    density_site: bool = True,
    clip: bool = False,
) -> None:
    """AR(1) on `ssoe()` with the ``obs_future`` line; the flags break the contract."""
    h = Horizon.from_data(covariates, data)
    phi = jnp.asarray(numpyro.sample("phi", dist.Uniform(-1.0, 1.0)))
    sigma = numpyro.sample("sigma", dist.LogNormal(-1.0, 1.0))
    r = ssoe(
        h,
        "eps",
        covariates[..., : h.t_obs, :1],
        jnp.zeros((1,)),
        lambda carry, _: phi * carry,
        lambda carry, y_t, eps_t, _: y_t,
        dist.Normal(0.0, sigma),
    )
    numpyro.sample("obs", dist.Normal(r.mu, sigma), obs=h.data)
    if h.future > 0:
        if density_site:
            numpyro.sample("obs_future", dist.Normal(r.mu_future, sigma), obs=r.y_future)
        numpyro.deterministic("forecast", jnp.clip(r.y_future, 0.0) if clip else r.y_future)


def var1_model(covariates: Array, data: Array | None = None) -> None:
    """VAR(1) on `ssoe()` with correlated shocks and the ``obs_future`` line."""
    h = Horizon.from_data(covariates, data)
    phi = jnp.asarray(numpyro.sample("phi", dist.Normal(0.0, 1.0).expand([1, 2, 2]).to_event(3)))
    mean, update = var_step(phi)
    noise = dist.MultivariateNormal(jnp.zeros(2), scale_tril=_VAR_SCALE_TRIL)
    r = ssoe(h, "eps", covariates[..., : h.t_obs, :], jnp.zeros((1, 2)), mean, update, noise)
    numpyro.sample("obs", dist.MultivariateNormal(r.mu, scale_tril=_VAR_SCALE_TRIL), obs=h.data)
    if h.future > 0:
        numpyro.sample(
            "obs_future",
            dist.MultivariateNormal(r.mu_future, scale_tril=_VAR_SCALE_TRIL),
            obs=r.y_future,
        )
        numpyro.deterministic("forecast", r.y_future)


def tiled(num_samples: int, **values: float | Array) -> dict[str, Array]:
    """A posterior of fixed values repeated over a leading sample axis."""
    return {
        name: jnp.broadcast_to(jnp.asarray(value), (num_samples, *jnp.shape(value)))
        for name, value in values.items()
    }


def horizon_arrays() -> tuple[Array, Array, Array]:
    """``(covariates, data, truth)`` of a univariate window without covariates."""
    truth = jnp.linspace(-1.0, 1.0, _DENSITY_FUTURE)[:, None]
    return (
        empty_covariates(_DENSITY_T_OBS + _DENSITY_FUTURE),
        jnp.zeros((_DENSITY_T_OBS, 1)),
        truth,
    )


def markov_rw_model(covariates: Array, data: Array | None = None) -> None:
    """The random walk of ``rw_model`` with its level as a `markov_series()` latent."""
    h = Horizon.from_data(covariates, data)
    drift_scale = numpyro.sample("drift_scale", dist.LogNormal(-1.0, 1.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-1.0, 1.0))
    level = markov_series(
        h, "level", jnp.zeros((1,)), lambda carry, _: dist.Normal(carry, drift_scale)
    )
    predict(h, dist.Normal(0.0, sigma), level)


class TestForecastLogDensity:
    """`forecast_log_density()`."""

    def test_constant_normal_mean_matches_the_closed_form(self) -> None:
        covariates, data, truth = horizon_arrays()
        got = forecast_log_density(
            random.PRNGKey(0),
            mean_model,
            tiled(_DENSITY_SAMPLES, bias=0.3, sigma=1.7),
            data,
            covariates,
            truth,
        )
        expected = dist.Normal(0.3, 1.7).log_prob(truth)
        assert got.shape == (_DENSITY_SAMPLES, _DENSITY_FUTURE, 1)
        np.testing.assert_allclose(got, jnp.broadcast_to(expected, got.shape), rtol=1e-6)

    def test_missing_truth_scores_nan_and_keeps_the_other_cells(self) -> None:
        covariates, data, truth = horizon_arrays()
        posterior = tiled(_DENSITY_SAMPLES, bias=0.3, sigma=1.7)
        full = forecast_log_density(
            random.PRNGKey(0), mean_model, posterior, data, covariates, truth
        )
        got = forecast_log_density(
            random.PRNGKey(0), mean_model, posterior, data, covariates, truth.at[1, 0].set(jnp.nan)
        )
        assert jnp.isnan(got[:, 1, 0]).all()
        np.testing.assert_array_equal(jnp.delete(got, 1, axis=1), jnp.delete(full, 1, axis=1))

    def test_poisson_rate_matches_the_closed_form(self) -> None:
        counts = jnp.ones((_DENSITY_T_OBS, 1), dtype=jnp.int32)
        truth = jnp.array([[0], [1], [2], [5]], dtype=jnp.int32)
        got = forecast_log_density(
            random.PRNGKey(0),
            poisson_model,
            tiled(_DENSITY_SAMPLES, log_rate=jnp.log(1.5)),
            counts,
            empty_covariates(_DENSITY_T_OBS + _DENSITY_FUTURE),
            truth,
        )
        expected = dist.Poisson(1.5).log_prob(truth)
        np.testing.assert_allclose(got, jnp.broadcast_to(expected, got.shape), rtol=1e-6)

    @pytest.mark.parametrize(
        ("model", "in_sample"),
        [
            (rw_model, {"drift": _RW_DRIFT}),
            (time_reparam(rw_model, "haar"), {"drift_haar": HaarTransform(dim=-2)(_RW_DRIFT)}),
            (
                numpyro.handlers.reparam(rw_model, config={"drift": LocScaleReparam(0)}),
                {"drift_decentered": _RW_DRIFT / _RW_DRIFT_SCALE},
            ),
            (markov_rw_model, {"level": jnp.cumsum(_RW_DRIFT, axis=-2)}),
        ],
        ids=["innovations", "time_reparam", "loc_scale_reparam", "markov_series"],
    )
    def test_random_walk_matches_the_density_at_each_step(
        self, model: ForecastModel, in_sample: dict[str, Array]
    ) -> None:
        """The mean over the future paths recovers the normal density at ``h`` steps.

        The four models are one random walk: its drift as an `innovations()` site, that
        site under `time_reparam()` and under ``LocScaleReparam``, and its level as a
        `markov_series()` site. With the in-sample latent fixed, the level at the last
        observation is known and step ``h`` is normal with variance
        ``h * drift_scale**2 + sigma**2``. The standard error of the estimate is largest
        at the last step, 0.008 nats for 20,000 paths (from the second moment of the
        density, which is also normal); the tolerance is five times that.
        """
        sigma = 0.5
        level = float(_RW_DRIFT.sum())
        truth = level + jnp.array([[0.3], [-0.4], [0.8], [-1.0]])
        got = forecast_log_density(
            random.PRNGKey(0),
            model,
            tiled(_DENSITY_PATHS, drift_scale=_RW_DRIFT_SCALE, sigma=sigma, **in_sample),
            jnp.zeros((_DENSITY_T_OBS, 1)),
            empty_covariates(_DENSITY_T_OBS + _DENSITY_FUTURE),
            truth,
        )
        steps = jnp.arange(1, _DENSITY_FUTURE + 1)[:, None]
        expected = dist.Normal(level, jnp.sqrt(steps * _RW_DRIFT_SCALE**2 + sigma**2)).log_prob(
            truth
        )
        np.testing.assert_allclose(log_predictive_density(got).log_density, expected, atol=0.04)

    def test_ar1_ssoe_matches_the_density_at_each_step(self) -> None:
        """An AR(1) with the ``obs_future`` line recovers its ``h``-step normal density.

        Step ``h`` is normal with mean ``phi**h * y_t`` and variance
        ``sigma**2 * (1 - phi ** (2 * h)) / (1 - phi**2)``. The first step has no
        simulated predecessor and is exact; the standard error of the others is at most
        0.004 nats for 20,000 paths, and the tolerance is five times that.
        """
        phi, sigma, last = 0.7, 0.8, 2.0
        y_obs = jnp.full((_DENSITY_T_OBS, 1), last)
        truth = jnp.array([[1.9], [1.2], [0.4], [-0.3]])
        got = forecast_log_density(
            random.PRNGKey(0),
            ar1_model,
            tiled(_DENSITY_PATHS, phi=phi, sigma=sigma),
            y_obs,
            jnp.concatenate([y_obs, jnp.zeros((_DENSITY_FUTURE, 1))], axis=-2),
            truth,
        )
        steps = jnp.arange(1, _DENSITY_FUTURE + 1)[:, None]
        scale = sigma * jnp.sqrt((1 - phi ** (2 * steps)) / (1 - phi**2))
        expected = dist.Normal(phi**steps * last, scale).log_prob(truth)
        estimate = log_predictive_density(got).log_density
        np.testing.assert_allclose(estimate[0], expected[0], rtol=1e-5)
        np.testing.assert_allclose(estimate, expected, atol=0.02)

    def test_var1_ssoe_matches_the_marginal_of_each_cell(self) -> None:
        """A VAR(1) with a multivariate ``obs_future`` line recovers the marginal of each cell.

        Step ``h`` is normal with mean ``phi**h @ y_t`` and covariance the sum of
        ``phi**k @ cov @ phi**k.T`` over ``k < h``; a cell is scored with its diagonal
        entry. The first step is exact; the standard error of the others is at most
        0.002 nats for 20,000 paths, and the tolerance is five times that.
        """
        last = jnp.array([1.0, -0.5])
        y_obs = jnp.broadcast_to(last, (_DENSITY_T_OBS, 2))
        truth = jnp.array([[0.4, 0.1], [0.5, -0.6], [-0.3, 0.2], [0.1, 0.4]])
        got = forecast_log_density(
            random.PRNGKey(0),
            var1_model,
            tiled(_DENSITY_PATHS, phi=_VAR_PHI[None]),
            y_obs,
            jnp.concatenate([y_obs, jnp.zeros((_DENSITY_FUTURE, 2))], axis=-2),
            truth,
        )
        phi, cov = np.asarray(_VAR_PHI), np.asarray(_VAR_SCALE_TRIL @ _VAR_SCALE_TRIL.T)
        mean, power, total = np.asarray(last), np.eye(2), np.zeros((2, 2))
        expected = np.empty((_DENSITY_FUTURE, 2))
        for step in range(_DENSITY_FUTURE):
            mean, total = phi @ mean, total + power @ cov @ power.T
            power = phi @ power
            expected[step] = normal_log_pdf(np.asarray(truth[step]), mean, np.diag(total))
        estimate = log_predictive_density(got).log_density
        assert estimate.shape == (_DENSITY_FUTURE, 2)
        np.testing.assert_allclose(estimate[0], expected[0], rtol=1e-5)
        np.testing.assert_allclose(estimate, expected, atol=0.01)

    def test_time_correlated_normal_matches_the_conditional_normal(self) -> None:
        rho = 0.6
        with jax.enable_x64(True):
            data = jnp.sin(jnp.arange(_DENSITY_T_OBS, dtype=float))[:, None]
            truth = jnp.linspace(-1.0, 1.0, _DENSITY_FUTURE)[:, None]
            got = forecast_log_density(
                random.PRNGKey(0),
                mvn_model,
                tiled(_DENSITY_SAMPLES, rho=rho),
                data,
                jnp.zeros((_DENSITY_T_OBS + _DENSITY_FUTURE, 0)),
                truth,
            )
        idx = np.arange(_DENSITY_T_OBS + _DENSITY_FUTURE)
        cov = rho ** np.abs(idx[:, None] - idx[None, :])
        gain = np.linalg.solve(
            cov[:_DENSITY_T_OBS, :_DENSITY_T_OBS], cov[:_DENSITY_T_OBS, _DENSITY_T_OBS:]
        ).T
        mean = gain @ np.asarray(data)
        variance = np.diag(
            cov[_DENSITY_T_OBS:, _DENSITY_T_OBS:] - gain @ cov[:_DENSITY_T_OBS, _DENSITY_T_OBS:]
        )[:, None]
        expected = normal_log_pdf(np.asarray(truth), mean, variance)
        assert got.shape == (_DENSITY_SAMPLES, _DENSITY_FUTURE, 1)
        np.testing.assert_allclose(got, np.broadcast_to(expected, got.shape), rtol=1e-6)

    def test_series_plate_keeps_the_batch_axes(self) -> None:
        bias = jnp.array([-1.0, 0.0, 1.0])[:, None, None]
        truth = random.normal(random.PRNGKey(1), (3, _DENSITY_FUTURE, 1))
        got = forecast_log_density(
            random.PRNGKey(0),
            series_model,
            tiled(_DENSITY_SAMPLES, bias=bias),
            jnp.zeros((3, _DENSITY_T_OBS, 1)),
            jnp.zeros((3, _DENSITY_T_OBS + _DENSITY_FUTURE, 0)),
            truth,
        )
        assert got.shape == (_DENSITY_SAMPLES, 3, _DENSITY_FUTURE, 1)
        expected = dist.Normal(bias, 1.0).log_prob(truth)
        np.testing.assert_allclose(got, jnp.broadcast_to(expected, got.shape), rtol=1e-6)

    def test_bernoulli_scores_bool_truth_for_bool_data(self) -> None:
        truth = jnp.array([[True], [False], [False], [True]])
        got = forecast_log_density(
            random.PRNGKey(0),
            bernoulli_model,
            tiled(_DENSITY_SAMPLES, logit=0.4),
            jnp.ones((_DENSITY_T_OBS, 1), dtype=bool),
            empty_covariates(_DENSITY_T_OBS + _DENSITY_FUTURE),
            truth,
        )
        expected = dist.Bernoulli(logits=0.4).log_prob(truth.astype(jnp.int32))
        np.testing.assert_allclose(got, jnp.broadcast_to(expected, got.shape), rtol=1e-6)

    def test_ignores_deterministic_and_empty_horizon_sites(self) -> None:
        """A posterior as ``mcmc.get_samples()`` returns it: only its sample sites are substituted."""
        covariates, data, truth = horizon_arrays()
        posterior = tiled(
            _DENSITY_SAMPLES, bias=0.3, sigma=1.7, mean=jnp.full((_DENSITY_T_OBS, 1), 50.0)
        )
        posterior["forecast"] = jnp.zeros((_DENSITY_SAMPLES, 0, 1))
        got = forecast_log_density(
            random.PRNGKey(0), deterministic_mean_model, posterior, data, covariates, truth
        )
        expected = dist.Normal(0.3, 1.7).log_prob(truth)
        np.testing.assert_allclose(got, jnp.broadcast_to(expected, got.shape), rtol=1e-6)

    def test_horizon_site_with_values_raises_and_an_empty_one_changes_nothing(self) -> None:
        """A future path in the posterior would pin every draw: the rule of `forecast()`."""
        covariates, data, truth = horizon_arrays()
        posterior = tiled(
            _DENSITY_SAMPLES, drift_scale=_RW_DRIFT_SCALE, sigma=0.3, drift=_RW_DRIFT
        )
        key = random.PRNGKey(0)
        pinned = {**posterior, "drift_future": jnp.zeros((_DENSITY_SAMPLES, _DENSITY_FUTURE, 1))}
        with pytest.raises(ValueError, match="forecast-horizon sites"):
            forecast_log_density(key, rw_model, pinned, data, covariates, truth)
        empty = {**posterior, "drift_future": jnp.zeros((_DENSITY_SAMPLES, 0, 1))}
        np.testing.assert_array_equal(
            forecast_log_density(key, rw_model, empty, data, covariates, truth),
            forecast_log_density(key, rw_model, posterior, data, covariates, truth),
        )

    @pytest.mark.parametrize(
        ("model", "match"),
        [
            (partial(ar1_model, clip=True), "same array.*transformed forecast at 'obs_future'"),
            (partial(ar1_model, density_site=False), r'numpyro.sample\("obs_future"'),
        ],
        ids=["transformed-forecast", "missing-site"],
    )
    def test_ssoe_model_outside_the_contract_raises(
        self, model: ForecastModel, match: str
    ) -> None:
        y_obs = jnp.ones((_DENSITY_T_OBS, 1))
        with pytest.raises(ValueError, match=match):
            forecast_log_density(
                random.PRNGKey(0),
                model,
                tiled(8, phi=0.5, sigma=1.0),
                y_obs,
                jnp.concatenate([y_obs, jnp.zeros((_DENSITY_FUTURE, 1))], axis=-2),
                jnp.zeros((_DENSITY_FUTURE, 1)),
            )

    def test_shared_predictor_without_a_plate_raises(self) -> None:
        with pytest.raises(ValueError, match=r"shape \(4, 1\) per draw.*shape \(4, 3\).*plate"):
            forecast_log_density(
                random.PRNGKey(0),
                shared_level_model,
                tiled(8, level=0.0),
                jnp.zeros((_DENSITY_T_OBS, 3)),
                empty_covariates(_DENSITY_T_OBS + _DENSITY_FUTURE),
                jnp.zeros((_DENSITY_FUTURE, 3)),
            )

    @pytest.mark.parametrize("strict", [False, True])
    def test_latent_site_without_a_posterior_key_is_reported(self, strict: bool) -> None:
        """A posterior without ``bias`` would score the prior of ``bias`` (issue #382)."""
        covariates, data, truth = horizon_arrays()
        args = (random.PRNGKey(0), mean_model, tiled(8, sigma=1.7), data, covariates, truth)
        if strict:
            with pytest.raises(ValueError, match=r"\['bias'\] of the model have no posterior key"):
                forecast_log_density(*args, strict=True)
        else:
            with pytest.warns(MissingPosteriorSiteWarning, match=r"\['bias'\] of the model"):
                forecast_log_density(*args)

    @pytest.mark.parametrize(
        ("truth", "match"),
        [
            (
                jnp.zeros((_DENSITY_FUTURE, 1), dtype=jnp.int32),
                "dtype int32 and data has dtype float32",
            ),
            (jnp.zeros((_DENSITY_FUTURE + 1, 1)), r"truth must have shape \(4, 1\).*got \(5, 1\)"),
            (jnp.zeros((_DENSITY_FUTURE, 2)), r"truth must have shape \(4, 1\).*got \(4, 2\)"),
        ],
        ids=["dtype", "steps", "obs"],
    )
    def test_truth_with_another_dtype_or_shape_raises(self, truth: Array, match: str) -> None:
        covariates, data, _ = horizon_arrays()
        with pytest.raises(ValueError, match=match):
            forecast_log_density(
                random.PRNGKey(0),
                mean_model,
                tiled(8, bias=0.0, sigma=1.0),
                data,
                covariates,
                truth,
            )

    def test_chunked_equals_unchunked_and_compiles_once(self, count_compilations) -> None:
        """Without future randomness the chunks change no value, and they share one program.

        The first chunked call also compiles the eager gather, split and stitch helpers,
        so the count is taken on the second one.
        """
        covariates, data, truth = horizon_arrays()
        posterior = {
            "bias": random.normal(random.PRNGKey(1), (_DENSITY_SAMPLES,)),
            "sigma": jnp.linspace(0.5, 2.0, _DENSITY_SAMPLES),
        }
        args = (random.PRNGKey(0), mean_model, posterior, data, covariates, truth)
        whole = forecast_log_density(*args)
        jax.block_until_ready(forecast_log_density(*args, batch_size=20))
        with count_compilations() as tally:
            chunked = jax.block_until_ready(forecast_log_density(*args, batch_size=20))
        np.testing.assert_allclose(chunked, whole, rtol=1e-6)
        assert not np.allclose(whole[0], whole[1])
        assert tally.count == 1

    def test_runs_inside_jit_and_vmap_over_windows(self) -> None:
        windows = 3
        posterior = {
            "bias": random.normal(random.PRNGKey(1), (windows, _DENSITY_SAMPLES)),
            "sigma": jnp.full((windows, _DENSITY_SAMPLES), 1.3),
        }
        truth = random.normal(random.PRNGKey(2), (windows, _DENSITY_FUTURE, 1))
        score = jax.jit(
            jax.vmap(
                lambda key, post, data, covariates, truth: forecast_log_density(
                    key, mean_model, post, data, covariates, truth
                )
            )
        )
        got = score(
            random.split(random.PRNGKey(0), windows),
            posterior,
            jnp.zeros((windows, _DENSITY_T_OBS, 1)),
            jnp.zeros((windows, _DENSITY_T_OBS + _DENSITY_FUTURE, 0)),
            truth,
        )
        assert got.shape == (windows, _DENSITY_SAMPLES, _DENSITY_FUTURE, 1)
        expected = dist.Normal(posterior["bias"][..., None, None], 1.3).log_prob(truth[:, None])
        np.testing.assert_allclose(got, expected, rtol=1e-5)

    @pytest.mark.parametrize("device", ["host", "numpy"])
    def test_host_placement_with_a_numpy_posterior(self, device: str) -> None:
        covariates, data, truth = horizon_arrays()
        posterior = {
            name: np.asarray(leaf) for name, leaf in tiled(8, bias=0.3, sigma=1.7).items()
        }
        got = forecast_log_density(
            random.PRNGKey(0),
            mean_model,
            posterior,
            data,
            covariates,
            truth,
            batch_size=3,
            device=device,
        )
        if device == "host":
            assert_host_resident(got)
        else:
            assert_numpy_host(got)
        expected = np.asarray(dist.Normal(0.3, 1.7).log_prob(truth))
        np.testing.assert_allclose(
            np.asarray(got), np.broadcast_to(expected, got.shape), rtol=1e-6
        )


class TestLogPredictiveDensity:
    """`log_predictive_density()`: the estimate per cell and its effective sample size."""

    def test_gives_the_estimate_and_the_effective_sample_size(self) -> None:
        densities = jnp.array([[1.0, 0.0, 0.5, 0.0], [3.0, 0.0, 0.5, 0.0], [0.0, 0.0, 0.5, 4.0]])
        estimate, ess = log_predictive_density(jnp.log(densities))
        np.testing.assert_allclose(
            estimate, [np.log(4 / 3), -np.inf, np.log(0.5), np.log(4 / 3)], rtol=1e-6
        )
        np.testing.assert_allclose(ess, [1.6, 0.0, 3.0, 1.0], rtol=1e-6)

    def test_ess_of_equal_draws_does_not_pass_the_number_of_draws(self) -> None:
        """Rounding would give 4000.002 for some cells, and ``1 / ess - 1 / S`` below zero."""
        cell = random.normal(random.PRNGKey(0), (50,)) * 2 - 1
        ess = log_predictive_density(jnp.broadcast_to(cell, (4_000, 50))).ess
        assert float(ess.max()) <= 4_000
        np.testing.assert_allclose(ess, 4_000, rtol=1e-5)

    def test_missing_cell_is_nan(self) -> None:
        estimate, ess = log_predictive_density(jnp.array([[jnp.nan, -1.0], [jnp.nan, -1.0]]))
        np.testing.assert_array_equal(np.isnan(estimate), [True, False])
        np.testing.assert_array_equal(np.isnan(ess), [True, False])

    def test_numpy_input_gives_the_values_of_a_jax_input(self) -> None:
        log_density = np.random.default_rng(0).normal(size=(8, 3, 2)).astype(np.float32)
        got = log_predictive_density(log_density)
        expected = log_predictive_density(jnp.asarray(log_density))
        assert got.log_density.shape == got.ess.shape == (3, 2)
        np.testing.assert_array_equal(got.log_density, expected.log_density)
        np.testing.assert_array_equal(got.ess, expected.ess)
