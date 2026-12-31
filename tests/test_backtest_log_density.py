"""Tests for ``log_density=True`` in `backtest()` and `backtest_vectorized()`."""

from itertools import count
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from conftest import rw_model
from jax import Array, random
from numpyro.infer import Predictive
from numpyro.infer.autoguide import AutoNormal

from numpyro_forecast.evaluate import (
    BacktestResult,
    _reduce_log_density,
    _window_key_streams,
    backtest,
    backtest_vectorized,
)
from numpyro_forecast.models import Horizon, predict
from numpyro_forecast.names import Site
from numpyro_forecast.predictive import forecast, forecast_log_density
from numpyro_forecast.typing import FitFn, FitForecastFn, ForecastModel, ForecastOutput

DURATION, TRAIN, TEST, SAMPLES = 26, 20, 3, 16
WINDOWS = 2
SERIES = 2
DENSITY_FIELDS = ("log_density", "log_density_ess")


def panel_model(covariates: Array, data: Array | None = None) -> None:
    """Constant-mean series under a series plate at ``dim=-3``, with two columns each."""
    h = Horizon.from_data(covariates, data)
    with numpyro.plate("series", SERIES, dim=-3):
        bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    predict(h, dist.Normal(0.0, 1.0), jnp.broadcast_to(bias, (SERIES, h.duration, 2)))


def no_site_model(covariates: Array, data: Array | None = None) -> None:
    """A model whose ``forecast`` site has no ``obs_future`` sample site behind it."""
    h = Horizon.from_data(covariates, data)
    bias = jnp.asarray(numpyro.sample("bias", dist.Normal(0.0, 10.0)))
    with numpyro.plate("time", h.t_obs, dim=-2):
        numpyro.sample("obs", dist.Normal(bias, 1.0), obs=data)
    if h.future:
        numpyro.deterministic("forecast", jnp.broadcast_to(bias, (h.future, 1)))


def _series(shape: tuple[int, ...] = (DURATION, 1)) -> tuple[Array, Array]:
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), shape), axis=-2)
    return data, jnp.zeros((DURATION, 0))


def _counted_fit(calls: list[int]) -> FitFn:
    """Build a ``fit_fn`` that returns prior draws: no test here checks the quality of a fit."""

    def fit_fn(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        calls.append(train_data.shape[-2])
        draws = Predictive(model, num_samples=SAMPLES)(rng_key, train_covariates)
        return {name: value for name, value in draws.items() if name != Site.OBS}

    return fit_fn


def _forecast_fn(*, with_posterior: bool) -> FitForecastFn:
    def forecast_fn(
        rng_key: Array,
        model: ForecastModel,
        train_data: Array,
        train_covariates: Array,
        full_covariates: Array,
        num_samples: int,
        *,
        fit: dict[str, Array],
        batch_size: int | None = None,
    ) -> Array | np.ndarray | ForecastOutput:
        draws = forecast(rng_key, model, fit, train_data, full_covariates, batch_size=batch_size)
        return ForecastOutput(draws, fit) if with_posterior else draws

    return forecast_fn


def _backtest(
    rng_key: Array,
    model: ForecastModel = rw_model,
    data_shape: tuple[int, ...] = (DURATION, 1),
    *,
    with_posterior: bool = True,
    calls: list[int] | None = None,
    **kwargs: Any,
) -> list[BacktestResult]:
    data, covariates = _series(data_shape)
    return backtest(
        rng_key,
        lambda: model,
        data,
        covariates,
        fit_fn=_counted_fit([] if calls is None else calls),
        forecast_fn=_forecast_fn(with_posterior=with_posterior),
        train_window=TRAIN,
        test_window=TEST,
        stride=TEST,
        num_samples=SAMPLES,
        **kwargs,
    )


def _vectorized(
    rng_key: Array,
    model: ForecastModel = rw_model,
    data_shape: tuple[int, ...] = (DURATION, 1),
    **kwargs: Any,
) -> Any:
    data, covariates = _series(data_shape)
    return backtest_vectorized(
        rng_key,
        lambda: model,
        data,
        covariates,
        train_window=TRAIN,
        test_window=TEST,
        stride=TEST,
        guide=kwargs.pop("guide", None) or AutoNormal(model),
        num_steps=20,
        num_samples=SAMPLES,
        **kwargs,
    )


def _density_fields(result: Any) -> tuple[np.ndarray, np.ndarray]:
    assert result.log_density is not None
    assert result.log_density_ess is not None
    return np.asarray(result.log_density), np.asarray(result.log_density_ess)


def _assert_same_fields(got: Any, expected: Any, skip: tuple[str, ...]) -> None:
    got_fields, expected_fields = got.to_dict(), expected.to_dict()
    assert got_fields.keys() == expected_fields.keys()
    for name in got_fields.keys() - set(skip):
        jax.tree.map(np.testing.assert_array_equal, got_fields[name], expected_fields[name])


def test_reduce_log_density_gives_the_estimate_and_the_effective_sample_size() -> None:
    densities = jnp.array([[1.0, 0.0, 0.5, 0.0], [3.0, 0.0, 0.5, 0.0], [0.0, 0.0, 0.5, 4.0]])
    estimate, ess = _reduce_log_density(jnp.log(densities))
    np.testing.assert_allclose(
        estimate, [np.log(4 / 3), -np.inf, np.log(0.5), np.log(4 / 3)], rtol=1e-6
    )
    np.testing.assert_allclose(ess, [1.6, 0.0, 3.0, 1.0], rtol=1e-6)


def test_reduce_log_density_passes_a_missing_cell_on_as_nan() -> None:
    estimate, ess = _reduce_log_density(jnp.array([[jnp.nan, -1.0], [jnp.nan, -1.0]]))
    np.testing.assert_array_equal(np.isnan(estimate), [True, False])
    np.testing.assert_array_equal(np.isnan(ess), [True, False])


def test_bare_draws_with_log_density_raise_and_name_the_fix(rng_key: Array) -> None:
    with pytest.raises(ValueError, match=r"return ForecastOutput\(draws, posterior\)"):
        _backtest(rng_key, with_posterior=False, log_density=True)


def test_log_density_changes_no_other_field(rng_key: Array) -> None:
    """The draws, the metrics and the truth do not depend on ``log_density``."""
    bare = _backtest(rng_key, with_posterior=False, keep_predictions=True)
    ignored = _backtest(rng_key, keep_predictions=True)
    scored = _backtest(rng_key, keep_predictions=True, log_density=True)
    assert len(bare) == len(ignored) == len(scored) == WINDOWS
    for bare_window, ignored_window, scored_window in zip(bare, ignored, scored, strict=True):
        _assert_same_fields(ignored_window, bare_window, skip=("walltime",))
        _assert_same_fields(scored_window, bare_window, skip=("walltime", *DENSITY_FIELDS))
        assert ignored_window.log_density is None
        assert ignored_window.log_density_ess is None
        assert scored_window.log_density is not None


def test_the_density_key_is_the_third_fold_of_the_base_key(rng_key: Array) -> None:
    """The stored fields equal the reduction of a hand-made pass with ``fold_in(rng_key, 3)``."""
    data, covariates = _series()
    result = _backtest(rng_key, log_density=True)[0]
    train_data, truth = data[:TRAIN], data[TRAIN : TRAIN + TEST]
    posterior = _counted_fit([])(
        random.fold_in(rng_key, 2), rw_model, train_data, covariates[:TRAIN]
    )
    expected, expected_ess = _reduce_log_density(
        jnp.asarray(
            forecast_log_density(
                random.fold_in(rng_key, 3),
                rw_model,
                posterior,
                train_data,
                covariates[: TRAIN + TEST],
                truth,
            )
        )
    )
    density, ess = _density_fields(result)
    np.testing.assert_allclose(density, expected, rtol=1e-6)
    np.testing.assert_allclose(ess, expected_ess, rtol=1e-6)
    other, _ = _reduce_log_density(
        jnp.asarray(
            forecast_log_density(
                random.fold_in(rng_key, 2),
                rw_model,
                posterior,
                train_data,
                covariates[: TRAIN + TEST],
                truth,
            )
        )
    )
    assert not np.allclose(density, other, rtol=1e-6)


def test_a_model_that_cannot_be_scored_fails_before_the_first_fit(rng_key: Array) -> None:
    calls: list[int] = []
    with pytest.raises(ValueError, match=r"no sample site 'obs_future'"):
        _backtest(rng_key, no_site_model, calls=calls, log_density=True)
    assert calls == []
    assert len(_backtest(rng_key, no_site_model, calls=calls)) == WINDOWS
    assert calls == [TRAIN] * WINDOWS


@pytest.mark.parametrize(
    ("model", "data_shape"),
    [(rw_model, (DURATION, 1)), (panel_model, (SERIES, DURATION, 2))],
    ids=["univariate", "panel"],
)
def test_density_fields_have_the_shape_of_the_test_window(
    rng_key: Array, model: ForecastModel, data_shape: tuple[int, ...]
) -> None:
    cell_shape = (*data_shape[:-2], TEST, data_shape[-1])
    data, _ = _series(data_shape)
    for result in _backtest(rng_key, model, data_shape, log_density=True):
        assert result.prediction is None
        assert result.truth is not None
        density, ess = _density_fields(result)
        assert density.shape == ess.shape == result.truth.shape == cell_shape
        assert np.all(np.isfinite(density))
        assert np.all((ess > 0) & (ess <= SAMPLES))

    vectorized = _vectorized(rng_key, model, data_shape, log_density=True)
    assert vectorized.predictions is None
    np.testing.assert_array_equal(
        vectorized.truth,
        np.stack(
            [data[..., TRAIN + w * TEST : TRAIN + (w + 1) * TEST, :] for w in range(WINDOWS)]
        ),
    )
    for value in (vectorized.log_density, vectorized.log_density_ess):
        assert value.shape == (WINDOWS, *cell_shape)
    assert np.all(np.isfinite(vectorized.log_density))
    assert np.all((vectorized.log_density_ess > 0) & (vectorized.log_density_ess <= SAMPLES))


def test_truth_is_stored_after_transform_and_the_density_is_on_the_data_scale(
    rng_key: Array,
) -> None:
    data, _ = _series()
    plain = _backtest(rng_key, log_density=True)
    doubled = _backtest(rng_key, log_density=True, transform=lambda p, t: (2 * p, 2 * t))
    for plain_window, doubled_window in zip(plain, doubled, strict=True):
        truth = data[plain_window.t1 : plain_window.t2]
        np.testing.assert_array_equal(plain_window.truth, truth)
        np.testing.assert_array_equal(doubled_window.truth, 2 * truth)
        np.testing.assert_array_equal(doubled_window.log_density, plain_window.log_density)
        np.testing.assert_array_equal(doubled_window.log_density_ess, plain_window.log_density_ess)


def test_vectorized_log_density_changes_no_other_field(rng_key: Array) -> None:
    plain = _vectorized(rng_key, keep_predictions=True)
    scored = _vectorized(rng_key, keep_predictions=True, log_density=True)
    _assert_same_fields(scored, plain, skip=DENSITY_FIELDS)
    assert plain.log_density is None
    assert plain.log_density_ess is None


def test_walltime_does_not_include_the_density_pass(
    rng_key: Array, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a clock that ticks once per call, a pass inside the timed block adds a tick."""
    ticks = count()

    def clock() -> float:
        return float(next(ticks))

    def timed_pass(*args: Any, **kwargs: Any) -> Array | np.ndarray:
        clock()
        return forecast_log_density(*args, **kwargs)

    monkeypatch.setattr("numpyro_forecast.evaluate.perf_counter", clock)
    monkeypatch.setattr("numpyro_forecast.evaluate.forecast_log_density", timed_pass)
    results = _backtest(rng_key, log_density=True)
    assert [result.walltime for result in results] == [1.0] * WINDOWS
    assert next(ticks) == 3 * WINDOWS


def test_backtest_passes_batch_size_to_the_density_pass(
    rng_key: Array, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int | None] = []

    def recording_pass(*args: Any, **kwargs: Any) -> Array | np.ndarray:
        seen.append(kwargs["batch_size"])
        return forecast_log_density(*args, **kwargs)

    monkeypatch.setattr("numpyro_forecast.evaluate.forecast_log_density", recording_pass)
    results = _backtest(rng_key, log_density=True, batch_size=5)
    assert seen == [5] * WINDOWS
    for result in results:
        density, ess = _density_fields(result)
        assert density.shape == ess.shape == (TEST, 1)
        assert np.isfinite(density).all()


def test_vectorized_density_keys_come_from_a_parent_that_no_window_uses(
    rng_key: Array, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Window ``i`` gets key ``i`` of a split of ``fold_in(rng_key, num_windows)``."""

    def keyed_pass(key: Array, *args: Any) -> Array:
        return random.normal(key, (SAMPLES, TEST, 1))

    monkeypatch.setattr("numpyro_forecast.evaluate.forecast_log_density", keyed_pass)
    density, ess = _density_fields(_vectorized(rng_key, log_density=True))
    density_keys = random.split(random.fold_in(rng_key, WINDOWS), WINDOWS)
    for window, key in enumerate(density_keys):
        expected, expected_ess = _reduce_log_density(keyed_pass(key))
        np.testing.assert_allclose(density[window], expected, rtol=1e-6)
        np.testing.assert_allclose(ess[window], expected_ess, rtol=1e-6)

    parents = jax.vmap(lambda i: random.fold_in(rng_key, i))(jnp.arange(WINDOWS))
    used = jnp.concatenate([*_window_key_streams(rng_key, WINDOWS), parents])
    raw = {tuple(key.tolist()) for key in np.asarray(random.key_data(used))}
    assert len(raw) == 4 * WINDOWS
    assert raw.isdisjoint(tuple(key.tolist()) for key in np.asarray(density_keys))


def test_vectorized_model_that_cannot_be_scored_fails_before_the_fit(rng_key: Array) -> None:
    calls: list[int] = []

    def guide(covariates: Array, data: Array | None = None) -> None:
        calls.append(1)
        numpyro.sample("bias", dist.Normal(jnp.asarray(numpyro.param("loc", 0.0)), 1.0))

    with pytest.raises(ValueError, match=r"no sample site 'obs_future'"):
        _vectorized(rng_key, no_site_model, guide=guide, log_density=True)
    assert calls == []
    assert _vectorized(rng_key, no_site_model, guide=guide).log_density is None
    assert calls
