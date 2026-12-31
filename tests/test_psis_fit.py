"""Tests for `make_psis_fit()`: a ``fit_fn`` that keeps the last MCMC fit while PSIS allows it."""

import math
import types
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from arviz_stats.base import array_stats
from conftest import rw_model
from jax import Array, random
from numpyro.infer import MCMC, NUTS

from numpyro_forecast.evaluate import (
    _log_joint_pass,
    _window_log_joint,
    backtest,
    make_psis_fit,
)
from numpyro_forecast.models import Horizon, predict, ssoe
from numpyro_forecast.predictive import forecast
from numpyro_forecast.typing import ForecastModel

PRIOR_SCALE = 10.0
CENTER_SCALE = 0.1
BLOCK = 8
ALWAYS_KEEP: dict[str, Any] = {"k_threshold": math.inf, "min_ess_fraction": 0.0}


def _series(duration: int, seed: int = 0) -> Array:
    """Return an AR(1) series with coefficient 0.8 and unit noise, shaped ``(duration, 1)``."""
    noise = np.random.default_rng(seed).normal(size=duration)
    values = np.zeros(duration)
    for t in range(1, duration):
        values[t] = 0.8 * values[t - 1] + noise[t]
    return jnp.asarray(values[:, None], jnp.float32)


def _noise(duration: int, seed: int = 0) -> Array:
    """Return independent standard normal values, shaped ``(duration, 1)``."""
    return jnp.asarray(np.random.default_rng(seed).normal(size=(duration, 1)), jnp.float32)


def mean_model(covariates: Array, data: Array | None = None) -> None:
    """A normal mean with unit noise and a deterministic site; its posterior is conjugate."""
    h = Horizon.from_data(covariates, data)
    mu = jnp.asarray(numpyro.sample("mu", dist.Normal(0.0, PRIOR_SCALE)))
    level = numpyro.deterministic("level", mu + jnp.zeros((h.duration, 1)))
    predict(h, dist.Normal(0.0, 1.0), jnp.asarray(level))


def improper_prior_model(covariates: Array, data: Array | None = None) -> None:
    """A normal mean with unit noise and an improper flat prior."""
    h = Horizon.from_data(covariates, data)
    mu = jnp.asarray(numpyro.sample("mu", dist.ImproperUniform(dist.constraints.real, (), ())))
    predict(h, dist.Normal(0.0, 1.0), mu + jnp.zeros((h.duration, 1)))


def ar1_model(covariates: Array, data: Array | None = None) -> None:
    """An AR(1) through `ssoe()` that reads the series from the covariates."""
    h = Horizon.from_data(covariates, data)
    phi = jnp.asarray(numpyro.sample("phi", dist.Uniform(-1.0, 1.0)))
    sigma = jnp.asarray(numpyro.sample("sigma", dist.HalfNormal(1.0)))
    r = ssoe(
        h,
        "eps",
        covariates[: h.t_obs],
        jnp.zeros((1,)),
        lambda carry, _: phi * carry,
        lambda carry, y_t, eps_t, _: y_t,
        dist.Normal(0.0, sigma),
    )
    numpyro.sample("obs", dist.Normal(r.mu, sigma), obs=h.data)


def centered_prior_model(covariates: Array, data: Array | None = None) -> None:
    """A normal mean whose prior is centered on the mean of the training window."""
    mu = numpyro.sample("mu", dist.Normal(covariates.mean(), CENTER_SCALE))
    numpyro.sample("obs", dist.Normal(mu, 1.0), obs=data)


def masked_model(covariates: Array, data: Array | None = None) -> None:
    """A normal mean; an observation counts only where the covariate is positive."""
    mu = numpyro.sample("mu", dist.Normal(0.0, PRIOR_SCALE))
    numpyro.sample("obs", dist.Normal(mu, 1.0).mask(covariates > 0), obs=data)


def block_model(covariates: Array, data: Array | None = None) -> None:
    """One effect per block of ``BLOCK`` steps, so the latent grows with the window."""
    duration = covariates.shape[-2]
    prior = dist.Normal(0.0, 1.0).expand([-(-duration // BLOCK)]).to_event(1)
    effect = jnp.asarray(numpyro.sample("effect", prior))
    numpyro.sample("obs", dist.Normal(jnp.repeat(effect, BLOCK)[:duration, None], 1.0), obs=data)


def _mean_fit(num_draws: int, calls: list[int] | None = None, prior_scale: float = PRIOR_SCALE):
    """Build a ``fit_fn`` that draws the exact posterior of ``mu`` under a zero-mean prior."""

    def fit(rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array):
        if calls is not None:
            calls.append(train_data.shape[-2])
        precision = 1.0 / prior_scale**2 + train_data.shape[-2]
        loc = train_data.sum() / precision
        return {"mu": loc + random.normal(rng_key, (num_draws,)) / jnp.sqrt(precision)}

    return fit


def _forecast_fn(
    rng_key: Array,
    model: ForecastModel,
    train_data: Array,
    train_covariates: Array,
    full_covariates: Array,
    num_samples: int,
    *,
    fit: Any,
    batch_size: int | None = None,
) -> Array | np.ndarray:
    del train_covariates, num_samples
    return forecast(rng_key, model, fit, train_data, full_covariates, batch_size=batch_size)


def _normal_log_prob(value: np.ndarray, loc: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return -0.5 * ((value - loc) / scale) ** 2 - np.log(scale) - 0.5 * math.log(2 * math.pi)


def _ar1_new_terms(
    series: Array, phi: np.ndarray, sigma: np.ndarray, t1: int, t2: int
) -> np.ndarray:
    """Chain-rule sum of ``log p(y_t | y_{t-1})`` over ``t1 <= t < t2``, per draw, in float64."""
    y = np.asarray(series, np.float64)[:, 0]
    loc = phi[:, None] * y[None, t1 - 1 : t2 - 1]
    return _normal_log_prob(y[None, t1:t2], loc, sigma[:, None]).sum(-1)


def test_log_ratio_of_an_ar1_is_the_chain_rule_sum_over_the_new_observations() -> None:
    series = _series(60)
    phi = np.linspace(-0.5, 0.95, 30)
    sigma = np.linspace(0.6, 1.6, 30)
    draws = {"phi": jnp.asarray(phi, jnp.float32), "sigma": jnp.asarray(sigma, jnp.float32)}
    log_joint_pass = _log_joint_pass(ar1_model)

    before = _window_log_joint(log_joint_pass, draws, series[:40], series[:40])
    after = _window_log_joint(log_joint_pass, draws, series[:60], series[:60])

    assert before.dtype == np.float64
    assert before.shape == (30,)
    expected = _ar1_new_terms(series, phi.astype(np.float32), sigma.astype(np.float32), 40, 60)
    np.testing.assert_allclose(after - before, expected, rtol=1e-4, atol=1e-3)


def test_resampled_draws_follow_the_likelihood_of_the_new_observations() -> None:
    """The weights grow with the log ratio: this pins the sign passed to ``psislw``."""
    series = _series(60)
    phi = np.linspace(0.0, 0.95, 200).astype(np.float32)
    sigma = np.ones(200, np.float32)
    history: list[tuple[float, float, bool]] = []

    def fixed_fit(*args: object) -> dict[str, Array]:
        return {"phi": jnp.asarray(phi), "sigma": jnp.asarray(sigma)}

    fit = make_psis_fit(fixed_fit, history=history, **ALWAYS_KEEP)
    key = random.PRNGKey(0)
    first = fit(key, ar1_model, series[:40], series[:40])
    second = fit(key, ar1_model, series[:60], series[:60])

    np.testing.assert_array_equal(first["phi"], phi)
    assert [refit for _, _, refit in history] == [True, False]
    log_ratio = _ar1_new_terms(series, phi, sigma, 40, 60)
    weights = np.exp(log_ratio - log_ratio.max())
    wrong = np.exp(log_ratio.min() - log_ratio)
    expected = float(np.sum(weights * phi) / weights.sum())
    wrong_sign = float(np.sum(wrong * phi) / wrong.sum())
    assert abs(expected - wrong_sign) > 0.3
    assert float(second["phi"].mean()) == pytest.approx(expected, abs=0.02)
    assert np.all(np.diff(np.asarray(second["phi"])) >= 0)
    np.testing.assert_array_equal(second["sigma"], sigma)


def test_k_threshold_minus_inf_refits_every_window_and_equals_the_plain_backtest() -> None:
    data = _noise(52) + 2.0
    covariates = jnp.zeros((52, 0))
    calls: list[int] = []
    history: list[tuple[float, float, bool]] = []
    common: dict[str, Any] = {
        "forecast_fn": _forecast_fn,
        "min_train_window": 40,
        "test_window": 4,
        "stride": 4,
        "num_samples": 100,
        "keep_predictions": True,
    }
    plain = backtest(
        random.PRNGKey(1), lambda: mean_model, data, covariates, fit_fn=_mean_fit(100), **common
    )
    wrapped = backtest(
        random.PRNGKey(1),
        lambda: mean_model,
        data,
        covariates,
        fit_fn=make_psis_fit(_mean_fit(100, calls), k_threshold=-math.inf, history=history),
        **common,
    )

    assert calls == [40, 44, 48]
    assert len(history) == len(plain) == len(wrapped) == 3
    assert all(refit for _, _, refit in history)
    assert math.isnan(history[0][0])
    assert math.isnan(history[0][1])
    assert all(math.isfinite(ess) for _, ess, _ in history[1:])
    for got, expected in zip(wrapped, plain, strict=True):
        np.testing.assert_array_equal(got.prediction, expected.prediction)
        assert got.metrics == expected.metrics


def test_a_model_with_an_improper_prior_runs_and_the_guards_decide_the_second_window() -> None:
    data = _noise(48) + 2.0
    history: list[tuple[float, float, bool]] = []
    results = backtest(
        random.PRNGKey(1),
        lambda: improper_prior_model,
        data,
        jnp.zeros((48, 0)),
        fit_fn=make_psis_fit(_mean_fit(400, prior_scale=math.inf), history=history),
        forecast_fn=_forecast_fn,
        min_train_window=40,
        test_window=4,
        stride=4,
        num_samples=100,
    )

    assert len(results) == len(history) == 2
    assert math.isfinite(history[1][0])
    assert math.isfinite(history[1][1])


def test_backtest_keeps_the_fit_and_history_has_one_entry_per_window() -> None:
    """A posterior with a deterministic site runs through ``backtest`` and ``forecast``."""
    data = _noise(64) + 2.0
    calls: list[int] = []
    history: list[tuple[float, float, bool]] = []
    exact = _mean_fit(400, calls)

    def fit_with_deterministic(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        posterior = exact(rng_key, model, train_data, train_covariates)
        level = posterior["mu"][:, None, None] + jnp.zeros((train_data.shape[-2], 1))
        return {**posterior, "level": level}

    results = backtest(
        random.PRNGKey(1),
        lambda: mean_model,
        data,
        jnp.zeros((64, 0)),
        fit_fn=make_psis_fit(fit_with_deterministic, history=history),
        forecast_fn=_forecast_fn,
        min_train_window=40,
        test_window=4,
        stride=4,
        num_samples=400,
        keep_predictions=True,
    )

    assert len(history) == len(results) == 6
    assert [refit for _, _, refit in history] == [
        size in calls for size in (40, 44, 48, 52, 56, 60)
    ]
    assert 1 <= len(calls) < 6
    for (k, ess, refit), result in zip(history, results, strict=True):
        assert refit or (k <= 0.7 and ess >= 200)
        assert result.prediction is not None
        assert result.prediction.shape == (400, 4, 1)
        assert np.all(np.isfinite(result.prediction))
        posterior_loc = float(data[: result.t1].sum() / (1.0 / PRIOR_SCALE**2 + result.t1))
        assert float(result.prediction.mean()) == pytest.approx(posterior_loc, abs=0.1)


def test_returned_mapping_has_the_latent_sample_sites_and_no_deterministic_site() -> None:
    series = _noise(44)
    exact = _mean_fit(100)

    def fit_with_deterministic(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        posterior = exact(rng_key, model, train_data, train_covariates)
        return {**posterior, "level": jnp.zeros((100, train_data.shape[-2], 1))}

    fit = make_psis_fit(fit_with_deterministic, **ALWAYS_KEEP)
    key = random.PRNGKey(0)
    fitted = fit(key, mean_model, series[:40], jnp.zeros((40, 0)))
    kept = fit(key, mean_model, series[:44], jnp.zeros((44, 0)))

    assert set(fitted) == set(kept) == {"mu"}
    assert kept["mu"].shape == (100,)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("failure", ["nan", "raises"])
def test_a_k_that_is_not_a_number_refits(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """A NaN ``k`` fails the test also at ``k_threshold=inf`` with uniform weights.

    The floating-point warnings of ``psislw`` do not reach the caller.
    """

    def psislw(ary: np.ndarray, r_eff: float = 1, axis: int = -1) -> tuple[np.ndarray, float]:
        if failure == "raises":
            raise ValueError("flat tail")
        return np.full_like(ary, -math.log(ary.shape[0])), float(np.log(np.zeros(1))[0] * 0)

    monkeypatch.setattr(array_stats, "psislw", psislw)
    series = _noise(44)
    calls: list[int] = []
    history: list[tuple[float, float, bool]] = []
    fit = make_psis_fit(_mean_fit(100, calls), history=history, **ALWAYS_KEEP)
    key = random.PRNGKey(0)
    fit(key, mean_model, series[:40], jnp.zeros((40, 0)))
    fit(key, mean_model, series[:44], jnp.zeros((44, 0)))

    assert calls == [40, 44]
    k, ess, refit = history[1]
    assert refit
    assert math.isnan(k)
    assert math.isnan(ess) if failure == "raises" else ess == pytest.approx(100.0)


def test_the_ess_floor_refits_where_k_alone_keeps_the_fit() -> None:
    series = _noise(48)
    windows = [(series[:t], jnp.zeros((t, 0))) for t in (40, 48)]
    key = random.PRNGKey(0)
    outcomes = {}
    for floor in (0.0, 0.999):
        calls: list[int] = []
        history: list[tuple[float, float, bool]] = []
        fit = make_psis_fit(_mean_fit(400, calls), min_ess_fraction=floor, history=history)
        for train_data, train_covariates in windows:
            fit(key, mean_model, train_data, train_covariates)
        outcomes[floor] = (calls, history[1])

    assert outcomes[0.0][0] == [40]
    assert outcomes[0.999][0] == [40, 48]
    k, ess, refit = outcomes[0.999][1]
    assert refit
    assert k <= 0.7
    assert 1.0 < ess < 0.999 * 400
    assert outcomes[0.0][1] == (k, ess, False)


def test_windows_with_other_latent_shapes_run_no_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """The log joint of the window of a fit is computed only when a later window needs it."""
    passes: list[int] = []
    monkeypatch.setattr(
        "numpyro_forecast.evaluate._window_log_joint", lambda *args: passes.append(1)
    )

    def prior_fit(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        return {
            "drift_scale": jnp.ones(30),
            "sigma": jnp.ones(30),
            "drift": jnp.zeros((30, *train_data.shape)),
        }

    history: list[tuple[float, float, bool]] = []
    fit = make_psis_fit(prior_fit, history=history)
    for t1 in (20, 24, 28):
        fit(random.PRNGKey(0), rw_model, jnp.zeros((t1, 1)), jnp.zeros((t1, 0)))

    assert passes == []
    assert [refit for _, _, refit in history] == [True, True, True]


@pytest.mark.parametrize("window_type", ["expanding", "rolling"])
def test_an_innovations_model_is_fitted_again_at_every_window(window_type: str) -> None:
    """One latent per time step: the shapes change, or the weights collapse."""
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (28, 1)), axis=-2)
    calls: list[int] = []
    history: list[tuple[float, float, bool]] = []

    def increments_fit(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        """Draws of the drift around the increments of the window, as its posterior has them."""
        calls.append(train_data.shape[-2])
        increments = jnp.diff(train_data, axis=-2, prepend=0.0)
        noise = random.normal(rng_key, (100, *train_data.shape))
        return {
            "drift_scale": jnp.full(100, 0.1),
            "sigma": jnp.full(100, 0.1),
            "drift": increments + 0.05 * noise,
        }

    fit = make_psis_fit(increments_fit, history=history)
    for t1 in (20, 24, 28):
        t0 = t1 - 20 if window_type == "rolling" else 0
        fit(random.PRNGKey(1), rw_model, data[t0:t1], jnp.zeros((t1 - t0, 0)))

    assert len(calls) == 3
    assert [refit for _, _, refit in history] == [True, True, True]
    if window_type == "expanding":
        assert all(math.isnan(k) and math.isnan(ess) for k, ess, _ in history)
    else:
        assert all(not (k <= 0.7 and ess >= 50) for k, ess, _ in history[1:])


def test_a_latent_that_grows_in_blocks_is_fitted_again_where_its_shape_changes() -> None:
    series = _series(18)
    calls: list[int] = []
    history: list[tuple[float, float, bool]] = []

    def exact_fit(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        duration = train_data.shape[-2]
        calls.append(duration)
        blocks = jnp.arange(duration) // BLOCK
        count = jnp.zeros(-(-duration // BLOCK)).at[blocks].add(1.0)
        total = jnp.zeros_like(count).at[blocks].add(train_data[:, 0])
        noise = random.normal(rng_key, (200, count.shape[0]))
        return {"effect": total / (1.0 + count) + noise / jnp.sqrt(1.0 + count)}

    fit = make_psis_fit(exact_fit, history=history, **ALWAYS_KEEP)
    key = random.PRNGKey(0)
    shapes = [
        fit(key, block_model, series[:t], jnp.zeros((t, 0)))["effect"].shape for t in (12, 14, 18)
    ]

    assert shapes == [(200, 2), (200, 2), (200, 3)]
    assert calls == [12, 18]
    assert [refit for _, _, refit in history] == [True, False, True]
    assert math.isnan(history[2][0])
    assert math.isnan(history[2][1])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_window_whose_new_observations_are_all_masked_is_fitted_again() -> None:
    series = _noise(30)
    keep = jnp.concatenate([jnp.ones((20, 1)), jnp.zeros((10, 1))])
    calls: list[int] = []
    history: list[tuple[float, float, bool]] = []
    fit = make_psis_fit(_mean_fit(100, calls), history=history, **ALWAYS_KEEP)
    key = random.PRNGKey(0)
    for t in (20, 25, 30):
        fit(key, masked_model, series[:t], keep[:t])

    assert calls == [20, 25, 30]
    assert all(math.isnan(k) for k, _, _ in history)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_posterior_of_20_draws_is_fitted_again_at_every_window() -> None:
    series = _noise(48)
    calls: list[int] = []
    history: list[tuple[float, float, bool]] = []
    fit = make_psis_fit(_mean_fit(20, calls), history=history, **ALWAYS_KEEP)
    key = random.PRNGKey(0)
    for t in (40, 44, 48):
        assert fit(key, mean_model, series[:t], jnp.zeros((t, 0)))["mu"].shape == (20,)

    assert calls == [40, 44, 48]
    assert all(math.isnan(k) for k, _, _ in history)


def test_a_prior_centered_on_the_training_mean_is_counted_in_the_weights() -> None:
    """The exact posterior mean is the window mean; the kept draws must move to it."""
    series = _noise(44, seed=2)
    num_draws = 2_000
    history: list[tuple[float, float, bool]] = []

    def exact_fit(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        scale = 1.0 / jnp.sqrt(1.0 / CENTER_SCALE**2 + train_data.shape[-2])
        return {"mu": train_data.mean() + scale * random.normal(rng_key, (num_draws,))}

    fit = make_psis_fit(exact_fit, min_ess_fraction=0.1, history=history)
    key = random.PRNGKey(0)
    fit(key, centered_prior_model, series[:40], series[:40])
    kept = fit(key, centered_prior_model, series[4:], series[4:])

    k, ess, refit = history[1]
    assert not refit
    assert k <= 0.7
    scale = 1.0 / math.sqrt(1.0 / CENTER_SCALE**2 + 40)
    tolerance = 4.0 * scale / math.sqrt(ess)
    shift = abs(float(series[4:].mean() - series[:40].mean()))
    assert shift > 5.0 * tolerance
    assert float(kept["mu"].mean()) == pytest.approx(float(series[4:].mean()), abs=tolerance)
    assert float(kept["mu"].std()) == pytest.approx(scale, rel=0.15)


@pytest.mark.parametrize("refit", [False, True], ids=["kept", "refit"])
def test_rolling_windows_of_one_model_compile_the_pass_once(
    count_compilations: Callable[[], AbstractContextManager[types.SimpleNamespace]], refit: bool
) -> None:
    series = _noise(60)
    history: list[tuple[float, float, bool]] = []
    guards = {"k_threshold": -math.inf} if refit else ALWAYS_KEEP
    fit = make_psis_fit(_mean_fit(100), history=history, **guards)
    key = random.PRNGKey(0)
    for t0 in (0, 4):
        fit(key, mean_model, series[t0 : t0 + 40], jnp.zeros((40, 0)))
    with count_compilations() as tally:
        for t0 in (8, 12, 16):
            fit(key, mean_model, series[t0 : t0 + 40], jnp.zeros((40, 0)))

    assert tally.count == 0
    assert [again for _, _, again in history] == [True, *[refit] * 4]


@pytest.mark.parametrize(
    "fit_value", [[jnp.zeros(100)], MCMC(NUTS(mean_model), num_warmup=1, num_samples=1)]
)
def test_a_fit_that_is_not_a_mapping_raises(fit_value: object) -> None:
    fit = make_psis_fit(lambda *args: fit_value)
    with pytest.raises(TypeError, match=r"mcmc\.get_samples\(\)"):
        fit(random.PRNGKey(0), mean_model, _noise(40), jnp.zeros((40, 0)))


@pytest.mark.parametrize(
    "posterior",
    [{"level": jnp.zeros((100, 40, 1))}, {"mu": jnp.zeros((2, 50))}],
    ids=["missing_site", "chain_axis"],
)
def test_a_fit_without_the_latent_sites_of_the_model_raises(posterior: dict[str, Array]) -> None:
    fit = make_psis_fit(lambda *args: posterior)
    with pytest.raises(ValueError, match=r"latent sample sites \['mu'\].*mcmc\.get_samples\(\)"):
        fit(random.PRNGKey(0), mean_model, _noise(40), jnp.zeros((40, 0)))
