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
"""End-to-end smoke tests for the example models."""

from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pytest
import scipy.linalg
import scipy.special
import scipy.stats
from example_models import (
    log_mixing_moments,
    low_frequency_basis,
    make_hierarchical_model,
    make_rts_model,
    make_trend_inflation_model,
    stationary_factor,
    stationary_precision,
    univariate_model,
)
from jax import Array, random
from numpyro.infer import MCMC, NUTS, SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.infer.util import log_density

from numpyro_forecast.datasets import (
    bart_available,
    load_bart_hierarchical,
    load_bart_weekly,
    load_state_employment,
    load_us_inflation,
)
from numpyro_forecast.evaluate import eval_crps
from numpyro_forecast.features import fourier_features
from numpyro_forecast.predictive import draw_posterior, forecast
from numpyro_forecast.typing import ForecastModel

PosteriorFactory = Callable[[Array, ForecastModel, Array, Array], dict[str, Array]]


def _svi_posterior_factory(num_steps: int, num_samples: int = 100) -> PosteriorFactory:
    """A plain-NumPyro SVI posterior factory with fixed step/draw counts (BART smoke tests).

    Mirrors ``conftest``'s ``posterior_factory`` fixture but with custom hyperparameters
    the fast-test defaults are too small for.
    """

    def draw(
        rng_key: Array, model: ForecastModel, data: Array, covariates: Array
    ) -> dict[str, Array]:
        key_fit, key_draw = random.split(rng_key)
        guide = AutoNormal(model)
        svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
        state = svi.run(key_fit, num_steps, covariates, data, progress_bar=False)
        return cast("dict[str, Array]", draw_posterior(key_draw, guide, state.params, num_samples))

    return draw


def _fit_and_forecast_univariate(
    rng_key: Array,
    y: Array,
    period: float,
    num_terms: int,
    future: int,
    posterior_factory: PosteriorFactory,
) -> Array:
    duration = y.shape[0]
    covariates = fourier_features(duration, period, num_terms)
    t = duration - future
    key_fit, key_forecast = random.split(rng_key)
    posterior = posterior_factory(key_fit, univariate_model, y[:t], covariates[:t])
    pred = forecast(key_forecast, univariate_model, posterior, y[:t], covariates)
    assert isinstance(pred, jax.Array)
    return pred


def test_univariate_synthetic(
    posterior_factory: PosteriorFactory, rng_key: Array, fast_mcmc: dict[str, int]
) -> None:
    t = jnp.arange(120.0)
    season = jnp.sin(2 * jnp.pi * t / 52.0)
    y = (5.0 + season)[:, None] + 0.1 * random.normal(rng_key, (120, 1))
    pred = _fit_and_forecast_univariate(
        rng_key, y, period=52.0, num_terms=5, future=12, posterior_factory=posterior_factory
    )
    assert pred.shape == (fast_mcmc["num_samples"], 12, 1)
    crps = eval_crps(pred, y[-12:])
    assert jnp.isfinite(jnp.asarray(crps))


@pytest.mark.skipif(not bart_available(), reason="BART dataset unavailable")
def test_univariate_bart_smoke(rng_key: Array) -> None:
    y = load_bart_weekly()[-120:]
    pred = _fit_and_forecast_univariate(
        rng_key,
        y,
        period=52.18,
        num_terms=10,
        future=12,
        posterior_factory=_svi_posterior_factory(200),
    )
    assert pred.shape == (100, 12, 1)
    crps = eval_crps(pred, y[-12:])
    assert jnp.isfinite(jnp.asarray(crps))
    assert crps >= 0.0


def _fit_and_forecast_hierarchical(
    rng_key: Array,
    y: Array,
    period: int,
    future: int,
    posterior_factory: PosteriorFactory,
) -> Array:
    n_origin, duration, n_destin = y.shape
    covariates = jnp.zeros((n_origin, duration, n_destin))
    t = duration - future
    model = make_hierarchical_model(period=period)
    key_fit, key_forecast = random.split(rng_key)
    posterior = posterior_factory(key_fit, model, y[:, :t, :], covariates[:, :t, :])
    pred = forecast(key_forecast, model, posterior, y[:, :t, :], covariates)
    assert isinstance(pred, jax.Array)
    return pred


def test_hierarchical_synthetic(
    posterior_factory: PosteriorFactory, rng_key: Array, fast_mcmc: dict[str, int]
) -> None:
    n_origin, duration, n_destin = 3, 48, 3
    season = jnp.sin(2 * jnp.pi * jnp.arange(duration) / 12.0)
    y = 2.0 + season[None, :, None] + 0.1 * random.normal(rng_key, (n_origin, duration, n_destin))
    pred = _fit_and_forecast_hierarchical(
        rng_key, y, period=12, future=6, posterior_factory=posterior_factory
    )
    assert pred.shape == (fast_mcmc["num_samples"], 3, 6, 3)
    assert jnp.isfinite(jnp.asarray(eval_crps(pred, y[:, -6:, :])))


@pytest.mark.skipif(not bart_available(), reason="BART dataset unavailable")
def test_hierarchical_bart_smoke(rng_key: Array) -> None:
    y, _split, _stations = load_bart_hierarchical()
    y = y[:4, -120:, :4]
    pred = _fit_and_forecast_hierarchical(
        rng_key, y, period=24 * 7, future=24, posterior_factory=_svi_posterior_factory(80, 50)
    )
    assert pred.shape == (50, 4, 24, 4)
    assert jnp.isfinite(jnp.asarray(eval_crps(pred, y[:, -24:, :])))


def _nuts_posterior(
    rng_key: Array, model: ForecastModel, data: Array, fast_mcmc: dict[str, int]
) -> dict[str, Array]:
    mcmc = MCMC(
        NUTS(model),
        num_warmup=fast_mcmc["num_warmup"],
        num_samples=fast_mcmc["num_samples"],
        num_chains=fast_mcmc["num_chains"],
        progress_bar=False,
    )
    mcmc.run(rng_key, jnp.zeros((data.shape[0], 0)), data)
    return mcmc.get_samples()


@pytest.mark.parametrize("num_measures", [1, 4])
@pytest.mark.parametrize("stochastic_volatility", [True, False])
@pytest.mark.parametrize("common_transitory", [False, True])
def test_trend_inflation_prior_predictive_shapes(
    rng_key: Array, num_measures: int, stochastic_volatility: bool, common_transitory: bool
) -> None:
    model = make_trend_inflation_model(
        num_measures,
        stochastic_volatility=stochastic_volatility,
        common_transitory=common_transitory,
    )
    prior = Predictive(model, num_samples=5)(rng_key, jnp.zeros((30, 0)))
    assert prior["obs"].shape == (5, 30, num_measures)
    assert prior["trend"].shape == (5, 30, 1)
    assert prior["gap_vol"].shape == (5, 30, num_measures)
    assert ("common_shock" in prior) == common_transitory
    if common_transitory:
        assert prior["common_shock"].shape == (5, 30, 1)


def test_trend_inflation_stochastic_volatility_moves_over_the_horizon(rng_key: Array) -> None:
    model = make_trend_inflation_model(4, common_transitory=True)
    future = Predictive(model, num_samples=5, return_sites=["gap_vol", "common_vol"])(
        rng_key, jnp.zeros((48, 0)), jnp.zeros((40, 4))
    )
    for site in ("gap_vol", "common_vol"):
        horizon_scale = future[site][:, 40:]
        assert not bool(jnp.all(horizon_scale == horizon_scale[:, :1]))


def test_trend_inflation_us_smoke(rng_key: Array, fast_mcmc: dict[str, int]) -> None:
    rates = load_us_inflation().rates[-60:]
    model = make_trend_inflation_model(rates.shape[1], common_transitory=True)
    key_fit, key_forecast = random.split(rng_key)
    posterior = _nuts_posterior(key_fit, model, rates, fast_mcmc)
    pred = forecast(key_forecast, model, posterior, rates, jnp.zeros((68, 0)))
    assert pred.shape == (fast_mcmc["num_samples"], 8, 4)
    assert bool(jnp.all(jnp.isfinite(pred)))


@pytest.mark.parametrize(("num_periods", "num_terms"), [(119, 3), (359, 9)])
def test_low_frequency_basis_matches_the_random_walk_eigenvectors(
    num_periods: int, num_terms: int
) -> None:
    cumsum = np.tril(np.ones((num_periods, num_periods)))
    demean = np.eye(num_periods) - 1.0 / num_periods
    eigenvalues, eigenvectors = np.linalg.eigh(demean @ cumsum @ cumsum.T @ demean.T)
    order = np.argsort(eigenvalues)[::-1][:num_terms]
    expected = eigenvectors[:, order] * np.sqrt(eigenvalues[order])
    expected = expected * np.sign(expected[0])
    basis = np.asarray(low_frequency_basis(num_periods, num_terms))
    assert basis.shape == (num_periods, num_terms)
    np.testing.assert_allclose(basis, expected, atol=1e-5 * np.sqrt(eigenvalues[order[0]]))


def _companion(phi: np.ndarray) -> np.ndarray:
    num_lags = phi.shape[0]
    companion = np.zeros((num_lags, num_lags))
    companion[0] = phi
    companion[1:, :-1] = np.eye(num_lags - 1)
    return companion


def _stationary_covariance(phi: np.ndarray) -> np.ndarray:
    shock = np.zeros((phi.shape[0], phi.shape[0]))
    shock[0, 0] = 1.0
    return scipy.linalg.solve_discrete_lyapunov(_companion(phi), shock)


def _with_flat_sites(model: ForecastModel, num_states: int) -> ForecastModel:
    """Fix the two sites with a flat prior, which a prior draw cannot sample."""
    return numpyro.handlers.condition(
        model, data={"mu": jnp.ones(num_states), "log_scale_loc": jnp.asarray(1.0)}
    )


def test_rts_stationary_precision_is_the_inverse_of_the_stationary_covariance() -> None:
    rng = np.random.default_rng(0)
    phi = 0.2 / np.arange(1, 13) * rng.normal(size=12)
    with jax.enable_x64(True):
        precision = np.asarray(stationary_precision(jnp.asarray(phi)))
    np.testing.assert_allclose(precision @ _stationary_covariance(phi), np.eye(12), atol=1e-9)


def test_rts_stationary_factor_puts_an_explosive_process_on_the_bound() -> None:
    rng = np.random.default_rng(1)
    stationary = 0.2 / np.arange(1, 13) * rng.normal(size=12)
    explosive = stationary + np.eye(12)[0] * 0.7 + np.eye(12)[1] * 0.4
    assert np.abs(np.linalg.eigvals(_companion(explosive))).max() > 0.98
    step = 1e-3 * rng.normal(size=12)
    with jax.enable_x64(True):
        assert float(stationary_factor(jnp.asarray(stationary))) == 1.0
        factor = float(stationary_factor(jnp.asarray(explosive)))
        gradient = np.asarray(jax.grad(stationary_factor)(jnp.asarray(explosive)))
        difference = float(stationary_factor(jnp.asarray(explosive + step))) - float(
            stationary_factor(jnp.asarray(explosive - step))
        )
    assert factor < 1.0
    largest_root = np.abs(np.linalg.eigvals(_companion(factor * explosive))).max()
    assert largest_root == pytest.approx(0.98, abs=1e-5)
    assert 2.0 * gradient @ step == pytest.approx(difference, rel=0.05)


def test_rts_log_density_is_the_density_of_the_paper_equations() -> None:
    """Compare Model V with equations (3) to (24) of Müller and Watson, written in NumPy."""
    num_months, num_states, num_terms = 100, 3, 2
    rng = np.random.default_rng(2)
    lag = np.arange(1, 13)
    y = np.asarray(load_state_employment().growth[:num_months, :num_states], dtype=float)
    site = {
        "mu": rng.normal(1.0, 1.0, num_states),
        "log_scale_loc": np.asarray(2.0),
        "sigma_loc": np.asarray(0.3),
        "log_v_sigma": np.asarray(-2.0),
        "log_scale2": rng.normal(2.0, 0.3, num_states),
        "phi_loc": 0.05 / lag,
        "log_v_phi": np.log((0.2 / lag) ** 2) + 0.1,
        "phi_z": rng.normal(size=(12, num_states)),
        "nu_loc": np.asarray(1.2),
        "log_v_nu": np.asarray(-1.2),
        "log_nu_minus_2_z": rng.normal(size=num_states),
        "kappa_loc": np.asarray(-4.0),
        "log_v_kappa": np.asarray(-2.0),
        "log_kappa2_z": rng.normal(size=num_states),
        "nu_o_loc": np.asarray(0.8),
        "log_v_nu_o": np.asarray(-1.5),
        "log_nu_o_minus_2_z": rng.normal(size=num_states),
        "outlier_z": rng.normal(size=(num_months, num_states)),
        "outlier_log_s_z": rng.normal(size=(num_months, num_states)),
        "xi_loc": rng.normal(0.0, 0.01, num_terms),
        "log_v_xi": np.asarray(-8.0),
        "xi_z": rng.normal(size=(num_terms, num_states)),
        "initial_z": rng.normal(size=(num_states, 12)),
    }
    site["phi_z"][0, 0] = 5.0
    with jax.enable_x64(True):
        values = {name: jnp.asarray(value) for name, value in site.items()}
        panel = jnp.asarray(y)
        actual, _ = log_density(make_rts_model(num_states, 5), (panel, panel), {}, values)
        actual = float(actual)

    def normal(value: np.ndarray, mean: float | np.ndarray, variance: float | np.ndarray) -> float:
        return float(scipy.stats.norm.logpdf(value, mean, np.sqrt(variance)).sum())

    phi = site["phi_loc"][:, None] + np.exp(0.5 * site["log_v_phi"])[:, None] * site["phi_z"]
    nu = 2.0 + np.exp(site["nu_loc"] + np.exp(0.5 * site["log_v_nu"]) * site["log_nu_minus_2_z"])
    nu_o = 2.0 + np.exp(
        site["nu_o_loc"] + np.exp(0.5 * site["log_v_nu_o"]) * site["log_nu_o_minus_2_z"]
    )
    kappa = np.exp(
        0.5 * (site["kappa_loc"] + np.exp(0.5 * site["log_v_kappa"]) * site["log_kappa2_z"])
    )
    omega = np.exp(0.5 * (site["log_scale_loc"] - site["sigma_loc"]))
    sigma = np.exp(0.5 * site["log_scale2"]) / omega
    cumsum = np.tril(np.ones((num_months, num_months)))
    demean = np.eye(num_months) - 1.0 / num_months
    eigenvalues, eigenvectors = np.linalg.eigh(demean @ cumsum @ cumsum.T @ demean.T)
    order = np.argsort(eigenvalues)[::-1][:num_terms]
    basis = eigenvectors[:, order] * np.sqrt(eigenvalues[order])
    basis = basis * np.sign(basis[0])
    xi = site["xi_loc"][:, None] + np.exp(0.5 * site["log_v_xi"]) * site["xi_z"]
    sigma_t = sigma * np.exp(0.5 * (basis @ xi))
    mixing_loc = np.log(0.5 * nu_o) - scipy.special.digamma(0.5 * nu_o)
    mixing_scale = np.sqrt(scipy.special.polygamma(1, 0.5 * nu_o))
    mixing = np.exp(mixing_loc + mixing_scale * site["outlier_log_s_z"])
    u = (y - site["mu"]) / omega - kappa * np.sqrt(mixing) * site["outlier_z"]
    expected = 0.0
    factors = []

    for j in range(num_states):
        factor = 1.0
        roots = np.abs(np.linalg.eigvals(_companion(phi[:, j])))
        if roots.max() > 0.98:
            low, high = 0.0, 1.0
            for _ in range(60):
                factor = 0.5 * (low + high)
                if np.abs(np.linalg.eigvals(_companion(factor * phi[:, j]))).max() < 0.98:
                    low = factor
                else:
                    high = factor
        factors.append(factor)
        covariance = sigma[j] ** 2 * _stationary_covariance(factor * phi[:, j])
        cholesky = np.linalg.cholesky(np.linalg.inv(covariance))
        u_init = np.linalg.solve(cholesky.T, site["initial_z"][j])
        path = np.concatenate([u_init, u[:, j]])
        for t in range(num_months):
            mean = sum(phi[k, j] * path[12 + t - 1 - k] for k in range(12))
            expected += scipy.stats.t.logpdf(
                (path[12 + t] - mean) / sigma_t[t, j], nu[j]
            ) - np.log(omega * sigma_t[t, j])

    assert min(factors) < 1.0
    assert max(factors) == 1.0
    expected += normal(site["phi_loc"], 0.0, 0.25 * (0.2 / lag) ** 2)
    expected += normal(site["log_v_phi"], np.log((0.2 / lag) ** 2), 0.25)
    expected += normal(site["phi_z"], 0.0, 1.0)
    expected += normal(site["sigma_loc"], 0.0, 0.25)
    expected += normal(site["log_v_sigma"], np.log(0.3**2), 0.25)
    expected += normal(np.log(sigma**2), site["sigma_loc"], np.exp(site["log_v_sigma"]))
    expected += normal(site["nu_loc"], np.log(10.0), 0.25)
    expected += normal(site["log_v_nu"], np.log(0.5**2), 0.25)
    expected += normal(site["log_nu_minus_2_z"], 0.0, 1.0)
    expected += normal(site["nu_o_loc"], np.log(2.0), 0.25)
    expected += normal(site["log_v_nu_o"], np.log(0.5**2), 0.25)
    expected += normal(site["log_nu_o_minus_2_z"], 0.0, 1.0)
    expected += normal(site["kappa_loc"], np.log(0.1**2), 0.25)
    expected += normal(site["log_v_kappa"], np.log(0.3**2), 0.25)
    expected += normal(site["log_kappa2_z"], 0.0, 1.0)
    expected += normal(site["outlier_z"], 0.0, 1.0)
    expected += float(
        (
            scipy.stats.invgamma.logpdf(mixing, 0.5 * nu_o, scale=0.5 * nu_o)
            + np.log(mixing * mixing_scale)
        ).sum()
    )
    expected += normal(site["xi_loc"], 0.0, 0.01**2)
    expected += normal(site["log_v_xi"], np.log(0.01**2), 0.25)
    expected += normal(site["xi_z"], 0.0, 1.0)
    expected += normal(site["initial_z"], 0.0, 1.0)
    assert actual == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("rung", [1, 2, 3, 4, 5])
def test_rts_prior_predictive_shapes(rng_key: Array, rung: int) -> None:
    model = _with_flat_sites(make_rts_model(3, rung), 3)
    history = jnp.zeros((72, 3))
    prior = Predictive(model, num_samples=4)(rng_key, history)
    assert prior["obs"].shape == (4, 72, 3)
    assert prior["obs_loc"].shape == (4, 72, 3)
    assert prior["obs_scale"].shape == (4, 72, 3)
    assert prior["phi"].shape == (4, 12, 3)
    assert prior["initial_z"].shape == (4, 3, 12)
    assert ("nu" in prior) == (rung >= 3)
    assert ("outlier" in prior) == (rung >= 4)
    assert ("nu_o" in prior) == (rung >= 4)
    assert ("xi_loc" in prior) == (rung == 5)
    forecast_draws = Predictive(model, num_samples=4)(
        rng_key, jnp.concatenate([history, jnp.zeros((8, 3))]), history
    )
    assert forecast_draws["forecast"].shape == (4, 8, 3)
    assert forecast_draws["forecast_loc"].shape == (4, 8, 3)
    assert forecast_draws["forecast_scale"].shape == (4, 8, 3)
    assert forecast_draws["obs_loc"].shape == (4, 72, 3)
    if rung >= 4:
        assert forecast_draws["outlier"].shape == (4, 72, 3)


def test_rts_model_1_has_the_fixed_priors_of_the_paper(rng_key: Array) -> None:
    model = _with_flat_sites(make_rts_model(3, 1), 3)
    prior = Predictive(
        model, num_samples=2_000, return_sites=["phi", "log_scale2"], parallel=True
    )(rng_key, jnp.zeros((24, 3)))
    np.testing.assert_allclose(
        np.asarray(prior["phi"]).std(axis=(0, 2)), 0.2 / np.arange(1, 13), rtol=0.1
    )
    assert float(prior["log_scale2"].std()) == pytest.approx(0.3, rel=0.1)
    assert float(prior["log_scale2"].mean()) == pytest.approx(1.0, abs=0.02)


def test_rts_volatility_and_outlier_reach_the_horizon(rng_key: Array) -> None:
    """Pin the horizon of Model V: the scale walks on from the last month, the outlier is added."""
    history = load_state_employment().growth[:72, :2]
    model = numpyro.handlers.condition(
        _with_flat_sites(make_rts_model(2, 5), 2), data={"xi_loc": jnp.asarray([0.5, -0.3])}
    )
    draws = Predictive(model, num_samples=1)(
        rng_key, jnp.concatenate([history, jnp.zeros((6, 2))]), history
    )
    draw = {name: np.asarray(value[0]) for name, value in draws.items()}
    spread = np.exp(0.5 * draw["log_v_xi"])
    xi = np.asarray([0.5, -0.3])[:, None] + spread * draw["xi_z"]
    basis = np.asarray(low_frequency_basis(72, 2))
    np.testing.assert_allclose(
        2.0 * np.log(draw["obs_scale"][-1] / draw["obs_scale"][0]),
        (basis[-1] - basis[0]) @ xi,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.log(draw["forecast_scale"] / draw["obs_scale"][-1]),
        spread * np.cumsum(draw["log_sigma_z_future"], axis=0),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        draw["forecast"] - draw["forecast_loc"], draw["eps_future"], atol=1e-3
    )
    window = np.asarray(history[-12:]) - draw["outlier"][-12:]
    center = draw["mu"] * (1.0 - draw["phi"].sum(axis=0)) + (draw["phi"] * window[::-1]).sum(
        axis=0
    )
    omega = np.exp(0.5 * draw["log_omega2"])
    mixing_loc = np.log(0.5 * draw["nu_o"]) - scipy.special.digamma(0.5 * draw["nu_o"])
    mixing_scale = np.sqrt(scipy.special.polygamma(1, 0.5 * draw["nu_o"]))
    np.testing.assert_allclose(
        draw["forecast_loc"][0],
        center
        + omega
        * draw["kappa"]
        * draw["outlier_z_future"][0]
        * np.exp(0.5 * (mixing_loc + mixing_scale * draw["outlier_log_s_z_future"][0])),
        rtol=1e-4,
        atol=1e-3,
    )


def test_rts_outlier_leaves_the_lag_window(rng_key: Array) -> None:
    history = load_state_employment().growth[:72, :2]
    model = make_rts_model(2, 4)
    draw = Predictive(_with_flat_sites(model, 2), num_samples=1)(rng_key, history)
    values = {name: value[0] for name, value in draw.items() if name != "obs"}
    values["outlier_z"] = jnp.zeros_like(history)
    values["outlier_log_s_z"] = jnp.zeros_like(history)
    clean = numpyro.handlers.trace(numpyro.handlers.condition(model, data=values)).get_trace(
        history, history
    )
    spike = 50.0
    spiked = history.at[20, 0].add(spike)
    scale = (
        jnp.exp(0.5 * clean["log_omega2"]["value"])
        * clean["kappa"]["value"]
        * jnp.exp(0.5 * log_mixing_moments(clean["nu_o"]["value"])[0])
    )
    values["outlier_z"] = values["outlier_z"].at[20, 0].set(spike / scale[0])
    with_outlier = numpyro.handlers.trace(
        numpyro.handlers.condition(model, data=values)
    ).get_trace(spiked, spiked)
    np.testing.assert_allclose(
        np.asarray(with_outlier["obs_loc"]["value"] - with_outlier["outlier"]["value"]),
        np.asarray(clean["obs_loc"]["value"]),
        atol=1e-3,
    )
    assert float(with_outlier["outlier"]["value"][20, 0]) == pytest.approx(spike, rel=1e-5)


def test_rts_state_employment_smoke(rng_key: Array, fast_mcmc: dict[str, int]) -> None:
    history = load_state_employment().growth[:120, :4]
    model = make_rts_model(4, 1)
    key_fit, key_forecast = random.split(rng_key)
    mcmc = MCMC(
        NUTS(model),
        num_warmup=fast_mcmc["num_warmup"],
        num_samples=fast_mcmc["num_samples"],
        num_chains=fast_mcmc["num_chains"],
        progress_bar=False,
    )
    mcmc.run(key_fit, history, history)
    covariates = jnp.concatenate([history, jnp.zeros((6, 4))])
    pred = forecast(key_forecast, model, mcmc.get_samples(), history, covariates)
    assert pred.shape == (fast_mcmc["num_samples"], 6, 4)
    assert bool(jnp.all(jnp.isfinite(pred)))


def test_rts_ols_plug_in_forecast_mean_is_the_one_step_prediction(rng_key: Array) -> None:
    panel = load_state_employment().growth[:120, :3]
    num_lags, num_states = 12, panel.shape[1]
    history = panel[num_lags:]
    rows = jnp.arange(history.shape[0])[:, None] + (num_lags - 1 - jnp.arange(num_lags))[None, :]
    design = jnp.concatenate([jnp.ones((history.shape[0], 1, num_states)), panel[rows]], axis=1)
    coefficients = jnp.stack(
        [jnp.linalg.lstsq(design[:, :, s], history[:, s])[0] for s in range(num_states)],
        axis=1,
    )
    intercept, phi = coefficients[0], coefficients[1:]
    residual = history - jnp.einsum("tks,ks->ts", design, coefficients)
    sigma = residual.std(axis=0)
    num_draws = 4_000
    posterior = {
        "mu": jnp.broadcast_to(intercept / (1.0 - phi.sum(axis=0)), (num_draws, num_states)),
        "phi": jnp.broadcast_to(phi, (num_draws, num_lags, num_states)),
        "log_scale_loc": jnp.broadcast_to(jnp.log(sigma**2).mean(), (num_draws,)),
        "log_scale2": jnp.broadcast_to(jnp.log(sigma**2), (num_draws, num_states)),
        "initial_z": jnp.zeros((num_draws, num_states, num_lags)),
    }
    model = make_rts_model(num_states, 1)
    pred = forecast(rng_key, model, posterior, panel, jnp.concatenate([panel, jnp.zeros((6, 3))]))
    one_step = intercept + jnp.einsum("ls,ls->s", phi, panel[-num_lags:][::-1])
    assert bool(
        jnp.all(jnp.abs(pred[:, 0].mean(axis=0) - one_step) < 3.0 * sigma / jnp.sqrt(num_draws))
    )
    assert bool(
        jnp.all(jnp.abs(pred[:, 0].std(axis=0) - sigma) < 4.0 * sigma / jnp.sqrt(2 * num_draws))
    )
