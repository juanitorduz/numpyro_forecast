"""Tests for forecast log densities: ``cell_log_prob``, the contract check and the driver.

Every test is an identity or a contract: closed-form densities of models with known
parameters, wrappers against the family they wrap, and each failure of the contract.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from conftest import (
    assert_host_resident,
    assert_numpy_host,
    empty_covariates,
    poisson_model,
    rw_model,
)
from jax import Array, random
from jax.scipy.special import logsumexp

from numpyro_forecast.models import Horizon, predict, ssoe
from numpyro_forecast.predictive import forecast_log_density
from numpyro_forecast.surgery import cell_log_prob, shift_loc
from numpyro_forecast.typing import ForecastModel
from numpyro_forecast.validation import require_density_site
from numpyro_forecast.var import var_step

T_OBS, FUTURE, SAMPLES, PATHS = 12, 4, 64, 20_000
VAR_PHI = jnp.array([[0.5, 0.2], [-0.1, 0.4]])
VAR_SCALE_TRIL = jnp.array([[0.8, 0.0], [0.3, 0.6]])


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
    noise = dist.MultivariateNormal(jnp.zeros(2), scale_tril=VAR_SCALE_TRIL)
    r = ssoe(h, "eps", covariates[..., : h.t_obs, :], jnp.zeros((1, 2)), mean, update, noise)
    numpyro.sample("obs", dist.MultivariateNormal(r.mu, scale_tril=VAR_SCALE_TRIL), obs=h.data)
    if h.future > 0:
        numpyro.sample(
            "obs_future",
            dist.MultivariateNormal(r.mu_future, scale_tril=VAR_SCALE_TRIL),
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
    truth = jnp.linspace(-1.0, 1.0, FUTURE)[:, None]
    return empty_covariates(T_OBS + FUTURE), jnp.zeros((T_OBS, 1)), truth


def cell_estimate(log_density: Array | np.ndarray) -> Array:
    """The estimate per cell from the docstring of `forecast_log_density()`."""
    return logsumexp(jnp.asarray(log_density), axis=0) - jnp.log(log_density.shape[0])


def normal_log_pdf(value: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """The normal log density written out, independent of NumPyro."""
    return -0.5 * (value - mean) ** 2 / variance - 0.5 * np.log(2 * np.pi * variance)


def density_trace() -> dict[str, dict[str, Any]]:
    """A hand-written trace that satisfies the contract for a ``(FUTURE, 1)`` truth."""
    value = jnp.zeros((FUTURE, 1))
    return {
        "sigma": {"type": "sample", "is_observed": False, "value": jnp.ones(())},
        "obs_future": {"type": "sample", "is_observed": True, "value": value},
        "forecast": {"type": "deterministic", "value": value},
    }


@pytest.mark.parametrize(
    "wrap",
    [
        lambda d: d.to_event(1),
        lambda d: d.expand((3, FUTURE, 2)),
        lambda d: d.mask(jnp.arange(FUTURE)[:, None] != 1),
        lambda d: d.mask(False).expand((3, FUTURE, 2)).to_event(2),
    ],
    ids=["independent", "expanded", "masked", "nested"],
)
def test_cell_log_prob_of_a_wrapper_equals_the_base_family(
    wrap: Callable[[dist.Distribution], dist.Distribution],
) -> None:
    base = dist.StudentT(5.0, jnp.linspace(-1.0, 1.0, FUTURE * 2).reshape(FUTURE, 2), 0.7)
    wrapped = wrap(base)
    value = random.normal(random.PRNGKey(0), wrapped.shape())
    got = cell_log_prob(wrapped, value)
    assert got.shape == value.shape
    np.testing.assert_array_equal(got, base.log_prob(value))


@pytest.mark.parametrize("plate", [(), (2,)], ids=["bare", "plate"])
@pytest.mark.parametrize("layout", ["series", "time"])
def test_cell_log_prob_of_a_normal_event_is_the_marginal_of_each_cell(
    layout: str, plate: tuple[int, ...]
) -> None:
    with jax.enable_x64(True):
        size = 3 if layout == "series" else FUTURE
        factor = random.normal(random.PRNGKey(0), (size, size))
        cov = factor @ factor.T + jnp.eye(size)
        if layout == "series":
            mean = random.normal(random.PRNGKey(1), (FUTURE, 3))
            variance = jnp.diag(cov)
            fn = dist.MultivariateNormal(mean, covariance_matrix=cov)
        else:
            mean = random.normal(random.PRNGKey(1), (FUTURE, 1))
            variance = jnp.diag(cov)[:, None]
            fn = shift_loc(dist.MultivariateNormal(jnp.zeros(FUTURE), cov), mean)
            assert fn.event_shape == (FUTURE, 1)
        fn = fn.expand((*plate, *fn.batch_shape))
        value = random.normal(random.PRNGKey(2), fn.shape())
        got = cell_log_prob(fn, value)
    assert got.shape == (*plate, FUTURE, size if layout == "series" else 1)
    expected = normal_log_pdf(np.asarray(value), np.asarray(mean), np.asarray(variance))
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_cell_log_prob_of_a_low_rank_normal_is_the_marginal_of_each_cell() -> None:
    with jax.enable_x64(True):
        fn = dist.LowRankMultivariateNormal(
            random.normal(random.PRNGKey(0), (FUTURE, 3)),
            random.normal(random.PRNGKey(1), (3, 2)),
            jnp.array([0.5, 1.0, 2.0]),
        )
        value = random.normal(random.PRNGKey(2), fn.shape())
        got = cell_log_prob(fn, value)
        expected = dist.Normal(fn.mean, jnp.sqrt(fn.variance)).log_prob(value)
    assert got.shape == (FUTURE, 3)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_cell_log_prob_rejects_a_multivariate_student_t() -> None:
    fn = dist.MultivariateStudentT(4.0, jnp.zeros((FUTURE, 3)), jnp.eye(3))
    with pytest.raises(ValueError, match=r"MultivariateStudentT with event shape \(3,\)"):
        cell_log_prob(fn, jnp.zeros((FUTURE, 3)))


@pytest.mark.parametrize(
    ("fn", "outside"),
    [
        (dist.Poisson(1.5), -1),
        (dist.NegativeBinomial2(2.0, 1.5), -1),
        (dist.Bernoulli(probs=0.3), 2),
        (dist.Gamma(2.0, 1.0), -1.0),
        (dist.LogNormal(0.0, 1.0), -1.0),
        (dist.TruncatedNormal(0.0, 1.0, low=0.0), -1.0),
    ],
    ids=["poisson", "negative-binomial", "bernoulli", "gamma", "lognormal", "truncated"],
)
def test_cell_log_prob_outside_the_support_is_minus_inf(
    fn: dist.Distribution, outside: float
) -> None:
    value = jnp.ones((FUTURE, 1), dtype=jnp.result_type(outside)).at[1, 0].set(outside)
    got = jax.jit(partial(cell_log_prob, fn))(value)
    assert got.shape == (FUTURE, 1)
    assert got[1, 0] == -jnp.inf
    assert bool(jnp.all(jnp.isfinite(jnp.delete(got, 1, axis=0))))


@pytest.mark.parametrize(
    "make_fn",
    [lambda: dist.TruncatedNormal(0.0, 1.0, low=0.0), lambda: dist.Gamma(2.0, 1.0)],
    ids=["truncated", "gamma"],
)
def test_cell_log_prob_outside_the_support_is_minus_inf_with_validation_off(
    make_fn: Callable[[], dist.Distribution],
) -> None:
    value = jnp.ones((FUTURE, 1)).at[1, 0].set(-1.0)
    with numpyro.validation_enabled(False):
        fn = make_fn()
        assert jnp.asarray(fn.log_prob(value))[1, 0] != -jnp.inf
        got = cell_log_prob(fn, value)
    assert got[1, 0] == -jnp.inf
    assert bool(jnp.all(jnp.isfinite(jnp.delete(got, 1, axis=0))))


@pytest.mark.parametrize("posterior_names", [None, ["sigma", "sigma_auto_loc"]])
def test_require_density_site_accepts_the_contract(posterior_names: list[str] | None) -> None:
    require_density_site(density_trace(), posterior_names, (FUTURE, 1))


@pytest.mark.parametrize("change", ["missing", "deterministic"])
def test_require_density_site_rejects_a_trace_without_the_sample_site(change: str) -> None:
    model_trace = density_trace()
    if change == "missing":
        del model_trace["obs_future"]
    else:
        model_trace["obs_future"]["type"] = "deterministic"
    with pytest.raises(ValueError, match=r'ssoe\(\) model adds numpyro.sample\("obs_future"'):
        require_density_site(model_trace, None, (FUTURE, 1))


@pytest.mark.parametrize("change", ["missing", "copy"])
def test_require_density_site_rejects_a_forecast_that_is_not_the_site_value(change: str) -> None:
    model_trace = density_trace()
    if change == "missing":
        del model_trace["forecast"]
    else:
        model_trace["forecast"]["value"] = model_trace["obs_future"]["value"] + 0.0
    with pytest.raises(ValueError, match=r"same array.*transformed forecast at 'obs_future'"):
        require_density_site(model_trace, None, (FUTURE, 1))


def test_require_density_site_rejects_another_shape_than_the_truth() -> None:
    with pytest.raises(ValueError, match=r"shape \(4, 1\) per draw.*shape \(4, 3\).*plate"):
        require_density_site(density_trace(), None, (FUTURE, 3))


@pytest.mark.parametrize("posterior_names", [["sigma_auto_loc"], ["obs_future"], ["forecast"], []])
def test_require_density_site_rejects_a_posterior_without_a_latent_site(
    posterior_names: list[str],
) -> None:
    with pytest.raises(ValueError, match=r"mcmc.get_samples\(\).*not the SVI params"):
        require_density_site(density_trace(), posterior_names, (FUTURE, 1))


def test_constant_normal_mean_matches_the_closed_form() -> None:
    covariates, data, truth = horizon_arrays()
    got = forecast_log_density(
        random.PRNGKey(0), mean_model, tiled(SAMPLES, bias=0.3, sigma=1.7), data, covariates, truth
    )
    expected = dist.Normal(0.3, 1.7).log_prob(truth)
    assert got.shape == (SAMPLES, FUTURE, 1)
    np.testing.assert_allclose(got, jnp.broadcast_to(expected, got.shape), rtol=1e-6)


def test_missing_truth_value_scores_nan_and_leaves_the_other_cells() -> None:
    covariates, data, truth = horizon_arrays()
    posterior = tiled(SAMPLES, bias=0.3, sigma=1.7)
    full = forecast_log_density(random.PRNGKey(0), mean_model, posterior, data, covariates, truth)
    got = forecast_log_density(
        random.PRNGKey(0), mean_model, posterior, data, covariates, truth.at[1, 0].set(jnp.nan)
    )
    assert jnp.isnan(got[:, 1, 0]).all()
    np.testing.assert_array_equal(jnp.delete(got, 1, axis=1), jnp.delete(full, 1, axis=1))


def test_poisson_rate_matches_the_closed_form() -> None:
    counts = jnp.ones((T_OBS, 1), dtype=jnp.int32)
    truth = jnp.array([[0], [1], [2], [5]], dtype=jnp.int32)
    got = forecast_log_density(
        random.PRNGKey(0),
        poisson_model,
        tiled(SAMPLES, log_rate=jnp.log(1.5)),
        counts,
        empty_covariates(T_OBS + FUTURE),
        truth,
    )
    expected = dist.Poisson(1.5).log_prob(truth)
    np.testing.assert_allclose(got, jnp.broadcast_to(expected, got.shape), rtol=1e-6)


def test_random_walk_matches_the_density_at_each_step() -> None:
    """The mean over the future paths recovers the normal density at ``h`` steps.

    With the in-sample drift fixed, the level at the last observation is known and
    step ``h`` is normal with variance ``h * drift_scale**2 + sigma**2``. The
    standard error of the estimate is largest at the last step, 0.008 nats for
    20,000 paths (from the second moment of the density, which is also normal); the
    tolerance is five times that.
    """
    drift_scale, sigma = 0.5, 0.5
    drift = jnp.full((T_OBS, 1), 0.1)
    level = float(drift.sum())
    truth = level + jnp.array([[0.3], [-0.4], [0.8], [-1.0]])
    got = forecast_log_density(
        random.PRNGKey(0),
        rw_model,
        tiled(PATHS, drift_scale=drift_scale, sigma=sigma, drift=drift),
        jnp.zeros((T_OBS, 1)),
        empty_covariates(T_OBS + FUTURE),
        truth,
    )
    steps = jnp.arange(1, FUTURE + 1)[:, None]
    expected = dist.Normal(level, jnp.sqrt(steps * drift_scale**2 + sigma**2)).log_prob(truth)
    np.testing.assert_allclose(cell_estimate(got), expected, atol=0.04)


def test_ar1_ssoe_matches_the_density_at_each_step() -> None:
    """An AR(1) with the ``obs_future`` line recovers its ``h``-step normal density.

    Step ``h`` is normal with mean ``phi**h * y_t`` and variance
    ``sigma**2 * (1 - phi ** (2 * h)) / (1 - phi**2)``. The first step has no
    simulated predecessor and is exact; the standard error of the others is at most
    0.004 nats for 20,000 paths, and the tolerance is five times that.
    """
    phi, sigma, last = 0.7, 0.8, 2.0
    y_obs = jnp.full((T_OBS, 1), last)
    truth = jnp.array([[1.9], [1.2], [0.4], [-0.3]])
    got = forecast_log_density(
        random.PRNGKey(0),
        ar1_model,
        tiled(PATHS, phi=phi, sigma=sigma),
        y_obs,
        jnp.concatenate([y_obs, jnp.zeros((FUTURE, 1))], axis=-2),
        truth,
    )
    steps = jnp.arange(1, FUTURE + 1)[:, None]
    scale = sigma * jnp.sqrt((1 - phi ** (2 * steps)) / (1 - phi**2))
    expected = dist.Normal(phi**steps * last, scale).log_prob(truth)
    estimate = cell_estimate(got)
    np.testing.assert_allclose(estimate[0], expected[0], rtol=1e-5)
    np.testing.assert_allclose(estimate, expected, atol=0.02)


def test_var1_ssoe_matches_the_marginal_density_of_each_cell() -> None:
    """A VAR(1) with a multivariate ``obs_future`` line recovers the marginal of each cell.

    Step ``h`` is normal with mean ``phi**h @ y_t`` and covariance the sum of
    ``phi**k @ cov @ phi**k.T`` over ``k < h``; a cell is scored with its diagonal
    entry. The first step is exact; the standard error of the others is at most
    0.002 nats for 20,000 paths, and the tolerance is five times that.
    """
    last = jnp.array([1.0, -0.5])
    y_obs = jnp.broadcast_to(last, (T_OBS, 2))
    truth = jnp.array([[0.4, 0.1], [0.5, -0.6], [-0.3, 0.2], [0.1, 0.4]])
    got = forecast_log_density(
        random.PRNGKey(0),
        var1_model,
        tiled(PATHS, phi=VAR_PHI[None]),
        y_obs,
        jnp.concatenate([y_obs, jnp.zeros((FUTURE, 2))], axis=-2),
        truth,
    )
    phi, cov = np.asarray(VAR_PHI), np.asarray(VAR_SCALE_TRIL @ VAR_SCALE_TRIL.T)
    mean, power, total = np.asarray(last), np.eye(2), np.zeros((2, 2))
    expected = np.empty((FUTURE, 2))
    for step in range(FUTURE):
        mean, total = phi @ mean, total + power @ cov @ power.T
        power = phi @ power
        expected[step] = normal_log_pdf(np.asarray(truth[step]), mean, np.diag(total))
    estimate = cell_estimate(got)
    assert estimate.shape == (FUTURE, 2)
    np.testing.assert_allclose(estimate[0], expected[0], rtol=1e-5)
    np.testing.assert_allclose(estimate, expected, atol=0.01)


def test_time_correlated_normal_matches_the_conditional_normal() -> None:
    rho = 0.6
    with jax.enable_x64(True):
        data = jnp.sin(jnp.arange(T_OBS, dtype=float))[:, None]
        truth = jnp.linspace(-1.0, 1.0, FUTURE)[:, None]
        got = forecast_log_density(
            random.PRNGKey(0),
            mvn_model,
            tiled(SAMPLES, rho=rho),
            data,
            jnp.zeros((T_OBS + FUTURE, 0)),
            truth,
        )
    idx = np.arange(T_OBS + FUTURE)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    gain = np.linalg.solve(cov[:T_OBS, :T_OBS], cov[:T_OBS, T_OBS:]).T
    mean = gain @ np.asarray(data)
    variance = np.diag(cov[T_OBS:, T_OBS:] - gain @ cov[:T_OBS, T_OBS:])[:, None]
    expected = normal_log_pdf(np.asarray(truth), mean, variance)
    assert got.shape == (SAMPLES, FUTURE, 1)
    np.testing.assert_allclose(got, np.broadcast_to(expected, got.shape), rtol=1e-6)


def test_series_plate_keeps_the_batch_axes() -> None:
    bias = jnp.array([-1.0, 0.0, 1.0])[:, None, None]
    truth = random.normal(random.PRNGKey(1), (3, FUTURE, 1))
    got = forecast_log_density(
        random.PRNGKey(0),
        series_model,
        tiled(SAMPLES, bias=bias),
        jnp.zeros((3, T_OBS, 1)),
        jnp.zeros((3, T_OBS + FUTURE, 0)),
        truth,
    )
    assert got.shape == (SAMPLES, 3, FUTURE, 1)
    expected = dist.Normal(bias, 1.0).log_prob(truth)
    np.testing.assert_allclose(got, jnp.broadcast_to(expected, got.shape), rtol=1e-6)


def test_bernoulli_model_scores_bool_truth_for_bool_data() -> None:
    truth = jnp.array([[True], [False], [False], [True]])
    got = forecast_log_density(
        random.PRNGKey(0),
        bernoulli_model,
        tiled(SAMPLES, logit=0.4),
        jnp.ones((T_OBS, 1), dtype=bool),
        empty_covariates(T_OBS + FUTURE),
        truth,
    )
    expected = dist.Bernoulli(logits=0.4).log_prob(truth.astype(jnp.int32))
    np.testing.assert_allclose(got, jnp.broadcast_to(expected, got.shape), rtol=1e-6)


def test_posterior_with_deterministic_and_empty_horizon_sites_works() -> None:
    """A posterior as ``mcmc.get_samples()`` returns it: only its sample sites are substituted."""
    covariates, data, truth = horizon_arrays()
    posterior = tiled(SAMPLES, bias=0.3, sigma=1.7, mean=jnp.full((T_OBS, 1), 50.0))
    posterior["forecast"] = jnp.zeros((SAMPLES, 0, 1))
    got = forecast_log_density(
        random.PRNGKey(0), deterministic_mean_model, posterior, data, covariates, truth
    )
    expected = dist.Normal(0.3, 1.7).log_prob(truth)
    np.testing.assert_allclose(got, jnp.broadcast_to(expected, got.shape), rtol=1e-6)


@pytest.mark.parametrize(
    ("model", "match"),
    [
        (partial(ar1_model, clip=True), "same array.*transformed forecast at 'obs_future'"),
        (partial(ar1_model, density_site=False), r'numpyro.sample\("obs_future"'),
    ],
    ids=["transformed-forecast", "missing-site"],
)
def test_ssoe_model_outside_the_contract_raises(model: ForecastModel, match: str) -> None:
    y_obs = jnp.ones((T_OBS, 1))
    with pytest.raises(ValueError, match=match):
        forecast_log_density(
            random.PRNGKey(0),
            model,
            tiled(8, phi=0.5, sigma=1.0),
            y_obs,
            jnp.concatenate([y_obs, jnp.zeros((FUTURE, 1))], axis=-2),
            jnp.zeros((FUTURE, 1)),
        )


def test_shared_predictor_without_a_plate_raises() -> None:
    with pytest.raises(ValueError, match=r"shape \(4, 1\) per draw.*shape \(4, 3\).*plate"):
        forecast_log_density(
            random.PRNGKey(0),
            shared_level_model,
            tiled(8, level=0.0),
            jnp.zeros((T_OBS, 3)),
            empty_covariates(T_OBS + FUTURE),
            jnp.zeros((FUTURE, 3)),
        )


def test_posterior_that_matches_no_site_raises() -> None:
    covariates, data, truth = horizon_arrays()
    params = tiled(8, bias_auto_loc=0.3, sigma_auto_loc=0.5)
    with pytest.raises(ValueError, match=r"\['bias_auto_loc', 'sigma_auto_loc'\].*SVI params"):
        forecast_log_density(random.PRNGKey(0), mean_model, params, data, covariates, truth)


@pytest.mark.parametrize(
    ("truth", "match"),
    [
        (jnp.zeros((FUTURE, 1), dtype=jnp.int32), "dtype int32 and data has dtype float32"),
        (jnp.zeros((FUTURE + 1, 1)), r"truth must have shape \(4, 1\).*got \(5, 1\)"),
        (jnp.zeros((FUTURE, 2)), r"truth must have shape \(4, 1\).*got \(4, 2\)"),
    ],
    ids=["dtype", "steps", "obs"],
)
def test_truth_with_another_dtype_or_shape_raises(truth: Array, match: str) -> None:
    covariates, data, _ = horizon_arrays()
    with pytest.raises(ValueError, match=match):
        forecast_log_density(
            random.PRNGKey(0), mean_model, tiled(8, bias=0.0, sigma=1.0), data, covariates, truth
        )


def test_chunked_equals_unchunked_and_compiles_once(count_compilations) -> None:
    """Without future randomness the chunks change no value, and they share one program.

    The first chunked call also compiles the eager gather, split and stitch helpers,
    so the count is taken on the second one.
    """
    covariates, data, truth = horizon_arrays()
    posterior = {
        "bias": random.normal(random.PRNGKey(1), (SAMPLES,)),
        "sigma": jnp.linspace(0.5, 2.0, SAMPLES),
    }
    args = (random.PRNGKey(0), mean_model, posterior, data, covariates, truth)
    whole = forecast_log_density(*args)
    jax.block_until_ready(forecast_log_density(*args, batch_size=20))
    with count_compilations() as tally:
        chunked = jax.block_until_ready(forecast_log_density(*args, batch_size=20))
    np.testing.assert_allclose(chunked, whole, rtol=1e-6)
    assert not np.allclose(whole[0], whole[1])
    assert tally.count == 1


def test_runs_inside_jit_and_vmap_over_windows() -> None:
    windows = 3
    posterior = {
        "bias": random.normal(random.PRNGKey(1), (windows, SAMPLES)),
        "sigma": jnp.full((windows, SAMPLES), 1.3),
    }
    truth = random.normal(random.PRNGKey(2), (windows, FUTURE, 1))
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
        jnp.zeros((windows, T_OBS, 1)),
        jnp.zeros((windows, T_OBS + FUTURE, 0)),
        truth,
    )
    assert got.shape == (windows, SAMPLES, FUTURE, 1)
    expected = dist.Normal(posterior["bias"][..., None, None], 1.3).log_prob(truth[:, None])
    np.testing.assert_allclose(got, expected, rtol=1e-5)


@pytest.mark.parametrize("device", ["host", "numpy"])
def test_host_placement_with_a_numpy_posterior(device: str) -> None:
    covariates, data, truth = horizon_arrays()
    posterior = {name: np.asarray(leaf) for name, leaf in tiled(8, bias=0.3, sigma=1.7).items()}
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
    np.testing.assert_allclose(np.asarray(got), np.broadcast_to(expected, got.shape), rtol=1e-6)
