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
"""Validated example forecasting models, kept for end-to-end tests.

Reference models for `tests.test_examples`: plain functional models (a pure
``(covariates, data=None)`` callable opening with ``Horizon.from_data``) that
mirror the example notebooks under ``docs/examples/`` and act as a regression
target for the full fit-draw-forecast path.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax import lax
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import digamma, polygamma
from jaxtyping import Float
from numpyro.distributions import constraints
from numpyro.distributions.transforms import AffineTransform, ExpTransform
from numpyro.handlers import scope
from numpyro.infer.reparam import LocScaleReparam

from numpyro_forecast.arrays import pad_future
from numpyro_forecast.features import periodic_repeat
from numpyro_forecast.models import Horizon, SSOEResult, innovations, predict, ssoe
from numpyro_forecast.typing import Array, ForecastModel


def univariate_model(covariates: Array, data: Array | None = None) -> None:
    """Local level + regression model with Student-T observations.

    The mean is ``bias + level_t + weight @ covariates_t`` where ``level`` is a
    Gaussian random walk (``LocScaleReparam`` improves the SVI geometry). The
    regression design ``covariates`` is supplied by the caller (e.g. Fourier
    features from `numpyro_forecast.features.fourier_features()`).

    Parameters
    ----------
    covariates
        Regression design with time at axis ``-2``, shape
        ``(duration, num_features)``.
    data
        Observed data with time at axis ``-2`` (``None`` for prior sampling).
    """
    h = Horizon.from_data(covariates, data)
    num_features = covariates.shape[-1]

    bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    weight = numpyro.sample("weight", dist.Normal(0.0, 0.1).expand([num_features]).to_event(1))
    drift_scale = numpyro.sample("drift_scale", dist.LogNormal(-20.0, 5.0))
    nu = numpyro.sample("nu", dist.Gamma(10.0, 2.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-5.0, 5.0))
    centered = numpyro.sample("centered", dist.Uniform(0.0, 1.0))

    drift = innovations(
        h,
        "drift",
        dist.Normal(0.0, drift_scale),
        reparam=LocScaleReparam(centered=centered),
    )
    level = jnp.cumsum(drift, axis=-2)
    regression = (weight * covariates).sum(axis=-1, keepdims=True)
    prediction = level + bias + regression

    predict(h, dist.StudentT(df=nu, loc=0.0, scale=sigma), prediction)


def make_hierarchical_model(period: int = 24 * 7) -> ForecastModel:
    """Build a hierarchical OD model with per-station seasonality and drift.

    Data and covariates use the ``(origin, time, destin)`` layout. ``covariates``
    is only used for its shape (a dummy zero panel, as in the tutorial).

    Parameters
    ----------
    period
        Seasonal period in time steps (default ``24 * 7`` for hourly data).

    Returns
    -------
    ForecastModel
        A callable ``(covariates, data=None) -> None`` closed over ``period``.
    """

    def hierarchical_model(covariates: Array, data: Array | None = None) -> None:
        """Define the hierarchical forecasting model.

        Parameters
        ----------
        covariates
            Dummy covariates shaped ``(origin, duration, destin)``.
        data
            Observed data with time at axis ``-2`` (``None`` for prior sampling).
        """
        h = Horizon.from_data(covariates, data)
        n_origin = covariates.shape[-3]
        n_destin = covariates.shape[-1]
        duration = covariates.shape[-2]

        origin_plate = numpyro.plate("origin", n_origin, dim=-3)
        destin_plate = numpyro.plate("destin", n_destin, dim=-1)
        hour_plate = numpyro.plate("hour_of_week", period, dim=-2)

        drift_scale = numpyro.sample("drift_scale", dist.LogNormal(-20.0, 5.0))
        destin_centered = numpyro.sample("destin_centered", dist.Uniform(0.0, 1.0))

        with origin_plate, hour_plate:
            origin_seasonal = numpyro.sample("origin_seasonal", dist.Normal(0.0, 5.0))
        with hour_plate, destin_plate:
            destin_seasonal = numpyro.sample("destin_seasonal", dist.Normal(0.0, 5.0))

        with destin_plate:
            drift = innovations(
                h,
                "drift",
                dist.Normal(0.0, drift_scale),
                reparam=LocScaleReparam(centered=destin_centered),
            )
        level = jnp.cumsum(drift, axis=-2)

        with origin_plate, destin_plate:
            pairwise = numpyro.sample("pairwise", dist.Normal(0.0, 1.0))

        with origin_plate:
            origin_scale = numpyro.sample("origin_scale", dist.LogNormal(-5.0, 5.0))
        with destin_plate:
            destin_scale = numpyro.sample("destin_scale", dist.LogNormal(-5.0, 5.0))
        scale = origin_scale + destin_scale

        seasonal = jnp.asarray(origin_seasonal + destin_seasonal)
        seasonal_repeat = periodic_repeat(seasonal, duration, axis=-2)
        prediction = level + seasonal_repeat + pairwise

        predict(h, dist.Normal(0.0, scale), prediction)

    return hierarchical_model


TREND_INFLATION_GAP_FLOOR = 0.1
"""Smallest gap volatility of ``make_trend_inflation_model``, in percentage points."""


def _log_volatility(h: Horizon, name: str, initial: Array, vol_of_vol: float | Array) -> Array:
    """Volatility ``exp(log_var / 2)`` of a log-variance random walk from standardized steps."""
    steps = innovations(h, name, dist.Normal(0.0, 1.0))
    return jnp.exp((initial + vol_of_vol * jnp.cumsum(steps, axis=-2)) / 2.0)


def _measure_offsets(num_measures: int) -> Array:
    """Offsets of the measures over the last one, whose offset is zero."""
    if num_measures == 1:
        return jnp.zeros(1)

    alpha = numpyro.sample("alpha", dist.Normal(0.0, 1.0).expand([num_measures - 1]).to_event(1))
    offset = jnp.concatenate([jnp.asarray(alpha), jnp.zeros(1)])
    return jnp.asarray(numpyro.deterministic("offset", offset))


def _trend_component(h: Horizon, vol_of_vol: float | Array, stochastic_volatility: bool) -> Array:
    """Random-walk trend ``(duration, 1)`` whose step volatility is itself a random walk."""
    tau0 = jnp.asarray(numpyro.sample("tau0", dist.Normal(3.0, 2.0)))
    h0 = jnp.asarray(numpyro.sample("h0", dist.Normal(-1.5, 1.0)))

    if stochastic_volatility:
        trend_vol = _log_volatility(h, "trend_log_var_z", h0, vol_of_vol)
    else:
        trend_vol = jnp.full((h.duration, 1), jnp.exp(h0 / 2.0))

    trend_vol = jnp.asarray(numpyro.deterministic("trend_vol", trend_vol))
    trend_z = innovations(h, "trend_z", dist.Normal(0.0, 1.0))
    return jnp.asarray(
        numpyro.deterministic("trend", tau0 + jnp.cumsum(trend_vol * trend_z, axis=-2))
    )


def _gap_volatility(
    h: Horizon, num_measures: int, vol_of_vol: float | Array, stochastic_volatility: bool
) -> Array:
    """Gap volatility ``(duration, num_measures)``: the floor plus a log-variance random walk."""
    with numpyro.plate("measure", num_measures, dim=-1):
        g0 = jnp.asarray(numpyro.sample("g0", dist.Normal(0.0, 1.0)))

        if stochastic_volatility:
            scale = _log_volatility(h, "gap_log_var_z", g0, vol_of_vol)
        else:
            scale = jnp.broadcast_to(jnp.exp(g0 / 2.0), (h.duration, num_measures))

    return jnp.asarray(numpyro.deterministic("gap_vol", TREND_INFLATION_GAP_FLOOR + scale))


def _common_transitory_shock(h: Horizon, vol_of_vol: float | Array) -> Array:
    """White-noise shock ``(duration, 1)`` shared by every measure, with stochastic volatility."""
    q0 = jnp.asarray(numpyro.sample("q0", dist.Normal(0.0, 1.0)))
    common_vol = numpyro.deterministic(
        "common_vol", _log_volatility(h, "common_log_var_z", q0, vol_of_vol)
    )
    common_z = innovations(h, "common_z", dist.Normal(0.0, 1.0))
    return jnp.asarray(numpyro.deterministic("common_shock", jnp.asarray(common_vol) * common_z))


def make_trend_inflation_model(
    num_measures: int,
    *,
    vol_of_vol: float | Array = 0.1,
    stochastic_volatility: bool = True,
    common_transitory: bool = False,
) -> ForecastModel:
    r"""Build the multi-measure trend inflation model of ``trend_inflation.ipynb``.

    Every measure is a common random-walk trend plus a measure offset (zero for
    the last measure), plus, when ``common_transitory`` is set, a white-noise shock
    shared by every measure, plus a transitory gap of its own. The gap volatility
    is ``TREND_INFLATION_GAP_FLOOR`` plus ``exp(g / 2)``. The log-variances of the
    trend shock, of the shared shock and of each gap are random walks with the
    vol-of-vol ``vol_of_vol``, built from standardized steps with ``jnp.cumsum``
    (non-centered form).

    Parameters
    ----------
    num_measures
        Number of price measures (the observation axis of ``data``).
    vol_of_vol
        Standard deviation of the log-variance random walk steps, $\gamma$: a fixed
        number or a value sampled by an enclosing model.
    stochastic_volatility
        Whether the trend and gap log-variances move over time; ``False`` keeps them
        at their initial values (constant variances).
    common_transitory
        Whether a white-noise shock with stochastic volatility moves every measure
        by the same amount.

    Returns
    -------
    ForecastModel
        A callable ``(covariates, data=None) -> None`` that reads only the
        shape of ``covariates`` (pass ``jnp.zeros((duration, 0))``).
    """

    def trend_inflation_model(covariates: Array, data: Array | None = None) -> None:
        """Define the trend inflation model.

        Parameters
        ----------
        covariates
            Dummy covariates shaped ``(duration, 0)``; only the duration is read.
        data
            Observed rates ``(duration, num_measures)`` (``None`` for prior sampling).
        """
        h = Horizon.from_data(covariates, data)
        prediction = _trend_component(h, vol_of_vol, stochastic_volatility) + _measure_offsets(
            num_measures
        )

        if common_transitory:
            prediction = prediction + _common_transitory_shock(h, vol_of_vol)

        gap_vol = _gap_volatility(h, num_measures, vol_of_vol, stochastic_volatility)
        predict(h, dist.Normal(0.0, gap_vol), prediction)

    return trend_inflation_model


def low_frequency_basis(num_periods: int, num_terms: int) -> Float[Array, " periods terms"]:
    r"""Leading eigenvectors of a demeaned random walk, scaled by the root eigenvalues.

    Müller and Watson (2026, Section 3.5) write the covariance matrix of a
    demeaned random walk of length $T$ with unit innovation variance as
    $\bar\Sigma_{RW} = \sum_l \varphi_l \varphi_l'$ with
    $\varphi_l = \lambda_l^{1/2} e_l$, and keep the $q$ columns with the largest
    eigenvalues: the demeaned walk is approximately $\sum_{l \le q} \varphi_l \xi_l$
    with iid $\xi_l$ of the innovation variance. The eigenvectors are cosines of
    $l$ half-periods over the sample, so the columns have the closed form

    $$
    \varphi_l(t) = \sqrt{2 / T} \, \cos\!\left(\pi l (t - \tfrac{1}{2}) / T\right)
    \big/ \left(2 \sin(\pi l / 2T)\right), \qquad t = 1, \dots, T,
    $$

    with eigenvalues $\lambda_l = 1 / (4 \sin^2(\pi l / 2T))$, an amplitude of about
    $\sqrt{2T}/(l\pi)$ and a positive first row.

    Parameters
    ----------
    num_periods
        Length $T$ of the walk.
    num_terms
        Number of columns $q$ kept (the largest eigenvalues first).

    Returns
    -------
    Float[Array, " periods terms"]
        The basis $(\varphi_1, \dots, \varphi_q)$ as a ``(num_periods, num_terms)`` array.
    """
    t = np.arange(1, num_periods + 1)[:, None] - 0.5
    terms = np.arange(1, num_terms + 1)[None, :]
    root_eigenvalues = 1.0 / (2.0 * np.sin(np.pi * terms / (2.0 * num_periods)))
    cosines = np.sqrt(2.0 / num_periods) * np.cos(np.pi * terms * t / num_periods)
    return jnp.asarray(cosines * root_eigenvalues)


def stability_margin(phi: Float[Array, " lags"]) -> Float[Array, ""]:
    r"""Smallest $1 - k^2$ over the partial autocorrelations $k$ of an AR process.

    The step-down recursion of Levinson and Durbin turns the coefficients of an AR(p)
    into its $p$ partial autocorrelations. The process is stationary when all of them
    are inside $(-1, 1)$.

    Parameters
    ----------
    phi
        AR coefficients, lag one first.

    Returns
    -------
    Float[Array, ""]
        The margin: positive for a stationary process, zero on the boundary.
    """
    margin = jnp.asarray(jnp.inf)
    coefficients = phi

    for order in range(phi.shape[0], 0, -1):
        k = coefficients[order - 1]
        gap = 1.0 - k**2
        margin = jnp.minimum(margin, gap)
        coefficients = (coefficients[:-1] + k * coefficients[:-1][::-1]) / jnp.where(
            gap > 0.0, gap, 1.0
        )

    return margin


def stationary_factor(phi: Float[Array, " lags"], max_root: float = 0.98) -> Float[Array, ""]:
    r"""The constant $c \le 1$ of the prior of the initial values of Müller and Watson.

    The prior (their equation (9)) uses the stationary covariance of the AR process with
    coefficients $c \phi$, where $c$ keeps the largest root of the companion matrix at or
    below ``max_root``. The roots of $\phi$ are below ``max_root`` when the polynomial with
    coefficients $\phi_l / \text{max\_root}^l$ is stationary, which `stability_margin`
    tests. When it is not, a bisection finds the $c$ with a zero margin, and one Newton
    step on the margin carries the derivative of $c$ with respect to $\phi$.

    Parameters
    ----------
    phi
        AR coefficients, lag one first.
    max_root
        Largest modulus allowed for a root of the companion matrix.

    Returns
    -------
    Float[Array, ""]
        One for a process inside the bound, else the factor that puts it on the bound.
    """
    scaled = phi / max_root ** jnp.arange(1, phi.shape[0] + 1)

    def bisect(bounds: tuple[Array, Array], _: None) -> tuple[tuple[Array, Array], None]:
        """Halve the interval that contains the boundary of the stationary region."""
        low, high = bounds
        middle = 0.5 * (low + high)
        stationary = stability_margin(middle * scaled) > 0.0
        return (jnp.where(stationary, middle, low), jnp.where(stationary, high, middle)), None

    (low, _), _ = lax.scan(bisect, (jnp.zeros(()), jnp.ones(())), None, length=20)
    inside = stability_margin(scaled) > 0.0
    c = lax.stop_gradient(jnp.where(inside, 1.0, low))
    margin = stability_margin(c * scaled)
    slope = jax.grad(lambda factor: stability_margin(factor * lax.stop_gradient(scaled)))(c)
    newton_step = (margin - lax.stop_gradient(margin)) / jnp.where(inside, 1.0, slope)
    return jnp.where(inside, 1.0, c - newton_step)


def stationary_precision(phi: Float[Array, " lags"]) -> Float[Array, " lags lags"]:
    r"""Inverse covariance of $p$ consecutive values of a stationary AR(p).

    The closed form of Galbraith and Galbraith (1974) for unit innovation variance:
    $\Sigma_{\text{AR}}(\phi)^{-1} = L L^\top - M M^\top$, where $L$ and $M$ are lower
    triangular with constant diagonals and the first columns
    $(-1, \phi_1, \dots, \phi_{p-1})$ and $(\phi_p, \phi_{p-1}, \dots, \phi_1)$.

    Parameters
    ----------
    phi
        AR coefficients of a stationary process, lag one first.

    Returns
    -------
    Float[Array, " lags lags"]
        The precision matrix.
    """
    num_lags = phi.shape[0]
    offset = jnp.arange(num_lags)[:, None] - jnp.arange(num_lags)[None, :]
    lower = offset >= 0
    a = jnp.concatenate([-jnp.ones(1), phi])
    left = jnp.where(lower, a[jnp.clip(offset, 0)], 0.0)
    right = jnp.where(lower, a[num_lags - jnp.clip(offset, 0)], 0.0)
    return left @ left.T - right @ right.T


def _rts_initial_values(phi: Array, scale: Array) -> Array:
    """Sample the values before the sample ``(lags, states)``, the oldest month first."""
    num_lags, num_states = phi.shape
    c = jax.vmap(stationary_factor, in_axes=1)(phi)
    precision = jax.vmap(stationary_precision, in_axes=1)(c * phi)
    z = jnp.asarray(
        numpyro.sample(
            "initial_z", dist.Normal(0.0, 1.0).expand([num_states, num_lags]).to_event(2)
        )
    )
    cholesky = jnp.linalg.cholesky(precision)
    u = jax.vmap(lambda factor, z_j: solve_triangular(factor.T, z_j, lower=False))(cholesky, z)
    return scale * u.T


def _rts_pooled_coefficients(minnesota_scale: Array, num_states: int) -> Array:
    """Sample the AR coefficients ``(lags, states)`` with a center and a spread per lag."""
    phi_loc = jnp.asarray(
        numpyro.sample("phi_loc", dist.Normal(0.0, 0.5 * minnesota_scale).to_event(1))
    )
    log_v_phi = jnp.asarray(
        numpyro.sample("log_v_phi", dist.Normal(jnp.log(minnesota_scale**2), 0.5).to_event(1))
    )
    with (
        numpyro.plate("lag", minnesota_scale.shape[0], dim=-2),
        numpyro.plate("state", num_states, dim=-1),
    ):
        phi_z = jnp.asarray(numpyro.sample("phi_z", dist.Normal(0.0, 1.0)))
    return jnp.asarray(
        numpyro.deterministic("phi", phi_loc[:, None] + jnp.exp(0.5 * log_v_phi)[:, None] * phi_z)
    )


def _rts_pooled_scales(log_scale_loc: Array, num_states: int) -> tuple[Array, Array]:
    """Sample the scales ``omega * sigma_j`` ``(states,)`` and return them with ``ln(omega^2)``."""
    sigma_loc = jnp.asarray(numpyro.sample("sigma_loc", dist.Normal(0.0, 0.5)))
    log_omega2 = jnp.asarray(numpyro.deterministic("log_omega2", log_scale_loc - sigma_loc))
    log_v_sigma = jnp.asarray(numpyro.sample("log_v_sigma", dist.Normal(jnp.log(0.3**2), 0.5)))
    with numpyro.plate("state", num_states, dim=-1):
        log_scale2 = jnp.asarray(
            numpyro.sample("log_scale2", dist.Normal(log_scale_loc, jnp.exp(0.5 * log_v_sigma)))
        )
    return jnp.exp(0.5 * log_scale2), log_omega2


def _rts_degrees_of_freedom(name: str, median: float, num_states: int) -> Array:
    """Sample degrees of freedom ``(states,)`` with a pooled prior on ``ln(nu - 2)``."""
    loc = jnp.asarray(numpyro.sample(f"{name}_loc", dist.Normal(jnp.log(median - 2.0), 0.5)))
    log_v = jnp.asarray(numpyro.sample(f"log_v_{name}", dist.Normal(jnp.log(0.5**2), 0.5)))
    with numpyro.plate("state", num_states, dim=-1):
        z = jnp.asarray(numpyro.sample(f"log_{name}_minus_2_z", dist.Normal(0.0, 1.0)))
    return jnp.asarray(numpyro.deterministic(name, 2.0 + jnp.exp(loc + jnp.exp(0.5 * log_v) * z)))


def log_mixing_moments(nu: Array) -> tuple[Array, Array]:
    r"""Mean and standard deviation of $\ln S$ for the mixing variance of a Student-t.

    A Student-t value with $\nu$ degrees of freedom is $\sqrt{S} z$ with a standard
    Normal $z$ and $S \sim \text{InverseGamma}(\nu / 2, \nu / 2)$.

    Parameters
    ----------
    nu
        Degrees of freedom.

    Returns
    -------
    tuple[Array, Array]
        $\ln(\nu / 2) - \psi(\nu / 2)$ and $\sqrt{\psi'(\nu / 2)}$.
    """
    return jnp.log(0.5 * nu) - digamma(0.5 * nu), jnp.sqrt(polygamma(1, 0.5 * nu))


def _rts_additive_outliers(h: Horizon, omega: Array, num_states: int) -> Array:
    """Sample the additive outliers ``(duration, states)`` over the sample and the horizon."""
    kappa_loc = jnp.asarray(numpyro.sample("kappa_loc", dist.Normal(jnp.log(0.1**2), 0.5)))
    log_v_kappa = jnp.asarray(numpyro.sample("log_v_kappa", dist.Normal(jnp.log(0.3**2), 0.5)))
    nu_o = _rts_degrees_of_freedom("nu_o", 4.0, num_states)
    loc, scale = log_mixing_moments(nu_o)
    standardized_log_s = dist.TransformedDistribution(
        dist.InverseGamma(0.5 * nu_o, 0.5 * nu_o),
        [ExpTransform().inv, AffineTransform(-loc / scale, 1.0 / scale)],
    )
    with numpyro.plate("state", num_states, dim=-1):
        log_kappa2_z = jnp.asarray(numpyro.sample("log_kappa2_z", dist.Normal(0.0, 1.0)))
        z = innovations(h, "outlier_z", dist.Normal(0.0, 1.0))
        log_s_z = innovations(h, "outlier_log_s_z", standardized_log_s)
    eta = z * jnp.exp(0.5 * (loc + scale * log_s_z))
    kappa = jnp.asarray(
        numpyro.deterministic(
            "kappa", jnp.exp(0.5 * (kappa_loc + jnp.exp(0.5 * log_v_kappa) * log_kappa2_z))
        )
    )
    outlier = omega * kappa * eta
    numpyro.deterministic("outlier", outlier[: h.t_obs])
    if h.future > 0:
        numpyro.deterministic("outlier_horizon", outlier[h.t_obs :])
    return outlier


def _rts_stochastic_volatility(h: Horizon, scale: Array, num_states: int) -> tuple[Array, Array]:
    """Scale of every month ``(t_obs, states)`` and of every horizon month ``(future, states)``."""
    num_terms = h.t_obs // 36
    basis = low_frequency_basis(h.t_obs, num_terms)
    xi_loc = jnp.asarray(
        numpyro.sample("xi_loc", dist.Normal(0.0, 0.01).expand([num_terms]).to_event(1))
    )
    log_v_xi = jnp.asarray(numpyro.sample("log_v_xi", dist.Normal(jnp.log(0.01**2), 0.5)))
    with numpyro.plate("term", num_terms, dim=-2), numpyro.plate("state", num_states, dim=-1):
        xi_z = jnp.asarray(numpyro.sample("xi_z", dist.Normal(0.0, 1.0)))
    scale_t = scale * jnp.exp(0.5 * (basis @ (xi_loc[:, None] + jnp.exp(0.5 * log_v_xi) * xi_z)))
    if h.future == 0:
        return scale_t, scale_t[-1]
    with (
        numpyro.plate("time_future", h.future, dim=-2),
        numpyro.plate("state", num_states, dim=-1),
    ):
        step = jnp.asarray(numpyro.sample("log_sigma_z_future", dist.Normal(0.0, 1.0)))
    return scale_t, scale_t[-1] * jnp.exp(jnp.exp(0.5 * log_v_xi) * jnp.cumsum(step, axis=0))


def make_rts_model(num_states: int, rung: int) -> ForecastModel:
    r"""Build one rung of the related time series ladder of ``related_time_series.ipynb``.

    The models are Models I to V of Müller and Watson (2026), equations (3) to (24).
    Each series $j$ is $y_{j,t} = \mu_j + \omega (u_{j,t} + o_{j,t})$ with the AR(12)
    $u_{j,t} = \sum_{l \le 12} \phi_{j,l} u_{j,t-l} + \sigma_{j,t} \varepsilon_{j,t}$,
    run through `~~numpyro_forecast.models.ssoe()` on the observed history. The priors
    on $\mu_j$ and $\ln \omega^2$ are flat, and the twelve values before the sample
    have the prior $\text{Normal}(0, \sigma_j^2 \Sigma_{\text{AR}}(c_j \phi_j))$ of
    `stationary_factor` and `stationary_precision`. The rungs add the paper's features
    one at a time:

    1. the Minnesota prior $\phi_{j,l} \sim \text{Normal}(0, (0.2 / l)^2)$ and
       $\ln \sigma_j^2 \sim \text{Normal}(0, 0.3^2)$,
    2. hierarchical priors that pool $\phi_{j,l}$ and $\ln \sigma_j^2$ across series,
    3. Student-t innovations with pooled degrees of freedom $\nu_j$,
    4. Student-t additive outliers $o_{j,t} = \kappa_j \eta_{j,t}$ with pooled scales and
       degrees of freedom $\nu^o_j$, which leave the lag window (the recursion runs on
       $y - \omega o$). The Student-t value is the scale mixture $\eta = \sqrt{S} z$ of
       `log_mixing_moments`: the sites are ``outlier_z`` and ``outlier_log_s_z``, the
       standardized $\ln S$,
    5. a low-frequency random walk in $\ln \sigma^2_{j,t}$ on `low_frequency_basis` with
       $q = \lfloor t_{\text{obs}} / 36 \rfloor$ terms, and over the horizon a random walk
       in $\ln \sigma_{j,t}$ with step variance $v_\xi$.

    The sample sites are in the units of the data: ``log_scale2`` is
    $\ln(\omega^2 \sigma_j^2)$ around the flat site ``log_scale_loc``, which is
    $\ln \omega^2$ plus the center $m_\sigma$ of the $\ln \sigma_j^2$ (site ``sigma_loc``,
    zero in rung 1), and ``initial_z`` holds standard Normal values that the model turns
    into $\omega u_{j,-11:0}$. The joint distribution is the paper's. The coefficient,
    degrees of freedom, outlier scale and volatility hierarchies are non-centered by
    hand. The sites ``obs_loc`` and ``obs_scale`` hold the location and the scale of the
    one-step predictive.

    Parameters
    ----------
    num_states
        Number of series in the panel.
    rung
        The model of the ladder, 1 (Model I) to 5 (Model V).

    Returns
    -------
    ForecastModel
        A callable ``(covariates, data=None) -> None`` that reads the observed
        history from ``covariates[:t_obs]`` (the panel itself, shape
        ``(duration, states)``); ``data`` is the same panel while training.
    """
    num_lags = 12
    minnesota_scale = 0.2 / jnp.arange(1, num_lags + 1)

    def rts_model(covariates: Array, data: Array | None = None) -> None:
        """Define the related time series model.

        Parameters
        ----------
        covariates
            The growth panel ``(duration, states)``; rows past ``t_obs`` are unread.
        data
            Observed growth ``(t_obs, states)`` (``None`` for prior sampling).
        """
        h = Horizon.from_data(covariates, data)
        mu = jnp.asarray(
            numpyro.sample("mu", dist.ImproperUniform(constraints.real, (), (num_states,)))
        )
        log_scale_loc = jnp.asarray(
            numpyro.sample("log_scale_loc", dist.ImproperUniform(constraints.real, (), ()))
        )
        if rung == 1:
            log_omega2 = jnp.asarray(numpyro.deterministic("log_omega2", log_scale_loc))
            with (
                numpyro.plate("lag", num_lags, dim=-2),
                numpyro.plate("state", num_states, dim=-1),
            ):
                phi = jnp.asarray(
                    numpyro.sample("phi", dist.Normal(0.0, minnesota_scale[:, None]))
                )
            with numpyro.plate("state", num_states, dim=-1):
                log_scale2 = jnp.asarray(
                    numpyro.sample("log_scale2", dist.Normal(log_omega2, 0.3))
                )
            scale = jnp.exp(0.5 * log_scale2)
        else:
            phi = _rts_pooled_coefficients(minnesota_scale, num_states)
            scale, log_omega2 = _rts_pooled_scales(log_scale_loc, num_states)
        scale_t, scale_future = scale, scale
        if rung == 5:
            scale_t, scale_future = _rts_stochastic_volatility(h, scale, num_states)
        family = dist.Normal
        if rung >= 3:
            family = partial(dist.StudentT, _rts_degrees_of_freedom("nu", 12.0, num_states))
        outlier = jnp.zeros((h.duration, num_states))
        if rung >= 4:
            outlier = _rts_additive_outliers(h, jnp.exp(0.5 * log_omega2), num_states)
        past, future = outlier[: h.t_obs], outlier[h.t_obs :]
        seed = mu + _rts_initial_values(phi, scale)
        intercept = mu * (1.0 - phi.sum(axis=0))

        def mean(window: Array, _: object) -> Array:
            """Conditional mean from the lag window ``(12, states)``, most recent row last."""
            return intercept + jnp.einsum("ls,ls->s", phi, window[::-1])

        def update(window: Array, y_t: Array, eps_t: Array, _: object) -> Array:
            """Shift the lag window by one row."""
            return jnp.concatenate([window[1:], y_t[None]], axis=0)

        r = ssoe(
            h, "eps", covariates[: h.t_obs] - past, seed, mean, update, family(0.0, scale_future)
        )
        numpyro.deterministic("obs_loc", r.mu + past)
        numpyro.deterministic("obs_scale", jnp.broadcast_to(scale_t, r.mu.shape))
        with numpyro.plate("time", h.t_obs, dim=-2), numpyro.plate("state", num_states, dim=-1):
            numpyro.sample("obs", family(r.mu + past, scale_t), obs=h.data)
        if h.future > 0:
            path = r.y_future + future
            numpyro.deterministic("forecast", path)
            numpyro.deterministic("forecast_loc", r.mu_future + future)
            numpyro.deterministic("forecast_scale", jnp.broadcast_to(scale_future, path.shape))

    return rts_model


def _level_channel(h: Horizon, name: str, values: Array, gate: Array) -> tuple[SSOEResult, Array]:
    """Gated simple exponential smoothing level channel on `ssoe()`.

    Samples the channel priors (``smoothing``, ``init``, ``noise``) and runs the
    where-gated level recursion; the level updates only where ``gate`` is true
    and is frozen over the forecast horizon (``pad_future`` zeroes the gate
    there), so the forecast is the last level plus iid errors. Meant to be
    called under `numpyro.handlers.scope()`, which prefixes the parameter
    sites and the block's ``f"{name}_future"`` site per channel.

    Parameters
    ----------
    h
        The train/forecast horizon for the current model call.
    name
        Error-site name handed to `ssoe()` (``"eps"`` under a scope).
    values
        Driving series ``(t_obs, 1)``; read only where ``gate`` is true.
    gate
        Boolean update gate ``(t_obs, 1)``.

    Returns
    -------
    tuple[SSOEResult, Array]
        The block result (in-sample means, forecast means, sampled future
        values) and the observation noise scale.
    """
    smoothing = jnp.asarray(numpyro.sample("smoothing", dist.Beta(2.0, 20.0)))
    init = jnp.asarray(numpyro.sample("init", dist.Normal(0.0, 1.0)))
    noise = jnp.asarray(numpyro.sample("noise", dist.HalfNormal(1.0)))

    def mean(level: Array, _: Array | None) -> Array:
        return level

    def update(level: Array, y_t: Array, _: Array, gate_t: Array | None) -> Array:
        assert gate_t is not None
        return jnp.where(gate_t, smoothing * y_t + (1.0 - smoothing) * level, level)

    result = ssoe(
        h,
        name,
        values,
        init[None],
        mean,
        update,
        dist.Normal(0.0, noise),
        xs=pad_future(gate, h.future),
    )
    return result, noise


def croston_model(covariates: Array, data: Array | None = None) -> None:
    """Croston's method as two scoped level channels composed on `ssoe()`.

    The observed demand series doubles as the covariate: ``covariates`` is the
    series over the full horizon with shape ``(duration, 1)`` and only its first
    ``h.t_obs`` rows are read (the block's ``t_obs`` check is the leak guard).
    The demand-size channel ``z`` smooths the demand at demand events; the
    inverse-interval channel ``p_inv`` smooths ``1 / interval`` at the same
    events. The likelihoods and the ``"forecast"`` product are registered
    outside the scopes, from the channels' results.

    Parameters
    ----------
    covariates
        The demand series over the full horizon, shape ``(duration, 1)``.
    data
        Observed demand with time at axis ``-2`` (``None`` for prior sampling
        and under ``predict_in_sample``).
    """
    h = Horizon.from_data(covariates, data)
    y = covariates[..., : h.t_obs, :]
    is_demand = y > 0
    idx = jnp.arange(h.t_obs)[:, None]
    last_at_or_before = jax.lax.cummax(jnp.where(is_demand, idx, -1), axis=0)
    last_before = jnp.concatenate([jnp.full((1, 1), -1), last_at_or_before[:-1]])
    p_inv_obs = 1.0 / (idx - last_before).astype(y.dtype)

    z, z_noise = scope(_level_channel, "z", divider="_")(h, "eps", y, is_demand)
    p_inv, p_inv_noise = scope(_level_channel, "p_inv", divider="_")(
        h, "eps", p_inv_obs, is_demand
    )

    numpyro.deterministic("rate", z.mu * p_inv.mu)
    numpyro.sample("obs", dist.Normal(z.mu, z_noise).mask(is_demand), obs=h.data)
    numpyro.sample(
        "obs_intervals", dist.Normal(p_inv.mu, p_inv_noise).mask(is_demand), obs=p_inv_obs
    )
    if h.future > 0:
        numpyro.deterministic("rate_future", z.mu_future * p_inv.mu_future)
        numpyro.deterministic("forecast", z.y_future * p_inv.y_future)
