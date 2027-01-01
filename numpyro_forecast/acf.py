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
"""Batched autocorrelation and partial autocorrelation diagnostics.

This module provides the empirical autocorrelation function (`acf()`) and
partial autocorrelation function (`pacf()`) used to identify ARMA-style
dependence structure in time series. The ACF uses the FFT-based algorithm from
`numpyro.diagnostics.autocorrelation()` (itself adapted from Stan), ported
to `jax.numpy` so it is jittable and batched; the PACF applies the
Durbin-Levinson recursion to the ACF.

Unlike the model-data layout used elsewhere in the package (time at axis
``-2``), these functions reduce over time and return a lag spectrum, so they
take time on the **last** axis: inputs are shaped ``(*batch, time)`` and
outputs ``(*batch, max_lag + 1)``, with lag ``0`` included (identically
``1.0``, except for a constant series, where every lag is NaN). For
package-layout data shaped ``(*batch, time, obs)``, pass
``jnp.moveaxis(data, -2, -1)`` to get per-series spectra
``(*batch, obs, max_lag + 1)``.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Float, Real
from numpyro.diagnostics import _fft_next_fast_len

from numpyro_forecast.offload import float_view_resident, working_dtype
from numpyro_forecast.typing import Array


@partial(jax.jit, static_argnames=("max_lag",))
def _acf(
    y: Float[Array, " *batch time"],
    *,
    max_lag: int,
) -> Float[Array, " *batch lags"]:
    """Jitted ACF core; the ``max_lag`` bounds guard lives in `acf()`."""
    m2 = 2 * _fft_next_fast_len(y.shape[-1])
    # The float32 mean of a constant series is generally not exactly that
    # constant (the sum rounds, and XLA multiplies by 1 / T), so centering alone
    # leaves a tiny nonzero residual whose normalized autocovariance is a
    # finite, AR(1)-like ratio such as (T - k) / T. After subtracting the first
    # sample a constant series is exactly zero, so the mean, the FFT and the
    # autocovariance are exact zeros and every lag is 0 / 0 = NaN. The ACF is
    # shift invariant, and the shift also bounds every value by the range of
    # the series, which avoids float32 cancellation for a large level.
    y = y - y[..., :1]
    y_centered = y - y.mean(axis=-1, keepdims=True)
    freq = jnp.fft.rfft(y_centered, n=m2, axis=-1)
    autocov = jnp.fft.irfft(freq * jnp.conj(freq), n=m2, axis=-1)[..., : max_lag + 1]
    return autocov / autocov[..., :1]


@partial(jax.jit, static_argnames=("max_lag",))
def _pacf(
    y: Float[Array, " *batch time"],
    *,
    max_lag: int,
) -> Float[Array, " *batch lags"]:
    """Jitted PACF core; the ``max_lag`` bounds guard lives in `pacf()`."""
    rho = _acf(y, max_lag=max_lag)
    # Durbin-Levinson recursion over lags k = 1..max_lag. ``max_lag`` is static,
    # so the Python loop unrolls at trace time with static slice bounds and every
    # step is a batched array op; a lax.scan variant would need masked dot
    # products and only pays off for max_lag in the hundreds.
    phi = jnp.zeros_like(rho)
    # rho[..., 0] is exactly 1.0 for a non-degenerate series and NaN for a
    # constant one; reusing it (rather than a literal 1.0) propagates the NaN.
    out = [rho[..., 0]]
    for k in range(1, max_lag + 1):
        # At k == 1 the slices are empty, the sums are 0, and phi_kk = rho[..., 1].
        prev = phi[..., 1:k]
        numerator = rho[..., k] - jnp.sum(prev * rho[..., k - 1 : 0 : -1], axis=-1)
        denominator = 1.0 - jnp.sum(prev * rho[..., 1:k], axis=-1)
        phi_kk = numerator / denominator
        reflected = prev - phi_kk[..., None] * phi[..., k - 1 : 0 : -1]
        phi = phi.at[..., 1:k].set(reflected).at[..., k].set(phi_kk)
        out.append(phi_kk)
    return jnp.stack(out, axis=-1)


def _validate_max_lag(name: str, time: int, max_lag: int) -> None:
    """Raise ``ValueError`` unless ``1 <= max_lag < time``."""
    if not 1 <= max_lag < time:
        msg = f"{name} requires 1 <= max_lag < time length {time}, got max_lag={max_lag}"
        raise ValueError(msg)


def acf(
    y: Real[ArrayLike, " *batch time"],
    max_lag: int,
) -> Float[Array, " *batch lags"]:
    r"""Compute the empirical autocorrelation function up to ``max_lag``.

    The lag-$k$ autocorrelation of a series $y_1, \ldots, y_T$ with
    sample mean $\bar{y}$ is estimated with the biased normalization

    $$
    \hat{\rho}_k =
    \frac{\sum_{t=k+1}^{T} (y_t - \bar{y})(y_{t-k} - \bar{y})}
         {\sum_{t=1}^{T} (y_t - \bar{y})^2},
    $$

    computed for all lags at once via the FFT of the centered series (the
    Wiener-Khinchin identity), so the cost is $O(T \log T)$ instead of
    $O(T \, k_{\max})$. The computation runs along the last axis and
    broadcasts over any leading batch axes.

    Parameters
    ----------
    y
        Time series with time on the last axis, shape ``(*batch, time)``.
        NumPy arrays are accepted directly; integer counts are cast to the
        default float dtype (`~~numpyro_forecast.offload.float_view_resident()`).
        A series in a float narrower than ``float32`` (``float16``, ``bfloat16``)
        is computed in ``float32`` and the result is cast back to its dtype.
        A CPU-committed series (``device="host"`` draws with the CPU backend
        initialized, see `~~numpyro_forecast.predictive.draw_posterior()`)
        stays on the CPU; a pinned series, floating or integer, is copied
        back onto its own device first.
    max_lag
        Largest lag to evaluate; must satisfy ``1 <= max_lag < time``.

    Returns
    -------
    Float[Array, "*batch lags"]
        Autocorrelations for lags ``0, 1, ..., max_lag`` (``max_lag + 1``
        values; lag ``0`` is identically ``1.0``; all NaN for a constant
        series).

    Raises
    ------
    ValueError
        If ``max_lag`` is not in ``[1, time)``.

    Notes
    -----
    A constant series has zero variance and no autocorrelation, so every lag,
    lag ``0`` included, is NaN (a ``0 / 0``), with or without `jax.jit()`.
    The series is shifted by its first sample before centering, which makes a
    constant series exactly zero in floating point. NaN does not imply a
    constant series: a NaN or infinite sample also gives NaN at every lag,
    and in float32 a series whose deviations from the mean are near the
    underflow threshold (about ``1e-19``) can give NaN or inaccurate values.

    References
    ----------
    Adapted from `numpyro.diagnostics.autocorrelation()`, itself adapted
    from the Stan implementation.
    """
    y = float_view_resident(y)
    _validate_max_lag("acf", y.shape[-1], max_lag)
    return _acf(y.astype(working_dtype(y.dtype)), max_lag=max_lag).astype(y.dtype)


def pacf(
    y: Real[ArrayLike, " *batch time"],
    max_lag: int,
) -> Float[Array, " *batch lags"]:
    r"""Compute the empirical partial autocorrelation function up to ``max_lag``.

    The lag-$k$ partial autocorrelation is the correlation between
    $y_t$ and $y_{t-k}$ after removing the linear effect of the
    intermediate observations $y_{t-1}, \ldots, y_{t-k+1}$; it equals the
    last coefficient $\phi_{kk}$ of the best linear predictor of order
    $k$. The coefficients are obtained from the empirical
    autocorrelations (see `acf()`) with the Durbin-Levinson recursion

    $$
    \phi_{kk} =
    \frac{\hat{\rho}_k - \sum_{j=1}^{k-1} \phi_{k-1,j}\, \hat{\rho}_{k-j}}
         {1 - \sum_{j=1}^{k-1} \phi_{k-1,j}\, \hat{\rho}_j}.
    $$

    The recursion runs along the last axis and broadcasts over any leading
    batch axes.

    Parameters
    ----------
    y
        Time series with time on the last axis, shape ``(*batch, time)``.
        NumPy arrays are accepted directly; integer counts are cast to the
        default float dtype (`~~numpyro_forecast.offload.float_view_resident()`).
        A series in a float narrower than ``float32`` (``float16``, ``bfloat16``)
        is computed in ``float32`` and the result is cast back to its dtype.
        A CPU-committed series (``device="host"`` draws with the CPU backend
        initialized, see `~~numpyro_forecast.predictive.draw_posterior()`)
        stays on the CPU; a pinned series, floating or integer, is copied
        back onto its own device first.
    max_lag
        Largest lag to evaluate; must satisfy ``1 <= max_lag < time``.

    Returns
    -------
    Float[Array, "*batch lags"]
        Partial autocorrelations for lags ``0, 1, ..., max_lag``
        (``max_lag + 1`` values; lag ``0`` is identically ``1.0``; all NaN
        for a constant series).

    Raises
    ------
    ValueError
        If ``max_lag`` is not in ``[1, time)``.

    Notes
    -----
    A constant series gives NaN at every lag, as in `acf()`; a
    near-deterministic series can overflow the recursion (the denominator
    above approaches zero) and produce infinities or NaNs.

    References
    ----------
    James Durbin (1960). "The Fitting of Time-Series Models". *Revue de
    l'Institut International de Statistique*.
    """
    y = float_view_resident(y)
    _validate_max_lag("pacf", y.shape[-1], max_lag)
    return _pacf(y.astype(working_dtype(y.dtype)), max_lag=max_lag).astype(y.dtype)
