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
"""Array shaping helpers for the package's time-axis layout.

Arrays put time at axis ``-2`` and the observation dim at ``-1`` (matching
Pyro). These helpers build horizon-shaped zeros, concatenate in-sample and
forecast-horizon segments along the time axis, and pad an in-sample array with
constant forecast-horizon rows (the frozen-gate recipe of
`numpyro_forecast.models.ssoe()`).
"""

import operator

import jax.numpy as jnp

from numpyro_forecast.typing import Array, IntScalar, RealScalar


def zero_data_like(data: Array, covariates: Array) -> Array:
    """Return zeros shaped like ``data`` but extended to the covariate duration.

    Mirrors Pyro's ``zero_data``: it exposes the shape/dtype of the data over the
    full forecast horizon without leaking observed values into the model. The
    functional API exposes the equivalent value as
    `numpyro_forecast.models.Horizon.zero_data`.

    Parameters
    ----------
    data
        Observed data with time at axis ``-2``, shape ``(*batch, t, obs)``.
    covariates
        Covariates with time at axis ``-2``, shape ``(*batch, duration, cov)``.

    Returns
    -------
    Array
        Zeros of shape ``(*batch, duration, obs)``.
    """
    return jnp.zeros((*data.shape[:-2], covariates.shape[-2], data.shape[-1]), dtype=data.dtype)


def concat_future(prefix: Array, suffix: Array, *, axis: int = -2) -> Array:
    """Concatenate in-sample and forecast-horizon arrays along the time axis.

    Parameters
    ----------
    prefix
        In-sample array.
    suffix
        Forecast-horizon array (same shape as ``prefix`` except along ``axis``).
    axis
        Time axis to concatenate along (defaults to ``-2``).

    Returns
    -------
    Array
        The concatenation of ``prefix`` and ``suffix`` along ``axis``.
    """
    return jnp.concatenate([prefix, suffix], axis=axis)


def pad_future(x: Array, future: IntScalar, *, value: RealScalar = 0.0) -> Array:
    """Append ``future`` rows filled with ``value`` along the time axis.

    The frozen-gate recipe of `numpyro_forecast.models.ssoe()`: an update
    gate observed in-sample (``(*batch, t_obs, obs)``) becomes a full-horizon
    ``xs`` leaf whose forecast rows are ``value`` (``0.0`` freezes the carry,
    ``1.0`` keeps an availability mask open). Zero ``future`` returns ``x``
    unchanged in shape.

    Parameters
    ----------
    x
        In-sample array with time at axis ``-2``, shape ``(*batch, t_obs, obs)``.
    future
        Number of forecast rows to append, a non-negative Python or NumPy
        integer (for example ``h.future`` or ``np.sum(mask)``).
    value
        Fill value of the appended rows, a Python or NumPy integer or float,
        cast to ``x.dtype`` by ``jnp.full`` (an integer fill stays exact).

    Returns
    -------
    Array
        ``x`` followed by ``future`` constant rows, shape ``(*batch, t_obs + future, obs)``.

    Raises
    ------
    ValueError
        If ``future`` is negative.
    """
    rows = operator.index(future)
    if rows < 0:
        msg = f"future must be non-negative, got {rows}"
        raise ValueError(msg)
    suffix = jnp.full((*x.shape[:-2], rows, x.shape[-1]), value, dtype=x.dtype)
    return concat_future(x, suffix)
