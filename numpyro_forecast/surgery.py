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
"""Distribution surgery: time-axis operations on observation distributions.

`shift_loc()`, `slice_time()`, and `prefix_condition()` are
implemented with `functools.singledispatch()` so new distribution families
can be registered without modifying call sites, the functional analogue of
Pyro's messenger-based dispatch. Elementwise families (independent per time/obs
cell) are declared with `register_elementwise()`; correlated families such
as ``MultivariateNormal`` register dedicated dispatches for all three
surgeries. A ``MultivariateNormal`` over time has event shape ``(time,)``, with
no observation axis: `shift_loc()` with a ``(*batch, time, 1)`` predictor
returns it with event shape ``(time, 1)``, the package layout of one series,
and `slice_time()` and `prefix_condition()` keep that layout.
"""

from functools import singledispatch
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.typing import ArrayLike, DTypeLike
from numpyro.distributions.transforms import ReshapeTransform

from numpyro_forecast.exceptions import MVNLayoutError
from numpyro_forecast.typing import Array

_ELEMENTWISE_FAMILIES: set[type[dist.Distribution]] = set()
"""Distribution families declared elementwise (independent per time/obs cell).

Membership is by exact type (subclasses do not inherit it). Elementwise
families get generic `slice_time()` and `prefix_condition()` support:
slicing a parameter along the time axis is a valid restriction, and the
forecast-horizon conditional reduces to the horizon marginal.
"""

_ELEMENTWISE_CHECKED: set[type[dist.Distribution]] = set()
"""Cache of families that have passed `_check_elementwise()` (keyed by type)."""


def register_elementwise[Family: dist.Distribution](cls: type[Family]) -> type[Family]:
    """Declare a distribution family elementwise (usable as a decorator).

    An elementwise family is independent across every batch cell with an empty
    event shape, so `slice_time()` may slice its broadcast parameters along
    the time axis and `prefix_condition()` may reduce to the horizon
    marginal. Common scalar NumPyro families are registered by default,
    including both concrete Bernoulli and Binomial parameterizations,
    ``GammaPoisson``, ``ZeroInflatedPoisson``, ``Gamma`` and ``LogNormal``.
    Membership is by exact type; register each additional concrete subclass
    you rely on.

    Parameters
    ----------
    cls
        The distribution class to register.

    Returns
    -------
    type[Family]
        ``cls`` unchanged, so this can decorate a class definition.
    """
    _ELEMENTWISE_FAMILIES.add(cls)
    return cls


def _check_elementwise(noise_dist: dist.Distribution) -> None:
    """Validate that ``noise_dist`` is genuinely elementwise (cached per type).

    Requires an empty ``event_shape`` and every constructor parameter to
    broadcast against ``batch_shape``. Passing types are cached so repeated
    slicing pays the check once.

    Parameters
    ----------
    noise_dist
        The instance to validate.

    Raises
    ------
    NotImplementedError
        If the event shape is non-empty or a parameter does not broadcast to the
        batch shape, i.e. the family was registered but is not actually elementwise.
    """
    cls = type(noise_dist)
    if cls in _ELEMENTWISE_CHECKED:
        return
    if noise_dist.event_shape != ():
        msg = (
            f"{cls.__name__} is registered elementwise but has event_shape "
            f"{noise_dist.event_shape}; elementwise families must have an empty "
            "event shape."
        )
        raise NotImplementedError(msg)
    batch = noise_dist.batch_shape
    for name in cls.arg_constraints:
        param = getattr(noise_dist, name)
        try:
            jnp.broadcast_shapes(jnp.shape(param), batch)
        except ValueError as exc:
            msg = (
                f"{cls.__name__} parameter {name!r} with shape {jnp.shape(param)} "
                f"does not broadcast to batch_shape {batch}; it is not elementwise."
            )
            raise NotImplementedError(msg) from exc
    _ELEMENTWISE_CHECKED.add(cls)


def _require_elementwise(noise_dist: dist.Distribution) -> None:
    """Raise unless ``noise_dist``'s exact type is a validated elementwise family."""
    if type(noise_dist) not in _ELEMENTWISE_FAMILIES:
        msg = (
            f"{type(noise_dist).__name__} is not a registered elementwise family; "
            "register it with numpyro_forecast.register_elementwise (if it is "
            "independent over time) or add a dedicated slice_time/prefix_condition "
            "dispatch (for correlated families such as MultivariateNormal)."
        )
        raise NotImplementedError(msg)
    _check_elementwise(noise_dist)


@singledispatch
def shift_loc(noise_dist: dist.Distribution, loc: Array) -> dist.Distribution:
    """Shift the location parameter of a noise distribution by ``loc``.

    This converts Pyro's ``obs = data - prediction`` idiom into an additive
    shift of the observation distribution's location: the result is
    ``noise_dist`` with ``loc`` added to its location parameter and every other
    parameter unchanged. For noise with location ``0`` the result has its
    location at ``loc``, and that location is not the mean for every family:

    - ``Normal``, ``Laplace`` and ``MultivariateNormal``: ``loc`` is the mean
      (and also the median and the mode).
    - ``StudentT``: ``loc`` is the mean when ``df > 1`` (and always the median
      and the mode); for ``df <= 1`` there is no mean.
    - ``Cauchy``: ``loc`` is the mode (and the median); there is no mean.
    - ``Gumbel``: ``loc`` is the mode; the mean is
      ``loc + np.euler_gamma * scale`` (about ``loc + 0.5772 * scale``).
    - ``AsymmetricLaplace``: ``loc`` is the mode; the mean is
      ``loc + scale * (1 / asymmetry - asymmetry)``, which is ``loc`` only for
      ``asymmetry = 1`` (the symmetric case).

    ``Independent``, ``MaskedDistribution`` and ``ExpandedDistribution``
    wrappers follow their base distribution. A truncated wrapper shifts its
    base and its bounds, because ``data - loc`` follows the truncated noise.
    An expanded noise distribution is rebuilt at the broadcast of its expanded
    batch shape and the shifted base batch shape. When the predictor must be
    the mean of a ``Gumbel`` or ``AsymmetricLaplace`` observation, center the
    noise yourself, for example
    ``dist.Gumbel(-np.euler_gamma * scale, scale)`` or
    ``dist.AsymmetricLaplace(scale * (asymmetry - 1 / asymmetry), scale, asymmetry)``.

    A ``MultivariateNormal`` over time is noise correlated across the time
    steps of one series (``obs == 1``): a ``(*batch, time)`` location such as
    ``jnp.zeros(h.duration)`` with a ``(*batch, time, time)`` covariance.
    Shifted by a predictor with the observation axis, ``(*batch, time, 1)`` as
    `~~numpyro_forecast.models.predict()` supplies it, the result is the same
    Gaussian with event shape ``(time, 1)``: ``log_prob`` of
    ``(*batch, time, 1)`` data is the joint density over time, one value per
    series, and draws keep the observation axis. The series of a panel go in
    the batch, ``(series, time, 1)``, and a size-1 time axis, ``(*batch, 1, 1)``,
    shifts every time step by the same value. A ``(*batch, time)`` predictor,
    with no more axes than the noise location, keeps the ``(time,)`` event. A link
    callable for `~~numpyro_forecast.models.predict()` gets the
    ``(time, 1)`` event with
    ``lambda mu: shift_loc(dist.MultivariateNormal(jnp.zeros(h.duration), cov), mu)``.

    A ``MultivariateNormal`` across the series of a panel, with the
    observation axis as its event (independent over time), is read as the
    ``(*batch, time)`` layout above with the series as time, for example the
    noise ``dist.MultivariateNormal(jnp.zeros((h.duration, n)), cov)`` with a
    ``(duration, n)`` predictor. `slice_time()` and `prefix_condition()` then
    slice the series: forecasting fails with a broadcasting error, or with a
    forecast of the wrong shape when the panel has as many series as time
    steps. `~~numpyro_forecast.models.predict()` scores it in training but
    raises `~~numpyro_forecast.exceptions.MVNLayoutError` when it forecasts.

    Parameters
    ----------
    noise_dist
        A location-family noise distribution, usually with location ``0``.
    loc
        The deterministic predictor to add to the distribution's location.

    Returns
    -------
    dist.Distribution
        The same family with its location shifted by ``loc`` (the mean or the
        mode, depending on the family, see above). For a ``MultivariateNormal``
        and a ``(*batch, time, 1)`` predictor, a distribution with event shape
        ``(time, 1)``: its ``mean`` and ``variance`` have the observation axis,
        and its ``base_dist`` is the shifted ``MultivariateNormal`` (``loc``,
        ``covariance_matrix``, ``entropy()``).

    Raises
    ------
    NotImplementedError
        If ``noise_dist`` is of an unsupported type.
    MVNLayoutError
        If ``noise_dist`` is a ``MultivariateNormal`` and its location or
        ``loc`` matches neither layout above, for example a ``(time, obs)``
        predictor with ``obs > 1``.
    """
    msg = f"shift_loc() does not support {type(noise_dist).__name__}"
    raise NotImplementedError(msg)


def _shift_loc_elementwise(noise_dist: dist.Distribution, loc: Array) -> dist.Distribution:
    """Rebuild ``type(noise_dist)`` with ``loc`` shifted, other parameters unchanged.

    Shared implementation for the location-family ``shift_loc`` registrations: the
    family's constructor parameters are read back from ``arg_constraints`` (each a
    distribution attribute), the ``loc`` parameter is shifted by ``loc``, and the
    distribution is reconstructed. It is registered only for the explicit families
    in `_SHIFT_LOC_FAMILIES`, so the generic ``shift_loc`` keeps refusing
    unknown families.
    """
    kwargs = {name: getattr(noise_dist, name) for name in type(noise_dist).arg_constraints}
    kwargs["loc"] = jnp.asarray(kwargs["loc"]) + loc
    return type(noise_dist)(**kwargs)


_SHIFT_LOC_FAMILIES: tuple[type[dist.Distribution], ...] = (
    dist.Normal,
    dist.StudentT,
    dist.Laplace,
    dist.Cauchy,
    dist.Gumbel,
    dist.AsymmetricLaplace,
)
"""Location-scale families that share `_shift_loc_elementwise()`."""

for _family in _SHIFT_LOC_FAMILIES:
    shift_loc.register(_family, _shift_loc_elementwise)


@shift_loc.register
def _(noise_dist: dist.Independent, loc: Array) -> dist.Distribution:
    base = shift_loc(noise_dist.base_dist, loc)
    return dist.Independent(base, noise_dist.reinterpreted_batch_ndims)


@shift_loc.register
def _(noise_dist: dist.MaskedDistribution, loc: Array) -> dist.Distribution:
    base = shift_loc(noise_dist.base_dist, loc)
    return dist.MaskedDistribution(base, noise_dist._mask)


@shift_loc.register
def _(noise_dist: dist.ExpandedDistribution, loc: Array) -> dist.Distribution:
    base = shift_loc(noise_dist.base_dist, loc)
    batch = jnp.broadcast_shapes(noise_dist.batch_shape, base.batch_shape)
    return base.expand(batch)


@singledispatch
def slice_time(noise_dist: dist.Distribution, index: slice) -> dist.Distribution:
    """Slice an elementwise distribution along the time axis ``-2``.

    The default implementation handles registered elementwise families (empty
    ``event_shape``, ``batch_shape`` ending in ``(time, obs)``; e.g. ``Normal``,
    ``StudentT``, ``Poisson``) by slicing each broadcast parameter. Truncated
    and masked wrappers slice their base and their broadcast bounds or mask.
    An ``ExpandedDistribution`` slices its base only when the base has a
    non-broadcast time axis, then rebuilds the requested sliced batch shape.
    Correlated families register a dedicated dispatch instead: a ``MultivariateNormal``
    over time slices its time axis and keeps its layout, so the event
    ``(time, 1)`` returned by `shift_loc()` stays ``(steps, 1)`` and a bare
    ``(time,)`` event stays ``(steps,)``. Every ``MultivariateNormal`` event is
    read as time, so one across the series of a panel gets its series sliced
    (see `shift_loc()`).

    Parameters
    ----------
    noise_dist
        The distribution to slice.
    index
        A ``slice`` applied to the time axis ``-2`` of the batch shape.

    Returns
    -------
    dist.Distribution
        The same distribution family restricted to the selected time steps.

    Raises
    ------
    NotImplementedError
        If ``noise_dist`` is not a registered elementwise family (and has no
        dedicated dispatch).
    """
    _require_elementwise(noise_dist)
    batch = noise_dist.batch_shape
    params: dict[str, Any] = {
        name: jnp.broadcast_to(getattr(noise_dist, name), batch)[..., index, :]
        for name in type(noise_dist).arg_constraints
    }
    return type(noise_dist)(**params)


@slice_time.register
def _(noise_dist: dist.Independent, index: slice) -> dist.Distribution:
    base = slice_time(noise_dist.base_dist, index)
    return dist.Independent(base, noise_dist.reinterpreted_batch_ndims)


def _slice_batch_value(value: ArrayLike, batch: tuple[int, ...], index: slice) -> Array | bool:
    """Broadcast a wrapper parameter to ``batch`` and slice its time axis."""
    if isinstance(value, bool):
        return value
    return jnp.broadcast_to(value, batch)[..., index, :]


_Truncated = (
    dist.LeftTruncatedDistribution
    | dist.RightTruncatedDistribution
    | dist.TwoSidedTruncatedDistribution
)
"""Truncation wrappers that share time-axis surgery."""


def _truncated_base(noise_dist: _Truncated) -> dist.Distribution:
    """Return the base of a truncated wrapper rebuilt at the wrapper's batch shape.

    The truncated constructors broadcast the bounds but keep the base as
    passed, so a base with a smaller batch shape (``TruncatedNormal(0.0, 1.0,
    low=mu)``) gets its parameters broadcast to the wrapper's batch shape
    before its time axis is sliced. The base must be a registered elementwise
    family.
    """
    base = noise_dist.base_dist
    _require_elementwise(base)
    batch = noise_dist.batch_shape
    params: dict[str, Any] = {
        name: jnp.broadcast_to(getattr(base, name), batch) for name in type(base).arg_constraints
    }
    return type(base)(**params)


def _slice_truncated(noise_dist: _Truncated, index: slice) -> dist.Distribution:
    """Slice a truncated distribution's base and broadcast bounds."""
    base: Any = slice_time(_truncated_base(noise_dist), index)
    bounds: dict[str, Any] = {
        name: _slice_batch_value(getattr(noise_dist, name), noise_dist.batch_shape, index)
        for name in type(noise_dist).arg_constraints
    }
    return type(noise_dist)(base, **bounds)


def _shift_truncated(noise_dist: _Truncated, loc: Array) -> dist.Distribution:
    """Shift a truncated distribution's base and its bounds by ``loc``.

    For truncated noise, ``data - loc`` follows ``noise_dist``, so ``data``
    follows the base shifted by ``loc`` and truncated at the shifted bounds.
    """
    base: Any = shift_loc(noise_dist.base_dist, loc)
    bounds: dict[str, Any] = {
        name: jnp.asarray(getattr(noise_dist, name)) + loc
        for name in type(noise_dist).arg_constraints
    }
    return type(noise_dist)(base, **bounds)


shift_loc.register(_Truncated, _shift_truncated)
slice_time.register(_Truncated, _slice_truncated)


def _require_masked_time_axis(noise_dist: dist.MaskedDistribution) -> None:
    """Raise unless the masked base has an empty event shape and time at batch axis ``-2``."""
    if len(noise_dist.batch_shape) < 2 or noise_dist.base_dist.event_shape != ():
        msg = (
            "MaskedDistribution time-axis surgery requires a base with an empty "
            "event shape and time at batch axis -2; an event-shaped base (for "
            "example a MultivariateNormal) is not supported."
        )
        raise NotImplementedError(msg)


@slice_time.register
def _(noise_dist: dist.MaskedDistribution, index: slice) -> dist.Distribution:
    _require_masked_time_axis(noise_dist)
    base = slice_time(noise_dist.base_dist, index)
    mask = _slice_batch_value(noise_dist._mask, noise_dist.batch_shape, index)
    return dist.MaskedDistribution(base, mask)


def _expanded_base_has_time_axis(noise_dist: dist.ExpandedDistribution) -> bool:
    """Return whether the left-padded base batch has a non-broadcast time axis.

    The expanded batch must have time at axis ``-2`` and the base an empty
    event shape (an ``ExpandedDistribution`` has the event shape of its base,
    through any wrapper). A base without a time axis is reused unchanged, which
    is valid for any such family: expanding it gives independent copies over
    time. A base with a time axis is sliced through its own `slice_time()`
    dispatch.
    """
    if noise_dist.event_shape != () or len(noise_dist.batch_shape) < 2:
        msg = (
            f"an ExpandedDistribution of {type(noise_dist.base_dist).__name__} with batch "
            f"shape {noise_dist.batch_shape} and event shape {noise_dist.event_shape} is not "
            "supported: time-axis surgery needs an empty event shape and time at batch axis "
            "-2; give the base its batch axes instead of expanding it."
        )
        raise NotImplementedError(msg)
    padding = len(noise_dist.batch_shape) - len(noise_dist.base_dist.batch_shape)
    base_batch = (1,) * padding + noise_dist.base_dist.batch_shape
    return base_batch[-2] > 1


def _expanded_batch_slice(noise_dist: dist.ExpandedDistribution, index: slice) -> tuple[int, ...]:
    """Return the expanded batch shape after slicing its time axis."""
    batch = list(noise_dist.batch_shape)
    batch[-2] = len(range(*index.indices(batch[-2])))
    return tuple(batch)


@slice_time.register
def _(noise_dist: dist.ExpandedDistribution, index: slice) -> dist.Distribution:
    base = (
        slice_time(noise_dist.base_dist, index)
        if _expanded_base_has_time_axis(noise_dist)
        else noise_dist.base_dist
    )
    return base.expand(_expanded_batch_slice(noise_dist, index))


@singledispatch
def prefix_condition(noise_dist: dist.Distribution, data: Array) -> dist.Distribution:
    """Condition a ``(t+f)``-length distribution on a ``t``-length data prefix.

    For independent-over-time noise (the elementwise default) the conditional
    reduces to the forecast-horizon marginal, i.e. a time slice ``[t:]``. Only
    registered elementwise families take this path; correlated families (e.g.
    ``MultivariateNormal``) need a dedicated dispatch implementing a genuine
    Gaussian conditional, which is checked here rather than silently reduced to
    a slice (the R1 fix). An ``Independent`` wrapper (e.g. from ``.to_event(1)``)
    conditions its base distribution and keeps its ``reinterpreted_batch_ndims``.
    Truncated, masked and expanded wrappers accept only a base with an empty
    event shape (and raise otherwise), so their conditional is the horizon
    marginal, the ``[t:]`` slice of `slice_time()`.
    A ``MultivariateNormal`` over time keeps its layout: the event ``(time, 1)``
    returned by `shift_loc()` gives a conditional with event ``(f, 1)``, and a
    bare ``(time,)`` event gives ``(f,)``. Its conditional factors the full
    covariance once, after adding
    $10^{-6}$ (float32) or $10^{-8}$ (float64) times the variance of each time
    step to the diagonal. The jitter is relative, so the result does not depend
    on the scale of the covariance, overall or per time step, but it still
    inflates a forecast variance that is far below the marginal variance: for a
    smooth kernel, the jitter rather than the kernel can set the one-step
    forecast variance. Every ``MultivariateNormal`` event is read as time, so
    one across the series of a panel is not supported (see `shift_loc()`).

    Parameters
    ----------
    noise_dist
        The observation distribution over the full horizon ``(*batch, t+f, obs)``.
    data
        The observed prefix with shape ``(*batch, t, obs)``.

    Returns
    -------
    dist.Distribution
        The forecast-horizon distribution over ``(*batch, f, obs)``.

    Raises
    ------
    ValueError
        If the data prefix has more time steps than the distribution.
    NotImplementedError
        If ``noise_dist`` (or the base of an ``Independent`` wrapper) is not a
        registered elementwise family (and has no dedicated dispatch).
    """
    _require_elementwise(noise_dist)
    return _prefix_by_slice(noise_dist, data)


@prefix_condition.register
def _(noise_dist: dist.Independent, data: Array) -> dist.Distribution:
    base = prefix_condition(noise_dist.base_dist, data)
    return dist.Independent(base, noise_dist.reinterpreted_batch_ndims)


def _require_prefix_length(data: Array, time_steps: int) -> None:
    """Require the data prefix to fit within ``time_steps``."""
    prefix_steps = data.shape[-2]
    if prefix_steps > time_steps:
        msg = (
            f"prefix_condition got a data prefix of {prefix_steps} time steps, longer than "
            f"the {time_steps} time steps of the distribution"
        )
        raise ValueError(msg)


def _prefix_by_slice(noise_dist: dist.Distribution, data: Array) -> dist.Distribution:
    """Condition an elementwise distribution on a data prefix: the ``[t:]`` slice.

    A registered elementwise family and the truncated, masked and expanded
    wrappers (whose `slice_time()` dispatches admit only bases with an empty
    event shape) have independent cells, so the conditional on the prefix is
    the horizon marginal.
    """
    # Slice first so the wrapper checks of `slice_time()` raise before the length check.
    future = slice_time(noise_dist, slice(data.shape[-2], None))
    # A successful slice indexes batch axis -2, so that axis exists.
    _require_prefix_length(data, noise_dist.batch_shape[-2])
    return future


prefix_condition.register(
    _Truncated | dist.MaskedDistribution | dist.ExpandedDistribution, _prefix_by_slice
)


def _mvn_time_params(
    noise_dist: dist.MultivariateNormal,
) -> tuple[Array, Array]:
    """Return ``(loc, cov)`` with ``loc`` shaped ``(*batch, time)``.

    The number of time steps is read from the covariance matrix
    (``cov.shape[-1]``), which is unambiguous, rather than guessed from ``loc``.
    Supported ``loc`` layouts:

    - ``(*batch, time, 1)`` -- the trailing singleton is squeezed (checked
      first, so the rule holds even when ``time == 1``).
    - ``(*batch, time)`` -- returned unchanged.

    The remaining ``time == 1`` tie -- a 2-d ``(*batch, 1)`` -- is resolved as
    "the trailing axis is time" (kept unchanged), pinned by
    ``test_mvn_time_params_time_one_tiebreak``. The resolved loc batch must
    broadcast against the cov batch, so a mismatched construction fails here
    rather than deep in ``solve_triangular``.

    Raises
    ------
    MVNLayoutError
        If ``loc`` is 0-d, its trailing axes match neither layout, or its batch
        shape does not broadcast against the covariance batch shape.
    """
    loc = jnp.asarray(noise_dist.loc)
    cov = jnp.asarray(noise_dist.covariance_matrix)
    time = cov.shape[-1]
    if loc.ndim == 0:
        raise MVNLayoutError()
    if loc.ndim >= 2 and loc.shape[-1] == 1 and loc.shape[-2] == time:
        resolved = loc[..., 0]  # (*batch, time, 1) -> (*batch, time)
    elif loc.shape[-1] == time:
        resolved = loc
    else:
        raise MVNLayoutError()
    try:
        jnp.broadcast_shapes(resolved.shape[:-1], cov.shape[:-2])
    except ValueError as err:
        raise MVNLayoutError() from err
    return resolved, cov


def _mvn_relative_jitter(dtype: DTypeLike) -> float:
    """Jitter added to each MVN variance, relative to that variance, for a float ``dtype``.

    ``1e-6`` for a 32-bit float and ``1e-8`` for a 64-bit one (the convention of
    GPyTorch): a smooth kernel is singular to working precision in both, and the
    smaller float64 jitter keeps the error of a long random walk's forecast
    variance near ``2e-5`` instead of ``2e-3``. An integer ``dtype`` resolves to
    the float that ``jnp.linalg.cholesky`` promotes it to.
    """
    return 1e-8 if jnp.finfo(jnp.result_type(dtype, float)).bits >= 64 else 1e-6


def _mvn_prefix_condition(loc: Array, cov: Array, data: Array) -> dist.MultivariateNormal:
    """Gaussian conditional of an MVN over time given a prefix observation.

    With the lower Cholesky factor ``L`` of the full covariance split into the
    prefix (``p``) and future (``f``) blocks, the conditional mean is
    ``loc_f + L_fp @ solve(L_pp, x - loc_p)`` and the conditional covariance is
    ``L_ff @ L_ff.T``. This needs one factorization and never forms the Schur
    complement by subtraction, so the result stays positive definite. Before the
    factorization each variance grows by the factor ``1 + _mvn_relative_jitter()``
    (the jitter of the correlation matrix), so the conditional is invariant to
    the scale of each time step and a covariance that is positive semidefinite
    to working precision still factors. A step with zero variance gets the
    jitter of the mean variance, and an all-zero covariance the jitter of a unit
    variance, so a zero noise scale gives a finite forecast at the mean whose
    standard deviation is the square root of the jitter (``1e-3`` in float32).
    """
    t = data.shape[-2]
    _require_prefix_length(data, cov.shape[-1])
    variance = jnp.diagonal(cov, axis1=-2, axis2=-1)
    mean_variance = jnp.mean(variance, axis=-1, keepdims=True)
    reference = jnp.where(variance > 0, variance, jnp.where(mean_variance > 0, mean_variance, 1.0))
    eye = jnp.eye(cov.shape[-1], dtype=cov.dtype)
    jitter = _mvn_relative_jitter(cov.dtype)
    scale_tril = jnp.linalg.cholesky(cov + jitter * reference[..., None] * eye)
    diff = (data[..., 0] - loc[..., :t])[..., None]
    chol_pp = scale_tril[..., :t, :t]
    batch = jnp.broadcast_shapes(chol_pp.shape[:-2], diff.shape[:-2])
    white = jax.scipy.linalg.solve_triangular(
        jnp.broadcast_to(chol_pp, (*batch, t, t)),
        jnp.broadcast_to(diff, (*batch, t, 1)),
        lower=True,
    )
    cond_mean = loc[..., t:] + (scale_tril[..., t:, :t] @ white)[..., 0]
    return dist.MultivariateNormal(loc=cond_mean, scale_tril=scale_tril[..., t:, t:])


class _MVNWithObsAxis(dist.TransformedDistribution):
    """A ``MultivariateNormal`` over time with a trailing size-1 observation axis.

    The package layout puts time at axis ``-2`` and the observation axis at
    ``-1``, while a ``MultivariateNormal`` over time has event shape
    ``(time,)``. This wrapper reshapes the event to ``(time, 1)``, so
    ``log_prob`` of ``(*batch, time, 1)`` data is the joint density over time
    (one value per batch cell) and draws keep the observation axis.
    `shift_loc()` returns it for a predictor with the observation axis, and
    `slice_time()` and `prefix_condition()` keep it. The wrapped distribution
    is ``mvn`` (also ``base_dist``); ``mean`` and ``variance`` are its moments
    with the observation axis restored.
    """

    def __init__(self, mvn: dist.MultivariateNormal) -> None:
        time = mvn.event_shape[-1]
        super().__init__(mvn, ReshapeTransform((time, 1), (time,)))

    @property
    def mvn(self) -> dist.MultivariateNormal:
        """The wrapped ``MultivariateNormal``, with event shape ``(time,)``."""
        # The reshape keeps the base batch and event rank, so numpyro stores the
        # MVN itself as ``base_dist`` (no ``expand`` or ``to_event`` wrapper).
        return cast("dist.MultivariateNormal", self.base_dist)

    @property
    def mean(self) -> Array:
        """The mean, shape ``(*batch, time, 1)``."""
        return jnp.asarray(self.mvn.mean)[..., None]

    @property
    def variance(self) -> Array:
        """The marginal variance of each time step, shape ``(*batch, time, 1)``."""
        return jnp.asarray(self.mvn.variance)[..., None]


def _mvn_shift(
    noise_dist: dist.MultivariateNormal, loc: Array
) -> tuple[dist.MultivariateNormal, bool]:
    """Add ``loc`` to the mean of an MVN over time and return if ``loc`` has the obs axis.

    A ``loc`` with a trailing size-1 observation axis, ``(*batch, time, 1)``
    (time may broadcast from size 1), is added along time and its batch axes
    broadcast against the noise batch. A scalar or a ``(*batch, time)`` ``loc``
    with no more axes than the noise location is added as is: the axis limit
    keeps a ``(time, obs)`` predictor with ``obs > 1`` from being read as a
    batch of series that share the time correlation.
    """
    base_loc, cov = _mvn_time_params(noise_dist)
    time = cov.shape[-1]
    if loc.ndim >= 2 and loc.shape[-1] == 1 and loc.shape[-2] in (1, time):
        return dist.MultivariateNormal(loc=base_loc + loc[..., 0], covariance_matrix=cov), True
    if loc.ndim == 0 or (loc.shape[-1] == time and loc.ndim <= base_loc.ndim):
        return dist.MultivariateNormal(loc=base_loc + loc, covariance_matrix=cov), False
    raise MVNLayoutError()


def _mvn_slice_time(noise_dist: dist.MultivariateNormal, index: slice) -> dist.MultivariateNormal:
    """Restrict an MVN over time to the time steps selected by ``index``."""
    base_loc, cov = _mvn_time_params(noise_dist)
    new_cov = cov[..., index, :][..., :, index]
    return dist.MultivariateNormal(loc=base_loc[..., index], covariance_matrix=new_cov)


@shift_loc.register
def _(noise_dist: dist.MultivariateNormal, loc: Array) -> dist.Distribution:
    shifted, obs_axis = _mvn_shift(noise_dist, loc)
    return _MVNWithObsAxis(shifted) if obs_axis else shifted


@shift_loc.register
def _(noise_dist: _MVNWithObsAxis, loc: Array) -> dist.Distribution:
    shifted, _ = _mvn_shift(noise_dist.mvn, loc)
    return _MVNWithObsAxis(shifted)


@slice_time.register
def _(noise_dist: dist.MultivariateNormal, index: slice) -> dist.Distribution:
    return _mvn_slice_time(noise_dist, index)


@slice_time.register
def _(noise_dist: _MVNWithObsAxis, index: slice) -> dist.Distribution:
    return _MVNWithObsAxis(_mvn_slice_time(noise_dist.mvn, index))


@prefix_condition.register
def _(noise_dist: dist.MultivariateNormal, data: Array) -> dist.Distribution:
    base_loc, cov = _mvn_time_params(noise_dist)
    return _mvn_prefix_condition(base_loc, cov, data)


@prefix_condition.register
def _(noise_dist: _MVNWithObsAxis, data: Array) -> dist.Distribution:
    base_loc, cov = _mvn_time_params(noise_dist.mvn)
    return _MVNWithObsAxis(_mvn_prefix_condition(base_loc, cov, data))


def cell_log_prob(fn: dist.Distribution, value: Array) -> Array:
    """Return the log density of each cell of ``value`` under the family of ``fn``.

    The per-cell reader of
    `~~numpyro_forecast.predictive.forecast_log_density()`: ``fn`` is the
    distribution of the ``"obs_future"`` site of one model call and ``value``
    the realized values. ``dist.Independent``, ``dist.ExpandedDistribution`` and
    ``dist.MaskedDistribution`` wrappers are removed first, so
    ``Normal(...).to_event(1)``, a site inside a plate and a masked site give
    the values of the family they wrap. A mask is a wrapper like the others:
    the forecast is a draw of the unmasked family, so the density of a realized
    value does not depend on the mask.

    - A family with an empty event shape returns its ``log_prob(value)``.
    - A ``MultivariateNormal`` or ``LowRankMultivariateNormal`` (an event over
      the series) and the time-correlated normal of
      `~~numpyro_forecast.models.predict()` (an event over time)
      return the log density of the normal marginal of each cell, a normal with
      the mean and the variance of the cell. The correlation between the cells
      is not scored.
    - Any other family with an event raises, because it has no per-cell
      density that this function knows.

    Models with different observation families therefore return the same
    shape. A value outside the support of the family gives ``-inf``, also
    after ``numpyro.enable_validation(False)``, where ``log_prob`` alone
    returns a finite value or NaN there.

    Parameters
    ----------
    fn
        The distribution of a site with shape ``(*batch, future, obs)``.
    value
        The values to score, shape ``(*batch, future, obs)``, with the dtype
        that the family expects (integers for a count family).

    Returns
    -------
    Array
        The log density of each cell, with the shape of ``value``.

    Raises
    ------
    ValueError
        If the family of ``fn`` has an event and is not a normal family
        (``MultivariateNormal`` or ``LowRankMultivariateNormal``).
    """
    family = fn
    while isinstance(
        family, dist.Independent | dist.ExpandedDistribution | dist.MaskedDistribution
    ):
        family = family.base_dist
    if isinstance(
        family, dist.MultivariateNormal | dist.LowRankMultivariateNormal | _MVNWithObsAxis
    ):
        family = dist.Normal(family.mean, jnp.sqrt(family.variance))
    elif family.event_shape:
        msg = (
            f"cell_log_prob() has no log density per cell for {type(family).__name__} with "
            f"event shape {tuple(family.event_shape)}. It supports a family with an empty "
            "event shape (also inside Independent, ExpandedDistribution and "
            "MaskedDistribution wrappers) and a MultivariateNormal or "
            "LowRankMultivariateNormal, whose cells have normal marginals. Use an "
            "elementwise observation family, or stack from the forecast draws."
        )
        raise ValueError(msg)
    # numpyro's annotation reaches ty as ``Constraint | None``; no distribution sets None.
    support = family.support
    inside = True if support is None else support(value)
    return jnp.broadcast_to(jnp.where(inside, family.log_prob(value), -jnp.inf), jnp.shape(value))


register_elementwise(dist.Normal)
register_elementwise(dist.StudentT)
register_elementwise(dist.Laplace)
register_elementwise(dist.Cauchy)
register_elementwise(dist.AsymmetricLaplace)
register_elementwise(dist.Gumbel)
register_elementwise(dist.Poisson)
register_elementwise(dist.NegativeBinomial2)
register_elementwise(dist.BernoulliLogits)
register_elementwise(dist.BernoulliProbs)
register_elementwise(dist.BinomialLogits)
register_elementwise(dist.BinomialProbs)
register_elementwise(dist.GammaPoisson)
register_elementwise(dist.ZeroInflatedPoisson)
register_elementwise(dist.Gamma)
register_elementwise(dist.LogNormal)
