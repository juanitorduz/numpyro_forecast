"""Probabilistic forecast metrics.

This module ports `pyro.ops.stats.crps_empirical()` to JAX and adds the
pinball (quantile) loss, the Winkler interval score, and a MASE metric factory.
"""

import math
from collections.abc import Sequence
from functools import partial
from typing import no_type_check

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from jaxtyping import Float, Real

from numpyro_forecast.offload import float_view
from numpyro_forecast.typing import Array, IntScalar, Metric
from numpyro_forecast.validation import normalize_by, require_pred_truth_shapes


@jax.jit
def _crps_empirical(
    pred: Float[Array, " sample *batch"],
    truth: Float[Array, " *batch"],
) -> Float[Array, " *batch"]:
    """Jitted CRPS core; the ``>= 2`` samples guard lives in `crps_empirical()`."""
    num_samples = pred.shape[0]
    pred_sorted = jnp.sort(pred, axis=0)
    diff = pred_sorted[1:] - pred_sorted[:-1]
    # Normalized rank weights (i / n) * ((n - i) / n) <= 1/4: neither the weights
    # nor the weighted sum (at most a quarter of the sample range) overflow a
    # low-precision dtype; float16 cannot hold i * (n - i) or n ** 2 from 256
    # draws (#184). The integer ranks divided by n give the default float dtype,
    # where the ranks are exact even past the float16 range, and no int32 product
    # i * (n - i) forms (it overflows to negative values once n exceeds ~46k).
    lower = jnp.arange(1, num_samples) / num_samples
    upper = jnp.arange(num_samples - 1, 0, -1) / num_samples
    weight = (
        (lower * upper).astype(pred.dtype).reshape((num_samples - 1,) + (1,) * (diff.ndim - 1))
    )
    absolute_error = jnp.abs(pred - truth).mean(axis=0)
    return absolute_error - (diff * weight).sum(axis=0)


def crps_empirical(
    pred: Real[ArrayLike, " sample *batch"],
    truth: Real[ArrayLike, " *batch"],
) -> Float[Array, " *batch"]:
    r"""Compute the empirical Continuous Ranked Probability Score (CRPS).

    The CRPS generalises the mean absolute error to probabilistic forecasts and
    is computed elementwise as

    $$
    \mathrm{CRPS}(F, y) = \mathbb{E}|X - y| - \tfrac{1}{2}\,\mathbb{E}|X - X'|,
    $$

    where $X, X'$ are independent draws from the forecast distribution
    $F$. The expectations are estimated from the forecast ``sample`` axis
    using the sorted-sample $O(n \log n)$ identity.

    Parameters
    ----------
    pred
        Forecast samples with the sample axis first, shape ``(sample, *batch)``.
        May be host-committed (e.g. draws sampled with ``device="host"``),
        regardless of whether ``truth`` is: either operand is moved to device
        memory first (`~~numpyro_forecast.offload.float_view()`). Integer
        draws (a count model) are cast to the default float dtype there; a
        floating ``pred`` keeps its dtype.
    truth
        Ground-truth values with shape ``(*batch)`` (matching ``pred`` without the sample axis).
        Integer values are cast like ``pred``.

    Returns
    -------
    Float[Array, "*batch"]
        Elementwise CRPS, one value per ``batch`` location.

    Raises
    ------
    ValueError
        If ``pred`` has no forecast samples, ``truth.shape`` is not ``pred.shape[1:]`` (see
        `~~numpyro_forecast.typing.Metric`), or ``pred`` has only 1 sample.

    References
    ----------
    Tilmann Gneiting, Adrian E. Raftery (2007). "Strictly Proper Scoring Rules,
    Prediction, and Estimation". *Journal of the American Statistical
    Association*.
    """
    require_pred_truth_shapes(pred, truth)
    pred_arr = float_view(pred)
    num_samples = pred_arr.shape[0]
    if num_samples < 2:
        msg = f"crps_empirical needs at least 2 samples, got {num_samples}"
        raise ValueError(msg)
    return _crps_empirical(pred_arr, float_view(truth))


@partial(jax.jit, static_argnames=("quantile", "rest", "order"))
def _eval_pinball(
    pred: Float[Array, " sample *batch"],
    truth: Float[Array, " *batch"],
    *,
    quantile: float,
    rest: tuple[int, ...] | None = None,
    order: tuple[int, ...] | None = None,
) -> Array:
    """Jitted pinball-loss core; `eval_pinball()` places and casts the operands."""
    estimate = jnp.quantile(pred, quantile, axis=0)
    diff = truth - estimate
    losses = jnp.maximum(quantile * diff, (quantile - 1.0) * diff)
    if rest is None:
        return losses.mean()
    return losses.mean(axis=rest).transpose(order)


def eval_pinball(
    pred: Real[ArrayLike, " sample *batch"],
    truth: Real[ArrayLike, " *batch"],
    *,
    quantile: float = 0.5,
    by: IntScalar | Sequence[IntScalar] | None = None,
) -> Array:
    r"""Mean pinball (quantile) loss of the forecast ``quantile``.

    The pinball loss for the forecast $\hat q$ of quantile $\tau$ is
    $\max(\tau (y - \hat q), (\tau - 1)(y - \hat q))$, averaged over all
    data elements (or over the axes not in ``by``). At ``quantile=0.5`` it is
    half the mean absolute error. A pure JAX kernel; with the default
    ``by=None`` it returns a 0-d array and is a
    `~~numpyro_forecast.typing.Metric`.
    ``quantile`` is static so each level specializes its own branch. ``pred``
    and ``truth`` are moved to device memory first
    (`~~numpyro_forecast.offload.float_view()`), so either (or
    both) may be host-committed, e.g. draws sampled with ``device="host"``.
    An integer operand (the draws of a count model) is cast to the default
    float dtype in the same step.

    Parameters
    ----------
    pred
        Forecast samples with the sample axis first.
    truth
        Ground-truth values (matching ``pred`` without the sample axis).
    quantile
        Target quantile in ``(0, 1)``.
    by
        Axes of ``truth`` to keep: one axis or a sequence of axes, a negative
        axis counted from the end of ``truth``. The per-cell losses are
        averaged over the other axes, so ``by=-2`` gives one loss per forecast
        step and ``by=(-3, -2)`` one loss per series and step of a
        ``(series, time, obs)`` panel. Every slice holds the same number of
        cells, so the plain mean of the ``by`` scores is the score with
        ``by=None``. A NaN cell makes only the slices that hold it NaN.
        ``by`` must be static under ``jax.jit``: bind it with
        `functools.partial()` or pass ``static_argnames="by"``. With ``by``
        set the function is not a `~~numpyro_forecast.typing.Metric`:
        `~~numpyro_forecast.evaluate.evaluate_forecast()` raises
        ``ValueError`` when it checks the result,
        `~~numpyro_forecast.evaluate.backtest()` raises it before the first
        fit for a `functools.partial()` that binds ``by``, and
        `~~numpyro_forecast.evaluate.backtest_vectorized()` raises it before
        the fit. ``None`` (default) averages over every cell.

    Returns
    -------
    Array
        The mean pinball loss: a 0-d array for ``by=None``, else one value per
        slice, with one axis per ``by`` axis in the order given (shape
        ``(truth.shape[-2],)`` for ``by=-2``).

    Raises
    ------
    ValueError
        If ``quantile`` is not strictly inside ``(0, 1)``, ``pred`` has no forecast samples, or
        ``truth.shape`` is not ``pred.shape[1:]`` (see `~~numpyro_forecast.typing.Metric`),
        or if ``by`` names no axis, an axis outside ``truth`` or the same axis twice.
    """
    require_pred_truth_shapes(pred, truth)
    if not 0.0 < quantile < 1.0:
        msg = f"quantile must be in (0, 1), got {quantile}"
        raise ValueError(msg)
    rest, order = (None, None) if by is None else normalize_by(by, np.ndim(truth))
    return _eval_pinball(
        float_view(pred), float_view(truth), quantile=quantile, rest=rest, order=order
    )


@partial(jax.jit, static_argnames=("alpha", "rest", "order"))
def _eval_interval_score(
    pred: Float[Array, " sample *batch"],
    truth: Float[Array, " *batch"],
    *,
    alpha: float,
    rest: tuple[int, ...] | None = None,
    order: tuple[int, ...] | None = None,
) -> Array:
    """Jitted interval-score core; `eval_interval_score()` places and casts the operands."""
    tail = (1.0 - alpha) / 2.0
    lo = jnp.quantile(pred, tail, axis=0)
    hi = jnp.quantile(pred, 1.0 - tail, axis=0)
    penalty = 2.0 / (1.0 - alpha)
    # A comparison with NaN is False, so a NaN truth or quantile takes the
    # penalty branch and the NaN reaches the mean. A multiply by the mask
    # (truth < lo) compiles to a select that sets a NaN cell to zero.
    below = jnp.where(truth >= lo, 0.0, penalty * (lo - truth))
    above = jnp.where(truth <= hi, 0.0, penalty * (truth - hi))
    scores = hi - lo + below + above
    if rest is None:
        return scores.mean()
    return scores.mean(axis=rest).transpose(order)


def eval_interval_score(
    pred: Real[ArrayLike, " sample *batch"],
    truth: Real[ArrayLike, " *batch"],
    *,
    alpha: float = 0.9,
    by: IntScalar | Sequence[IntScalar] | None = None,
) -> Array:
    r"""Mean Winkler interval score for the central ``alpha`` prediction interval.

    For the central ``alpha`` interval $[l, u]$ (the $(1-\alpha)/2$
    and $1-(1-\alpha)/2$ quantiles), the interval score is
    $(u - l) + \tfrac{2}{1-\alpha}\big[(l - y)\mathbf 1_{y<l} + (y - u)\mathbf 1_{y>u}\big]$,
    averaged over all data elements (or over the axes not in ``by``). It
    rewards narrow intervals and penalizes ground truth falling outside them;
    lower is better. A pure JAX kernel; with the default ``by=None`` it
    returns a 0-d array and is a `~~numpyro_forecast.typing.Metric`.
    ``pred`` and ``truth`` are moved to device memory first
    (`~~numpyro_forecast.offload.float_view()`), so either (or
    both) may be host-committed, e.g. draws sampled with ``device="host"``.
    An integer operand (the draws of a count model) is cast to the default
    float dtype in the same step.

    Parameters
    ----------
    pred
        Forecast samples with the sample axis first.
    truth
        Ground-truth values (matching ``pred`` without the sample axis).
    alpha
        Nominal interval level in ``(0, 1)``.
    by
        Axes of ``truth`` to keep: one axis or a sequence of axes, a negative
        axis counted from the end of ``truth``. The per-cell scores are
        averaged over the other axes, so ``by=-2`` gives one score per
        forecast step and ``by=(-3, -2)`` one score per series and step of a
        ``(series, time, obs)`` panel. Every slice holds the same number of
        cells, so the plain mean of the ``by`` scores is the score with
        ``by=None``. A NaN cell makes only the slices that hold it NaN.
        ``by`` must be static under ``jax.jit``: bind it with
        `functools.partial()` or pass ``static_argnames="by"``. With ``by``
        set the function is not a `~~numpyro_forecast.typing.Metric`:
        `~~numpyro_forecast.evaluate.evaluate_forecast()` raises
        ``ValueError`` when it checks the result,
        `~~numpyro_forecast.evaluate.backtest()` raises it before the first
        fit for a `functools.partial()` that binds ``by``, and
        `~~numpyro_forecast.evaluate.backtest_vectorized()` raises it before
        the fit. ``None`` (default) averages over every cell.

    Returns
    -------
    Array
        The mean interval score: a 0-d array for ``by=None``, else one value
        per slice, with one axis per ``by`` axis in the order given (shape
        ``(truth.shape[-2],)`` for ``by=-2``). NaN when a ``truth`` value or a
        forecast draw is NaN (see `~~numpyro_forecast.evaluate.DEFAULT_METRICS`).

    Raises
    ------
    ValueError
        If ``alpha`` is not strictly inside ``(0, 1)``, ``pred`` has no forecast samples, or
        ``truth.shape`` is not ``pred.shape[1:]`` (see `~~numpyro_forecast.typing.Metric`),
        or if ``by`` names no axis, an axis outside ``truth`` or the same axis twice.
    """
    require_pred_truth_shapes(pred, truth)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must be in (0, 1), got {alpha}"
        raise ValueError(msg)
    rest, order = (None, None) if by is None else normalize_by(by, np.ndim(truth))
    return _eval_interval_score(
        float_view(pred), float_view(truth), alpha=alpha, rest=rest, order=order
    )


@partial(jax.jit, static_argnames=("rest", "order"))
def _mase(
    pred: Float[Array, " sample *batch"],
    truth: Float[Array, " *batch"],
    scale: Float[Array, " *scale"],
    *,
    rest: tuple[int, ...] | None = None,
    order: tuple[int, ...] | None = None,
) -> Array:
    """Jitted MASE core; the `make_mase()` closure places and casts the operands."""
    errors = jnp.abs(jnp.median(pred, axis=0) - truth)
    if rest is None:
        return errors.mean() / scale
    mae = errors.mean(axis=rest).transpose(order)
    # The slice scales are not weak-typed like the pooled one: keep the dtype of pred.
    return mae / scale.astype(mae.dtype)


def make_mase(
    train_data: Real[ArrayLike, " *batch time obs_dim"],
    *,
    seasonality: int = 1,
    by: IntScalar | Sequence[IntScalar] | None = None,
) -> Metric:
    """Build a Mean Absolute Scaled Error metric scaled by ``train_data``.

    MASE divides the forecast MAE (using the sample median as point estimate) by
    the in-sample MAE of the seasonal-naive forecast on ``train_data``,
    ``mean(|y_t - y_{t-seasonality}|)``. A pair with a NaN value (a missing
    observation) is left out of this mean, as R's `forecast::accuracy()` does
    ([source](https://github.com/robjhyndman/forecast/blob/master/R/errors.R)), so a
    training window with a gap still gets a scale. The scale is computed once
    at factory time; the returned metric takes ``(pred, truth)``, and with the
    default ``by=None`` it returns a 0-d array and is a
    `~~numpyro_forecast.typing.Metric`. ``train_data`` and the returned
    metric's ``pred``/``truth`` are all moved to device memory first
    (`~~numpyro_forecast.offload.float_view()`), so any of
    them may be host-committed, e.g. draws sampled with ``device="host"``.
    Integer counts are cast to the default float dtype in the same step, so
    the seasonal-naive differences of ``train_data`` are computed in floating
    point: in the integer dtype a ``uint8`` difference wraps and the ``abs`` of
    the ``int16`` minimum stays negative.

    Parameters
    ----------
    train_data
        Training data with time at axis ``-2``; leading batch axes are allowed
        and the seasonal-naive scale is averaged over all axes. Integer counts
        are accepted.
    seasonality
        Seasonal period (``>= 1``); ``1`` is the random-walk naive baseline.
    by
        Axes of ``truth`` to keep, bound when the metric is built: one axis or
        a sequence of axes, a negative axis counted from the end. It is
        checked against the axes of ``train_data``, which ``truth`` must have.
        With ``by`` set, each slice gets its own seasonal-naive scale: the sum
        of ``|y_t - y_{t-seasonality}|`` over the count of observed pairs
        (both values non-NaN), with the sum and the count taken over the time
        axis and over every axis not in ``by``. The scale never keeps the time
        axis: ``by=-2`` alone uses the pooled scale, and ``by=(-2, -3)`` uses
        one scale per series for every step. A slice whose scale is zero (a
        constant series) or that has no observed pair gives NaN; it does not
        raise. The value of a slice is the mean of ``|median(pred) - truth|``
        over the axes not in ``by``, divided by the scale of the slice. The
        plain mean of the ``by`` scores is the score with ``by=None`` for
        ``by=-2`` only, because other slices have their own scales. Two
        warnings:

        - on intermittent demand many series have a zero scale, so average
          the ``by`` scores with `numpy.nanmean()`;
        - a step profile with one scale per series is the mean over the
          series axis ``a`` of ``by=(-2, a)`` (``-3`` for a
          ``(series, time, obs)`` panel, ``-1`` when the series are the
          columns), not ``by=-2``, which divides every series by the pooled
          scale.

        With ``by`` set the metric is not a `~~numpyro_forecast.typing.Metric`:
        the drivers raise ``ValueError`` when they check its result (see
        `~~numpyro_forecast.evaluate.eval_mae()` for the other ``by`` rules).
        ``None`` (default) uses one pooled scale and returns a 0-d array.

    Returns
    -------
    Metric
        A ``(pred, truth)`` callable computing MASE: a 0-d array for
        ``by=None``, else one value per slice, with one axis per ``by`` axis
        in the order given; in the floating dtype of ``pred`` either way. It
        raises ``ValueError`` if ``pred`` has no forecast samples or
        ``truth.shape`` is not ``pred.shape[1:]`` (see
        `~~numpyro_forecast.typing.Metric`), and, with ``by`` set, unless
        ``truth`` has as many axes as ``train_data`` and the length of
        ``train_data`` on every ``by`` axis other than the time axis.

    Raises
    ------
    ValueError
        If ``seasonality < 1``, ``train_data`` is not longer than
        ``seasonality`` along the time axis, the seasonal-naive scale is not finite
        (a pair of non-NaN values ``seasonality`` steps apart holds inf, no such pair
        exists, or the seasonal differences overflow the dtype of ``train_data``), or
        the scale is zero (every pair of non-NaN values ``seasonality`` steps apart is
        equal, as in a constant series; MASE is then undefined). These checks use the
        pooled scale, also with ``by`` set. Also if ``by`` names no axis, an axis
        outside ``train_data`` or the same axis twice.
    """
    if seasonality < 1:
        msg = f"seasonality must be >= 1, got {seasonality}"
        raise ValueError(msg)
    # Cast before the lag difference: integer differences wrap (#163, pymc-labs/pymc-forecast#72).
    train_arr = float_view(train_data)
    if train_arr.shape[-2] <= seasonality:
        msg = (
            f"train_data must be longer than seasonality along the time axis "
            f"(got length {train_arr.shape[-2]}, seasonality {seasonality})"
        )
        raise ValueError(msg)
    train_shape, ndim = train_arr.shape, train_arr.ndim
    rest, order = (None, None) if by is None else normalize_by(by, ndim)
    diff = train_arr[..., seasonality:, :] - train_arr[..., :-seasonality, :]
    # A pair with a NaN value is a missing observation: skip it, as R's forecast::accuracy does.
    observed = ~jnp.isnan(train_arr)
    pair_observed = observed[..., seasonality:, :] & observed[..., :-seasonality, :]
    scale = float(jnp.abs(diff).mean(where=pair_observed))
    if not math.isfinite(scale):
        msg = (
            "seasonal-naive scale is not finite: a pair of non-NaN values seasonality steps "
            "apart in train_data holds inf, no such pair exists, or the seasonal differences "
            "overflow the dtype of train_data"
        )
        raise ValueError(msg)
    if scale == 0.0:
        msg = (
            "seasonal-naive scale is zero (every pair of non-NaN values seasonality steps "
            "apart in train_data is equal, as in a constant series); MASE is undefined. Use a "
            "different metric or seasonality."
        )
        raise ValueError(msg)
    time_axis = ndim - 2
    if rest is None:
        scale_arr = jnp.asarray(scale)
        by_lengths: dict[int, int] = {}
    else:
        scale_axes = tuple(sorted({*rest, time_axis}))
        slice_scale = jnp.abs(diff).mean(axis=scale_axes, where=pair_observed, keepdims=True)
        slice_scale = slice_scale.squeeze(axis=rest).transpose(order)
        # A constant slice (zero scale) or one without an observed pair (0 / 0) scores NaN.
        scale_arr = jnp.where(slice_scale == 0.0, jnp.nan, slice_scale)
        kept = (axis for axis in range(ndim) if axis not in rest and axis != time_axis)
        by_lengths = {axis: train_shape[axis] for axis in kept}

    @no_type_check
    def mase(pred: Real[ArrayLike, " sample *batch"], truth: Real[ArrayLike, " *batch"]) -> Array:
        """MASE for one ``(pred, truth)`` pair, scaled by the enclosing ``train_data``."""
        require_pred_truth_shapes(pred, truth)
        truth_shape = np.shape(truth)
        if rest is not None and (
            len(truth_shape) != ndim
            or any(truth_shape[axis] != length for axis, length in by_lengths.items())
        ):
            msg = (
                f"truth of shape {truth_shape} does not fit a MASE built with by={by!r} on "
                f"train_data of shape {train_shape}: truth needs {ndim} axes and the length "
                "of train_data on every by axis other than the time axis"
            )
            raise ValueError(msg)
        return _mase(float_view(pred), float_view(truth), scale_arr, rest=rest, order=order)

    return mase
