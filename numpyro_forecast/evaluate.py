"""Backtesting and evaluation metrics.

This is the JAX/NumPyro port of ``pyro.contrib.forecast.evaluate``. Unlike Pyro
there is no global parameter store, so each backtest window is a pure call into
user-supplied fitting and predictive closures (see `~~numpyro_forecast.typing.ForecastFn`).
`backtest()` supports two windowing strategies, an
``"expanding"`` window (always trains from ``t0 = 0``) and a fixed-size
``"rolling"`` window (see `WindowType`), selected via ``window_type``.
"""

import copy
import inspect
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, cast, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from jax.typing import ArrayLike
from jaxtyping import Float, Int, Real
from numpyro.infer import SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoGuide
from numpyro.infer.util import compute_log_probs
from numpyro.optim import Adam

from numpyro_forecast.exceptions import BacktestWindowError, VectorizedMetricError
from numpyro_forecast.metrics import crps_empirical, eval_interval_score, eval_pinball
from numpyro_forecast.names import Site
from numpyro_forecast.offload import (
    chunk_indices,
    float_view,
    host_resident,
    leaf_view,
    oom_advice,
)
from numpyro_forecast.optional import require
from numpyro_forecast.predictive import forecast, forecast_log_density, log_predictive_density
from numpyro_forecast.typing import (
    Array,
    FitFn,
    FitForecastFn,
    FitInSampleFn,
    ForecastFn,
    ForecastModel,
    Guide,
    InSampleFn,
    IntScalar,
    LogJointTerms,
    Metric,
    ModelFactory,
    PosteriorDraws,
    PsisRecord,
    PsisWeights,
)
from numpyro_forecast.validation import (
    latent_site_shapes,
    mean_by,
    normalize_by,
    require_latent_draws,
    require_positive_num_samples,
    require_posterior_draws,
    require_pred_truth_shapes,
    require_scorable_density,
    require_time_axis,
    scalar_metric_value,
)

if TYPE_CHECKING:
    import pandas as pd
    from numpyro.optim import _NumPyroOptim


@partial(jax.jit, static_argnames=("rest", "order"))
def _eval_mae(
    pred: Float[Array, " sample *batch"],
    truth: Float[Array, " *batch"],
    *,
    rest: tuple[int, ...] | None = None,
    order: tuple[int, ...] | None = None,
) -> Array:
    """Jitted MAE core; `eval_mae()` places and casts the operands and normalizes ``by``."""
    return mean_by(jnp.abs(jnp.median(pred, axis=0) - truth), rest, order)


def eval_mae(
    pred: Real[ArrayLike, " sample *batch"],
    truth: Real[ArrayLike, " *batch"],
    *,
    by: IntScalar | Sequence[IntScalar] | None = None,
) -> Array:
    """Mean absolute error using the forecast sample median as point estimate.

    A pure JAX kernel; with the default ``by=None`` it returns a 0-d array and
    is a `~~numpyro_forecast.typing.Metric`.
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
    by
        Axes of ``truth`` to keep. The absolute errors are averaged over the
        other axes, so ``by=-2`` gives one MAE per forecast step; a NaN cell
        makes only its slices NaN. With ``by`` set the function is not a
        `~~numpyro_forecast.typing.Metric` (see there for the ``by`` rules).

    Returns
    -------
    Array
        The mean absolute error: a 0-d array for ``by=None``, else one value
        per slice, with the ``by`` axes in the order given.

    Raises
    ------
    ValueError
        If ``pred`` has no forecast samples or ``truth.shape`` is not
        ``pred.shape[1:]`` (see `~~numpyro_forecast.typing.Metric`), or if
        ``by`` names no axis, an axis outside ``truth`` or the same axis twice.
    """
    require_pred_truth_shapes(pred, truth)
    rest, order = normalize_by(by, np.ndim(truth))
    return _eval_mae(float_view(pred), float_view(truth), rest=rest, order=order)


@partial(jax.jit, static_argnames=("rest", "order"))
def _eval_rmse(
    pred: Float[Array, " sample *batch"],
    truth: Float[Array, " *batch"],
    *,
    rest: tuple[int, ...] | None = None,
    order: tuple[int, ...] | None = None,
) -> Array:
    """Jitted RMSE core; `eval_rmse()` places and casts the operands and normalizes ``by``."""
    dtype = jnp.result_type(pred, truth)
    # Form the square in at least float32: 300**2 overflows float16 although an RMSE of 300 fits.
    # finfo, not promote_types: JAX gives the 8- and 4-bit floats no implicit promotion path.
    work_dtype = dtype if jnp.finfo(dtype).bits >= 32 else jnp.float32
    error = pred.astype(work_dtype).mean(axis=0) - truth.astype(work_dtype)
    return jnp.sqrt(mean_by(jnp.square(error), rest, order)).astype(dtype)


def eval_rmse(
    pred: Real[ArrayLike, " sample *batch"],
    truth: Real[ArrayLike, " *batch"],
    *,
    by: IntScalar | Sequence[IntScalar] | None = None,
) -> Array:
    """Root mean squared error using the forecast sample mean as point estimate.

    A pure JAX kernel; with the default ``by=None`` it returns a 0-d array and
    is a `~~numpyro_forecast.typing.Metric`.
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
    by
        Axes of ``truth`` to keep. The squared errors are averaged over the
        other axes and the root is taken after the mean, so ``by=-2`` gives
        one RMSE per forecast step; a NaN cell makes only its slices NaN. With
        ``by`` set the function is not a `~~numpyro_forecast.typing.Metric`
        (see there for the ``by`` rules).

    Returns
    -------
    Array
        The root mean squared error: a 0-d array for ``by=None``, else one
        value per slice, with the ``by`` axes in the order given.

    Raises
    ------
    ValueError
        If ``pred`` has no forecast samples or ``truth.shape`` is not
        ``pred.shape[1:]`` (see `~~numpyro_forecast.typing.Metric`), or if
        ``by`` names no axis, an axis outside ``truth`` or the same axis twice.
    """
    require_pred_truth_shapes(pred, truth)
    rest, order = normalize_by(by, np.ndim(truth))
    return _eval_rmse(float_view(pred), float_view(truth), rest=rest, order=order)


_crps_cells = jax.jit(crps_empirical)
"""Jitted per-cell CRPS kernel for the chunked evaluation path."""


@partial(jax.jit, static_argnames=("rest", "order"))
def _eval_crps_single_pass(
    pred: Float[Array, " sample *batch"],
    truth: Float[Array, " *batch"],
    *,
    rest: tuple[int, ...] | None = None,
    order: tuple[int, ...] | None = None,
) -> Array:
    """Whole-panel CRPS mean as one fused kernel (the pre-chunking eval_crps graph)."""
    return mean_by(crps_empirical(pred, truth), rest, order)


def _chunked_cell_metric(
    kernel: Callable[..., Array],
    pred: "Real[Array, ' sample *batch'] | Real[np.ndarray, ' sample *batch']",
    truth: "Real[Array, ' *batch'] | Real[np.ndarray, ' *batch']",
    batch_size: int,
    mean_dtype: type[np.floating] | None = None,
    rest: tuple[int, ...] | None = None,
    order: tuple[int, ...] | None = None,
) -> Array:
    """Average a per-cell metric kernel over fixed-size cell chunks.

    The batch shape is flattened to ``n_cells`` data cells and evaluated in
    wrapped index blocks of exactly ``batch_size`` cells
    (`~~numpyro_forecast.offload.chunk_indices()`), so the
    jitted ``kernel`` compiles once; each block's per-cell values are staged on
    the host before the next block runs, bounding accelerator memory by
    ``sample * batch_size`` values plus the kernel workspace. The sample axis
    is never chunked. Inputs are normalized with
    `~~numpyro_forecast.offload.leaf_view()` so a host-committed
    panel is sliced on the host instead of raising when a device-resident
    index array gathers against it. When called directly, each block goes
    through `~~numpyro_forecast.offload.float_view()` on its way to the
    kernel, so an integer panel is cast one block at a time; inside
    `evaluate_forecast()` (and with it `backtest()`) the whole panel is cast
    once up front, before any metric runs.

    Parameters
    ----------
    kernel
        Jitted per-cell metric ``(pred_cells, truth_cells) -> values`` with
        the sample axis first on ``pred_cells``.
    pred
        Forecast samples with the sample axis first.
    truth
        Ground-truth values (matching ``pred`` without the sample axis).
    batch_size
        Number of flattened data cells per device pass.
    mean_dtype
        NumPy dtype of the host mean of the per-cell values; ``None`` (default)
        uses the dtype of the values.
    rest, order
        The ``(rest, order)`` pair of `normalize_by()`: the per-cell values
        take the shape of ``truth`` and go through `mean_by()`. ``None``
        (default) averages over every cell.

    Returns
    -------
    Array
        The mean of the per-cell metric values, as a scalar array for
        ``rest=None``, else over the ``by`` axes.
    """
    pred_view = leaf_view(pred)
    truth_view = leaf_view(truth)
    sample = pred_view.shape[0]
    pred_flat = pred_view.reshape(sample, -1)
    truth_flat = truth_view.reshape(-1)
    n_cells = truth_flat.shape[0]
    indices = chunk_indices(n_cells, batch_size)
    with oom_advice("metric evaluation", batch_size):
        chunks = [
            np.asarray(kernel(float_view(pred_flat[:, idx]), float_view(truth_flat[idx])))
            for idx in indices
        ]
    values = np.concatenate(chunks, axis=0)[:n_cells].reshape(truth_view.shape)
    return mean_by(values, rest, order, dtype=mean_dtype)


def eval_crps(
    pred: Real[ArrayLike, " sample *batch"],
    truth: Real[ArrayLike, " *batch"],
    *,
    batch_size: int | None = None,
    by: IntScalar | Sequence[IntScalar] | None = None,
) -> Array:
    """Empirical CRPS averaged over all data elements, or over the axes not in ``by``.

    A pure JAX kernel; with the default ``by=None`` it returns a 0-d array and
    is a `~~numpyro_forecast.typing.Metric`. An
    integer ``pred`` or ``truth`` (the draws of a count model) is cast to the
    default float dtype (`~~numpyro_forecast.offload.float_view()`), one
    ``batch_size`` block at a time on the chunked path.

    Parameters
    ----------
    pred
        Forecast samples with the sample axis first.
    truth
        Ground-truth values (matching ``pred`` without the sample axis).
    batch_size
        Optional number of flattened data cells (the product of the batch
        shape, e.g. time times series) evaluated on the accelerator per pass;
        the sample axis is never chunked. With host-resident inputs (e.g.
        draws sampled with ``device="host"``) this bounds accelerator memory
        by ``sample * batch_size`` values plus the CRPS sort workspace instead
        of the full panel, since both ``pred`` and ``truth`` are staged as
        NumPy views before chunking, whatever their own memory kind. Chunking
        only changes the summation order of the final mean (results are equal
        to float tolerance, not bitwise); at or above the cell count the
        single-pass path runs instead, which moves any host-committed operand
        back to device memory first
        (`~~numpyro_forecast.offload.float_view()`) so either
        ``pred`` or ``truth`` (or both) may be host-committed regardless of
        ``batch_size``. ``None`` (default) evaluates in one pass. It works
        with ``by`` too: the chunked path averages the per-cell values over
        the axes not in ``by`` on the host.
    by
        Axes of ``truth`` to keep. The per-cell CRPS values
        (`~~numpyro_forecast.metrics.crps_empirical()`) are averaged over the
        other axes, so ``by=-2`` gives one CRPS per forecast step; a NaN cell
        makes only its slices NaN. With ``by`` set the function is not a
        `~~numpyro_forecast.typing.Metric` (see there for the ``by`` rules).

    Returns
    -------
    Array
        The mean empirical CRPS: a 0-d array for ``by=None``, else one value
        per slice, with the ``by`` axes in the order given.

    Raises
    ------
    ValueError
        If ``pred`` has fewer than 2 forecast samples or ``truth.shape`` is not
        ``pred.shape[1:]`` (see `~~numpyro_forecast.typing.Metric`), or if
        ``by`` names no axis, an axis outside ``truth`` or the same axis twice.
    """
    require_pred_truth_shapes(pred, truth)
    rest, order = normalize_by(by, np.ndim(truth))
    if batch_size is None or batch_size >= np.size(truth):
        return _eval_crps_single_pass(float_view(pred), float_view(truth), rest=rest, order=order)
    return _chunked_cell_metric(
        _crps_cells,
        cast("Array | np.ndarray", pred),
        cast("Array | np.ndarray", truth),
        batch_size,
        rest=rest,
        order=order,
    )


@partial(jax.jit, static_argnames=("alpha",))
def _coverage_indicator(pred: Array, truth: Array, *, alpha: float) -> Array:
    """Per-cell coverage indicator: 1.0 inside the central ``alpha`` interval, else 0.0.

    The indicator is NaN where ``truth`` is NaN or a draw of the cell is NaN
    (which makes its quantiles NaN). float32 holds 0, 1 and NaN exactly, and
    its mean equals the mean of the boolean indicator, also with x64 on.
    `eval_coverage()` averages the chunked path in float64 on the host, so the
    count stays exact beyond the 2**24 cells a float32 sum can count.
    """
    tail = (1.0 - alpha) / 2.0
    lo = jnp.quantile(pred, tail, axis=0)
    hi = jnp.quantile(pred, 1.0 - tail, axis=0)
    inside = ((truth >= lo) & (truth <= hi)).astype(jnp.float32)
    return jnp.where(jnp.isnan(truth) | jnp.isnan(lo) | jnp.isnan(hi), jnp.nan, inside)


def eval_coverage(
    pred: Real[ArrayLike, " sample *batch"],
    truth: Real[ArrayLike, " *batch"],
    *,
    alpha: float = 0.9,
    batch_size: int | None = None,
    by: IntScalar | Sequence[IntScalar] | None = None,
) -> Array:
    """Empirical coverage of the central ``alpha`` prediction interval.

    The central ``alpha`` interval is bounded by the ``(1 - alpha) / 2`` and
    ``1 - (1 - alpha) / 2`` quantiles of the forecast samples; the metric is the
    fraction of ground-truth values that fall inside it. A well-calibrated
    forecast has coverage close to ``alpha``. A pure JAX kernel; with the
    default ``by=None`` it returns a 0-d array and is a
    `~~numpyro_forecast.typing.Metric`. Bind a non-default level with
    ``functools.partial(eval_coverage, alpha=...)``. An integer ``pred`` or
    ``truth`` (the draws of a count model) is cast to the default float dtype
    (`~~numpyro_forecast.offload.float_view()`), one ``batch_size`` block at a
    time on the chunked path.

    Parameters
    ----------
    pred
        Forecast samples with the sample axis first.
    truth
        Ground-truth values (matching ``pred`` without the sample axis).
    alpha
        Nominal interval level in ``(0, 1)``; defaults to ``0.9``.
    batch_size
        Optional number of flattened data cells evaluated on the accelerator
        per pass (see `eval_crps()`; the sample axis is never chunked).
        Coverage is a count of exact 0/1 indicators, so chunking recovers
        the identical count; only the precision of the final division differs
        from the single pass. Either path accepts a host-committed ``pred``
        or ``truth`` (or both); the single pass moves them to device memory
        first (`~~numpyro_forecast.offload.float_view()`).
        ``None`` (default) evaluates in one pass. It works with ``by`` too:
        the chunked path averages the indicators over the axes not in ``by``
        on the host, in ``float64``.
    by
        Axes of ``truth`` to keep. The 0/1 indicators are averaged over the
        other axes, so ``by=-2`` gives one coverage per forecast step; a NaN
        cell makes only its slices NaN. With ``by`` set the function is not a
        `~~numpyro_forecast.typing.Metric` (see there for the ``by`` rules).

    Returns
    -------
    Array
        The fraction of ground truth inside the central ``alpha`` interval: a
        0-d array for ``by=None``, else one value per slice, with the ``by``
        axes in the order given. NaN when a ``truth`` value or a forecast draw
        is NaN (see `DEFAULT_METRICS`), instead of counting that cell as a
        miss.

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
    rest, order = normalize_by(by, np.ndim(truth))
    if batch_size is None or batch_size >= np.size(truth):
        values = _coverage_indicator(float_view(pred), float_view(truth), alpha=alpha)
        return mean_by(values, rest, order)
    kernel = partial(_coverage_indicator, alpha=alpha)
    return _chunked_cell_metric(
        kernel,
        cast("Array | np.ndarray", pred),
        cast("Array | np.ndarray", truth),
        batch_size,
        mean_dtype=np.float64,
        rest=rest,
        order=order,
    )


DEFAULT_METRICS: dict[str, Metric] = {
    "mae": eval_mae,
    "rmse": eval_rmse,
    "crps": eval_crps,
    "coverage": eval_coverage,
}
"""Default metrics used by `backtest()` and `backtest_vectorized()`.

`eval_mae()`, `eval_rmse()`, `eval_crps()`, `eval_coverage()`,
`~~numpyro_forecast.metrics.eval_pinball()`,
`~~numpyro_forecast.metrics.eval_interval_score()` and the metric of
`~~numpyro_forecast.metrics.make_mase()` return NaN when a ``truth`` value or
a forecast draw is NaN, for example a missing observation in the test window.
So with these metrics a window with a NaN gets NaN for every metric, and
dropping the NaN rows of a backtest table drops that whole window. To score a
test window with missing observations, drop the missing cells before scoring,
for example ``pred[:, mask]`` and ``truth[mask]`` with
``mask = ~jnp.isnan(truth)``. In `backtest()`, pass
``transform=lambda p, t: (p[:, ~jnp.isnan(t)], t[~jnp.isnan(t)])`` to score
each window on its observed cells. `backtest_vectorized()` has no
``transform``, and a metric that masks this way raises
`~~numpyro_forecast.exceptions.VectorizedMetricError` because the mask gives a
value-dependent shape under ``vmap``. This covers scoring only: in a backtest the
model itself must handle a gap that falls in a later training window. The rule
covers NaN only: an infinite truth value or draw gives a finite, infinite or
NaN score depending on the metric.
"""


def evaluate_forecast(
    pred: Real[ArrayLike, " sample *batch"],
    truth: Real[ArrayLike, " *batch"],
    *,
    metrics: Mapping[str, Metric] | None = None,
) -> dict[str, float]:
    """Evaluate forecast samples against ground truth for several metrics at once.

    A one-call convenience that applies each metric in ``metrics`` to the same
    forecast samples and ground truth, converting to host floats at the end. It
    is the one-shot counterpart to `backtest()` and is also used internally
    by `backtest()` to score each rolling window.

    Metric-specific parameters live with the metric in the ``metrics`` mapping,
    not on this function. To tune a metric, bind its keyword with
    `functools.partial()`; for example, to score coverage at the 80% level:

    ```python
    from functools import partial

    metrics = {**DEFAULT_METRICS, "coverage": partial(eval_coverage, alpha=0.8)}
    evaluate_forecast(pred, truth, metrics=metrics)
    ```

    Parameters
    ----------
    pred
        Forecast samples with the sample axis first, shape ``(sample, *batch)``.
        Integer draws (a count model) are accepted.
    truth
        Ground-truth values with shape ``(*batch)``. Integer values are accepted.
    metrics
        Mapping of metric name to function; when ``None`` defaults to
        `DEFAULT_METRICS` (``mae``, ``rmse``, ``crps`` and ``coverage``).
        Each function takes ``(pred, truth)`` and returns a 0-d array (see
        `~~numpyro_forecast.typing.Metric`); bind any extra parameters
        with `functools.partial()` (see above). Each function receives
        floating arrays: an integer ``pred`` or ``truth`` is cast to the
        default float dtype once, before the first metric runs. A per-cell
        function such as `~~numpyro_forecast.metrics.crps_empirical()` is not
        a metric: use `eval_crps()`, its mean over the cells. A metric
        function called with ``by`` (for example
        ``partial(eval_crps, by=-2)``) is not a metric either, so the check of
        its result raises ``ValueError`` (see
        `~~numpyro_forecast.typing.Metric`).

    Returns
    -------
    dict[str, float]
        Each metric name mapped to its value. A bool, integer, ``float8`` or
        ``float4`` metric result is converted to ``float``, whatever the other
        metrics are (a ``float6`` result keeps its dtype: XLA on CPU cannot
        convert it).

    Raises
    ------
    ValueError
        If ``pred`` has no forecast samples or ``truth.shape`` is not ``pred.shape[1:]`` (see
        `~~numpyro_forecast.typing.Metric`). With the default metrics, `eval_crps()` also
        requires at least 2 forecast samples. The shape check runs here once, so a custom metric
        in ``metrics`` never sees an invalid pair. Also if a metric returns a value that is not
        0-d or does not have a bool, integer or floating dtype; the message names the metric and
        gives the shape and dtype it returned.
    """
    require_pred_truth_shapes(pred, truth)
    metrics = DEFAULT_METRICS if metrics is None else metrics
    if not metrics:
        return {}
    # NumPy (or any other ArrayLike) input is normalized once up front, and any
    # host-committed jax.Array input (e.g. draws sampled with device="host")
    # is moved to device memory so the jitted metric kernels below never see a
    # host/device memory-kind mismatch, whichever of pred/truth (or both) was
    # host-committed. Integer counts are cast to float here once, so every
    # metric (custom ones included) gets floating arrays and the built-in
    # metrics' own float_view() is a no-op.
    pred_arr, truth_arr = float_view(pred), float_view(truth)
    # Check each result on its own (shape and dtype are static, so no device sync), so
    # the outcome for one metric never depends on the others, then pull the whole batch
    # across the device boundary in a single host transfer instead of one per metric.
    # The stack uses the join of the result dtypes: jnp.stack alone would demote a
    # weak float32 result (jnp.asarray(0.1)) to bfloat16 next to a bfloat16 metric.
    values = [scalar_metric_value(name, fn(pred_arr, truth_arr)) for name, fn in metrics.items()]
    dtype = jnp.result_type(*(value.dtype for value in values))
    return dict(zip(metrics, jnp.stack(values, dtype=dtype).tolist(), strict=True))


@dataclass(frozen=True)
class BacktestResult:
    """Per-window result of a `backtest()` run.

    Attributes
    ----------
    t0, t1, t2
        Train-begin, train/test split, and test-end time indices.
    num_samples
        Number of forecast samples drawn.
    walltime
        Wall-clock seconds for the window's timed ``forecast_fn`` call. When
        ``backtest`` receives ``fit_fn``, this includes both ``fit_fn`` and
        ``forecast_fn``. It never includes ``in_sample_fn``, transforms,
        metric scoring, or the density pass of ``log_density=True``.
    metrics
        Mapping of metric name to value for the window.
    train_metrics
        Mapping of metric name to in-sample value for the window. Empty unless
        ``backtest`` was called with ``eval_train=True``.
    prediction
        Out-of-sample forecast samples for the window (sample axis leading), or
        ``None`` unless ``backtest`` was called with ``keep_predictions=True``.
    truth
        Truth of the test window after ``transform``, with shape
        ``(*batch, future, obs)``: the values that ``prediction`` was scored
        against. ``None`` unless ``backtest`` was called with
        ``keep_predictions=True`` or ``log_density=True``.
    log_density
        Estimate of the forecast log density of each realized value of the
        test window, on the scale of ``data`` (before ``transform``), with
        shape ``(*batch, future, obs)``. Higher is better. A missing (NaN)
        realized value gives NaN, and a value outside the support of the
        observation family gives ``-inf``. See
        `~~numpyro_forecast.predictive.forecast_log_density()`. ``None``
        unless ``backtest`` was called with ``log_density=True``.
    log_density_ess
        Effective sample size of each ``log_density`` cell, with the same
        shape: the number of posterior draws that carry the estimate. It is
        zero where ``log_density`` is ``-inf`` and NaN for a missing realized
        value. See `~~numpyro_forecast.predictive.forecast_log_density()`.
        ``None`` unless ``log_density=True``.
    """

    t0: int
    t1: int
    t2: int
    num_samples: int
    walltime: float
    metrics: dict[str, float]
    train_metrics: dict[str, float] = field(default_factory=dict)
    prediction: Array | np.ndarray | None = None
    truth: Array | np.ndarray | None = None
    log_density: Array | np.ndarray | None = None
    log_density_ess: Array | np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a flat dictionary view (Pyro-style access).

        The view does not copy the arrays: ``prediction`` and ``truth`` are the
        same objects as ``self.prediction`` and ``self.truth``, so an in-place
        write to a NumPy ``prediction`` changes the result. The ``metrics`` and
        ``train_metrics`` mappings are
        shallow copies, so adding or replacing entries of the returned
        dictionary (or of those mappings) never changes the result. Use
        ``copy.deepcopy(result.to_dict())`` for an independent copy of the
        arrays.

        Returns
        -------
        dict[str, Any]
            All fields as a plain dictionary.
        """
        return _fields_view(self)


def _fields_view(result: "BacktestResult | VectorizedBacktestResult") -> dict[str, Any]:
    """Map each field of a backtest result to its value without copying the arrays.

    Unlike ``dataclasses.asdict``, which deep-copies every array (the full
    forecast draws with ``keep_predictions=True``), this returns the arrays as
    they are. Only the dict-valued fields (the small metric mappings) are
    shallow-copied, so a caller who adds or replaces entries never changes the
    frozen result (an in-place write to a NumPy array field still does).
    """
    view: dict[str, Any] = {}
    for result_field in fields(result):
        value = getattr(result, result_field.name)
        view[result_field.name] = dict(value) if isinstance(value, dict) else value
    return view


WindowType = Literal["expanding", "rolling"]
"""Backtest windowing strategy: an expanding (``t0=0``) or fixed-size rolling window."""


def _resolve_window_type(window_type: WindowType | None, train_window: int | None) -> WindowType:
    """Resolve and validate the backtest window strategy.

    When ``window_type`` is ``None`` the strategy is inferred from ``train_window``
    for backward compatibility: a fixed ``train_window`` implies ``"rolling"``,
    otherwise ``"expanding"``. An explicit ``window_type`` is validated against
    ``train_window`` so contradictory combinations fail loudly.

    Parameters
    ----------
    window_type
        Requested strategy, or ``None`` to infer from ``train_window``.
    train_window
        Fixed training-window size, or ``None`` for an expanding window.

    Returns
    -------
    Literal["expanding", "rolling"]
        The resolved strategy.

    Raises
    ------
    BacktestWindowError
        If ``window_type="rolling"`` but ``train_window`` is ``None``, or
        ``window_type="expanding"`` but ``train_window`` is set.
    """
    if window_type is None:
        return "rolling" if train_window is not None else "expanding"
    if window_type == "rolling" and train_window is None:
        msg = "window_type='rolling' requires a fixed train_window"
        raise BacktestWindowError(msg)
    if window_type == "expanding" and train_window is not None:
        msg = "window_type='expanding' is incompatible with train_window (t0 is always 0)"
        raise BacktestWindowError(msg)
    return window_type


def _expanding_windows(
    duration: int,
    *,
    min_train_window: int,
    test_window: int | None,
    min_test_window: int,
    stride: int,
) -> Iterator[tuple[int, int, int]]:
    """Yield ``(t0, t1, t2)`` train-begin/split/test-end indices for expanding windows.

    Every window starts at ``t0 = 0``: the training span ``[0, t1)`` lengthens by
    ``stride`` each step while the test span ``[t1, t2)`` slides forward, so all
    history up to ``t1`` is used to forecast the next window.

    Parameters
    ----------
    duration
        Total number of time steps in the series.
    min_train_window
        Length of the first (smallest) training window.
    test_window
        Test-window size; if ``None`` every window forecasts to ``duration``.
    min_test_window
        Minimum test-window size used to bound the last split when
        ``test_window`` is ``None``.
    stride
        Step between successive train/test splits.

    Yields
    ------
    tuple[int, int, int]
        The ``(t0, t1, t2)`` train-begin/split/test-end indices for each window.
    """
    stop = duration - (min_test_window if test_window is None else test_window) + 1
    for t1 in range(min_train_window, stop, stride):
        yield 0, t1, (duration if test_window is None else t1 + test_window)


def _rolling_windows(
    duration: int,
    *,
    train_window: int,
    test_window: int | None,
    min_test_window: int,
    stride: int,
) -> Iterator[tuple[int, int, int]]:
    """Yield ``(t0, t1, t2)`` train-begin/split/test-end indices for rolling windows.

    The training span ``[t0, t1)`` has constant length ``train_window`` and slides
    forward by ``stride`` each step (``t0 = t1 - train_window``), so old
    observations drop off the left edge as new ones enter the right.

    Parameters
    ----------
    duration
        Total number of time steps in the series.
    train_window
        Fixed training-window size held constant across all windows.
    test_window
        Test-window size; if ``None`` every window forecasts to ``duration``.
    min_test_window
        Minimum test-window size used to bound the last split when
        ``test_window`` is ``None``.
    stride
        Step between successive train/test splits.

    Yields
    ------
    tuple[int, int, int]
        The ``(t0, t1, t2)`` train-begin/split/test-end indices for each window.
    """
    stop = duration - (min_test_window if test_window is None else test_window) + 1
    for t1 in range(train_window, stop, stride):
        yield t1 - train_window, t1, (duration if test_window is None else t1 + test_window)


def _iter_windows(
    duration: int,
    *,
    window_type: WindowType,
    train_window: int | None,
    min_train_window: int,
    test_window: int | None,
    min_test_window: int,
    stride: int,
) -> Iterator[tuple[int, int, int]]:
    """Dispatch to the expanding or rolling window generator for ``window_type``.

    Parameters
    ----------
    duration
        Total number of time steps in the series.
    window_type
        Resolved strategy (see `_resolve_window_type()`).
    train_window
        Fixed training-window size; required (not ``None``) when
        ``window_type="rolling"`` and ignored otherwise.
    min_train_window
        Length of the first training window for the expanding strategy.
    test_window
        Test-window size; if ``None`` every window forecasts to ``duration``.
    min_test_window
        Minimum test-window size when ``test_window`` is ``None``.
    stride
        Step between successive train/test splits.

    Returns
    -------
    Iterator[tuple[int, int, int]]
        The ``(t0, t1, t2)`` indices for each window.

    Raises
    ------
    BacktestWindowError
        If ``window_type="rolling"`` but ``train_window`` is ``None``.
    """
    if window_type == "rolling":
        if train_window is None:
            msg = "rolling windows require train_window"
            raise BacktestWindowError(msg)
        return _rolling_windows(
            duration,
            train_window=train_window,
            test_window=test_window,
            min_test_window=min_test_window,
            stride=stride,
        )
    return _expanding_windows(
        duration,
        min_train_window=min_train_window,
        test_window=test_window,
        min_test_window=min_test_window,
        stride=stride,
    )


def _require_backtest_windows(
    duration: int,
    *,
    train_window: int | None,
    min_train_window: int | None,
    test_window: int | None,
    min_test_window: int | None,
    stride: int,
) -> None:
    """Validate backtest window sizes and require at least one window."""
    for name, size in (
        ("train_window", train_window),
        ("min_train_window", min_train_window),
        ("test_window", test_window),
        ("min_test_window", min_test_window),
        ("stride", stride),
    ):
        if size is not None and size < 1:
            raise BacktestWindowError(f"{name} must be >= 1")

    train_name = "train_window" if train_window is not None else "min_train_window"
    test_name = "test_window" if test_window is not None else "min_test_window"
    train_size = train_window if train_window is not None else min_train_window
    test_size = test_window if test_window is not None else min_test_window
    if train_size is not None and test_size is not None and train_size + test_size > duration:
        msg = f"{train_name} + {test_name} exceeds the series duration; no window fits"
        raise BacktestWindowError(msg)


def _slice_window(
    data: Array, covariates: Array, t0: int, t1: int, t2: int
) -> tuple[Array, Array, Array, Array]:
    """Slice ``(train_data, train_covariates, full_covariates, truth)`` for one window."""
    train_data = data[..., t0:t1, :]
    train_covariates = covariates[..., t0:t1, :]
    full_covariates = covariates[..., t0:t2, :]
    truth = data[..., t1:t2, :]
    return train_data, train_covariates, full_covariates, truth


_TWO_SAMPLE_METRICS: tuple[Callable[..., Array], ...] = (eval_crps, crps_empirical)
"""Metric kernels that need at least 2 forecast samples (the empirical CRPS)."""

_BY_METRICS: tuple[Callable[..., Array], ...] = (
    eval_mae,
    eval_rmse,
    eval_crps,
    eval_coverage,
    eval_pinball,
    eval_interval_score,
)
"""Metric functions that return one value per slice, not a 0-d value, when called with ``by``."""


def _require_metrics_before_fit(num_samples: int, metrics: Mapping[str, Metric]) -> None:
    """Raise ``ValueError`` before any fit for a metric that cannot score the windows.

    ``num_samples`` must be positive, and at least 2 when a metric is (or is a
    `functools.partial()` of) one of `_TWO_SAMPLE_METRICS`. A
    `functools.partial()` of one of `_BY_METRICS` must not bind ``by`` to a
    value other than ``None``: the metric would return one value per slice,
    so it is not a `~~numpyro_forecast.typing.Metric`. Without this check the
    error comes from the metric itself or from `scalar_metric_value()`: in
    `backtest()` after the first window has been fitted and forecast, and in
    `backtest_vectorized()` from the trace of its scoring (see
    `_require_scorable_metrics()`), with a message that does not name
    ``num_samples`` or ``by``.
    """
    require_positive_num_samples(num_samples)
    needs_two: list[str] = []
    with_by: list[str] = []
    for name, fn in metrics.items():
        kernel: object = fn
        keywords: dict[str, object] = {}
        while isinstance(kernel, partial):
            # An outer partial overrides the keywords of the partials it wraps.
            keywords = {**kernel.keywords, **keywords}
            kernel = kernel.func
        if kernel in _TWO_SAMPLE_METRICS:
            needs_two.append(name)
        if kernel in _BY_METRICS and keywords.get("by") is not None:
            with_by.append(name)
    if with_by:
        msg = (
            f"the metrics {with_by} are metric functions called with by: each returns one "
            "value per slice of the by axes instead of one 0-d value, so it is not a Metric "
            "and the drivers cannot score it. Remove by from these entries, or keep the "
            "predictions (keep_predictions=True) and call the metric with by on them"
        )
        raise ValueError(msg)
    if needs_two and num_samples < 2:
        msg = (
            f"num_samples={num_samples} is too small for the metrics {needs_two}: the "
            "empirical CRPS needs at least 2 forecast samples per window. Pass "
            "num_samples >= 2, or remove those entries from the metrics mapping"
        )
        raise ValueError(msg)


def _require_closure_signature(
    name: str, fn: Callable[..., object], num_positional: int, fit_probe: Mapping[str, None]
) -> None:
    """Raise ``TypeError`` before any fit if ``fn`` cannot take the call that `backtest()` makes."""
    try:
        signature = inspect.signature(fn)
    except ValueError:  # no readable signature (some C callables): the call itself will tell
        return
    try:
        signature.bind(*[None] * num_positional, **fit_probe, batch_size=None)
    except TypeError as err:
        mode = "set" if fit_probe else "None"
        msg = f"{name} cannot take the arguments backtest passes (fit_fn={mode}): {err}"
        raise TypeError(msg) from err


def _eval_train_window(
    rng_key: Array,
    in_sample_fn: InSampleFn | FitInSampleFn,
    model: ForecastModel,
    train_data: Array,
    train_covariates: Array,
    *,
    num_samples: int,
    batch_size: int | None,
    metrics: Mapping[str, Metric],
    transform: Callable[[Array, Array], tuple[Array, Array]] | None,
    fit_kwargs: Mapping[str, Any],
) -> dict[str, float]:
    """Score the in-sample posterior predictive over one training window.

    A thin call into the user-supplied in-sample closure, which either owns the
    fit or receives the shared fitted state of `~~numpyro_forecast.typing.FitFn`
    through ``fit_kwargs``.
    """
    train_pred = in_sample_fn(
        rng_key,
        model,
        train_data,
        train_covariates,
        num_samples,
        **fit_kwargs,
        batch_size=batch_size,
    )
    train_truth = train_data
    if transform is not None:
        # A host forecast closure may return NumPy (no CPU backend); a transform
        # sees whatever the closure returned, the metrics accept either.
        train_pred, train_truth = transform(cast("Array", train_pred), train_truth)
    return evaluate_forecast(train_pred, train_truth, metrics=metrics)


def run_window(
    rng_key: Array,
    t0: int,
    t1: int,
    t2: int,
    *,
    data: Array,
    covariates: Array,
    model_fn: ModelFactory,
    shared_model: ForecastModel | None,
    forecast_fn: ForecastFn | FitForecastFn,
    in_sample_fn: InSampleFn | FitInSampleFn | None,
    num_samples: int,
    batch_size: int | None,
    metrics: Mapping[str, Metric],
    per_window_metrics: Callable[[int, int, int], Mapping[str, Metric]] | None,
    transform: Callable[[Array, Array], tuple[Array, Array]] | None,
    eval_train: bool,
    keep_predictions: bool,
    fit_fn: FitFn | None = None,
    log_density: bool = False,
    check_density: bool = False,
    host_predictions: bool = False,
) -> BacktestResult:
    """Fit, forecast and score one window of a backtest.

    The body of the loop of `backtest()`, which checks its arguments once
    before the first window: call `backtest()` unless you need one window
    alone. The window trains on ``data[t0:t1]`` and is scored on
    ``data[t1:t2]``.

    Parameters
    ----------
    rng_key
        PRNG key of the window. The forecast, the in-sample draws, the fit and
        the log density each get their own key from it.
    t0
        First time index of the training window.
    t1
        First time index of the test window.
    t2
        Time index after the end of the test window.
    data
        Observed data with time at axis ``-2``.
    covariates
        Covariates with time at axis ``-2`` and the duration of ``data``.
    model_fn
        Factory of the model. Called once for this window when
        ``shared_model`` is ``None``.
    shared_model
        The model of every window, or ``None``.
    forecast_fn
        Closure that forecasts the test window
        (`~~numpyro_forecast.typing.ForecastFn`, or
        `~~numpyro_forecast.typing.FitForecastFn` with ``fit_fn``).
    in_sample_fn
        Closure that draws the in-sample predictive, or ``None``. Read only
        with ``eval_train=True``.
    num_samples
        Number of forecast draws.
    batch_size
        Chunk size that the closures and the log density get, or ``None``.
    metrics
        Metrics by name.
    per_window_metrics
        ``None``, or a function of ``(t0, t1, t2)`` that returns more metrics
        for this window, such as a scaled error that reads the training data.
    transform
        ``None``, or a function of the draws and the truth that returns both
        on the scale of the metrics.
    eval_train
        Whether to score the in-sample draws of the training window.
    keep_predictions
        Whether the result keeps the draws and the truth.
    fit_fn
        ``None``, or the closure that fits the model once for the window
        (`~~numpyro_forecast.typing.FitFn`). The other closures get its
        return value as ``fit``.
    log_density
        Whether to score the log density of the truth under the posterior
        that ``fit_fn`` returns (`~~numpyro_forecast.predictive.forecast_log_density()`).
    check_density
        Whether to check first that the model can be scored
        (`~~numpyro_forecast.validation.require_scorable_density()`).
        `backtest()` sets it for the first window.
    host_predictions
        Whether the kept draws move to host memory after the window is scored
        (`~~numpyro_forecast.offload.host_resident()`).

    Returns
    -------
    BacktestResult
        The scores of the window, its wall time, and the kept arrays.

    Raises
    ------
    TypeError
        If ``log_density`` is set and ``fit_fn`` does not return a mapping.
    """
    train_data, train_covariates, full_covariates, truth = _slice_window(
        data, covariates, t0, t1, t2
    )
    if per_window_metrics is not None:
        metrics = {**metrics, **per_window_metrics(t0, t1, t2)}

    model = shared_model if shared_model is not None else model_fn()
    if check_density:
        require_scorable_density(model, train_data, full_covariates, truth)
    # One unconditional split gives each closure its own child key. Two keys from one
    # split are independent, so nothing forecast_fn derives from its key reaches
    # train_key, and the split does not depend on eval_train, so enabling in-sample
    # scoring never changes the out-of-sample draws.
    forecast_key, train_key = random.split(rng_key)
    start = perf_counter()
    # Empty without fit_fn, so the two-closure path calls the closures as before.
    fit_kwargs: dict[str, Any] = {}
    if fit_fn is not None:
        # A third stream: fold_in leaves forecast_key and train_key unchanged.
        fit = fit_fn(random.fold_in(rng_key, 2), model, train_data, train_covariates)
        if log_density and not isinstance(fit, Mapping):
            msg = (
                "log_density=True scores the posterior that fit_fn returns, so fit_fn must "
                "return a mapping of site name to draws (sample axis first), for example "
                "mcmc.get_samples() or draw_posterior(...), but it returned a "
                f"{type(fit).__name__}"
            )
            raise TypeError(msg)
        fit_kwargs["fit"] = fit
    pred = forecast_fn(
        forecast_key,
        model,
        train_data,
        train_covariates,
        full_covariates,
        num_samples,
        **fit_kwargs,
        batch_size=batch_size,
    )
    # Wait for the asynchronous compute, so the walltime measures work and not dispatch.
    jax.block_until_ready((fit_kwargs, pred))
    walltime = perf_counter() - start

    density = density_ess = None
    if log_density:
        # Its own stream: fold_in leaves the other keys unchanged. The truth is untransformed.
        # backtest() raises before the first window when log_density=True has no fit_fn.
        density, density_ess = log_predictive_density(
            forecast_log_density(
                random.fold_in(rng_key, 3),
                model,
                fit_kwargs["fit"],
                train_data,
                full_covariates,
                truth,
                batch_size=batch_size,
            )
        )

    if transform is not None:
        pred, truth = transform(cast("Array", pred), truth)

    train_metrics: dict[str, float] = {}
    if eval_train:
        # in_sample_fn is guaranteed non-None here: backtest's entry check raises
        # before any window runs when eval_train=True and in_sample_fn is None.
        train_metrics = _eval_train_window(
            train_key,
            cast("InSampleFn | FitInSampleFn", in_sample_fn),
            model,
            train_data,
            train_covariates,
            num_samples=num_samples,
            batch_size=batch_size,
            metrics=metrics,
            transform=transform,
            fit_kwargs=fit_kwargs,
        )

    return BacktestResult(
        t0=t0,
        t1=t1,
        t2=t2,
        num_samples=num_samples,
        walltime=walltime,
        metrics=evaluate_forecast(pred, truth, metrics=metrics),
        train_metrics=train_metrics,
        prediction=(
            (host_resident(pred) if host_predictions else pred) if keep_predictions else None
        ),
        truth=truth if keep_predictions or log_density else None,
        log_density=density,
        log_density_ess=density_ess,
    )


def posterior_forecast(
    rng_key: Array,
    model: ForecastModel,
    train_data: Array,
    train_covariates: Array,
    full_covariates: Array,
    num_samples: int,
    /,
    *,
    fit: Any,
    batch_size: int | None = None,
) -> Array | np.ndarray:
    """Forecast a test window from the posterior draws that a ``fit_fn`` returned.

    The default ``forecast_fn`` of `backtest()` with a ``fit_fn`` (a
    `~~numpyro_forecast.typing.FitForecastFn`): one call of
    `~~numpyro_forecast.predictive.forecast()` on the draws, with one forecast
    draw per posterior draw.

    Parameters
    ----------
    rng_key
        PRNG key of the forecast.
    model
        The forecasting model.
    train_data
        Data of the training window.
    train_covariates
        Covariates of the training window. Not used.
    full_covariates
        Covariates over the training window and the test window.
    num_samples
        The ``num_samples`` of the backtest. The fit must hold this many
        draws of every site.
    fit
        The return value of ``fit_fn``: posterior draws by site name, with
        the sample axis first (``mcmc.get_samples()`` or
        `~~numpyro_forecast.predictive.draw_posterior()`).
    batch_size
        Optional chunk size over the draws, as in ``forecast()``.

    Returns
    -------
    Array | np.ndarray
        Forecast draws with shape ``(num_samples, *batch, future, obs)``.

    Raises
    ------
    TypeError
        If ``fit`` is not a mapping.
    ValueError
        If ``fit`` does not hold ``num_samples`` draws of every site.
    """
    posterior = require_posterior_draws(fit, num_samples)
    return forecast(rng_key, model, posterior, train_data, full_covariates, batch_size=batch_size)


def backtest(
    rng_key: Array,
    model_fn: ModelFactory,
    data: Array,
    covariates: Array,
    *,
    forecast_fn: ForecastFn | FitForecastFn | None = None,
    in_sample_fn: InSampleFn | FitInSampleFn | None = None,
    fit_fn: FitFn | None = None,
    metrics: Mapping[str, Metric] | None = None,
    per_window_metrics: Callable[[int, int, int], Mapping[str, Metric]] | None = None,
    transform: Callable[[Array, Array], tuple[Array, Array]] | None = None,
    window_type: WindowType | None = None,
    train_window: int | None = None,
    min_train_window: int = 1,
    test_window: int | None = None,
    min_test_window: int = 1,
    stride: int = 1,
    num_samples: int = 100,
    batch_size: int | None = None,
    eval_train: bool = False,
    keep_predictions: bool = False,
    reuse_model: bool = True,
    log_density: bool = False,
) -> list[BacktestResult]:
    """Backtest a forecasting model on a moving window of ``(train, test)`` data.

    Fitting and forecasting are delegated entirely to user-supplied closures
    rather than an OOP forecaster. By default, ``forecast_fn`` and the optional
    ``in_sample_fn`` may each fit ``model`` themselves, preserving the original
    API. When ``fit_fn`` is set, it runs once per window and its return value is
    passed unchanged to both predictive closures as the keyword-only ``fit``
    argument. The shared-fit mode gives both scores the same fitted state and
    avoids a second fit when ``eval_train=True``. The closures own their
    inference backend (SVI, MCMC, or anything else), so ``backtest`` itself has
    no dependency on how a model is fit.

    ``forecast_fn`` has the call signature (see
    `~~numpyro_forecast.typing.ForecastFn`):

    ```python
    forecast_fn(
        rng_key, model, train_data, train_covariates, full_covariates,
        num_samples, *, batch_size=None,
    ) -> draws  # shape (num_samples, *batch, t2 - t1, obs)
    ```

    where ``full_covariates`` spans the *full* window, ``covariates[..., t0:t2, :]``
    (train followed by test), matching what the model needs to run the forecast
    horizon. The optional ``in_sample_fn`` has the call signature (see
    `~~numpyro_forecast.typing.InSampleFn`):

    ```python
    in_sample_fn(
        rng_key, model, train_data, train_covariates, num_samples, *, batch_size=None,
    ) -> draws  # shape (num_samples, *batch, t1 - t0, obs)
    ```

    With a shared fit, the closures instead have these signatures (see
    `~~numpyro_forecast.typing.FitFn`, `~~numpyro_forecast.typing.FitForecastFn`,
    and `~~numpyro_forecast.typing.FitInSampleFn`):

    ```python
    fit_fn(rng_key, model, train_data, train_covariates) -> fit
    forecast_fn(..., num_samples, *, fit, batch_size=None) -> draws
    in_sample_fn(..., num_samples, *, fit, batch_size=None) -> draws
    ```

    ``batch_size`` is forwarded unchanged into both closures so a chunked
    implementation can bound its own device memory. A closure may return draws
    committed to host memory (e.g. via ``device="host"``, to cap peak
    accelerator usage): every metric in `DEFAULT_METRICS` accepts a
    host-committed ``pred`` or ``truth`` (or both), in any mix and regardless
    of ``batch_size``, moving a host-committed operand to device memory first
    where needed. Returning draws already on-device still avoids the extra
    host-to-device hop for metrics scored every window.

    A minimal ``forecast_fn`` built on plain NumPyro (``AutoNormal`` + ``SVI.run``
    + ``Predictive``):

    ```python
    import numpyro
    from jax import random
    from numpyro.infer import SVI, Predictive, Trace_ELBO
    from numpyro.infer.autoguide import AutoNormal


    def forecast_fn(
        rng_key,
        model,
        train_data,
        train_covariates,
        full_covariates,
        num_samples,
        *,
        batch_size=None,
    ):
        guide = AutoNormal(model)
        svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
        key_fit, key_post, key_pred = random.split(rng_key, 3)
        state = svi.run(key_fit, 1_000, train_covariates, train_data, progress_bar=False)
        posterior = guide.sample_posterior(
            key_post, state.params, train_covariates, train_data, sample_shape=(num_samples,)
        )
        predictive = Predictive(model, posterior_samples=posterior, return_sites=["forecast"])
        return predictive(key_pred, full_covariates, train_data)["forecast"]
    ```

    Each window gets one value per metric. For one score per forecast step,
    per series or per column, keep the predictions and call a metric function
    with ``by`` on them. The truth of window ``r`` is
    ``data[..., r.t1:r.t2, :]``, and ``r.truth`` holds it (after
    ``transform``):

    ```python
    test_window = 8
    results = backtest(..., test_window=test_window, stride=test_window, keep_predictions=True)
    crps = np.stack(
        [eval_crps(r.prediction, data[..., r.t1 : r.t2, :], by=-2) for r in results]
    )  # (window, step)
    ```

    Position ``i`` along the time axis is step ``i + 1`` and scores
    ``data[..., r.t1 + i, :]``. Set ``test_window``: with
    ``test_window=None`` every window runs to the end of the data, so the
    arrays differ in length (``np.stack`` raises), the late steps rest on few
    windows, and every test block ends on the same date. With a
    ``transform``, ``r.prediction`` holds the transformed draws, so pass the
    truth through the same transformation (``r.truth`` is that transformed
    truth) and count the ``by`` axes on the
    arrays that the transform returns. An aggregation that keeps time at axis
    ``-2`` gives one score per aggregated series with ``by=-1``.

    Three caveats apply to a step profile:

    - the value of a step in one window on one series is one cell, so a
      profile from few windows is noisy;
    - with ``stride`` below the step, nearby windows forecast that step over
      mostly the same dates, so their values are correlated;
    - position ``i`` is scored on the dates ``t1 + i`` only, so with
      ``stride`` a multiple of the seasonal period each step sees one season.

    For data with gaps, run without the masking ``transform`` of
    `DEFAULT_METRICS`, pass every axis of the truth as ``by`` (the per-cell
    values) and reduce with `numpy.nanmean()`; for RMSE, take the root of
    the `numpy.nanmean()` of the squares.

    One scalar metric per step gives the same scores without kept
    predictions. Take the range from ``test_window``: JAX clamps an index past
    the end of the window, so a longer range repeats the last step without an
    error.

    ```python
    metrics = {
        f"crps_{i + 1}": lambda p, t, i=i: eval_crps(p[..., i, :], t[..., i, :])
        for i in range(test_window)
    }
    ```

    With ``eval_train=True`` these per-step entries also land in
    ``train_metrics``, where position ``i`` indexes the first training dates
    and has no meaning. A per-series or per-column entry is meaningful there.

    Parameters
    ----------
    rng_key
        Base PRNG key, used for every window (matching Pyro). Each window
        splits it once, ``forecast_key, train_key = random.split(rng_key)``:
        ``forecast_fn`` receives ``forecast_key`` and ``in_sample_fn`` receives
        ``train_key``. The split does not depend on ``eval_train``, so turning
        in-sample scoring on does not change the out-of-sample draws. In
        shared-fit mode, ``fit_fn`` receives ``random.fold_in(rng_key, 2)``;
        deriving this key separately leaves both existing closure keys
        bit-identical to the original path. With ``log_density=True`` the
        density pass receives ``random.fold_in(rng_key, 3)``, which changes
        none of the other keys.
    model_fn
        Factory returning a fresh `~~numpyro_forecast.typing.ForecastModel` per window.
    data
        Dataset with time at axis ``-2``.
    covariates
        Covariates with time at axis ``-2`` (same duration as ``data``).
    forecast_fn
        Closure that forecasts the test horizon and may fit ``model`` on the
        training window (see `~~numpyro_forecast.typing.ForecastFn` and the
        contract above). When ``fit_fn`` is set, it must instead follow
        `~~numpyro_forecast.typing.FitForecastFn` and accept ``fit``, and it
        may be left out: the default is `posterior_forecast()`, which draws
        the forecast from the posterior draws that ``fit_fn`` returns with
        `~~numpyro_forecast.predictive.forecast()`. The default needs
        ``num_samples`` to be the number of posterior draws. With
        ``keep_predictions=True`` and the default, the draws of a window move
        to host memory after the window is scored (as ``device="host"``
        places them), so the kept windows of a long backtest do not fill an
        accelerator.
    in_sample_fn
        Optional closure that draws the in-sample predictive and may fit
        ``model`` (see `~~numpyro_forecast.typing.InSampleFn` and the contract
        above). Required when ``eval_train=True``. When ``fit_fn`` is set, it
        must instead follow `~~numpyro_forecast.typing.FitInSampleFn` and
        accept the same ``fit`` object as ``forecast_fn``. It receives its own
        child of ``rng_key`` (see ``rng_key``), never a key that
        ``forecast_fn`` can derive from its own.
    fit_fn
        Optional closure that fits ``model`` once per training window and
        returns any fitted state (see `~~numpyro_forecast.typing.FitFn`). Its
        result is passed by identity to ``forecast_fn`` and, when
        ``eval_train=True``, ``in_sample_fn``. With ``log_density=True`` it
        is required and must return the posterior draws (see ``log_density``).
    metrics
        Mapping of metric name to function; defaults to `DEFAULT_METRICS`.
        Each function takes ``(pred, truth)`` and returns a scalar array (see
        `~~numpyro_forecast.typing.Metric`); bind any metric-specific
        parameters with `functools.partial()`, e.g.
        ``{**DEFAULT_METRICS, "coverage": partial(eval_coverage, alpha=0.8)}``.
        Each window is scored through `evaluate_forecast()`, so the integer
        draws of a count model need no cast and every metric receives
        floating arrays. ``transform`` receives the draws as ``forecast_fn``
        returned them; ``keep_predictions`` stores them after ``transform``.
        A metric function called with ``by`` returns one value per slice and
        is not a metric: see above for scores per step, and Raises for when
        it fails.
    per_window_metrics
        Optional ``(t0, t1, t2) -> Mapping[str, Metric]`` callable producing
        extra metrics merged over ``metrics`` for each window. Use it for
        window-dependent metrics such as a MASE scaled by that window's training
        data (`numpyro_forecast.metrics.make_mase()`). `make_mase()` leaves out
        the pairs with a missing (NaN) value, so a gap from an earlier test window
        does not stop the backtest. It raises ``ValueError`` when the window gives
        no finite, nonzero scale, for example when every value is NaN (see its
        Raises section).
    transform
        Optional ``(pred, truth) -> (pred, truth)`` applied before metrics. It
        runs before the metrics and receives the forecast/in-sample closure's
        draws as-is, so a transform that does its own array math against a
        device-resident operand must convert a host-committed ``pred`` or
        ``truth`` first, e.g. with `numpy.asarray()` (or move it back
        onto a device explicitly).
    window_type
        Windowing strategy. If ``None`` (default) it is inferred from
        ``train_window``: ``"expanding"`` when ``train_window`` is ``None`` and
        ``"rolling"`` when it is set, matching the historical behavior. Pass
        ``"expanding"`` to always train on all history from ``t0 = 0``, or
        ``"rolling"`` to hold the training length fixed at ``train_window`` and
        slide it forward. ``"expanding"`` and ``train_window`` are mutually
        exclusive, and ``"rolling"`` requires ``train_window`` (both validated).
    train_window
        Training window size (``>= 1``); if ``None`` the window expands from
        the start. Required for ``window_type="rolling"``.
    min_train_window
        Minimum training window size for the expanding strategy (used when
        ``train_window`` is ``None``). Must be ``>= 1``.
    test_window
        Test window size (``>= 1``); if ``None`` forecasts to the end of the data.
    min_test_window
        Minimum test window size when ``test_window`` is ``None``. Must be ``>= 1``.
    stride
        Step between successive train/test splits (``>= 1``).
    num_samples
        Number of forecast samples per window. Must be positive, and at least
        2 when ``metrics`` contains `eval_crps()` (as `DEFAULT_METRICS`
        does) or a `functools.partial()` of it. Both rules are checked before
        the first window is fitted. A CRPS inside another wrapper (a
        ``lambda`` or a ``jax.jit`` function) or added by
        ``per_window_metrics`` is not checked up front: it fails only when it
        runs.
    batch_size
        Optional chunk size forwarded to ``forecast_fn`` and ``in_sample_fn``
        (see the contract above).
    eval_train
        If ``True``, also score the in-sample posterior predictive over each training
        window with the same ``metrics`` and store them in
        ``BacktestResult.train_metrics``. Requires ``in_sample_fn``.
    keep_predictions
        If ``True``, store each window's out-of-sample forecast samples on
        ``BacktestResult.prediction`` and the truth of its test window on
        ``BacktestResult.truth``, both after ``transform``. Defaults to
        ``False`` to avoid retaining large Monte Carlo arrays. The truth is
        also stored with ``log_density=True``.
    reuse_model
        When ``True`` (default) and the windowing strategy is rolling, the model
        instance returned by the first ``model_fn()`` call is reused for every
        window, so ``model_fn`` runs once. Ignored for expanding windows and when
        ``False`` (``model_fn`` then runs once per window). It does not cache
        compiled programs: each `~~numpyro_forecast.predictive.forecast()` or
        `~~numpyro_forecast.predictive.predict_in_sample()` call that
        ``forecast_fn`` or ``in_sample_fn`` makes compiles once per window, and
        so does an SVI fit; for a single fused fit and forecast over all
        windows use `backtest_vectorized()`. Kept for API stability: it only
        matters for a ``model_fn`` that is expensive or stateful.
    log_density
        If ``True``, also score each realized value of every test window with
        its forecast log density, and store the estimate and its effective
        sample size on ``BacktestResult.log_density`` and
        ``BacktestResult.log_density_ess``. The score of a cell is the density
        of the horizon marginal at the realized value: the density of the
        observation noise, averaged over the future paths of the posterior
        draws (see `~~numpyro_forecast.predictive.forecast_log_density()`).

        The model must meet the contract of
        `~~numpyro_forecast.predictive.forecast_log_density()`. The first
        window traces the model on its shapes before its fit, with no
        computation, so a model that cannot be scored raises before the first
        fit.

        ``fit_fn`` must be set, and it must return the posterior of the window
        as a mapping of site name to draws with the sample axis first
        (``mcmc.get_samples()``, or
        `~~numpyro_forecast.predictive.draw_posterior()` for an SVI fit, not
        the SVI ``params``): ``backtest`` scores that mapping. A latent site
        of the model with no key in the mapping is drawn from its prior, so
        the densities are not those of the fit, and it is reported with a
        `~~numpyro_forecast.exceptions.MissingPosteriorSiteWarning`, as in
        `~~numpyro_forecast.predictive.forecast()`. A fit with NUTS, with
        the default ``forecast_fn``:

        ```python
        def nuts_fit(rng_key, model, train_data, train_covariates):
            mcmc = MCMC(NUTS(model), num_warmup=500, num_samples=400, progress_bar=False)
            mcmc.run(rng_key, train_covariates, train_data)
            return mcmc.get_samples()


        results = backtest(
            rng_key,
            model_fn,
            data,
            covariates,
            fit_fn=nuts_fit,
            min_train_window=140,
            test_window=14,
            stride=14,
            num_samples=400,
            log_density=True,
        )
        ```

        Every posterior draw gets its own future path, so more rows lower the
        error of the estimate. To add paths, repeat each draw in ``fit_fn``
        and forecast from every ``r``-th row in a ``forecast_fn`` of your
        own, so that the forecast keeps its number of draws:

        ```python
        fit = {name: jnp.repeat(value, r, axis=0) for name, value in posterior.items()}
        once = {name: value[::r] for name, value in fit.items()}
        ```

        The density pass runs with ``batch_size`` and after the wall time of
        the window is taken, so ``walltime`` does not include it.
        ``transform`` applies to the sample metrics only: the density is on
        the scale of ``data``, while ``BacktestResult.truth`` and
        ``BacktestResult.prediction`` are stored after ``transform``.

    Returns
    -------
    list[BacktestResult]
        One result per backtest window.

    Raises
    ------
    ValueError
        If ``data`` or ``covariates`` has fewer than two axes (time must be at
        axis ``-2``), if their durations differ, if ``eval_train=True`` but
        ``in_sample_fn`` is ``None``, if ``forecast_fn`` and ``fit_fn`` are
        both ``None``, if ``num_samples`` is too small (see
        ``num_samples``), or if ``data`` is bool-dtyped and ``transform`` is
        ``None``: the metrics take real truth, so cast with
        ``data.astype('int32')``. With a ``transform``, a bool truth that it
        does not cast fails when the first window is scored, after its fit.
        Also if a metric returns a value that is not 0-d or
        does not have a bool, integer or floating dtype (see
        `evaluate_forecast()`): the error names the metric and comes when the
        first window is scored, after its fit, because a metric may run on the
        host here and so is not traced before the fit. A `functools.partial()`
        of one of the six metric functions (`eval_mae()`, `eval_rmse()`,
        `eval_crps()`, `eval_coverage()`,
        `~~numpyro_forecast.metrics.eval_pinball()`,
        `~~numpyro_forecast.metrics.eval_interval_score()`) that binds ``by``
        to a value other than ``None`` raises before the first fit, with the
        name of the metric; a ``by`` inside a ``lambda``, in a
        `~~numpyro_forecast.metrics.make_mase()` metric or from
        ``per_window_metrics`` raises only when the first window is scored,
        after its fit. With ``log_density=True``: before the first fit, if
        ``fit_fn`` is ``None`` or the model of the first window cannot be
        scored (see `~~numpyro_forecast.predictive.forecast_log_density()`);
        after the first fit, if the posterior fails a check of that function.
        With the default ``forecast_fn``, after the first fit, if the fit does
        not hold ``num_samples`` draws of every site.
    BacktestWindowError
        If ``window_type`` and ``train_window`` disagree (``"rolling"`` without a
        ``train_window``, or ``"expanding"`` with one), if a window size or
        ``stride`` is below 1, or if there is no room for a single window.
    TypeError
        Before the first fit, if ``forecast_fn``, or ``in_sample_fn`` when
        ``eval_train=True``, cannot take the arguments that ``backtest`` passes:
        with ``fit_fn`` set, both must accept the keyword-only ``fit``; without
        it, neither may require ``fit``. A callable without a readable
        signature is not checked. With ``log_density=True`` or the default
        ``forecast_fn``, after the first fit and before the first forecast,
        if ``fit_fn`` does not return a mapping.
    """
    if eval_train and in_sample_fn is None:
        msg = "eval_train=True requires in_sample_fn to be set"
        raise ValueError(msg)
    if forecast_fn is None:
        if fit_fn is None:
            msg = (
                "backtest needs forecast_fn, or a fit_fn that returns the posterior draws: "
                "without forecast_fn the forecast is drawn from those draws with forecast()"
            )
            raise ValueError(msg)
        forecast_fn = posterior_forecast
    # Kept draws of the default forecast go to host memory after the window is scored: the
    # windows of a long backtest do not fill an accelerator, and the scores use the device.
    host_predictions = keep_predictions and forecast_fn is posterior_forecast
    if log_density and fit_fn is None:
        msg = (
            "log_density=True requires fit_fn: backtest scores the posterior that fit_fn "
            "returns (mcmc.get_samples() or draw_posterior(...))"
        )
        raise ValueError(msg)
    require_time_axis("data", data)
    if transform is None and data.dtype == jnp.bool_:
        msg = (
            "the metrics score data as real values, so bool data needs a cast, e.g. "
            "data.astype('int32'), or a transform that casts truth"
        )
        raise ValueError(msg)
    require_time_axis("covariates", covariates)
    if data.shape[-2] != covariates.shape[-2]:
        msg = "data and covariates must share the time axis length"
        raise ValueError(msg)
    window_type = _resolve_window_type(window_type, train_window)
    duration = data.shape[-2]
    _require_backtest_windows(
        duration,
        train_window=train_window,
        min_train_window=min_train_window,
        test_window=test_window,
        min_test_window=min_test_window,
        stride=stride,
    )
    metrics = DEFAULT_METRICS if metrics is None else metrics
    _require_metrics_before_fit(num_samples, metrics)
    fit_probe: dict[str, None] = {} if fit_fn is None else {"fit": None}
    _require_closure_signature("forecast_fn", forecast_fn, 6, fit_probe)
    if eval_train and in_sample_fn is not None:
        _require_closure_signature("in_sample_fn", in_sample_fn, 5, fit_probe)

    shared_model: ForecastModel | None = None
    if reuse_model and window_type == "rolling" and train_window is not None:
        shared_model = model_fn()

    results: list[BacktestResult] = []
    for t0, t1, t2 in _iter_windows(
        duration,
        window_type=window_type,
        train_window=train_window,
        min_train_window=min_train_window,
        test_window=test_window,
        min_test_window=min_test_window,
        stride=stride,
    ):
        results.append(
            run_window(
                rng_key,
                t0,
                t1,
                t2,
                data=data,
                covariates=covariates,
                model_fn=model_fn,
                shared_model=shared_model,
                forecast_fn=forecast_fn,
                in_sample_fn=in_sample_fn,
                fit_fn=fit_fn,
                num_samples=num_samples,
                batch_size=batch_size,
                metrics=metrics,
                per_window_metrics=per_window_metrics,
                transform=transform,
                eval_train=eval_train,
                keep_predictions=keep_predictions,
                log_density=log_density,
                check_density=log_density and not results,
                host_predictions=host_predictions,
            )
        )

    return results


def site_log_probs(
    model: ForecastModel, draw: dict[str, Array], covariates: Array, data: Array
) -> dict[str, Array]:
    """Return the log density of every sample site of ``model`` at one posterior draw.

    The terms that ``numpyro.infer.util.log_density`` adds: the log density of
    each sample site, latent and observed, times its ``scale``
    (``numpyro.infer.util.compute_log_probs``).

    Parameters
    ----------
    model
        The forecasting model.
    draw
        One posterior draw of the latent sample sites, without a sample axis.
    covariates
        Covariates of one training window.
    data
        Data of that window.

    Returns
    -------
    dict[str, Array]
        Site name to the log density of the site, with the shape of the site.
    """
    return compute_log_probs(model, (covariates, data), {}, draw, sum_log_prob=False)[0]


def compile_log_joint_terms(model: ForecastModel) -> LogJointTerms:
    """Build the compiled pass of ``model`` over the sample axis of posterior draws.

    The pass maps ``(draws, covariates, data)`` to the `site_log_probs()` of
    every draw, by site name and with the sample axis first: a jitted
    ``jax.vmap`` over the draws. It compiles once per shape of its arguments,
    so the rolling windows of one model object share one program.

    Parameters
    ----------
    model
        The forecasting model.

    Returns
    -------
    LogJointTerms
        The compiled pass.
    """
    return jax.jit(jax.vmap(partial(site_log_probs, model), in_axes=(0, None, None)))


def window_log_joint(
    log_joint_terms: LogJointTerms, draws: PosteriorDraws, covariates: Array, data: Array
) -> Float[np.ndarray, " sample"]:
    """Return the log joint density of one training window for each draw.

    The sum over the sites and over every axis but the sample axis runs in
    float64 on the host. The difference of two such sums is the log ratio of
    `make_psis_fit()`: summed in float32, the ratios of a window with about
    100,000 cells or more take few distinct values, Pareto $k$ is then often
    not a number, and many windows are fitted again (from about 500,000 cells
    nearly all).

    Parameters
    ----------
    log_joint_terms
        The compiled pass of the model (`compile_log_joint_terms()`).
    draws
        Posterior draws of the latent sample sites, with the sample axis first.
    covariates
        Covariates of the training window.
    data
        Data of the training window.

    Returns
    -------
    Float[np.ndarray, "sample"]
        The log joint density per draw, in float64.
    """
    terms = log_joint_terms(draws, covariates, data)
    return np.sum(
        [np.asarray(v).reshape(v.shape[0], -1).sum(-1, dtype=np.float64) for v in terms.values()],
        axis=0,
    )


def psis_weights(log_ratio: Float[np.ndarray, " sample"]) -> PsisWeights:
    r"""Turn the log importance ratios of posterior draws into Pareto smoothed weights.

    The weights come from ``arviz_stats.base.array_stats.psislw``, which
    smooths the tail of the ratios and returns the Pareto shape estimate $k$.
    The effective sample size of the weights $w_s$ is $1 / \sum_s w_s^2$.

    Parameters
    ----------
    log_ratio
        Log of the importance ratio of each draw: the log joint density on
        the new training window minus the one on the window of the fit.

    Returns
    -------
    PsisWeights
        The normalized weights, Pareto $k$ and the effective sample size. All
        are NaN when the smoothing has no answer (very wide log ratios, a
        constant ratio, fewer than 25 draws).
    """
    from arviz_stats.base import array_stats

    pareto_k = float("nan")
    try:
        # arviz-stats warns on the weights of a window that is fitted again anyway.
        with np.errstate(all="ignore"):
            log_weights, pareto_k = array_stats.psislw(-log_ratio, r_eff=1, axis=-1)
    except ValueError:
        # Older arviz-stats raises for a flat tail and for fewer than 25 draws,
        # where newer versions return a NaN k: both lead to a new fit.
        log_weights = np.full_like(log_ratio, np.nan)
    weights = np.exp(log_weights)
    return PsisWeights(weights, float(pareto_k), float(1.0 / np.sum(weights**2)))


def systematic_resample(
    rng_key: Array, weights: Float[np.ndarray, " sample"]
) -> Int[np.ndarray, " sample"]:
    r"""Draw the indices of a systematic resample of weighted draws.

    One uniform number $u$ places the points $(s + u) / S$, $s = 0, \dots,
    S - 1$, on the cumulative weights, and point $s$ takes the draw whose
    interval it falls in. A draw of weight $w$ is taken $\lfloor S w \rfloor$
    or $\lceil S w \rceil$ times, and the indices are sorted, so the order of
    the draws (the chains, one after the other) is kept.

    Parameters
    ----------
    rng_key
        PRNG key of the one uniform number.
    weights
        Normalized weights of the draws.

    Returns
    -------
    Int[np.ndarray, "sample"]
        One index into the draws per draw, in increasing order.
    """
    num_draws = weights.shape[0]
    points = (np.arange(num_draws) + float(random.uniform(rng_key))) / num_draws
    return np.minimum(np.searchsorted(np.cumsum(weights), points), num_draws - 1)


@dataclass
class PsisFit:
    """The ``fit_fn`` that `make_psis_fit()` returns: it keeps the last fit between windows.

    Build it with `make_psis_fit()`, which documents the method and the
    arguments. The object holds the draws of the last fit, so use a new one
    for each `backtest()` call and each model.

    Attributes
    ----------
    fit_fn
        The wrapped fit.
    k_threshold
        Largest Pareto $k$ at which the last fit is kept.
    min_ess_fraction
        Smallest effective sample size of the weights, as a fraction of the
        number of draws, at which the last fit is kept.
    history
        Optional list that receives one `~~numpyro_forecast.typing.PsisRecord`
        per window.
    draws
        Draws of the latent sample sites of the last fit.
    shapes
        Shape of one draw of each latent sample site of the last fit, or
        ``None`` before the first fit.
    fit_window
        The ``(covariates, data)`` of the window of the last fit.
    reference
        Log joint density of ``draws`` on the window of the last fit, or
        ``None`` until a later window needs it.
    model
        The model object that ``log_joint_terms`` was compiled for.
    log_joint_terms
        The compiled pass of ``model`` (`compile_log_joint_terms()`).
    """

    fit_fn: FitFn
    k_threshold: float = 0.7
    min_ess_fraction: float = 0.5
    history: list[tuple[float, float, bool]] | None = None
    draws: dict[str, Array | np.ndarray] = field(default_factory=dict, init=False, repr=False)
    shapes: dict[str, tuple[int, ...]] | None = field(default=None, init=False, repr=False)
    fit_window: tuple[Array, Array] | None = field(default=None, init=False, repr=False)
    reference: np.ndarray | None = field(default=None, init=False, repr=False)
    model: ForecastModel | None = field(default=None, init=False, repr=False)
    log_joint_terms: LogJointTerms | None = field(default=None, init=False, repr=False)

    def __call__(
        self, rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array, /
    ) -> dict[str, Array | np.ndarray]:
        """Return the posterior of one training window: resampled draws or a new fit.

        Parameters
        ----------
        rng_key
            PRNG key of the window. A new fit gets it unchanged, and a
            resample draws its one uniform number from it.
        model
            The forecasting model.
        train_data
            Data of the training window.
        train_covariates
            Covariates of the training window.

        Returns
        -------
        dict[str, Array | np.ndarray]
            The draws of the latent sample sites of the model.

        Raises
        ------
        TypeError
            If ``fit_fn`` does not return a mapping.
        ValueError
            If the mapping lacks a latent sample site of the model or holds
            one with a wrong shape.
        """
        shapes = latent_site_shapes(model, train_covariates, train_data)
        record = PsisRecord(float("nan"), float("nan"), True)
        if shapes == self.shapes:
            psis = psis_weights(self.log_ratio(model, train_data, train_covariates))
            # One test for both guards: it is false for a NaN, so a NaN k is fitted again.
            keep = (
                psis.pareto_k <= self.k_threshold
                and psis.ess >= self.min_ess_fraction * psis.weights.shape[0]
            )
            record = PsisRecord(psis.pareto_k, psis.ess, not keep)
            if keep:
                self.record(record)
                index = systematic_resample(rng_key, psis.weights)
                return {name: value[index] for name, value in self.draws.items()}
        posterior = self.fit_fn(rng_key, model, train_data, train_covariates)
        self.draws = require_latent_draws(posterior, shapes)
        self.shapes, self.fit_window, self.reference = shapes, (train_covariates, train_data), None
        self.record(record)
        return self.draws

    def log_ratio(
        self, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> Float[np.ndarray, " sample"]:
        """Return the log importance ratio of each draw of the last fit for a new window.

        The log joint density of the draws on the new training window minus
        the one on the window of the last fit (`window_log_joint()`). The pass
        of the model is compiled at the first call for a model object, and the
        density on the window of the fit is computed at the first window that
        needs it.

        Parameters
        ----------
        model
            The forecasting model.
        train_data
            Data of the new training window.
        train_covariates
            Covariates of the new training window.

        Returns
        -------
        Float[np.ndarray, "sample"]
            The log ratio per draw, in float64.

        Raises
        ------
        RuntimeError
            If no fit is kept yet.
        """
        if self.fit_window is None:
            msg = "no fit is kept yet: the log ratio needs the window of a fit"
            raise RuntimeError(msg)
        if model is not self.model or self.log_joint_terms is None:
            self.model, self.log_joint_terms = model, compile_log_joint_terms(model)
        if self.reference is None:
            # Not at the fit: a window with other latent shapes never needs this pass.
            self.reference = window_log_joint(self.log_joint_terms, self.draws, *self.fit_window)
        new = window_log_joint(self.log_joint_terms, self.draws, train_covariates, train_data)
        return new - self.reference

    def record(self, record: PsisRecord) -> None:
        """Append the record of one window to ``history``, when there is one.

        Parameters
        ----------
        record
            Pareto $k$, the effective sample size of the weights and whether
            the window was fitted again.
        """
        if self.history is not None:
            self.history.append(record)


def make_psis_fit(
    fit_fn: FitFn,
    *,
    k_threshold: float = 0.7,
    min_ess_fraction: float = 0.5,
    history: list[tuple[float, float, bool]] | None = None,
) -> FitFn:
    r"""Wrap the ``fit_fn`` of a `backtest()` so that it fits only the windows that need a fit.

    A backtest fits the model once per window. The closure that this function
    returns calls ``fit_fn`` at the first window. At a later window it gives
    the draws of the last fit importance weights for the new training data and
    resamples them, and it calls ``fit_fn`` again only when the weights are not
    reliable. This is leave-future-out cross-validation with Pareto smoothed
    importance sampling (PSIS), the method of
    [Bürkner, Gabry and Vehtari (2020)](https://arxiv.org/abs/1902.06281),
    applied to the windows of `backtest()`.

    Let $D$ be the training data of a window. The posterior of window $w$ and
    the posterior of an earlier fitted window $\star$ differ by the ratio of
    the two joint densities:

    $$
    p(\theta \mid D_w) \propto p(\theta \mid D_\star) \,
    \frac{p(\theta, D_w)}{p(\theta, D_\star)} .
    $$

    The draws of the fit at $\star$, with weights from this ratio, therefore
    stand in for a fit at $w$. Each joint density is one pass over the draws
    with the model on the training window (`window_log_joint()`). It sums the
    terms of ``numpyro.infer.util.log_density``: the log density of every
    sample site, latent and observed, times its ``scale``. A prior that
    depends on the training data and a site under ``numpyro.handlers.scale``
    are thus counted. The same ratio is valid for expanding windows and for
    rolling windows, where old observations also leave.

    The weights come from `psis_weights()`, which smooths their tail and
    returns the Pareto shape estimate $k$. The closure keeps the last fit only
    when both guards pass:

    - $k$ is at most ``k_threshold``. A $k$ that is not a number (very wide
      log ratios, a window that adds no term such as a block of masked
      observations, fewer than 25 draws) fails this test, so the window is
      fitted again.
    - The effective sample size of the weights, $1 / \sum_s w_s^2$, is at
      least ``min_ess_fraction`` times the number of draws. $k$ measures the
      tail of the weights and not how few draws carry them, so $k$ alone
      keeps a fit for too many windows.

    A window whose latent sample sites have other names or shapes than those
    of the last fit is fitted again without a look at the weights.

    The closure returns a mapping of the latent sample sites at every window:
    those of a new fit, or the draws of the last fit resampled with the
    weights (`systematic_resample()`). It
    drops the deterministic sites of the fit, because they hold the values of
    the window of that fit;
    `~~numpyro_forecast.predictive.forecast()` and
    `~~numpyro_forecast.predictive.predict_in_sample()` compute them again
    from the returned draws.

    The option can pay when a fit costs much more than a pass over the
    training window. Check ``history`` on a short run first: it shows how
    many windows keep the last fit.

    - An MCMC posterior whose sites do not depend on the training length can
      gain: an additive `~~numpyro_forecast.models.ssoe()` model or a
      regression through `~~numpyro_forecast.models.predict()`. A window
      that keeps the last fit costs one pass and one trace of the model, and
      the first window after a fit costs one pass more.
    - When every window needs a new fit, the closure costs more than the
      plain fit: each such window adds up to two passes. A model with one
      latent per time step (`~~numpyro_forecast.models.innovations()`,
      `~~numpyro_forecast.models.markov_series()`) is fitted again at every
      window. On expanding windows its shapes change, and a window then adds
      only the trace of the model.
    - It is not for an SVI posterior. The weights correct for the new data and
      not for the error of the guide, and an SVI fit costs about as much as a
      pass. Use `backtest_vectorized()`.

    The model must be a function of its two arguments, ``covariates`` and
    ``data``, alone. The closure holds the last fit, so build a new closure
    for each `backtest()` call and each model:

    ```python
    from numpyro.infer import MCMC, NUTS


    def nuts_fit(rng_key, model, train_data, train_covariates):
        mcmc = MCMC(NUTS(model), num_warmup=500, num_samples=400, progress_bar=False)
        mcmc.run(rng_key, train_covariates, train_data)
        return mcmc.get_samples()


    history = []
    results = backtest(
        rng_key,
        model_fn,
        data,
        covariates,
        fit_fn=make_psis_fit(nuts_fit, history=history),
        min_train_window=140,
        test_window=14,
        stride=14,
        num_samples=400,
    )
    num_fits = sum(refit for _, _, refit in history)
    ```

    Parameters
    ----------
    fit_fn
        The fit to wrap (see `~~numpyro_forecast.typing.FitFn`). It must
        return the posterior mapping of an MCMC run, site name to array with
        the sample axis first, for example ``mcmc.get_samples()``. The draws
        must be a sample of the posterior: a fit that did not converge is
        kept for the next windows, and the guards do not see it.
    k_threshold
        Largest Pareto $k$ at which the last fit is kept. ``-inf`` fits every
        window again.
    min_ess_fraction
        Smallest effective sample size of the weights, as a fraction of the
        number of draws, at which the last fit is kept. The default is the
        safe end; a lower value keeps a fit for more windows at a larger
        error.
    history
        Optional list that receives one
        `~~numpyro_forecast.typing.PsisRecord` per window, in window order: a
        tuple ``(pareto_k, ess, refit)``. A window with no weights (the first
        fit, and a new fit after a change of the latent sites) gets
        ``(nan, nan, True)``.

    Returns
    -------
    FitFn
        A `PsisFit` for the ``fit_fn`` argument of `backtest()`. The pass over
        the draws compiles once per model object and window shape: once for
        the rolling windows of ``reuse_model=True``, and once per window for
        expanding windows.

    Raises
    ------
    TypeError
        From the closure, at the window of the fit, if ``fit_fn`` does not
        return a mapping. Return ``mcmc.get_samples()``.
    ValueError
        From the closure, at the window of the fit, if the mapping lacks a
        latent sample site of the model or holds one whose shape is not the
        sample axis followed by the shape of the site. Return
        ``mcmc.get_samples()``.
    """
    return PsisFit(fit_fn, k_threshold, min_ess_fraction, history)


@dataclass(frozen=True)
class VectorizedBacktestResult:
    """Result of a `backtest_vectorized()` run (all windows at once).

    Unlike `BacktestResult` this holds every window's values stacked
    along a leading window axis, because the windows are fitted, drawn, and
    scored in single vmapped passes rather than one call each. There are no
    per-window walltimes (a single fused computation covers all windows).

    Attributes
    ----------
    t0, t1, t2
        Train-begin, train/test split, and test-end time indices, each an
        integer array of shape ``(num_windows,)``.
    num_samples
        Number of forecast samples drawn per window.
    losses
        SVI loss history with shape ``(num_windows, num_steps)``.
    metrics
        Mapping of metric name to a ``(num_windows,)`` array of per-window
        values.
    predictions
        Stacked out-of-sample forecast samples with shape
        ``(num_windows, num_samples, *batch, test_window, obs)``, or ``None``
        unless ``keep_predictions=True``.
    truth
        Truth of every test window, ``data[..., t1:t2, :]`` stacked along the
        window axis, with shape ``(num_windows, *batch, test_window, obs)``, or
        ``None`` unless ``keep_predictions=True`` or ``log_density=True``.
    log_density
        Estimate of the forecast log density of each realized value, with
        shape ``(num_windows, *batch, test_window, obs)``, or ``None`` unless
        ``log_density=True``. See the field of the same name of
        `BacktestResult`.
    log_density_ess
        Effective sample size of each ``log_density`` cell, with the same
        shape, or ``None`` unless ``log_density=True``. See the field of the
        same name of `BacktestResult`.
    """

    t0: Array
    t1: Array
    t2: Array
    num_samples: int
    losses: Array
    metrics: dict[str, Array]
    predictions: Array | None = None
    truth: Array | None = None
    log_density: Array | None = None
    log_density_ess: Array | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a flat dictionary view.

        The view does not copy the arrays: ``predictions``, ``truth``,
        ``losses`` and the window indices are the same objects as on the result.
        The ``metrics``
        mapping is a shallow copy, so adding or replacing entries of the
        returned dictionary (or of that mapping) never changes the result. Use
        ``copy.deepcopy(result.to_dict())`` for an independent copy of the
        arrays.

        Returns
        -------
        dict[str, Any]
            All fields as a plain dictionary.
        """
        return _fields_view(self)


def _checked_metric(name: str, fn: Metric, pred: Array, truth: Array) -> Array:
    """Score one window with ``fn`` and check the result (see `scalar_metric_value()`)."""
    return scalar_metric_value(name, fn(pred, truth))


def _vmapped_metrics(
    metrics: Mapping[str, Metric], predictions: Array, truth: Array
) -> dict[str, Array]:
    """Score every window at once, returning ``name -> (num_windows,)`` arrays.

    Metrics are pure JAX scalar kernels (see
    `~~numpyro_forecast.typing.Metric`), so any mapping, default or
    custom, is scored by one ``vmap`` per metric over the leading window axis;
    the single device-to-host transfer is deferred to the caller. Integer
    forecasts and truth (a count model) are cast to the default float dtype
    once for all windows and metrics, so every metric sees floating arrays;
    an empty mapping returns before the cast allocates anything. The result
    of each metric is checked inside the ``vmap``, where it is the value of one
    window, so a metric that does not return a 0-d value raises a
    ``ValueError`` that names it, and a bool, integer, ``float8`` or
    ``float4`` result is cast to float inside the vmapped computation (a
    ``float6`` result keeps its dtype: XLA on CPU cannot convert it).
    """
    if not metrics:
        return {}
    predictions, truth = float_view(predictions), float_view(truth)
    try:
        return {
            name: jax.vmap(partial(_checked_metric, name, fn))(predictions, truth)
            for name, fn in metrics.items()
        }
    except (
        jax.errors.ConcretizationTypeError,
        jax.errors.TracerArrayConversionError,
        jax.errors.TracerIntegerConversionError,
        jax.errors.NonConcreteBooleanIndexError,
    ) as err:
        raise VectorizedMetricError() from err


def _require_scorable_metrics(
    metrics: Mapping[str, Metric], num_samples: int, truth: Array
) -> None:
    """Trace the vectorized scoring of ``metrics`` on the window shapes, before any fit.

    ``jax.eval_shape`` runs `_vmapped_metrics()` on abstract values only: it
    does no computation and no backend compile, so a metric that would fail
    the scoring after the fit (a result that is not 0-d or not real, a host
    conversion, a CRPS wrapped in a ``lambda`` with ``num_samples=1``) fails
    here first, with the same error. The trace is a ``jit``-style trace, so
    it is stricter than the eager ``vmap`` of the scoring after the fit:
    every value the metric builds is a tracer, constants included, and a
    host conversion of a ``jnp`` value computed from shapes or constants
    (``int(jnp.ceil(p.shape[0] * 0.1))``) raises `VectorizedMetricError`
    here although an eager ``vmap`` would accept it. That is the
    `~~numpyro_forecast.typing.Metric` contract (``jit``- and
    ``vmap``-compatible); compute static values with Python or ``math``. The
    forecast dtype is known only after the fit, so the draws are traced in
    the default float dtype. That is the dtype `_vmapped_metrics()` sees after
    its `float_view()` cast when the model draws integers (a count model) or
    the default float dtype; any other floating draws keep their dtype through
    `float_view()` (a ``float16`` forecast, or a ``float32`` one under x64),
    so the trace can differ from the scoring after the fit in the dtype only.
    The scoring after the fit checks the real forecasts again through the
    same `_vmapped_metrics()`. The trace calls each metric
    once more, on tracers, before the fit: a metric with a side effect (a
    counter, a log line) sees two calls per `backtest_vectorized()` run.

    Parameters
    ----------
    metrics
        Mapping of metric name to function.
    num_samples
        Number of forecast samples drawn per window.
    truth
        Stacked test windows of ``data``, shape ``(num_windows, *batch, test_window, obs)``.

    Raises
    ------
    ValueError
        If a metric result is not 0-d or does not have a real dtype (see
        `scalar_metric_value()`), or a metric raises it for these shapes.
    VectorizedMetricError
        If a metric is not a pure JAX function under a ``jit``-style trace
        (a host conversion, including one of a ``jnp`` value computed from
        shapes or constants).
    """
    pred_spec = jax.ShapeDtypeStruct(
        (truth.shape[0], num_samples, *truth.shape[1:]), jnp.result_type(float)
    )
    jax.eval_shape(partial(_vmapped_metrics, metrics), pred_spec, truth)


def _held_autoguides(value: object) -> Iterator[AutoGuide]:
    """Yield the autoguides an attribute value is or holds in a list or dict."""
    if isinstance(value, AutoGuide):
        yield value
    elif isinstance(value, list):
        yield from (v for v in value if isinstance(v, AutoGuide))
    elif isinstance(value, dict):
        yield from (v for v in value.values() if isinstance(v, AutoGuide))


def _nested_autoguides(guide: AutoGuide) -> Iterator[AutoGuide]:
    """Yield ``guide`` and every autoguide it holds, recursively.

    Covers the parts of an ``AutoGuideList`` and the global and local guides of
    an ``AutoSemiDAIS``: each one sets itself up and caches its own state.
    """
    yield guide
    for value in vars(guide).values():
        for held in _held_autoguides(value):
            yield from _nested_autoguides(held)


def _fresh_copy(guide: AutoGuide) -> AutoGuide:
    """Copy a fresh autoguide so that setting the copy up leaves ``guide`` unchanged.

    The setup of an autoguide assigns attributes and writes into containers
    that its ``__init__`` created (``_prototype_frame_full_sizes``, the parts
    list of an ``AutoGuideList``). So the copy gets its own attribute dict and
    its own copy of every list, dict and set attribute, and each autoguide it
    holds is copied in the same way. All other attributes, the model first of
    all, are shared: a deep copy would also copy whatever object the model is
    bound to, which can fail (an object that holds a lock, or a PRNG key
    under ``jit``).

    This relies on NumPyro (0.22) writing in place only into top-level
    containers of the guide: a setup that wrote into a nested container would
    leak traced values into ``guide``.
    """
    clone = copy.copy(guide)
    for name, value in list(vars(clone).items()):
        if isinstance(value, AutoGuide):
            setattr(clone, name, _fresh_copy(value))
        elif isinstance(value, list | dict | set):
            # A shallow copy keeps the container type (an OrderedDict stays one).
            fresh = copy.copy(value)
            if isinstance(fresh, list):
                fresh[:] = [_fresh_copy(v) if isinstance(v, AutoGuide) else v for v in fresh]
            elif isinstance(fresh, dict):
                for key, item in fresh.items():
                    if isinstance(item, AutoGuide):
                        fresh[key] = _fresh_copy(item)
            setattr(clone, name, fresh)
    return clone


def _window_key_streams(rng_key: Array, num_windows: int) -> tuple[Array, Array, Array]:
    """Derive disjoint per-window ``(init, posterior, forecast)`` key streams.

    ``fold_in(rng_key, i)`` is the window-``i`` parent and is used as a split
    parent only, never consumed directly: consuming a key that also parents a
    split gives streams with no independence guarantee.

    Parameters
    ----------
    rng_key
        Base PRNG key.
    num_windows
        Number of rolling windows.

    Returns
    -------
    tuple[Array, Array, Array]
        ``(init_keys, post_keys, fc_keys)``, each a stacked key array with a
        leading ``num_windows`` axis.
    """
    window_keys = jax.vmap(lambda i: random.fold_in(rng_key, i))(jnp.arange(num_windows))
    subkeys = jax.vmap(lambda k: random.split(k, 3))(window_keys)
    return subkeys[:, 0], subkeys[:, 1], subkeys[:, 2]


def backtest_vectorized(
    rng_key: Array,
    model_fn: ModelFactory,
    data: Array,
    covariates: Array,
    *,
    train_window: int,
    test_window: int,
    guide: Guide,
    optim: "_NumPyroOptim | None" = None,
    stride: int = 1,
    num_steps: int = 1_001,
    num_samples: int = 100,
    metrics: Mapping[str, Metric] | None = None,
    keep_predictions: bool = False,
    log_density: bool = False,
) -> VectorizedBacktestResult:
    """Rolling-window backtest with all windows fitted in one vmapped SVI run.

    Estimator-equivalent to `backtest()` with rolling windows and a fresh
    guide fitted on each window; it differs only in PRNG stream layout and
    float reduction order, so the equivalence is statistical, not bitwise.
    Model, guide, and SVI compile once regardless of the number of windows,
    giving order-of-magnitude wall-clock wins for tens of windows on small
    models.

    Each window fits its own copy of ``guide``. An autoguide sets itself up
    at its first init and keeps state that depends on the data of that init:
    the support transform of every latent site, the deterministic sites, and
    for ``AutoLaplaceApproximation`` the loss whose Hessian gives the
    covariance. The copy of each window sets up on that window's training
    data, so all of this state comes from the window, as with a fresh guide
    per window in `backtest()`.

    PRNG: ``fold_in(rng_key, i)`` is the window-``i`` parent, split into
    SVI-init, posterior-draw, and forecast subkeys (the parent itself is
    never consumed; see `_window_key_streams()`). With ``log_density=True``
    the density pass of window ``i`` gets key ``i`` of a split of
    ``fold_in(rng_key, num_windows)``, a parent that no window uses, so it
    changes none of the other keys. The SVI-init subkey keys
    the setup of the window's guide copy, so a random ``init_loc_fn`` (such
    as the default ``init_to_uniform``) starts each window from its own
    point, and so does a callable initializer in a hand-written guide, such
    as ``numpyro.param("loc", lambda key: random.normal(key))``. It also
    seeds the Monte Carlo ELBO estimate of every SVI step of the window
    (``svi.init`` keeps a key split from it in the SVI state).

    Parameters
    ----------
    rng_key
        Base PRNG key.
    model_fn
        Factory returning a fresh model; called exactly once (per-window model
        variation is unsupported here, use `backtest()`). Must return the
        same model object ``guide`` was built on (see ``guide`` below).
    data
        Dataset with time at axis ``-2``.
    covariates
        Covariates with time at axis ``-2`` (same duration as ``data``).
    train_window
        Fixed training-window length (``>= 1``).
    test_window
        Fixed test-window length (``>= 1``).
    guide
        Any guide for the model object ``model_fn`` returns (see
        `~~numpyro_forecast.typing.Guide`): an autoguide instance built on that
        same object, sampled through its ``sample_posterior``, or a hand-written
        guide function with the model's signature, sampled through
        ``numpyro.infer.Predictive(guide, params=...)`` on each window's
        training data:

        ```python
        model = make_model()
        backtest_vectorized(..., model_fn=lambda: model, guide=AutoNormal(model))
        backtest_vectorized(..., model_fn=lambda: model, guide=my_guide_fn)
        ```

        An autoguide must be a fresh instance that was never run or fitted:
        each window fits its own copy of it, and the instance you pass is left
        unchanged, so it can be passed again to a later call. Its
        ``init_loc_fn`` runs inside the vmapped fit, so it must be traceable
        by JAX (no NumPy conversion of the values it receives). The copy per
        window applies only when ``guide`` itself is an autoguide: an autoguide
        behind a handler (``handlers.scale(AutoNormal(model), ...)``) or called
        from a guide function is shared by all windows and set up once, on
        window 0, so its supports and Laplace covariance come from window 0.

    optim
        NumPyro optimizer; ``None`` uses ``numpyro.optim.Adam(0.01)``. For an
        optax optimizer, wrap it with ``numpyro.optim.optax_to_numpyro`` first.
    stride
        Step between successive windows (``>= 1``).
    num_steps
        Number of SVI steps per window.
    num_samples
        Number of forecast samples drawn per window. Must be positive, and at
        least 2 when ``metrics`` contains `eval_crps()` (as
        `DEFAULT_METRICS` does) or a `functools.partial()` of it. Both rules
        are checked before the fit. A CRPS inside another wrapper (a
        ``lambda`` or a ``jax.jit`` function) raises the error of
        `~~numpyro_forecast.metrics.crps_empirical()` instead, also before the
        fit (see ``metrics``).
    metrics
        Mapping of metric name to function; defaults to `DEFAULT_METRICS`.
        Each metric is vmapped over the window axis, so any pure-JAX mapping,
        including partial-bound variants such as
        ``{**DEFAULT_METRICS, "coverage": partial(eval_coverage, alpha=0.5)}``,
        is scored inside the single fused computation. Host-side metrics are
        unsupported here; use `backtest()`, or ``keep_predictions=True``
        and score on the host. The integer draws of a count model need no
        cast: the forecasts and the truth windows are cast to the default
        float dtype once before scoring, so every metric (a custom one
        included) receives floating arrays, while ``predictions`` keeps the
        dtype of the draws. A custom metric that needs the integer draws must
        read them from ``predictions`` (``keep_predictions=True``) or cast
        back inside the metric. Before the fit, the scoring is traced with
        ``jax.eval_shape`` on the shapes of the windows (no computation), so a
        metric that breaks the `~~numpyro_forecast.typing.Metric` contract
        fails before any window is fitted; that trace calls each metric once
        more, on tracers. It is a ``jit``-style trace, so a metric must be
        ``jit``-compatible as `~~numpyro_forecast.typing.Metric` says: a host
        conversion of a ``jnp`` value, even one computed from shapes or
        constants (``int(jnp.ceil(p.shape[0] * 0.1))``), raises
        `VectorizedMetricError`; compute static values with Python or
        ``math`` instead. A bool, integer, ``float8`` or ``float4`` metric
        result is cast to float (a ``float6`` one keeps its dtype: XLA on CPU
        cannot convert it), so every entry of
        ``VectorizedBacktestResult.metrics`` has a floating dtype. A metric
        function called with ``by`` returns one value per slice, so it raises
        ``ValueError`` before the fit; for scores per step, see
        ``keep_predictions``.
    keep_predictions
        If ``True``, retain the stacked forecast samples on
        ``VectorizedBacktestResult.predictions`` and the truth of every test
        window, ``data[..., t1:t2, :]``, on ``VectorizedBacktestResult.truth``.
        To score the samples per forecast step, pass the window axis as one
        more ``by`` axis of a metric function:

        ```python
        eval_crps(jnp.moveaxis(result.predictions, 1, 0), result.truth, by=(0, -2))
        ```

        The result has shape ``(num_windows, test_window)``. This form takes
        ``batch_size``, while ``jax.vmap`` over a metric with ``batch_size``
        set fails, because the chunked path stages its values on the host.
    log_density
        If ``True``, also score each realized value of every test window with
        its forecast log density, and store the estimate and its effective
        sample size on ``VectorizedBacktestResult.log_density`` and
        ``VectorizedBacktestResult.log_density_ess``, and the truth on
        ``VectorizedBacktestResult.truth``. After the forecasts, one more
        vmapped pass calls
        `~~numpyro_forecast.predictive.forecast_log_density()` on the
        ``num_samples`` posterior draws of each window and reduces over the
        draws on the device. The model must meet the contract of that
        function. Before the fit, the model is traced on the shapes of window
        0, with no computation, so a model that cannot be scored raises before
        the fit. A latent site of the model that the guide does not sample is
        reported with a
        `~~numpyro_forecast.exceptions.MissingPosteriorSiteWarning`. The
        forecasts, the losses and the metrics are the same as with
        ``log_density=False``.

    Returns
    -------
    VectorizedBacktestResult
        The stacked per-window losses, metrics, and window indices.

    Raises
    ------
    ValueError
        If ``data`` or ``covariates`` has fewer than two axes (time must be at
        axis ``-2``), if their durations differ, if ``num_samples`` is too
        small (see ``num_samples``), if ``guide`` is an autoguide that is
        already set up (see ``guide``), or if ``metrics`` is not empty and the
        model's ``"forecast"`` site does not have the shape of ``data`` over
        the test window. Also, before the fit, if a metric returns a value that
        is not 0-d or does not have a bool, integer or floating dtype for one
        window: the message names the metric and gives the shape and dtype it
        returned for one window. With ``log_density=True``, before the fit,
        if the model cannot be scored (see
        `~~numpyro_forecast.predictive.forecast_log_density()`), and after
        the fit if the posterior fails a check of that function.
    BacktestWindowError
        If ``train_window``, ``test_window``, or ``stride`` is ``< 1``, or
        there is no room for a single window.
    RuntimeError
        If the SVI loss of a window is not finite at the first step (no valid
        start on that window), after the fit and before the forecasts. When an
        eager init of the first such window gives NumPyro's own error (for
        example no valid initial parameters), that error is raised instead;
        an eager init of window 0 before the fit raises it for window 0.
    VectorizedMetricError
        If a metric is not a pure JAX function under a ``jit``-style trace: it
        forces a host conversion (``float(...)``, ``int(...)``, ``range(...)``,
        Python list indexing or a NumPy call on a traced value, including a
        ``jnp`` value computed only from shapes or constants) or builds a
        value-dependent shape (a boolean mask index such as ``x[x > 0]``).
        Raised before the fit, from the trace of the scoring (see ``metrics``).
    """
    require_time_axis("data", data)
    require_time_axis("covariates", covariates)
    if data.shape[-2] != covariates.shape[-2]:
        msg = "data and covariates must share the time axis length"
        raise ValueError(msg)
    duration = data.shape[-2]
    _require_backtest_windows(
        duration,
        train_window=train_window,
        min_train_window=None,
        test_window=test_window,
        min_test_window=None,
        stride=stride,
    )
    resolved_metrics = DEFAULT_METRICS if metrics is None else metrics
    _require_metrics_before_fit(num_samples, resolved_metrics)
    if isinstance(guide, AutoGuide) and any(
        g.prototype_trace is not None for g in _nested_autoguides(guide)
    ):
        msg = (
            f"backtest_vectorized needs a fresh guide, but the {type(guide).__name__} passed "
            "(or an autoguide it holds) was already run or fitted, so it keeps the shapes, "
            "supports and data of that earlier call; pass a fresh instance built the same "
            "way, for example guide=AutoNormal(model). Each window fits its own copy of the "
            "guide and the instance you pass stays unchanged"
        )
        raise ValueError(msg)

    last_start = duration - train_window - test_window
    starts = jnp.arange(0, last_start + 1, stride)

    @no_type_check
    def slice_one(t0: Array) -> tuple[Array, Array, Array, Array]:
        train_d = lax.dynamic_slice_in_dim(data, t0, train_window, axis=-2)
        train_c = lax.dynamic_slice_in_dim(covariates, t0, train_window, axis=-2)
        hor_c = lax.dynamic_slice_in_dim(covariates, t0, train_window + test_window, axis=-2)
        truth = lax.dynamic_slice_in_dim(data, t0 + train_window, test_window, axis=-2)
        return train_d, train_c, hor_c, truth

    train_d, train_c, hor_c, truth = jax.vmap(slice_one)(starts)
    # The fit is the expensive part, so a metric that breaks the Metric contract fails
    # here, from a trace of the scoring on the window shapes (no compute, no compile).
    _require_scorable_metrics(resolved_metrics, num_samples, truth)

    model = model_fn()
    if log_density:
        require_scorable_density(model, train_d[0], hor_c[0], truth[0])
    resolved_optim = Adam(0.01) if optim is None else optim

    @no_type_check
    def window_svi() -> SVI:
        # An autoguide sets itself up at its first init and caches the
        # data-dependent state of that init on the instance (support transforms,
        # deterministic sites, the Laplace loss). Each window therefore sets up
        # its own copy, and the caller's guide is never set up, so no tracer of
        # the vmapped fit leaks into it.
        window_guide = _fresh_copy(guide) if isinstance(guide, AutoGuide) else guide
        return SVI(model, window_guide, resolved_optim, Trace_ELBO())

    @no_type_check
    def fit_and_draw_one(
        init_key: Array, post_key: Array, d: Array, c: Array
    ) -> tuple[dict[str, Array], Array]:
        svi = window_svi()
        state = svi.init(init_key, c, d)

        def step(carry: object, _: None) -> tuple[object, Array]:
            carry, loss = svi.update(carry, c, d)
            return carry, loss

        state, losses = lax.scan(step, state, length=num_steps)
        params = svi.get_params(state)
        # An autoguide samples its own posterior; any other guide is a plain
        # NumPyro program, sampled by replaying it under its learned params on
        # the window's training data (the same args it was fitted with).
        if isinstance(svi.guide, AutoGuide):
            posterior = svi.guide.sample_posterior(
                post_key, params, c, d, sample_shape=(num_samples,)
            )
        else:
            posterior = Predictive(svi.guide, params=params, num_samples=num_samples)(
                post_key, c, d
            )
        return posterior, losses

    init_keys, post_keys, fc_keys = _window_key_streams(rng_key, int(starts.shape[0]))
    # NumPyro raises its errors for a bad model or start (no valid initial point,
    # an unsupported site) only on concrete values; under vmap the fit returns NaN
    # silently. So one eager init of a throwaway copy on window 0, with the key of
    # window 0, runs first, and fails fast.
    window_svi().init(init_keys[0], train_c[0], train_d[0])
    posterior, losses = jax.jit(jax.vmap(fit_and_draw_one))(init_keys, post_keys, train_d, train_c)
    # A start can be valid on window 0 and not on a later window (init_loc_fn and
    # the supports use each window's data). Such a window has a non-finite loss
    # from the first step on, so its fit and forecasts are NaN.
    bad = np.flatnonzero(~np.isfinite(np.asarray(losses[:, 0]))) if num_steps > 0 else []
    if len(bad):
        # Same key as the vmapped init, so the same start: NumPyro names the cause.
        window_svi().init(init_keys[bad[0]], train_c[bad[0]], train_d[bad[0]])
        msg = (
            f"the SVI loss of the windows with t0 = {[int(starts[w]) for w in bad]} is not "
            "finite at the first step, so their fits and forecasts are NaN; check the model "
            "and the guide's init_loc_fn on those windows, or fit them one at a time with "
            "backtest() to see the error"
        )
        raise RuntimeError(msg)

    @no_type_check
    def forecast_one(key: Array, post_w: dict[str, Array], d: Array, hc: Array) -> Array:
        pred = Predictive(model, posterior_samples=post_w, return_sites=[Site.FORECAST])
        return pred(key, hc, d)[Site.FORECAST]

    predictions = jax.jit(jax.vmap(forecast_one))(fc_keys, posterior, train_d, hor_c)

    # Every window shares the forecast and truth shapes, so one comparison covers all of
    # them. A custom metric would otherwise broadcast a mismatched forecast silently.
    if resolved_metrics and predictions.shape[2:] != truth.shape[1:]:
        msg = (
            f"the model's 'forecast' site has shape {predictions.shape[2:]} per draw, but "
            f"each test window of data has shape {truth.shape[1:]}; the forecast site must "
            "have the shape of data over the test window, (..., test_window, obs)"
        )
        raise ValueError(msg)
    metric_values = _vmapped_metrics(resolved_metrics, predictions, truth)

    density = density_ess = None
    if log_density:
        # A parent that no window uses: the window parents are fold_in(rng_key, i < num_windows).
        num_windows = int(starts.shape[0])
        density_keys = random.split(random.fold_in(rng_key, num_windows), num_windows)
        density, density_ess = jax.jit(
            jax.vmap(
                lambda key, post, d, hc, truth_w: log_predictive_density(
                    forecast_log_density(key, model, post, d, hc, truth_w)
                )
            )
        )(density_keys, posterior, train_d, hor_c, truth)

    return VectorizedBacktestResult(
        t0=starts,
        t1=starts + train_window,
        t2=starts + train_window + test_window,
        num_samples=num_samples,
        losses=losses,
        metrics=metric_values,
        predictions=predictions if keep_predictions else None,
        truth=truth if keep_predictions or log_density else None,
        log_density=density,
        log_density_ess=density_ess,
    )


def results_to_dataframe(
    results: "Sequence[BacktestResult] | VectorizedBacktestResult",
) -> "pd.DataFrame":
    """Flatten backtest results into a tidy one-row-per-window ``DataFrame``.

    Columns are prefix-namespaced so metric and in-sample-metric names never
    collide: window metrics become ``metric_<name>`` and in-sample metrics
    ``train_metric_<name>``, alongside the window indices ``t0``/``t1``/``t2``,
    ``num_samples``, and ``walltime``. Forecast samples are excluded. Windows
    may carry different metric sets (e.g. via ``backtest(per_window_metrics=...)``);
    the union of columns is used and missing entries are left as ``NaN``.

    A `VectorizedBacktestResult` from `backtest_vectorized()` is also
    accepted; it produces the same ``metric_<name>`` columns for the same metric
    set, but has no ``train_metric_*`` or ``walltime`` columns (a vectorized run
    has no per-window walltimes), which are simply absent.

    Parameters
    ----------
    results
        A sequence of `BacktestResult` from `backtest()`, or a single
        `VectorizedBacktestResult` from `backtest_vectorized()`.

    Returns
    -------
    pandas.DataFrame
        One row per window with the namespaced columns described above.

    Raises
    ------
    ImportError
        If ``pandas`` is not installed (``pip install numpyro_forecast[dataframes]``).
    """
    pandas = require("pandas", extra="dataframes")
    if isinstance(results, VectorizedBacktestResult):
        return pandas.DataFrame(_vectorized_rows(results))
    rows: list[dict[str, Any]] = []
    for result in results:
        row: dict[str, Any] = {
            "t0": result.t0,
            "t1": result.t1,
            "t2": result.t2,
            "num_samples": result.num_samples,
            "walltime": result.walltime,
        }
        for name, value in result.metrics.items():
            row[f"metric_{name}"] = value
        for name, value in result.train_metrics.items():
            row[f"train_metric_{name}"] = value
        rows.append(row)
    return pandas.DataFrame(rows)


def _vectorized_rows(result: VectorizedBacktestResult) -> list[dict[str, Any]]:
    """Build one namespaced row dict per window from a vectorized result."""
    t0 = [int(x) for x in result.t0]
    t1 = [int(x) for x in result.t1]
    t2 = [int(x) for x in result.t2]
    metric_columns = {name: [float(x) for x in values] for name, values in result.metrics.items()}
    rows: list[dict[str, Any]] = []
    for i in range(len(t0)):
        row: dict[str, Any] = {
            "t0": t0[i],
            "t1": t1[i],
            "t2": t2[i],
            "num_samples": result.num_samples,
        }
        for name, column in metric_columns.items():
            row[f"metric_{name}"] = column[i]
        rows.append(row)
    return rows
