# evaluate.eval_coverage()

Empirical coverage of the central `alpha` prediction interval.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L390-L479)

``` python
evaluate.eval_coverage(
    pred,
    truth,
    *,
    alpha=0.9,
    batch_size=None,
    by=None,
)
```

The central `alpha` interval is bounded by the `(1 - alpha) / 2` and `1 - (1 - alpha) / 2` quantiles of the forecast samples; the metric is the fraction of ground-truth values that fall inside it. A well-calibrated forecast has coverage close to `alpha`. A pure JAX kernel; with the default `by=None` it returns a 0-d array and is a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric). Bind a non-default level with `functools.partial(eval_coverage, alpha=...)`. An integer `pred` or `truth` (the draws of a count model) is cast to the default float dtype (`float_view()`), one `batch_size` block at a time on the chunked path.

## Parameters

`pred: Real[ArrayLike, " sample *batch"]`  
Forecast samples with the sample axis first.

`truth: Real[ArrayLike, " *batch"]`  
Ground-truth values (matching `pred` without the sample axis).

`alpha: float = 0.9`  
Nominal interval level in `(0, 1)`; defaults to `0.9`.

`batch_size: int | None = None`  
Optional number of flattened data cells evaluated on the accelerator per pass (see [eval_crps()](../reference/evaluate.eval_crps.md#numpyro_forecast.evaluate.eval_crps); the sample axis is never chunked). Coverage is a count of exact 0/1 indicators, so chunking recovers the identical count; only the precision of the final division differs from the single pass. Either path accepts a host-committed `pred` or `truth` (or both); the single pass moves them to device memory first (`float_view()`). `None` (default) evaluates in one pass. It works with `by` too: the chunked path averages the indicators over the axes not in `by` on the host, in `float64`.

`by: IntScalar | Sequence[IntScalar] | None = None`  
Axes of `truth` to keep: one axis or a sequence of axes, a negative axis counted from the end of `truth`. The 0/1 indicators are averaged over the other axes, so `by=-2` gives one coverage per forecast step and `by=(-3, -2)` one coverage per series and step of a `(series, time, obs)` panel. Every slice holds the same number of cells, so the plain mean of the `by` scores is the score with `by=None`. A NaN cell makes only the slices that hold it NaN. `by` must be static under `jax.jit`: bind it with `functools.partial()` or pass `static_argnames="by"`. With `by` set the function is not a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric): [evaluate_forecast()](../reference/evaluate.evaluate_forecast.md#numpyro_forecast.evaluate.evaluate_forecast) raises `ValueError` when it checks the result, [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) raises it before the first fit for a `functools.partial()` that binds `by`, and [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) raises it before the fit. `None` (default) averages over every cell.

## Returns

`Array`  
The fraction of ground truth inside the central `alpha` interval: a 0-d array for `by=None`, else one value per slice, with one axis per `by` axis in the order given (shape `(truth.shape[-2],)` for `by=-2`). NaN when a `truth` value or a forecast draw is NaN (see [DEFAULT_METRICS](../reference/evaluate.DEFAULT_METRICS.md#numpyro_forecast.evaluate.DEFAULT_METRICS)), instead of counting that cell as a miss.

## Raises

`ValueError`  
If `alpha` is not strictly inside `(0, 1)`, `pred` has no forecast samples, or `truth.shape` is not `pred.shape[1:]` (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)), or if `by` names no axis, an axis outside `truth` or the same axis twice.
