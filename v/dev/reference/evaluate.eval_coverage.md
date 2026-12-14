# evaluate.eval_coverage()

Empirical coverage of the central `alpha` prediction interval.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/evaluate.py#L350-L429)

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
Axes of `truth` to keep. The 0/1 indicators are averaged over the other axes, so `by=-2` gives one coverage per forecast step; a NaN cell makes only its slices NaN. With `by` set the function is not a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric) (see there for the `by` rules).

## Returns

`Array`  
The fraction of ground truth inside the central `alpha` interval: a 0-d array for `by=None`, else one value per slice, with the `by` axes in the order given. NaN when a `truth` value or a forecast draw is NaN (see [DEFAULT_METRICS](../reference/evaluate.DEFAULT_METRICS.md#numpyro_forecast.evaluate.DEFAULT_METRICS)), instead of counting that cell as a miss.

## Raises

`ValueError`  
If `alpha` is not strictly inside `(0, 1)`, `pred` has no forecast samples, or `truth.shape` is not `pred.shape[1:]` (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)), or if `by` names no axis, an axis outside `truth` or the same axis twice.
