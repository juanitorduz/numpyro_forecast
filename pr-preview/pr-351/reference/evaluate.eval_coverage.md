# evaluate.eval_coverage()

Empirical coverage of the central `alpha` prediction interval.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L276-L339)

``` python
evaluate.eval_coverage(
    pred,
    truth,
    *,
    alpha=0.9,
    batch_size=None,
)
```

The central `alpha` interval is bounded by the `(1 - alpha) / 2` and `1 - (1 - alpha) / 2` quantiles of the forecast samples; the metric is the fraction of ground-truth values that fall inside it. A well-calibrated forecast has coverage close to `alpha`. A pure JAX scalar kernel (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)); bind a non-default level with `functools.partial(eval_coverage, alpha=...)`. An integer `pred` or `truth` (the draws of a count model) is cast to the default float dtype (`float_view()`), one `batch_size` block at a time on the chunked path.

## Parameters

`pred: Real[ArrayLike, " sample *batch"]`  
Forecast samples with the sample axis first.

`truth: Real[ArrayLike, " *batch"]`  
Ground-truth values (matching `pred` without the sample axis).

`alpha: float = 0.9`  
Nominal interval level in `(0, 1)`; defaults to `0.9`.

`batch_size: int | None = None`  
Optional number of flattened data cells evaluated on the accelerator per pass (see [eval_crps()](../reference/evaluate.eval_crps.md#numpyro_forecast.evaluate.eval_crps); the sample axis is never chunked). Coverage is a count of exact 0/1 indicators, so chunking recovers the identical count; only the precision of the final division differs from the single pass. Either path accepts a host-committed `pred` or `truth` (or both); the single pass moves them to device memory first (`float_view()`). `None` (default) evaluates in one pass.

## Returns

`Array`  
The fraction of ground truth inside the central `alpha` interval, as a scalar array. NaN when a `truth` value or a forecast draw is NaN (see [DEFAULT_METRICS](../reference/evaluate.DEFAULT_METRICS.md#numpyro_forecast.evaluate.DEFAULT_METRICS)), instead of counting that cell as a miss.

## Raises

`ValueError`  
If `alpha` is not strictly inside `(0, 1)`, `pred` has no forecast samples, or `truth.shape` is not `pred.shape[1:]` (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)).
