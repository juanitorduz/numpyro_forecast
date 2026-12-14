# metrics.eval_pinball()

Mean pinball (quantile) loss of the forecast `quantile`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/metrics.py#L118-L174)

``` python
metrics.eval_pinball(
    pred,
    truth,
    *,
    quantile=0.5,
    by=None,
)
```

The pinball loss for the forecast $`\hat q`$ of quantile $`\tau`$ is $`\max(\tau (y - \hat q), (\tau - 1)(y - \hat q))`$, averaged over all data elements (or over the axes not in `by`). At `quantile=0.5` it is half the mean absolute error. A pure JAX kernel; with the default `by=None` it returns a 0-d array and is a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric). `quantile` is static so each level specializes its own branch. `pred` and `truth` are moved to device memory first (`float_view()`), so either (or both) may be host-committed, e.g. draws sampled with `device="host"`. An integer operand (the draws of a count model) is cast to the default float dtype in the same step.

## Parameters

`pred: Real[ArrayLike, " sample *batch"]`  
Forecast samples with the sample axis first.

`truth: Real[ArrayLike, " *batch"]`  
Ground-truth values (matching `pred` without the sample axis).

`quantile: float = 0.5`  
Target quantile in `(0, 1)`.

`by: IntScalar | Sequence[IntScalar] | None = None`  
Axes of `truth` to keep. The per-cell losses are averaged over the other axes, so `by=-2` gives one loss per forecast step; a NaN cell makes only its slices NaN. With `by` set the function is not a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric) (see there for the `by` rules).

## Returns

`Array`  
The mean pinball loss: a 0-d array for `by=None`, else one value per slice, with the `by` axes in the order given.

## Raises

`ValueError`  
If `quantile` is not strictly inside `(0, 1)`, `pred` has no forecast samples, or `truth.shape` is not `pred.shape[1:]` (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)), or if `by` names no axis, an axis outside `truth` or the same axis twice.
