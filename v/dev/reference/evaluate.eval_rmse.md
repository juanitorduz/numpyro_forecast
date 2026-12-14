# evaluate.eval_rmse()

Root mean squared error using the forecast sample mean as point estimate.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/evaluate.py#L131-L175)

``` python
evaluate.eval_rmse(
    pred,
    truth,
    *,
    by=None,
)
```

A pure JAX kernel; with the default `by=None` it returns a 0-d array and is a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric). `pred` and `truth` are moved to device memory first (`float_view()`), so either (or both) may be host-committed, e.g. draws sampled with `device="host"`. An integer operand (the draws of a count model) is cast to the default float dtype in the same step.

## Parameters

`pred: Real[ArrayLike, " sample *batch"]`  
Forecast samples with the sample axis first.

`truth: Real[ArrayLike, " *batch"]`  
Ground-truth values (matching `pred` without the sample axis).

`by: IntScalar | Sequence[IntScalar] | None = None`  
Axes of `truth` to keep. The squared errors are averaged over the other axes and the root is taken after the mean, so `by=-2` gives one RMSE per forecast step; a NaN cell makes only its slices NaN. With `by` set the function is not a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric) (see there for the `by` rules).

## Returns

`Array`  
The root mean squared error: a 0-d array for `by=None`, else one value per slice, with the `by` axes in the order given.

## Raises

`ValueError`  
If `pred` has no forecast samples or `truth.shape` is not `pred.shape[1:]` (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)), or if `by` names no axis, an axis outside `truth` or the same axis twice.
