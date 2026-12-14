# evaluate.eval_mae()

Mean absolute error using the forecast sample median as point estimate.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L71-L125)

``` python
evaluate.eval_mae(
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
Axes of `truth` to keep: one axis or a sequence of axes, a negative axis counted from the end of `truth`. The absolute errors are averaged over the other axes, so `by=-2` gives one MAE per forecast step and `by=(-3, -2)` one MAE per series and step of a `(series, time, obs)` panel. Every slice holds the same number of cells, so the plain mean of the `by` scores is the score with `by=None`. A NaN cell makes only the slices that hold it NaN. `by` must be static under `jax.jit`: bind it with `functools.partial()` or pass `static_argnames="by"`. With `by` set the function is not a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric): [evaluate_forecast()](../reference/evaluate.evaluate_forecast.md#numpyro_forecast.evaluate.evaluate_forecast) raises `ValueError` when it checks the result, [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) raises it before the first fit for a `functools.partial()` that binds `by`, and [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) raises it before the fit. `None` (default) averages over every cell.

## Returns

`Array`  
The mean absolute error: a 0-d array for `by=None`, else one value per slice, with one axis per `by` axis in the order given (shape `(truth.shape[-2],)` for `by=-2`).

## Raises

`ValueError`  
If `pred` has no forecast samples or `truth.shape` is not `pred.shape[1:]` (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)), or if `by` names no axis, an axis outside `truth` or the same axis twice.
