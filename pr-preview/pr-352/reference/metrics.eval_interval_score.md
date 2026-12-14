# metrics.eval_interval_score()

Mean Winkler interval score for the central `alpha` prediction interval.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/metrics.py#L218-L288)

``` python
metrics.eval_interval_score(
    pred,
    truth,
    *,
    alpha=0.9,
    by=None,
)
```

For the central `alpha` interval $`[l, u]`$ (the $`(1-\alpha)/2`$ and $`1-(1-\alpha)/2`$ quantiles), the interval score is $`(u - l) + \tfrac{2}{1-\alpha}\big[(l - y)\mathbf 1_{y<l} + (y - u)\mathbf 1_{y>u}\big]`$, averaged over all data elements (or over the axes not in `by`). It rewards narrow intervals and penalizes ground truth falling outside them; lower is better. A pure JAX kernel; with the default `by=None` it returns a 0-d array and is a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric). `pred` and `truth` are moved to device memory first (`float_view()`), so either (or both) may be host-committed, e.g. draws sampled with `device="host"`. An integer operand (the draws of a count model) is cast to the default float dtype in the same step.

## Parameters

`pred: Real[ArrayLike, " sample *batch"]`  
Forecast samples with the sample axis first.

`truth: Real[ArrayLike, " *batch"]`  
Ground-truth values (matching `pred` without the sample axis).

`alpha: float = 0.9`  
Nominal interval level in `(0, 1)`.

`by: IntScalar | Sequence[IntScalar] | None = None`  
Axes of `truth` to keep: one axis or a sequence of axes, a negative axis counted from the end of `truth`. The per-cell scores are averaged over the other axes, so `by=-2` gives one score per forecast step and `by=(-3, -2)` one score per series and step of a `(series, time, obs)` panel. Every slice holds the same number of cells, so the plain mean of the `by` scores is the score with `by=None`. A NaN cell makes only the slices that hold it NaN. `by` must be static under `jax.jit`: bind it with `functools.partial()` or pass `static_argnames="by"`. With `by` set the function is not a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric): [evaluate_forecast()](../reference/evaluate.evaluate_forecast.md#numpyro_forecast.evaluate.evaluate_forecast) raises `ValueError` when it checks the result, [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) raises it before the first fit for a `functools.partial()` that binds `by`, and [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) raises it before the fit. `None` (default) averages over every cell.

## Returns

`Array`  
The mean interval score: a 0-d array for `by=None`, else one value per slice, with one axis per `by` axis in the order given (shape `(truth.shape[-2],)` for `by=-2`). NaN when a `truth` value or a forecast draw is NaN (see [DEFAULT_METRICS](../reference/evaluate.DEFAULT_METRICS.md#numpyro_forecast.evaluate.DEFAULT_METRICS)).

## Raises

`ValueError`  
If `alpha` is not strictly inside `(0, 1)`, `pred` has no forecast samples, or `truth.shape` is not `pred.shape[1:]` (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)), or if `by` names no axis, an axis outside `truth` or the same axis twice.
