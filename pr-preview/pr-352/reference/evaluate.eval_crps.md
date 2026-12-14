# evaluate.eval_crps()

Empirical CRPS averaged over all data elements, or over the axes not in `by`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L290-L370)

``` python
evaluate.eval_crps(
    pred,
    truth,
    *,
    batch_size=None,
    by=None,
)
```

A pure JAX kernel; with the default `by=None` it returns a 0-d array and is a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric). An integer `pred` or `truth` (the draws of a count model) is cast to the default float dtype (`float_view()`), one `batch_size` block at a time on the chunked path.

## Parameters

`pred: Real[ArrayLike, " sample *batch"]`  
Forecast samples with the sample axis first.

`truth: Real[ArrayLike, " *batch"]`  
Ground-truth values (matching `pred` without the sample axis).

`batch_size: int | None = None`  
Optional number of flattened data cells (the product of the batch shape, e.g. time times series) evaluated on the accelerator per pass; the sample axis is never chunked. With host-resident inputs (e.g. draws sampled with `device="host"`) this bounds accelerator memory by `sample * batch_size` values plus the CRPS sort workspace instead of the full panel, since both `pred` and `truth` are staged as NumPy views before chunking, whatever their own memory kind. Chunking only changes the summation order of the final mean (results are equal to float tolerance, not bitwise); at or above the cell count the single-pass path runs instead, which moves any host-committed operand back to device memory first (`float_view()`) so either `pred` or `truth` (or both) may be host-committed regardless of `batch_size`. `None` (default) evaluates in one pass. It works with `by` too: the chunked path averages the per-cell values over the axes not in `by` on the host.

`by: IntScalar | Sequence[IntScalar] | None = None`  
Axes of `truth` to keep: one axis or a sequence of axes, a negative axis counted from the end of `truth`. The per-cell CRPS values ([crps_empirical()](../reference/metrics.crps_empirical.md#numpyro_forecast.metrics.crps_empirical)) are averaged over the other axes, so `by=-2` gives one CRPS per forecast step and `by=(-3, -2)` one CRPS per series and step of a `(series, time, obs)` panel. Every slice holds the same number of cells, so the plain mean of the `by` scores is the score with `by=None`. A NaN cell makes only the slices that hold it NaN. `by` must be static under `jax.jit`: bind it with `functools.partial()` or pass `static_argnames="by"`. With `by` set the function is not a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric): [evaluate_forecast()](../reference/evaluate.evaluate_forecast.md#numpyro_forecast.evaluate.evaluate_forecast) raises `ValueError` when it checks the result, [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) raises it before the first fit for a `functools.partial()` that binds `by`, and [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) raises it before the fit. `None` (default) averages over every cell.

## Returns

`Array`  
The mean empirical CRPS: a 0-d array for `by=None`, else one value per slice, with one axis per `by` axis in the order given (shape `(truth.shape[-2],)` for `by=-2`).

## Raises

`ValueError`  
If `pred` has fewer than 2 forecast samples or `truth.shape` is not `pred.shape[1:]` (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)), or if `by` names no axis, an axis outside `truth` or the same axis twice.
