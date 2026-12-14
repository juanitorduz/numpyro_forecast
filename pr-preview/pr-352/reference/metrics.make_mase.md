# metrics.make_mase()

Build a Mean Absolute Scaled Error metric scaled by `train_data`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/metrics.py#L309-L458)

``` python
metrics.make_mase(
    train_data,
    *,
    seasonality=1,
    by=None,
)
```

MASE divides the forecast MAE (using the sample median as point estimate) by the in-sample MAE of the seasonal-naive forecast on `train_data`, `mean(|y_t - y_{t-seasonality}|)`. A pair with a NaN value (a missing observation) is left out of this mean, as R's `forecast::accuracy()` does ([source](https://github.com/robjhyndman/forecast/blob/master/R/errors.R)), so a training window with a gap still gets a scale. The scale is computed once at factory time; the returned metric takes `(pred, truth)`, and with the default `by=None` it returns a 0-d array and is a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric). `train_data` and the returned metric's `pred`/`truth` are all moved to device memory first (`float_view()`), so any of them may be host-committed, e.g. draws sampled with `device="host"`. Integer counts are cast to the default float dtype in the same step, so the seasonal-naive differences of `train_data` are computed in floating point: in the integer dtype a `uint8` difference wraps and the `abs` of the `int16` minimum stays negative.

## Parameters

`train_data: Real[ArrayLike, " *batch time obs_dim"]`  
Training data with time at axis `-2`; leading batch axes are allowed and the seasonal-naive scale is averaged over all axes. Integer counts are accepted.

`seasonality: int = 1`  
Seasonal period (`>= 1`); `1` is the random-walk naive baseline.

`by: IntScalar | Sequence[IntScalar] | None = None`  
Axes of `truth` to keep, bound when the metric is built: one axis or a sequence of axes, a negative axis counted from the end. It is checked against the axes of `train_data`, which `truth` must have. With `by` set, each slice gets its own seasonal-naive scale: the sum of `|y_t - y_{t-seasonality}|` over the count of observed pairs (both values non-NaN), with the sum and the count taken over the time axis and over every axis not in `by`. The scale never keeps the time axis: `by=-2` alone uses the pooled scale, and `by=(-2, -3)` uses one scale per series for every step. A slice whose scale is zero (a constant series) or that has no observed pair gives NaN; it does not raise. The value of a slice is the mean of `|median(pred) - truth|` over the axes not in `by`, divided by the scale of the slice. The plain mean of the `by` scores is the score with `by=None` for `by=-2` only, because other slices have their own scales. Two warnings:

- on intermittent demand many series have a zero scale, so average the `by` scores with `numpy.nanmean()`;
- a step profile with one scale per series is the mean over the series axis `a` of `by=(-2, a)` (`-3` for a `(series, time, obs)` panel, `-1` when the series are the columns), not `by=-2`, which divides every series by the pooled scale.

With `by` set the metric is not a [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric): the drivers raise `ValueError` when they check its result (see [eval_mae()](../reference/evaluate.eval_mae.md#numpyro_forecast.evaluate.eval_mae) for the other `by` rules). `None` (default) uses one pooled scale and returns a 0-d array.

## Returns

`Metric`  
A `(pred, truth)` callable computing MASE: a 0-d array for `by=None`, else one value per slice, with one axis per `by` axis in the order given; in the floating dtype of `pred` either way. It raises `ValueError` if `pred` has no forecast samples or `truth.shape` is not `pred.shape[1:]` (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)), and, with `by` set, unless `truth` has as many axes as `train_data` and the length of `train_data` on every `by` axis other than the time axis.

## Raises

`ValueError`  
If `seasonality < 1`, `train_data` is not longer than `seasonality` along the time axis, the seasonal-naive scale is not finite (a pair of non-NaN values `seasonality` steps apart holds inf, no such pair exists, or the seasonal differences overflow the dtype of `train_data`), or the scale is zero (every pair of non-NaN values `seasonality` steps apart is equal, as in a constant series; MASE is then undefined). These checks use the pooled scale, also with `by` set. Also if `by` names no axis, an axis outside `train_data` or the same axis twice.
