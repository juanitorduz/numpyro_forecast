# metrics.make_mase()

Build a Mean Absolute Scaled Error metric scaled by `train_data`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/metrics.py#L239-L324)

``` python
metrics.make_mase(
    train_data,
    *,
    seasonality=1,
)
```

MASE divides the forecast MAE (using the sample median as point estimate) by the in-sample MAE of the seasonal-naive forecast on `train_data`, `mean(|y_t - y_{t-seasonality}|)`. A pair with a NaN value (a missing observation) is left out of this mean, as R's `forecast::accuracy()` does ([source](https://github.com/robjhyndman/forecast/blob/master/R/errors.R)), so a training window with a gap still gets a scale. The scale is computed once at factory time; the returned metric has the standard scalar-array signature (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)). `train_data` and the returned metric's `pred`/`truth` are all moved to device memory first (`float_view()`), so any of them may be host-committed, e.g. draws sampled with `device="host"`. Integer counts are cast to the default float dtype in the same step, so the seasonal-naive differences of `train_data` are computed in floating point: in the integer dtype a `uint8` difference wraps and the `abs` of the `int16` minimum stays negative.

## Parameters

`train_data: Real[ArrayLike, " *batch time obs_dim"]`  
Training data with time at axis `-2`; leading batch axes are allowed and the seasonal-naive scale is averaged over all axes. Integer counts are accepted.

`seasonality: int = 1`  
Seasonal period (`>= 1`); `1` is the random-walk naive baseline.

## Returns

`Metric`  
A `(pred, truth)` callable computing MASE as a scalar array. It raises `ValueError` if `pred` has no forecast samples or `truth.shape` is not `pred.shape[1:]` (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)).

## Raises

`ValueError`  
If `seasonality < 1`, `train_data` is not longer than `seasonality` along the time axis, the seasonal-naive scale is not finite (a pair of non-NaN values `seasonality` steps apart holds inf, no such pair exists, or the seasonal differences overflow the dtype of `train_data`), or the scale is zero (every pair of non-NaN values `seasonality` steps apart is equal, as in a constant series; MASE is then undefined).
