# evaluate.BacktestResult

Per-window result of a [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) run.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/evaluate.py#L587-L660)

``` python
evaluate.BacktestResult(
    t0,
    t1,
    t2,
    num_samples,
    walltime,
    metrics,
    train_metrics=dict(),
    prediction=None,
    truth=None,
    log_density=None,
    log_density_ess=None,
)
```

## Attributes

`t0, t1, t2`  
Train-begin, train/test split, and test-end time indices.

`num_samples: int`  
Number of forecast samples drawn.

`walltime: float`  
Wall-clock seconds for the window's timed `forecast_fn` call. When [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) receives `fit_fn`, this includes both `fit_fn` and `forecast_fn`. It never includes `in_sample_fn`, transforms, metric scoring, or the density pass of `log_density=True`.

`metrics: dict[str, float]`  
Mapping of metric name to value for the window.

`train_metrics: dict[str, float]`  
Mapping of metric name to in-sample value for the window. Empty unless [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) was called with `eval_train=True`.

`prediction: Array | np.ndarray | None`  
Out-of-sample forecast samples for the window (sample axis leading), or `None` unless [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) was called with `keep_predictions=True`.

`truth: Array | np.ndarray | None`  
Truth of the test window after `transform`, with shape `(*batch, future, obs)`: the values that `prediction` was scored against. `None` unless [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) was called with `keep_predictions=True` or `log_density=True`.

`log_density: Array | np.ndarray | None`  
Estimate of the forecast log density of each realized value of the test window, on the scale of `data` (before `transform`), with shape `(*batch, future, obs)`. Higher is better. A missing (NaN) realized value gives NaN, and a value outside the support of the observation family gives `-inf`. See [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density). `None` unless [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) was called with `log_density=True`.

`log_density_ess: Array | np.ndarray | None`  
Effective sample size of each `log_density` cell, with the same shape: the number of posterior draws that carry the estimate. It is zero where `log_density` is `-inf` and NaN for a missing realized value. See [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density). `None` unless `log_density=True`.

## Methods

| Name | Description |
|----|----|
| [to_dict()](#numpyro_forecast.evaluate.BacktestResult.to_dict) | Return a flat dictionary view (Pyro-style access). |

### to_dict()

Return a flat dictionary view (Pyro-style access).

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/evaluate.py#L643-L660)

``` python
to_dict()
```

The view does not copy the arrays: `prediction` and `truth` are the same objects as `self.prediction` and `self.truth`, so an in-place write to a NumPy `prediction` changes the result. The `metrics` and `train_metrics` mappings are shallow copies, so adding or replacing entries of the returned dictionary (or of those mappings) never changes the result. Use `copy.deepcopy(result.to_dict())` for an independent copy of the arrays.

#### Returns

`dict[str, Any]`  
All fields as a plain dictionary.
