# evaluate.run_window()

Fit, forecast and score one window of a backtest.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L988-L1180)

``` python
evaluate.run_window(
    rng_key,
    t0,
    t1,
    t2,
    *,
    data,
    covariates,
    model_fn,
    shared_model,
    forecast_fn,
    in_sample_fn,
    num_samples,
    batch_size,
    metrics,
    per_window_metrics,
    transform,
    eval_train,
    keep_predictions,
    fit_fn=None,
    log_density=False,
    check_density=False,
    host_predictions=False,
)
```

The body of the loop of [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest), which checks its arguments once before the first window: call [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) unless you need one window alone. The window trains on `data[t0:t1]` and is scored on `data[t1:t2]`.

## Parameters

`rng_key: Array`  
PRNG key of the window. The forecast, the in-sample draws, the fit and the log density each get their own key from it.

`t0: int`  
First time index of the training window.

`t1: int`  
First time index of the test window.

`t2: int`  
Time index after the end of the test window.

`data: Array`  
Observed data with time at axis `-2`.

`covariates: Array`  
Covariates with time at axis `-2` and the duration of `data`.

`model_fn: ModelFactory`  
Factory of the model. Called once for this window when `shared_model` is `None`.

`shared_model: ForecastModel | None`  
The model of every window, or `None`.

`forecast_fn: ForecastFn | FitForecastFn`  
Closure that forecasts the test window ([ForecastFn](../reference/typing.ForecastFn.md#numpyro_forecast.typing.ForecastFn), or [FitForecastFn](../reference/typing.FitForecastFn.md#numpyro_forecast.typing.FitForecastFn) with `fit_fn`).

`in_sample_fn: InSampleFn | FitInSampleFn | None`  
Closure that draws the in-sample predictive, or `None`. Read only with `eval_train=True`.

`num_samples: int`  
Number of forecast draws.

`batch_size: int | None`  
Chunk size that the closures and the log density get, or `None`.

`metrics: Mapping[str, Metric]`  
Metrics by name.

`per_window_metrics: Callable[[int, int, int], Mapping[str, Metric]] | None`  
`None`, or a function of `(t0, t1, t2)` that returns more metrics for this window, such as a scaled error that reads the training data.

`transform: Callable[[Array, Array], tuple[Array, Array]] | None`  
`None`, or a function of the draws and the truth that returns both on the scale of the metrics.

`eval_train: bool`  
Whether to score the in-sample draws of the training window.

`keep_predictions: bool`  
Whether the result keeps the draws and the truth.

`fit_fn: FitFn | None = None`  
`None`, or the closure that fits the model once for the window ([FitFn](../reference/typing.FitFn.md#numpyro_forecast.typing.FitFn)). The other closures get its return value as `fit`.

`log_density: bool = False`  
Whether to score the log density of the truth under the posterior that `fit_fn` returns ([forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density)).

`check_density: bool = False`  
Whether to check first that the model can be scored (`require_scorable_density()`). [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) sets it for the first window.

`host_predictions: bool = False`  
Whether the kept draws move to host memory after the window is scored (`host_resident()`).

## Returns

`BacktestResult`  
The scores of the window, its wall time, and the kept arrays.

## Raises

`TypeError`  
If `log_density` is set and `fit_fn` does not return a mapping.
