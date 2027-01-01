# evaluate.posterior_forecast()

Forecast a test window from the posterior draws that a `fit_fn` returned.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/evaluate.py#L1128-L1182)

``` python
evaluate.posterior_forecast(
    rng_key,
    model,
    train_data,
    train_covariates,
    full_covariates,
    num_samples,
    /,
    *,
    fit,
    batch_size=None,
)
```

The default `forecast_fn` of [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) with a `fit_fn` (a [FitForecastFn](../reference/typing.FitForecastFn.md#numpyro_forecast.typing.FitForecastFn)): one call of [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) on the draws, with one forecast draw per posterior draw.

## Parameters

`rng_key: Array`  
PRNG key of the forecast.

`model: ForecastModel`  
The forecasting model.

`train_data: Array`  
Data of the training window.

`train_covariates: Array`  
Covariates of the training window. Not used.

`full_covariates: Array`  
Covariates over the training window and the test window.

`num_samples: int`  
The `num_samples` of the backtest. The fit must hold this many draws of every site.

`fit: Any`  
The return value of `fit_fn`: posterior draws by site name, with the sample axis first (`mcmc.get_samples()` or [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)).

`batch_size: int | None = None`  
Optional chunk size over the draws, as in [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast).

## Returns

`Array | np.ndarray`  
Forecast draws with shape `(num_samples, *batch, future, obs)`.

## Raises

`TypeError`  
If `fit` is not a mapping.

`ValueError`  
If `fit` does not hold `num_samples` draws of every site.
