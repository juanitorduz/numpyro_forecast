# typing.ForecastOutput

The forecast draws of a backtest window together with the posterior behind them.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L186-L212)

``` python
typing.ForecastOutput()
```

A forecast closure of [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) (a [ForecastFn](../reference/typing.ForecastFn.md#numpyro_forecast.typing.ForecastFn) or a [FitForecastFn](../reference/typing.FitForecastFn.md#numpyro_forecast.typing.FitForecastFn)) returns it in place of the bare draws when `backtest(..., log_density=True)` needs the posterior: [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) then scores the realized values of the window with [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density) on `posterior`. With `fit_fn`, a closure whose fit is the posterior mapping returns `ForecastOutput(draws, fit)`.

## Attributes

`draws: Array | np.ndarray`  
Forecast samples with the sample axis first, shape `(num_samples, *batch, t2 - t1, obs)`, as [ForecastFn](../reference/typing.ForecastFn.md#numpyro_forecast.typing.ForecastFn) returns them.

`posterior: Mapping[str, Any]`  
Posterior samples of the latent sites of the fit, sample axis leading (`mcmc.get_samples()` or [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior), not the SVI `params`). It may hold more draws than `draws`: the density pass draws one future path per posterior row, and more paths lower the error of its estimate.
