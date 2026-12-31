# typing.FitForecastFn

A closure that forecasts a test horizon from a shared fitted state.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L284-L310)

``` python
typing.FitForecastFn()
```

This is the shared-fit counterpart of [ForecastFn](../reference/typing.ForecastFn.md#numpyro_forecast.typing.ForecastFn). It receives the object returned by [FitFn](../reference/typing.FitFn.md#numpyro_forecast.typing.FitFn) as the keyword-only `fit` argument; all other arguments, return shapes, host-offload behavior, and `batch_size` forwarding follow the [ForecastFn](../reference/typing.ForecastFn.md#numpyro_forecast.typing.ForecastFn) contract. Return `ForecastOutput(draws, posterior)` when `backtest(..., log_density=True)` must score the posterior (`ForecastOutput(draws, fit)` when `fit` is the posterior mapping); return the bare draws otherwise.

## Methods

| Name | Description |
|----|----|
| [\_\_call\_\_()](#numpyro_forecast.typing.FitForecastFn.__call__) | Return forecast draws for the test window from `fit`. |

### \_\_call\_\_()

Return forecast draws for the test window from `fit`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L297-L310)

``` python
__call__(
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
