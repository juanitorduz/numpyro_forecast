# typing.FitInSampleFn

A closure that draws in-sample predictions from a shared fitted state.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/typing.py#L327-L349)

``` python
typing.FitInSampleFn()
```

This is the shared-fit counterpart of [InSampleFn](../reference/typing.InSampleFn.md#numpyro_forecast.typing.InSampleFn). It receives the same object as [FitForecastFn](../reference/typing.FitForecastFn.md#numpyro_forecast.typing.FitForecastFn) through the keyword-only `fit` argument; all other arguments, return shapes, host-offload behavior, and `batch_size` forwarding follow the [InSampleFn](../reference/typing.InSampleFn.md#numpyro_forecast.typing.InSampleFn) contract.

## Methods

| Name | Description |
|----|----|
| [\_\_call\_\_()](#numpyro_forecast.typing.FitInSampleFn.__call__) | Return in-sample predictive draws from `fit`. |

### \_\_call\_\_()

Return in-sample predictive draws from `fit`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/typing.py#L337-L349)

``` python
__call__(
    rng_key,
    model,
    train_data,
    train_covariates,
    num_samples,
    /,
    *,
    fit,
    batch_size=None,
)
```
