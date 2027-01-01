# typing.InSampleFn

A closure that draws in-sample predictions and may fit the model first.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/typing.py#L295-L317)

``` python
typing.InSampleFn()
```

Called by [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) (only when `eval_train=True`) positionally. Returns in-sample posterior-predictive samples with the sample axis first, shape `(num_samples, *batch, t1 - t0, obs)`. The same `batch_size`/host-offload notes as [ForecastFn](../reference/typing.ForecastFn.md#numpyro_forecast.typing.ForecastFn) apply.

## Methods

| Name | Description |
|----|----|
| [\_\_call\_\_()](#numpyro_forecast.typing.InSampleFn.__call__) | Return in-sample predictive draws, fitting the model if needed. |

### \_\_call\_\_()

Return in-sample predictive draws, fitting the model if needed.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/typing.py#L306-L317)

``` python
__call__(
    rng_key,
    model,
    train_data,
    train_covariates,
    num_samples,
    /,
    *,
    batch_size=None,
)
```
