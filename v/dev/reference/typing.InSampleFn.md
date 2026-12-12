# typing.InSampleFn

A closure that fits a model on a training window and scores its in-sample fit.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L219-L241)

``` python
typing.InSampleFn()
```

Called by [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) (only when `eval_train=True`) positionally. Returns in-sample posterior-predictive samples with the sample axis first, shape `(num_samples, *batch, t1 - t0, obs)`. The same `batch_size`/host-offload notes as [ForecastFn](../reference/typing.ForecastFn.md#numpyro_forecast.typing.ForecastFn) apply.

## Methods

| Name | Description |
|----|----|
| [\_\_call\_\_()](#numpyro_forecast.typing.InSampleFn.__call__) | Fit on the training window and return in-sample predictive draws. |

### \_\_call\_\_()

Fit on the training window and return in-sample predictive draws.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L230-L241)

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
