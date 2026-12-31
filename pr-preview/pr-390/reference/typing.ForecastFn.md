# typing.ForecastFn

A closure that forecasts a model's test horizon and may fit the model first.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L215-L253)

``` python
typing.ForecastFn()
```

Called by [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) positionally, with `full_covariates` spanning the *full* window (train followed by test, i.e. `covariates[..., t0:t2, :]`) and `batch_size` forwarded unchanged from [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) so a chunked closure can bound its own device memory. Returns forecast samples with the sample axis first, shape `(num_samples, *batch, t2 - t1, obs)`. The draws may stay in host memory (e.g. via `device="host"`): a jax Array committed to the CPU backend device or, without a CPU backend, a NumPy array. Every metric in [DEFAULT_METRICS](../reference/evaluate.DEFAULT_METRICS.md#numpyro_forecast.evaluate.DEFAULT_METRICS) accepts such a `pred` or `truth` (or both), in any mix and regardless of `batch_size`, moving a host-resident operand to device memory first where needed; draws already on-device avoid that hop for the metrics scored every window. The parameters are positional-only so a closure keeps its own parameter names. At runtime the beartype hook only checks that the value is callable (Python protocols never inspect signatures). At the [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) call site `ty` checks that the closure matches this Protocol or [FitForecastFn](../reference/typing.FitForecastFn.md#numpyro_forecast.typing.FitForecastFn), but not that it matches the `fit_fn` mode: [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) checks that before the first fit. Return [ForecastOutput](../reference/typing.ForecastOutput.md#numpyro_forecast.typing.ForecastOutput) (the draws and the posterior behind them) when `backtest(..., log_density=True)` must score the posterior; return the bare draws otherwise.

## Methods

| Name | Description |
|----|----|
| [\_\_call\_\_()](#numpyro_forecast.typing.ForecastFn.__call__) | Return forecast draws for the test window, fitting the model if needed. |

### \_\_call\_\_()

Return forecast draws for the test window, fitting the model if needed.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L241-L253)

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
    batch_size=None,
)
```
