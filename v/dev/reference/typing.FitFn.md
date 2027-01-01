# typing.FitFn

A closure that fits a model on one backtest training window.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/typing.py#L239-L266)

``` python
typing.FitFn()
```

Called once per window by [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) when its `fit_fn` argument is set. The returned object is passed unchanged as the keyword-only `fit` argument of [FitForecastFn](../reference/typing.FitForecastFn.md#numpyro_forecast.typing.FitForecastFn) and, when `eval_train=True`, [FitInSampleFn](../reference/typing.FitInSampleFn.md#numpyro_forecast.typing.FitInSampleFn). It may be any fitted state, such as a posterior sample dictionary, an SVI result, or an MCMC object. With `backtest(..., log_density=True)` it must be the posterior sample dictionary, because [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) scores it. The parameters are positional-only so a closure keeps its own parameter names. At runtime the beartype hook only checks that the value is callable (Python protocols never inspect signatures); `ty` checks the signature structurally at the [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) call site. Neither checks that the predictive closures accept `fit`: [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) checks that before the first fit.

## Methods

| Name | Description |
|----|----|
| [\_\_call\_\_()](#numpyro_forecast.typing.FitFn.__call__) | Fit on the training window and return the fitted state. |

### \_\_call\_\_()

Fit on the training window and return the fitted state.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/typing.py#L258-L266)

``` python
__call__(
    rng_key,
    model,
    train_data,
    train_covariates,
    /,
)
```
