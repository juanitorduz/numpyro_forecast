# typing.Guide

A NumPyro guide for a [ForecastModel](../reference/typing.ForecastModel.md#numpyro_forecast.typing.ForecastModel): a callable with the model's signature.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/typing.py#L186-L206)

``` python
typing.Guide()
```

A guide is called with the same `(covariates, data=None)` arguments as the model it approximates, so this Protocol has the same shape as [ForecastModel](../reference/typing.ForecastModel.md#numpyro_forecast.typing.ForecastModel). Both an autoguide instance (`numpyro.infer.autoguide.AutoGuide` subclasses are callables) and a hand-written guide function satisfy it structurally; nothing needs to subclass it. [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) samples an autoguide through its `sample_posterior` and any other guide through `numpyro.infer.Predictive(guide, params=...)`.

The same runtime caveat as [ForecastModel](../reference/typing.ForecastModel.md#numpyro_forecast.typing.ForecastModel) applies: the beartype hook's `isinstance` check on a `runtime_checkable` Protocol reduces to `callable(guide)` (Python never inspects signatures at runtime), while `ty` checks the signature structurally at the call site.

## Methods

| Name | Description |
|----|----|
| [\_\_call\_\_()](#numpyro_forecast.typing.Guide.__call__) | Run the guide against `covariates` and optional `data`. |

### \_\_call\_\_()

Run the guide against `covariates` and optional `data`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/typing.py#L205-L206)

``` python
__call__(
    covariates,
    data=None,
    /,
)
```
