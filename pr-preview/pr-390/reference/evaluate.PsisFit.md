# evaluate.PsisFit

The `fit_fn` that [make_psis_fit()](../reference/evaluate.make_psis_fit.md#numpyro_forecast.evaluate.make_psis_fit) returns: it keeps the last fit between windows.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L1879-L2027)

``` python
evaluate.PsisFit(
    fit_fn,
    k_threshold=0.7,
    min_ess_fraction=0.5,
    history=None,
)
```

Build it with [make_psis_fit()](../reference/evaluate.make_psis_fit.md#numpyro_forecast.evaluate.make_psis_fit), which documents the method and the arguments. The object holds the draws of the last fit, so use a new one for each [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) call and each model.

## Attributes

`fit_fn: FitFn`  
The wrapped fit.

`k_threshold: float`  
Largest Pareto $`k`$ at which the last fit is kept.

`min_ess_fraction: float`  
Smallest effective sample size of the weights, as a fraction of the number of draws, at which the last fit is kept.

`history: list[tuple[float, float, bool]] | None`  
Optional list that receives one [PsisRecord](../reference/typing.PsisRecord.md#numpyro_forecast.typing.PsisRecord) per window.

`draws: dict[str, Array | np.ndarray]`  
Draws of the latent sample sites of the last fit.

`shapes: dict[str, tuple[int, …]] | None`  
Shape of one draw of each latent sample site of the last fit, or `None` before the first fit.

`fit_window: tuple[Array, Array] | None`  
The `(covariates, data)` of the window of the last fit.

`reference: np.ndarray | None`  
Log joint density of `draws` on the window of the last fit, or `None` until a later window needs it.

`model: ForecastModel | None`  
The model object that `log_joint_terms` was compiled for.

`log_joint_terms: LogJointTerms | None`  
The compiled pass of `model` ([compile_log_joint_terms()](../reference/evaluate.compile_log_joint_terms.md#numpyro_forecast.evaluate.compile_log_joint_terms)).

## Methods

| Name | Description |
|----|----|
| [\_\_call\_\_()](#numpyro_forecast.evaluate.PsisFit.__call__) | Return the posterior of one training window: resampled draws or a new fit. |
| [log_ratio()](#numpyro_forecast.evaluate.PsisFit.log_ratio) | Return the log importance ratio of each draw of the last fit for a new window. |
| [record()](#numpyro_forecast.evaluate.PsisFit.record) | Append the record of one window to `history`, when there is one. |

### \_\_call\_\_()

Return the posterior of one training window: resampled draws or a new fit.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L1926-L1974)

``` python
__call__(
    rng_key,
    model,
    train_data,
    train_covariates,
    /,
)
```

#### Parameters

`rng_key: Array`  
PRNG key of the window. A new fit gets it unchanged, and a resample draws its one uniform number from it.

`model: ForecastModel`  
The forecasting model.

`train_data: Array`  
Data of the training window.

`train_covariates: Array`  
Covariates of the training window.

#### Returns

`dict[str, Array | np.ndarray]`  
The draws of the latent sample sites of the model.

#### Raises

`TypeError`  
If `fit_fn` does not return a mapping.

`ValueError`  
If the mapping lacks a latent sample site of the model or holds one with a wrong shape.

### log_ratio()

Return the log importance ratio of each draw of the last fit for a new window.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L1976-L2015)

``` python
log_ratio(
    model,
    train_data,
    train_covariates,
)
```

The log joint density of the draws on the new training window minus the one on the window of the last fit ([window_log_joint()](../reference/evaluate.window_log_joint.md#numpyro_forecast.evaluate.window_log_joint)). The pass of the model is compiled at the first call for a model object, and the density on the window of the fit is computed at the first window that needs it.

#### Parameters

`model: ForecastModel`  
The forecasting model.

`train_data: Array`  
Data of the new training window.

`train_covariates: Array`  
Covariates of the new training window.

#### Returns

`Float[np.ndarray, sample]`  
The log ratio per draw, in float64.

#### Raises

`RuntimeError`  
If no fit is kept yet.

### record()

Append the record of one window to `history`, when there is one.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L2017-L2027)

``` python
record(record)
```

#### Parameters

`record: PsisRecord`  
Pareto $`k`$, the effective sample size of the weights and whether the window was fitted again.
