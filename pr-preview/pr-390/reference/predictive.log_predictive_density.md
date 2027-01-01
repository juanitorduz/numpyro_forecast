# predictive.log_predictive_density()

Reduce the per-draw log densities of [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density) over the draws.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/predictive.py#L1210-L1248)

``` python
predictive.log_predictive_density(log_density)
```

With $`L_s`$ the log density of a cell under draw $`s`$ of $`S`$, the estimate of the log predictive density of the cell and its effective sample size are

``` math
\log \frac{1}{S} \sum_s \exp L_s, \qquad
\frac{\left( \sum_s \exp L_s \right)^2}{\sum_s \exp 2 L_s} ,
```

both computed in log space. The effective sample size is the number of draws that carry the mean: near $`S`$ when every draw counts, near one when one draw dominates.

## Parameters

`log_density: Float[ArrayLike, " sample *cells"]`  
Log densities with the sample axis first, the result of [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density). A host-resident result is moved to the default device.

## Returns

`LogPredictiveDensity`  
The estimate per cell and its effective sample size. The effective sample size is zero where the estimate is `-inf` (the expression is NaN there). A cell with a missing (NaN) realized value has NaN densities, and both results are NaN for it. The function works under `jax.jit` and `jax.vmap`.
