# predictive.log_predictive_density()

Reduce the per-draw log densities of [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density) over the draws.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/predictive.py#L1235-L1291)

``` python
predictive.log_predictive_density(log_density)
```

With $`L_s`$ the log density of a cell under draw $`s`$ of $`S`$, the estimate of the log predictive density of the cell and its effective sample size are

``` math
\log \frac{1}{S} \sum_s \exp L_s, \qquad
\frac{\left( \sum_s \exp L_s \right)^2}{\sum_s \exp 2 L_s} ,
```

both computed in log space. The effective sample size is the number of draws that carry the mean: near $`S`$ when every draw counts, near one when one draw dominates. It is clipped at $`S`$, which rounding would otherwise pass when the draws are almost equal.

For $`S`$ independent draws, the first-order (delta method) estimate of the squared Monte Carlo standard error of the log density of a cell is $`1 / \text{ESS} - 1 / S`$, with $`\text{ESS}`$ the effective sample size that this function returns. The estimate of the bias of the log density is minus half of that value, so the log density is low on average (equations 3 and 5 of Vehtari and Bockting 2026). The estimate of the squared standard error understates the error when few draws carry a cell (it is always below 1), and the paper uses a tail model there.

## Parameters

`log_density: Float[ArrayLike, " sample *cells"]`  
Log densities with the sample axis first, the result of [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density). A host-resident result is moved to the default device.

## Returns

`LogPredictiveDensity`  
The estimate per cell and its effective sample size. The effective sample size is zero where the estimate is `-inf` (the expression is NaN there). A cell with a missing (NaN) realized value has NaN densities, and both results are NaN for it. The function works under `jax.jit` and `jax.vmap`.

## References

Aki Vehtari, Florence Bockting (2026). "When can we trust Bayesian cross-validation computation? Diagnostics and new methods". arXiv:2611.41286.
