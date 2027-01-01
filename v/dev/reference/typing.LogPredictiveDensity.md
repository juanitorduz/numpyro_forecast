# typing.LogPredictiveDensity

Estimate of the log predictive density of each cell and how many draws carry it.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/typing.py#L364-L380)

``` python
typing.LogPredictiveDensity()
```

The result of [log_predictive_density()](../reference/predictive.log_predictive_density.md#numpyro_forecast.predictive.log_predictive_density). It unpacks as `log_density, ess`.

## Attributes

`log_density: Float[Array, " *cells"]`  
Log of the mean density over the draws, with shape `(*cells)`.

`ess: Float[Array, " *cells"]`  
Effective sample size of that mean, with the same shape: between zero and the number of draws.
