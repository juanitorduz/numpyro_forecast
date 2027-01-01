# predictive.draws_log_density()

Return the log density of `truth` under the forecast distribution of each draw.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/predictive.py#L1171-L1207)

``` python
predictive.draws_log_density(
    rng_key,
    model,
    posterior,
    covariates,
    data,
    truth,
)
```

The pass of [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density) over one chunk of posterior draws: one key per draw, then [draw_log_density()](../reference/predictive.draw_log_density.md#numpyro_forecast.predictive.draw_log_density) under `jax.vmap`.

## Parameters

`rng_key: Array`  
PRNG key of the chunk.

`model: ForecastModel`  
The forecasting model.

`posterior: Mapping[str, Array | np.ndarray]`  
Posterior draws of the chunk, with the sample axis first.

`covariates: Array`  
Covariates over the training window and the horizon.

`data: Array`  
Data of the training window.

`truth: Shaped[Array, " *batch future obs"]`  
Realized values over the horizon.

## Returns

`Float[Array, "sample *batch future obs"]`  
The log density of each cell for each draw.
