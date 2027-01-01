# predictive.draw_log_density()

Return the log density of `truth` under the forecast distribution of one draw.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/predictive.py#L1119-L1168)

``` python
predictive.draw_log_density(
    rng_key,
    model,
    draw,
    covariates,
    data,
    truth,
)
```

One pass of [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density): the model runs once with the sample sites of `draw` substituted ([posterior_site_value()](../reference/predictive.posterior_site_value.md#numpyro_forecast.predictive.posterior_site_value)), the future latents are drawn with `rng_key`, and the distribution of the `"obs_future"` site scores each cell of `truth` ([cell_log_prob()](../reference/surgery.cell_log_prob.md#numpyro_forecast.surgery.cell_log_prob)).

## Parameters

`rng_key: Array`  
PRNG key of the future path.

`model: ForecastModel`  
The forecasting model.

`draw: Mapping[str, Array]`  
One posterior draw: site name to value, without a sample axis.

`covariates: Array`  
Covariates over the training window and the horizon.

`data: Array`  
Data of the training window.

`truth: Shaped[Array, " *batch future obs"]`  
Realized values over the horizon.

## Returns

`Float[Array, "*batch future obs"]`  
The log density of each cell. A cell with a missing (NaN) realized value is NaN: NumPyro scores a NaN as outside the support, but a missing value has no density.

## Raises

`ValueError`  
If the model fails a check of `require_density_site()` or of [cell_log_prob()](../reference/surgery.cell_log_prob.md#numpyro_forecast.surgery.cell_log_prob).
