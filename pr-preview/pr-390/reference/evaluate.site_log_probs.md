# evaluate.site_log_probs()

Return the log density of every sample site of `model` at one posterior draw.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L1732-L1757)

``` python
evaluate.site_log_probs(
    model,
    draw,
    covariates,
    data,
)
```

The terms that `numpyro.infer.util.log_density` adds: the log density of each sample site, latent and observed, times its `scale` (`numpyro.infer.util.compute_log_probs`).

## Parameters

`model: ForecastModel`  
The forecasting model.

`draw: dict[str, Array]`  
One posterior draw of the latent sample sites, without a sample axis.

`covariates: Array`  
Covariates of one training window.

`data: Array`  
Data of that window.

## Returns

`dict[str, Array]`  
Site name to the log density of the site, with the shape of the site.
