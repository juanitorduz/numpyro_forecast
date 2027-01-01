# exceptions.MissingPosteriorSiteWarning

A latent site or a parameter of the model has no value from the fit.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/exceptions.py#L155-L175)

``` python
exceptions.MissingPosteriorSiteWarning()
```

Issued by [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast), [predict_in_sample()](../reference/predictive.predict_in_sample.md#numpyro_forecast.predictive.predict_in_sample), [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density) and [to_datatree()](../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) with the default `strict=False`: the drivers substitute posterior sites by name, so a latent site with no posterior key is drawn from its prior instead of from the fit, and a `numpyro.param` site keeps its initial value (see [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast)). Filter this warning by its category, because its text can change. A filter hides both cases, so first put the fitted parameters into the model. A partial posterior that is passed on purpose silences only this warning:

``` python
with warnings.catch_warnings():
    warnings.simplefilter("ignore", MissingPosteriorSiteWarning)
    draws = predict_in_sample(rng_key, model, posterior, covariates)
```
