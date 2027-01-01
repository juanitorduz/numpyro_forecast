# evaluate.compile_log_joint_terms()

Build the compiled pass of `model` over the sample axis of posterior draws.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L1760-L1778)

``` python
evaluate.compile_log_joint_terms(model)
```

The pass maps `(draws, covariates, data)` to the [site_log_probs()](../reference/evaluate.site_log_probs.md#numpyro_forecast.evaluate.site_log_probs) of every draw, by site name and with the sample axis first: a jitted `jax.vmap` over the draws. It compiles once per shape of its arguments, so the rolling windows of one model object share one program.

## Parameters

`model: ForecastModel`  
The forecasting model.

## Returns

`LogJointTerms`  
The compiled pass.
