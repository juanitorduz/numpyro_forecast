# predictive.forecast_log_density()

Return the log density of `truth` under the forecast distribution of each draw.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/predictive.py#L977-L1183)

``` python
predictive.forecast_log_density(
    rng_key,
    model,
    posterior,
    data,
    covariates,
    truth,
    *,
    batch_size=None,
    device=None,
    strict=False,
)
```

For each posterior draw the model runs once with the full-horizon `covariates` and the in-sample `data`, as in [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast): the sample sites of `posterior` are substituted, and the `_future` latents and the auxiliary sites of a reparameterization are drawn from the prior. The distribution of the `"obs_future"` site of that run is the forecast distribution given the sampled path, and the result is the log density of each cell of `truth` under it (see [cell_log_prob()](../reference/surgery.cell_log_prob.md#numpyro_forecast.surgery.cell_log_prob)). The model is not conditioned on `truth`, and the function returns no forecast draws.

**Reductions.** The result has one value per draw and cell. The mean of the densities over the draws estimates the forecast density of a cell, and the effective sample size of that mean tells how many draws carry it. [log_predictive_density()](../reference/predictive.log_predictive_density.md#numpyro_forecast.predictive.log_predictive_density) returns both:

``` python
ld = forecast_log_density(rng_key, model, posterior, data, covariates, truth)
log_density, ess = log_predictive_density(ld)
```

**Limit of the estimate.** The estimate averages the density of the observation noise over the sampled paths. It is low on average, and it is much too low at a cell where few paths come near the realized value. That happens when the observation noise is small against the spread of the future latent path, more so at late steps. A model without future latents has no such error, so a comparison of the two kinds of model is tilted against the model with future latents. More paths fix it: `posterior` may repeat each draw, because each row gets its own future path. A low effective sample size is a reason to add paths. Never use it as a mask: the cells with a low value are the cells where the model scores badly, so the score of the model goes up when they are left out.

**No sum over the horizon.** Do not sum the cells of one draw over the horizon to get a joint density of the block: for an [ssoe()](../reference/models.ssoe.md#numpyro_forecast.models.ssoe) model each cell is conditioned on simulated predecessors, not on the realized values.

**Contract.** A model can be scored when a call with a horizon has:

1.  a sample site `"obs_future"` whose distribution is the forecast distribution over the horizon given the sampled path, with shape `(*batch, future, obs)`;
2.  a `"forecast"` site that is registered with the value of that site (the same array, not a function of it).

A [predict()](../reference/models.predict.md#numpyro_forecast.models.predict) model has both. An additive [ssoe()](../reference/models.ssoe.md#numpyro_forecast.models.ssoe) model adds one line, the mirror of its `"obs"` line:

``` python
numpyro.sample("obs", dist.Normal(r.mu, sigma), obs=h.data)
if h.future > 0:
    numpyro.sample("obs_future", dist.Normal(r.mu_future, sigma), obs=r.y_future)
    numpyro.deterministic("forecast", r.y_future)
```

The site is observed at the simulated path, so it uses no randomness and [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) returns the same draws with and without the line. The function checks rule 2 and the shape of the site. It cannot check rule 1: a hand-written line with a wrong distribution (for example a wrong scale) gives wrong densities and no error. Test such a line with known parameters against the closed-form density at each step.

**Which models can be scored.**

- [predict()](../reference/models.predict.md#numpyro_forecast.models.predict) with an elementwise family or a link, also truncated, masked or expanded: yes, with no change.
- [predict()](../reference/models.predict.md#numpyro_forecast.models.predict) with normal noise correlated over time: yes, with the normal marginal of each cell.
- An additive [ssoe()](../reference/models.ssoe.md#numpyro_forecast.models.ssoe) model (ARMA, exponential smoothing, local level, VAR): yes, with the `"obs_future"` line.
- An [ssoe()](../reference/models.ssoe.md#numpyro_forecast.models.ssoe) model with a transformed forecast (for example a clip): `ValueError`. Register the distribution of the transformed forecast at `"obs_future"`, or stack from the forecast draws.
- Croston, TSB and availability TSB models: no. Their `"forecast"` site holds a rate and not a demand draw; stack from the forecast draws.
- [state_space()](../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space): no, it has no `"obs_future"` site; stack from the forecast draws.

## Parameters

`rng_key: Array`  
PRNG key of the future paths.

`model: ForecastModel`  
The forecasting model callable (the same one that produced `posterior`, with the fitted values of its `numpyro.param` sites: see [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast)).

`posterior: Mapping[str, ArrayLike]`  
Posterior samples of the latent sites of the training run, sample axis leading (`mcmc.get_samples()` of the fit, or [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)), with the rules of [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) for host-resident leaves and for forecast-horizon keys. Only sample sites are substituted, the rule of `numpyro.infer.Predictive`, so the deterministic sites of `mcmc.get_samples()` do no harm. It may hold more draws than the forecast that is scored next to it.

`data: Array`  
Observed data with time at axis `-2` and length `t`, as in [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast).

`covariates: Array`  
Covariates with time at axis `-2` and length `duration > t`.

`truth: Shaped[Array, " *batch future obs"]`  
The realized values over the horizon, shape `(*batch, duration - t, obs)` with the batch and observation axes of `data`, and with the dtype of `data`.

`batch_size: int | None = None`  
Optional chunk size over the draws (caps peak memory), as in [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast).

`device: jax.Device | str | None = None`  
Where each chunk is placed as soon as it is computed and where the stitched result lives; the same placement contract as the `device` argument of [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior).

`strict: bool = False`  
Whether a latent site of the model that `posterior` holds no key for raises `ValueError` instead of warning; the rule of [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast). Such a site is drawn from its prior, so the density would be the density of another model than the fit.

## Returns

`Float[Array, " sample *batch future obs"]`  
The log density of each cell of `truth` for each posterior draw. Higher is better, a cell outside the support of the observation family is `-inf`, and a cell with a missing (NaN) realized value is NaN. With a host `device` the result follows the contract of [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior).

## Raises

`ValueError`  
If `data` or `covariates` has fewer than two axes, if `covariates` does not extend beyond `data` along the time axis, if `truth` does not have the shape `(*batch, duration - t, obs)` or the dtype of `data`, if `posterior` fails a check of [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) (it is empty, a leaf has no sample axis, the leaves disagree on it, or a forecast-horizon key has values), if the model has no `"obs_future"` sample site, if its `"forecast"` site is not registered with the value of that site, if that value does not have the shape of `truth` (a predictor shared by the `n` series of `data` needs a size-`n` plate at `dim=-1` or shape `(duration, n)`), with `strict=True` if a latent `sample` site of the model has no `posterior` key or a `numpyro.param` site keeps its initial value (the text of the warning below), or if the observation family has an event and is not a normal family (`MultivariateNormal` or `LowRankMultivariateNormal`).

## Warns

`MissingPosteriorSiteWarning`  
If a latent `sample` site of the model has no `posterior` key (`strict=True` raises `ValueError` with the same text instead), for example when `posterior` holds the SVI `params` and not the posterior draws. Also if a `numpyro.param` site of the model keeps its initial value. The check is the one of [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast), with its rules for horizon sites and for sites that a handler sets.

## Notes

As in [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast), each call traces and compiles the model once, shares the program between the `batch_size` chunks and keeps nothing afterwards, and the values are reproducible per `(rng_key, batch_size)`. The call also runs inside an outer `jax.jit` or `jax.vmap` (one compilation for many windows) when `batch_size` and `device` keep their defaults.
