# predictive.predict_in_sample()

Sample the in-sample posterior predictive of the `obs` site.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/predictive.py#L806-L974)

``` python
predictive.predict_in_sample(
    rng_key,
    model,
    posterior,
    covariates,
    *,
    batch_size=None,
    parallel=True,
    device=None,
    strict=False,
)
```

Runs `Predictive` with the in-sample `covariates` and the supplied posterior latent draws. Unlike [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) there is no forecast horizon: `covariates` span only the observed window, so the model's `obs` site is sampled at every step. The number of predictive samples equals the leading (sample) axis of `posterior` (see [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)). The model gets `data=None`, so the draws have the axes that the model gives `obs`, and the driver has no data to check them against: a predictor shared by `n` series without a size-`n` plate at `dim=-1` draws one column. [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) and [to_datatree()](../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) get `data` and raise `ValueError` in that case.

## Parameters

`rng_key: Array`  
PRNG key.

`model: ForecastModel`  
The forecasting model callable (the same one that produced `posterior`, with the fitted values of its `numpyro.param` sites: see [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast)).

`posterior: Mapping[str, ArrayLike]`  
Posterior samples of the latent sites of the training run, sample axis leading (`mcmc.get_samples()` of the fit, or [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)). The output of a `device="host"` stage (CPU-committed jax leaves or NumPy leaves) is accepted directly. Forecast-horizon keys follow the rule of [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast): one with values raises `ValueError`, because it marks the output of a `numpyro.infer.Predictive` call over a horizon, and one with an empty leaf is dropped. An `"obs"` key is dropped too, so the draws come from the latent sites: `Predictive` substitutes every posterior sample site by name, and an `"obs"` key (the output of a `Predictive` call with `data`, or of a prior predictive call) would make every draw equal to it. Only `"obs"` is dropped: keep the other sites that the model observes when it gets `data` (a second likelihood) out of `posterior`, or they are substituted.

`covariates: Array`  
Covariates with time at axis `-2` spanning the observed window. Its time length must match the data the `posterior` was fit on, since the in-sample latent sites are sized to that window. An [innovations()](../reference/models.innovations.md#numpyro_forecast.models.innovations) site of another length raises `ValueError` however the model slices its `"obs"` site. For other latents the driver checks only that the `"obs"` draws have one step per row, and a [markov_series()](../reference/models.markov_series.md#numpyro_forecast.models.markov_series) latent replays a shorter posterior as a prefix and draws the remaining steps from the prior (a longer one raises NumPyro's `RuntimeError`).

`batch_size: int | None = None`  
Optional chunk size for sampling (caps peak memory).

`parallel: bool = True`  
Whether `Predictive` vectorizes over the sample axis with `vmap` (`True`, faster, higher peak memory) or maps it serially with `lax.map` (`False`). See [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) for how this interacts with `batch_size`.

`device: jax.Device | str | None = None`  
Where each chunk of draws is placed as soon as it is drawn and where the stitched result lives; the same placement contract as the `device` argument of [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) (`"host"` for pageable host memory as a CPU-committed `jax.Array`, or a NumPy array when no CPU backend is initialized; `"numpy"`; `"pinned_host"`; a `jax.Device` or platform name; `None` for the default device), including its mixing rules for host-committed results. With `batch_size` set on an accelerator, any host target bounds accelerator memory by a single chunk instead of the full `(sample, time, obs)` array; the draw values are unchanged, only where the result lives. The bound requires `batch_size` strictly below the sample count: at or above it, the single-shot path runs and the full array is materialized on the default device before the one transfer. The result feeds straight into [to_datatree()](../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) and the `batch_size`-chunked evaluation metrics in `evaluate`, which accept host-resident draws.

`strict: bool = False`  
Whether a latent site of the model that `posterior` holds no key for raises `ValueError` instead of warning; the rule of [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast). The model gets no data here, so a second likelihood site other than `"obs"` that takes its observations from `data` is unobserved and is reported too, although its draw is a normal predictive draw. Such a model cannot use `strict=True` here: keep the default `False` and silence [MissingPosteriorSiteWarning](../reference/exceptions.MissingPosteriorSiteWarning.md#numpyro_forecast.exceptions.MissingPosteriorSiteWarning). A second likelihood that takes its observations from `covariates` stays observed and is not reported.

## Returns

`Num[Array, " sample *batch time obs"]`  
In-sample posterior-predictive draws of the `obs` site (with `device="host"` committed to the CPU device, or a NumPy array when no CPU backend is initialized).

## Raises

`ValueError`  
If `posterior` is empty, a `posterior` leaf has no sample axis, the shared sample axis has no draws, or the leaves disagree on the sample-axis length, if a forecast-horizon key of `posterior` (one that ends in `"_future"` or contains `"_future_"`, or `"forecast"`) has a non-empty leaf, if `"obs"` is the only key of `posterior`, if `covariates` has fewer than two axes (time must be at axis `-2`) or no time steps, if a `posterior` value of an [innovations()](../reference/models.innovations.md#numpyro_forecast.models.innovations) site does not have one step per `covariates` row (a posterior drawn for a different training length), or if the `"obs"` draws do not have time at axis `-2` with one step per `covariates` row, or, with `strict=True`, if a latent `sample` site of the model has no `posterior` key or a `numpyro.param` site keeps its initial value (the text of the `UserWarning` below).

`HostMemoryKindError`  
If `device="pinned_host"` is requested on a device that exposes no host memory kind (see `_host_memory_kind()`).

`DevicePlatformError`  
If `device` names a platform whose backend is not initialized (see `resolve_device()`).

## Warns

`UserWarning`  
If `device="cpu"` is requested and the JAX CPU backend is not initialized, so the draws take the NumPy path of `"host"` instead.

`MissingPosteriorSiteWarning`  
If a latent `sample` site of the model has no `posterior` key (`strict=True` raises `ValueError` with the same text instead), so the site is drawn from its prior instead of from the fit. Also if a `numpyro.param` site of the model keeps its initial value. A partial posterior warns on purpose: a call with only the global sites draws the latent path from the prior, and a filter on this category silences the warning (see [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast)). A hand-written horizon sample site stays out of the check only when its name carries the `"_future"` suffix, and a second likelihood site other than `"obs"` that takes its observations from `data` is reported because the model gets no data here.

## Notes

Like [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast), each call compiles the predictive once (shared by every `batch_size` chunk) and keeps no compiled program afterwards, so the draws reflect the model as it is at call time and `model` need not be hashable.
