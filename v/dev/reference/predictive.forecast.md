# predictive.forecast()

Sample forecasts for the steps in `[t, duration)` from a posterior.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/predictive.py#L586-L803)

``` python
predictive.forecast(
    rng_key,
    model,
    posterior,
    data,
    covariates,
    *,
    batch_size=None,
    parallel=True,
    device=None,
    strict=False,
)
```

Runs `Predictive` with full-horizon `covariates` and the in-sample `data`: the in-sample latent sites are drawn from `posterior` while the `_future` suffix is drawn from the prior, and the `"forecast"` site is returned. The number of forecast samples equals the leading (sample) axis of `posterior` (see [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)).

**Model parameters.** `posterior` holds draws of the sample sites, and not the values that SVI fitted for the `numpyro.param` sites of the model (which include the weights of an `eqx_module` network). Such a site keeps its initial value, and the driver reports it. Put the fitted values into the model before the call:

``` python
fitted = numpyro.handlers.substitute(model, data={"level": fit.params["level"]})
draws = forecast(rng_key, fitted, posterior, data, covariates)
```

MCMC does not fit parameters, it runs with their initial values, so after MCMC put the same initial values into the model. The `mutable` sites of a model have the same limit, and the driver does not report them.

## Parameters

`rng_key: Array`  
PRNG key.

`model: ForecastModel`  
The forecasting model callable (the same one that produced `posterior`, with the fitted values of its `numpyro.param` sites).

`posterior: Mapping[str, ArrayLike]`  
Posterior samples of the latent sites of the training run, sample axis leading (`mcmc.get_samples()` of the fit, or [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)). The output of a `device="host"` stage (CPU-committed jax leaves or NumPy leaves) is accepted directly. A forecast-horizon key with values (one that ends in `"_future"` or contains `"_future_"`, or `"forecast"`) raises `ValueError`: it comes from a `numpyro.infer.Predictive` call over a horizon, whose sample sites would pin the horizon instead of drawing it from the prior, since the driver substitutes every posterior sample site by name. Such a key with an empty leaf (a site that the model registers on every call, recorded by the training run with a size-0 time axis) is dropped, so the model draws or computes the site as if the key were absent.

`data: Array`  
Observed data with time at axis `-2` and length `t`. When `posterior` holds in-sample time latents, `t` must be the training length that `posterior` was drawn for; a [innovations()](../reference/models.innovations.md#numpyro_forecast.models.innovations) site of another length raises `ValueError`.

`covariates: Array`  
Covariates with time at axis `-2` and length `duration > t`.

`batch_size: int | None = None`  
Optional chunk size for sampling (caps peak memory).

`parallel: bool = True`  
Whether `Predictive` vectorizes over the sample axis with `vmap` (`True`, faster, higher peak memory) or maps it serially with `lax.map` (`False`). With `parallel=True` the samples in each `batch_size` chunk are vectorized while the chunks are looped over, so `batch_size` remains the peak-memory governor. The two settings produce the same draws up to floating-point reduction order.

`device: jax.Device | str | None = None`  
Where each chunk of draws is placed as soon as it is drawn and where the stitched result lives; the same placement contract as the `device` argument of [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) (`"host"` for pageable host memory as a CPU-committed `jax.Array`, or a NumPy array when no CPU backend is initialized; `"numpy"`; `"pinned_host"`; a `jax.Device` or platform name; `None` for the default device), including its mixing rules for host-committed results. With `batch_size` set on an accelerator, any host target bounds accelerator memory by a single chunk instead of the full `(sample, future, obs)` array; the draw values are unchanged, only where the result lives. The bound requires `batch_size` strictly below the sample count: at or above it, the single-shot path runs and the full array is materialized on the default device before the one transfer. The result feeds straight into [to_datatree()](../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) and the `batch_size`-chunked evaluation metrics in `evaluate`, which accept host-resident draws.

`strict: bool = False`  
Whether a latent site of the model that `posterior` holds no key for raises `ValueError` instead of warning. The driver substitutes posterior sites by name, so such a site is drawn from its prior instead of from the fit, and its draws still look plausible: the default `False` reports it as a [MissingPosteriorSiteWarning](../reference/exceptions.MissingPosteriorSiteWarning.md#numpyro_forecast.exceptions.MissingPosteriorSiteWarning) before any draw. A partial posterior warns on purpose (see the `Warns` section). A site that `numpyro.handlers.substitute` or `numpyro.handlers.condition` sets inside `model` needs no key. It must not have one either: a posterior key replaces the value that a handler inside `model` sets, with no warning. A handler around the driver call is applied after the posterior, so it also sets a site that has a key. For a site with no key use `condition` there: the check cannot see a `substitute` around the call or a `numpyro.handlers.do`, and reports the site. A `numpyro.param` site that keeps its initial value is reported by the same rules, but `condition` does not set it: apply `substitute` to the model.

## Returns

`Num[Array, " sample *batch future obs"]`  
Forecast samples over the `future = duration - t` horizon (floating point for continuous observations, integer for discrete/count models built with [predict()](../reference/models.predict.md#numpyro_forecast.models.predict); with `device="host"` committed to the CPU device, or a NumPy array when no CPU backend is initialized).

## Raises

`ValueError`  
If `data` or `covariates` has fewer than two axes (time must be at axis `-2`), if `data` has no time steps, if `covariates` does not extend beyond `data` along the time axis, if `posterior` is empty, a `posterior` leaf has no sample axis, the shared sample axis has no draws, or the leaves disagree on the sample-axis length, if a forecast-horizon key of `posterior` (one that ends in `"_future"` or contains `"_future_"`, or `"forecast"`) has a non-empty leaf, if a `posterior` value of an [innovations()](../reference/models.innovations.md#numpyro_forecast.models.innovations) site does not have `t` steps (a posterior drawn for a different training length), if the `"forecast"` draws do not have time at axis `-2` with `duration - t` steps, or if they do not have the other axes of `data` (a predictor shared by the `n` series of `data` needs a size-`n` plate at `dim=-1` or shape `(duration, n)`; without either, the model draws one forecast for all series), or, with `strict=True`, if a latent `sample` site of the model has no `posterior` key or a `numpyro.param` site keeps its initial value (the text of the `UserWarning` below).

`HostMemoryKindError`  
If `device="pinned_host"` is requested on a device that exposes no host memory kind (see `_host_memory_kind()`).

`DevicePlatformError`  
If `device` names a platform whose backend is not initialized (see `resolve_device()`).

## Warns

`UserWarning`  
If `device="cpu"` is requested and the JAX CPU backend is not initialized, so the draws take the NumPy path of `"host"` instead.

`MissingPosteriorSiteWarning`  
If a latent `sample` site of the model has no `posterior` key (`strict=True` raises `ValueError` with the same text instead), so the site is drawn from its prior instead of from the fit. Also if a `numpyro.param` site of the model keeps its initial value. The param `"net$params"` of `random_eqx_module` is reported when a weight has no prior, or when `scope_divider` is not `"/"` or `"_"`. A partial posterior warns on purpose: silence the warning around such a call with `warnings.simplefilter("ignore", MissingPosteriorSiteWarning)` inside `warnings.catch_warnings()`. A hand-written horizon sample site stays out of the check only when its name carries the `"_future"` suffix, and a second likelihood site other than `"obs"` that takes its observations from `data` is reported when the model gets no data (see [predict_in_sample()](../reference/predictive.predict_in_sample.md#numpyro_forecast.predictive.predict_in_sample)). The check reads site names under `jax.eval_shape`, so it draws nothing, compiles nothing and leaves every draw unchanged; it runs once per call, before the `batch_size` chunks, and under a caller's `jax.jit` at trace time, so a repeated call of the compiled function reports on the first call only.

## Notes

Chunking is a memory knob, not a reproducibility knob: reproducibility is per `(rng_key, batch_size)`. Every chunk shares the exact `batch_size` shape (the final chunk wraps around to re-used draws that are discarded), so each call compiles the predictive exactly once, but changing `batch_size` changes the PRNG stream layout and therefore the exact draws. `device` never changes the draws, only where they live.

Each call traces and compiles the model once and keeps no compiled program afterwards. In exchange, like a plain `numpyro.infer.Predictive` call (which re-runs the model every time), the draws always reflect the model as it is at call time (a changed global, closure value or attribute it reads takes effect on the next call), and `model` can be any callable, hashable or not. A repeated call with the same model and shapes, for example in a scenario loop, therefore compiles again; so does [to_datatree()](../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree), which runs the drivers itself. To compile a loop over forecasts of the same shapes once, wrap the call in one `jax.jit` and map it over the scenarios with `jax.vmap`. Keep the `batch_size` and `device` arguments of this function at their defaults (a `batch_size` of this function inside `jax.jit` raises a tracer error). To limit the memory of that form, map over the scenarios with `jax.lax.map(f, xs, batch_size=n)` in place of `jax.vmap`. The program is then traced once, so it keeps the model as it was at that trace.
