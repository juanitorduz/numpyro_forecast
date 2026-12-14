# models.predict()

Register the observation and forecast sites for the model.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/models.py#L1174-L1309)

``` python
models.predict(
    h,
    obs_dist,
    prediction,
)
```

`prediction` is the deterministic predictor over the full horizon (time at axis `-2`, shape `(*batch, duration, obs)`). `obs_dist` takes one of two forms. A `numpyro.distributions.Distribution` is observation noise with location `0` (e.g. `dist.StudentT(nu, 0.0, sigma)`) whose location is shifted onto the predictor with [shift_loc()](../reference/surgery.shift_loc.md#numpyro_forecast.surgery.shift_loc), which also owns the multivariate-normal layout: noise correlated over time, `dist.MultivariateNormal(jnp.zeros(h.duration), cov)`, gets the event shape `(time, 1)`, so `"obs"` scores each series jointly and the forecast keeps the observation axis. The predictor is then the location of the observation distribution: the mean for `Normal`, `StudentT` (`df > 1`), `Laplace` and `MultivariateNormal` noise, but the mode for `Gumbel` and `AsymmetricLaplace` noise, whose mean is offset from it (for `AsymmetricLaplace` unless `asymmetry = 1`), and for `Cauchy` noise, which has no mean (see [shift_loc()](../reference/surgery.shift_loc.md#numpyro_forecast.surgery.shift_loc)). A callable is a link mapping the predictor to the observation distribution directly (the GLM form, e.g. `lambda eta: dist.Poisson(jnp.exp(eta))`). Either way, while training the observation site `"obs"` is observed; while forecasting the in-sample prefix is observed and the forecast suffix is sampled at `"obs_future"` and exposed as the `"forecast"` deterministic site that [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) reads. The observation distribution must support time-axis surgery ([slice_time()](../reference/surgery.slice_time.md#numpyro_forecast.surgery.slice_time) / [prefix_condition()](../reference/surgery.prefix_condition.md#numpyro_forecast.surgery.prefix_condition)), i.e. an elementwise family or a registered one. This also holds for a distribution wrapped in `Independent` (e.g. by `.to_event(1)`), masked (`.mask(...)`), expanded (`.expand(...)`) or truncated (e.g. `dist.TruncatedNormal`). A `MultivariateNormal` across the series of a panel (noise or a link with its event over the observation axis, independent over time) has no time-axis surgery: it trains, but forecasting it raises [MVNLayoutError](../reference/exceptions.MVNLayoutError.md#numpyro_forecast.exceptions.MVNLayoutError).

## Parameters

`h: Horizon`  
The horizon for the current model call (see [Horizon](../reference/models.Horizon.md#numpyro_forecast.models.Horizon)).

`obs_dist: dist.Distribution | Callable[[Array], dist.Distribution]`  
Noise distribution with location `0` (its location is shifted onto `prediction`) or a link callable from the full-horizon predictor to the observation distribution.

`prediction: Array`  
The deterministic predictor over the full horizon, shape `(*batch, duration, obs)`: `h.duration` steps at axis `-2` and the observation axis at `-1`, so `(duration, 1)` for a univariate series and `(duration, n)` for a panel of `n` series (or `(duration, 1)` inside a size-`n` plate at `dim=-1`). A 0-d or per-series predictor also works when a parameter of an elementwise `obs_dist` carries the time axis, for example a constant mean with a `(duration, 1)` noise scale; `MultivariateNormal` noise over time needs the `(duration, 1)` predictor.

## Raises

`TypeError`  
If `obs_dist` is a callable that does not return a distribution (for example a link that returns the predictor itself).

`RuntimeError`  
If forecasting (`future > 0`) but no observed data is available.

`ValueError`  
If `prediction` has shape `(duration,)` (for example `covariates @ beta`, which needs `[..., None]`); if the observation distribution has fewer than two axes (as a bare `MultivariateNormal` over time does: its `(time,)` event has no observation axis); if `h.data` is given and the observation distribution does not broadcast against it or would score each observation more than once (for example a `(duration,)` term added to a `(duration, 1)` predictor, a `(duration,)` noise scale, a second `[..., None]`, or a predictor built from a posterior drawn for a shorter training window); or if the observation distribution has discrete support but `h.data` is neither integer-dtyped nor, for a boolean-support distribution such as `Bernoulli`, boolean-dtyped (the usual mistake is floating data for a count model). Cast accepted boolean data to integer before scoring it with package metrics or evaluation drivers. The shape checks cannot tell a `(duration,)` term from a per-series one when `h.data` has `h.duration` series (a square panel in training), and they reject a model whose discrete latents are enumerated (for example `NUTS` with funsor installed), because the enumeration axes look like repeated observations.

`MVNLayoutError`  
If forecasting and the observation distribution, inside any `Independent` wrappers, is a `MultivariateNormal` whose event is the observation axis: correlated across the series and independent over time, for example `lambda mu: dist.MultivariateNormal(mu, cov)` or the noise `dist.MultivariateNormal(jnp.zeros((h.duration, n)), cov)` with a `(duration, n)` predictor. The time-axis surgery reads the event as time. Replace the [predict()](../reference/models.predict.md#numpyro_forecast.models.predict) call with `"obs"`, `"obs_future"` and `"forecast"` sites in the model. Also raised by [shift_loc()](../reference/surgery.shift_loc.md#numpyro_forecast.surgery.shift_loc) for MVN noise with an unsupported layout.
