---
name: numpyro_forecast
description: >-
  A JAX/NumPyro port of the ideas in Pyro's forecasting module. Use when writing
  Python code that uses the numpyro_forecast package.
license: Apache-2.0
compatibility: Requires Python >=3.12.
---

# numpyro_forecast

A JAX/NumPyro port of the ideas in Pyro's forecasting module.

## Installation

```bash
pip install numpyro_forecast
```

## When to use what

| Need | Use |
|------|-----|
| Derive the train/forecast split inside a model | `Horizon.from_data(covariates, data)` |
| Per-step iid latent innovations (random-walk level, local trend) | `innovations(h, name, prior); build the series with jnp.cumsum(drift, axis=-2)` |
| Latent whose per-step distribution depends on the previous state | `markov_series(h, name, init_carry, transition, advance=...)` |
| Single-source-of-error recursion (ARMA, exponential smoothing, Croston, TSB) | `ssoe(h, name, y, init_carry, mean, update, noise_dist)` |
| Register the likelihood over the training window and the forecast site | `predict(h, obs_dist, prediction)` |
| Vector autoregression | `var.var_step(...) as the mean/update pair of ssoe; priors.minnesota_prior for shrinkage` |
| Posterior draws from a fitted SVI guide | `draw_posterior(rng_key, guide, params, num_samples)` |
| Forecast over the horizon | `forecast(rng_key, model, posterior, data, covariates)` |
| In-sample posterior predictive | `predict_in_sample(rng_key, model, posterior, covariates)` |
| ArviZ DataTree with posterior, in-sample predictive, forecasts and observed data | `to_datatree(rng_key, model, posterior, data, covariates)` |
| Rolling or expanding window backtest with scores per window | `backtest(rng_key, model_fn, data, covariates, forecast_fn=...); pass fit_fn=... and fit-taking predictive closures to share one fit between test and train scores (with a fit_fn that returns the posterior draws, forecast_fn can be left out: the forecast is then drawn from those draws, and num_samples must be their number); backtest_vectorized for one vmapped SVI fit` |
| A backtest with many windows of a model that is fitted with MCMC | `backtest(..., fit_fn=make_psis_fit(nuts_fit, history=history)): it keeps the last fit, with importance weights for the new training window, while Pareto k and the weight ESS allow it; read history to see how many windows were fitted again` |
| Combine the forecasts of several models into one forecast distribution | `backtest every model with keep_predictions=True on the same test blocks (stride >= test_window, so the blocks do not overlap), then with the functions of numpyro_forecast.stacking: cells = stacking_cells(results) (an xarray.Dataset), terms = mixture_crps_terms(cells["draws"], cells["truth"]) (a Dataset with a and b), mean = terms.isel(window=fit_windows).mean(["window", "step", "obs_dim"]), weights = crps_stacking_weights(mean["a"], mean["b"])["weights"], mixture_crps(terms["a"], terms["b"], weights) on later windows, stack_forecasts(rng_key, cells["draws"], weights) for sample paths of the mixture` |
| Stacking weights by log score, or the log density of each realized value of a backtest | `backtest(..., fit_fn=..., log_density=True) with a fit_fn that returns the posterior draws (mcmc.get_samples() or draw_posterior(...), not the SVI params), or backtest_vectorized(..., log_density=True), then stacking_weights(cells["log_density"])["weights"] and log_score(cells["log_density"], weights) from numpyro_forecast.stacking; forecast_log_density(rng_key, model, posterior, data, covariates, truth) for one window` |
| Better SVI or NUTS geometry for a random-walk level | `time_reparam(model, "dct") or time_reparam(model, "haar"), created once and reused` |
| BlackJAX samplers or Pathfinder | `the separate blackro package (pip install blackro): blackro.mclmc(model) or blackro.nuts(model) as the MCMC kernel, blackro.multipathfinder(model, ...).run(rng_key, covariates, data) for Pathfinder; mcmc.get_samples() or the samples dict of the Pathfinder result goes to the drivers` |
| A dynestyx DynamicalModel as the series model (Kalman filter or smoother, explicit latent path, missing observations) | `contrib.dynestyx.state_space(h, name, y, dynamics, controls=...) with y read from the covariates; the dynestyx handler goes around every call that runs the model` |
| Many forecasts that share a long observed history under a dynestyx Filter (scenario updates, online updates between two refits, several forecast origins with one posterior) | `contrib.dynestyx.end_state(samples, name) once, start_state(name, state_dim) in a resumed model function, then forecast on the new observations only; one jax.jit around forecast, mapped over the scenarios with jax.vmap or jax.lax.map(..., batch_size=n) and with batch_size and device of forecast at their defaults, compiles the loop once` |

## API overview

### Model building blocks

Plain model functions that register the train/forecast sites for you.

- `models.Horizon`
- `models.Transition`
- `models.Advance`
- `models.innovations`
- `models.markov_series`
- `models.ssoe`
- `models.SSOEMean`
- `models.SSOEUpdate`
- `models.SSOEResult`
- `models.predict`

### Names

The site, plate, dimension, variable and group names the package creates in one module and reads in another, and the location of the dataset files, as plain `str` constants.

- `names.Site`
- `names.Plate`
- `names.Dim`
- `names.Var`
- `names.Group`
- `names.DataLocation`
- `names.future_site`
- `names.FUTURE_SUFFIX`
- `names.SAMPLE_DIMS`
- `names.DEFAULT_OBS_DIMS`
- `names.DEFAULT_COVARIATE_DIMS`
- `names.RESERVED_PREDICTION_GROUPS`

### Vector autoregression

VAR components that compose with `ssoe` and `markov_series`: conditional mean, step factory, companion matrix, impulse responses.

- `var.var_mean`
- `var.var_step`
- `var.companion_matrix`
- `var.impulse_response`

### Priors

Shrinkage prior moments for coefficient arrays.

- `priors.minnesota_prior`

### Distribution surgery

Time-axis operations on observation distributions, extensible via singledispatch.

- `surgery.shift_loc`
- `surgery.slice_time`
- `surgery.prefix_condition`
- `surgery.cell_log_prob`
- `surgery.register_elementwise`

### Reparameterization

Time-axis reparameterization of in-sample latents (Haar / DCT), after Pyro's `time_reparam`.

- `reparam.time_reparam`
- `reparam.TimeTransform`

### Producing draws

Drawing posterior samples and generating forecasts and in-sample predictions.

- `predictive.draw_posterior`
- `predictive.forecast`
- `predictive.predict_in_sample`
- `predictive.forecast_log_density`
- `predictive.log_predictive_density`

### Steps of the forecast log density

The functions that `forecast_log_density` is made of: one draw, one chunk of draws, and the rule that substitutes the posterior.

- `predictive.draws_log_density`
- `predictive.draw_log_density`
- `predictive.posterior_site_value`

### Backtesting & evaluation

Rolling-window backtesting, a backtest that reuses MCMC fits between windows, and forecast metrics.

- `evaluate.backtest`
- `evaluate.backtest_vectorized`
- `evaluate.posterior_forecast`
- `evaluate.run_window`
- `evaluate.make_psis_fit`
- `evaluate.BacktestResult`
- `evaluate.VectorizedBacktestResult`
- `evaluate.WindowType`
- `evaluate.DEFAULT_METRICS`
- `evaluate.evaluate_forecast`
- `evaluate.results_to_dataframe`
- `evaluate.eval_crps`
- `evaluate.eval_mae`
- `evaluate.eval_rmse`
- `evaluate.eval_coverage`
- `metrics.crps_empirical`
- `metrics.eval_pinball`
- `metrics.eval_interval_score`
- `metrics.make_mase`

### Steps of the reuse of fits

The functions that `make_psis_fit` is made of: the log joint density of a training window, Pareto smoothed importance weights, and the resampling of the draws.

- `evaluate.PsisFit`
- `evaluate.psis_weights`
- `evaluate.systematic_resample`
- `evaluate.window_log_joint`
- `evaluate.compile_log_joint_terms`
- `evaluate.site_log_probs`

### Model stacking

Combine the forecasts of several models into one mixture: the cells of their backtests, weights by CRPS or by log score, and a sampler of the mixture.

- `stacking.stacking_cells`
- `stacking.mixture_crps_terms`
- `stacking.mixture_crps`
- `stacking.crps_stacking_weights`
- `stacking.stacking_weights`
- `stacking.log_score`
- `stacking.StackingSolution`
- `stacking.stack_forecasts`

### Steps of model stacking

The functions that the stacking functions are made of: the two terms of the CRPS of a mixture, the steps of the two solvers, the labeled mode, and the checks and the assembly of the cells.

- `stacking.absolute_error_term`
- `stacking.model_distance_term`
- `stacking.cross_mean_distance`
- `stacking.half_mean_difference`
- `stacking.solve_crps_weights`
- `stacking.pair_step_state`
- `stacking.crps_pair_step`
- `stacking.solve_log_score_weights`
- `stacking.log_score_and_gradient`
- `stacking.squarem_step`
- `stacking.squarem_jump`
- `stacking.window_results`
- `stacking.unstack_windows`
- `stacking.window_truths`
- `stacking.require_cell_shapes`
- `stacking.require_same_truth`
- `stacking.stack_windows`
- `stacking.cells_dataset`

### ArviZ export

Convert posteriors into ArviZ-schema xarray DataTrees for diagnostics and plotting.

- `convert.to_datatree`
- `convert.add_forecast_groups`
- `convert.predictions_to_datatree`

### Extensions (contrib)

Optional backends behind pyproject extras (the backend library loads only on first use).

- `contrib.dynestyx.state_space`
- `contrib.dynestyx.StateSpaceResult`
- `contrib.dynestyx.end_state`
- `contrib.dynestyx.start_state`

### Typing

Public type contracts.

- `typing.ForecastModel`
- `typing.ForecastFn`
- `typing.FitFn`
- `typing.FitForecastFn`
- `typing.FitInSampleFn`
- `typing.Guide`
- `typing.InSampleFn`
- `typing.Metric`
- `typing.ModelFactory`
- `typing.Array`
- `typing.IntScalar`
- `typing.RealScalar`
- `typing.PosteriorDraws`
- `typing.ModelTrace`
- `typing.LogJointTerms`
- `typing.LogPredictiveDensity`
- `typing.MixtureCrpsTerms`
- `typing.PairStepState`
- `typing.ScoreGradient`
- `typing.SquaremState`
- `typing.PsisWeights`
- `typing.PsisRecord`

### Autocorrelation

Batched autocorrelation and partial autocorrelation diagnostics.

- `acf.acf`
- `acf.pacf`

### Seasonal features

Fourier design matrices and seasonal tiling.

- `features.fourier_features`
- `features.periodic_repeat`

### Array helpers

Time-axis array shaping for the train/forecast split.

- `arrays.zero_data_like`
- `arrays.concat_future`
- `arrays.pad_future`

### Datasets

Example datasets used in the tutorials.

- `datasets.load_bart_weekly`
- `datasets.load_bart_hierarchical`
- `datasets.load_victoria_electricity`
- `datasets.bart_available`
- `datasets.load_m5`
- `datasets.M5Data`
- `datasets.load_us_inflation`
- `datasets.USInflation`
- `datasets.load_state_employment`
- `datasets.StateEmployment`

### Optional dependencies

Lazy imports behind pyproject extras.

- `optional.require`

### Exceptions

Package exception hierarchy raised at validation boundaries, and the warning category of the missing-site check.

- `exceptions.NumpyroForecastError`
- `exceptions.BacktestWindowError`
- `exceptions.VectorizedMetricError`
- `exceptions.CovariateDimsError`
- `exceptions.MVNLayoutError`
- `exceptions.DeviceMemoryError`
- `exceptions.HostMemoryKindError`
- `exceptions.DevicePlatformError`
- `exceptions.MissingPosteriorSiteWarning`

## Gotchas

1. Array layout is time at axis -2 and the observation dim at -1, batch dims to the left: a univariate series is shape (time, 1), not (time,). The predictor passed to predict follows the same layout over the full horizon: (duration, 1) for a univariate series and (duration, n) for a panel of n series, or (duration, 1) inside a size-n plate at dim=-1 (forecast and to_datatree raise ValueError on a shared (duration, 1) predictor without the plate). predict raises ValueError on a (duration,) predictor (covariates @ beta needs [..., None]), on an observation distribution with fewer than two axes and, when data is given, on one that would score an observation more than once, such as level + covariates @ beta, a time-varying scale without [..., None], or a second [..., None] (a size-1 axis that the data does not have is fine). A model without covariates still takes covariates of shape (duration, 0), and data needs at least one time step: for a series with no history, call the model with data=None (predict_in_sample with only the global sites in the posterior, or numpyro.infer.Predictive for the prior).
2. There is no horizon argument. The forecast horizon is covariates.shape[-2] - data.shape[-2]: fit with covariates[:t_obs] and forecast with the full-horizon covariates, using the same model function.
3. The drivers read the sites by name: predict registers obs (training) and forecast (horizon), the building blocks sample the horizon steps of a site at <name>_future, and to_datatree stores obs and covariates under the time dimension. Spell these names as literals in your model function (numpyro_forecast.names holds them for package code).
4. Every xs leaf of markov_series and ssoe has h.duration rows in every model call: slice it from the full-horizon covariates, or extend an in-sample input (an update gate) with pad_future(x, h.future); never pass the observed window alone or a longer array.
5. A posterior with in-sample time latents serves only the training length it was drawn for. innovations raises ValueError when a posterior value of its site does not have h.t_obs rows, and forecast and predict_in_sample raise when the forecast or obs draws do not have one step per covariate row past data or per in-sample covariate row. When such a posterior is too short to cover data, predict raises first and names the same cause. A markov_series posterior is replayed as a prefix instead: a longer window draws the extra in-sample steps from the prior without an error, so always pass the training window.
6. Pass the posterior of the training run (mcmc.get_samples() or draw_posterior()) to forecast, predict_in_sample and to_datatree, never the output of a numpyro.infer.Predictive call over a horizon: the drivers substitute every posterior sample site by name, so its horizon sites would pin the draws instead of drawing them from the prior. They raise ValueError for a key with values that ends in _future or contains _future_, or is forecast; forecast and predict_in_sample drop such a key when its leaf is empty (a site registered on every call, as a training run records it). Give a hand-written horizon sample site the _future suffix so the check covers it (the suffix also keeps the site out of the warning about sites with no posterior key). predict_in_sample and to_datatree also drop an obs key (and raise when it is the only key), but they substitute any other observed site (a second likelihood), so keep those out of the posterior. A second likelihood that takes its observations from data is unobserved when these two functions call the model without data, so they warn that it has no posterior key: its draw is a normal predictive draw, so silence the warning with a filter on its category, MissingPosteriorSiteWarning, and do not pass strict=True to them for such a model. A second likelihood that takes its observations from the covariates stays observed and is not reported.
7. Every function that consumes randomness takes rng_key as its first positional argument (draw_posterior, forecast, predict_in_sample, forecast_log_density, to_datatree, backtest, stack_forecasts).
8. The drivers read the sites "obs" and "forecast" by name. Never put predict (or hand-written obs/forecast sites) inside handlers.scope; scope only the latent building blocks, with divider="_" on every scope call when you export the fit: scope joins the prefix and the site name with / by default (trend/drift), xarray.DataTree rejects / in a variable name, and to_datatree raises ValueError for such a posterior key before any draw (scope(fn, prefix="trend", divider="_") gives trend_drift). The divider changes only the names: a fit drawn under / exports once the model uses divider="_" and the posterior keys are renamed the same way. Both must change: forecast and predict_in_sample ignore a posterior key that matches no site and draw that site from the prior, which every driver reports as a MissingPosteriorSiteWarning (a UserWarning) naming the latent sites with no posterior key (strict=True on forecast, predict_in_sample, forecast_log_density and to_datatree raises ValueError with the same text instead, and a warnings filter on that category silences the deliberate case of a partial posterior), while to_datatree raises ValueError before any draw for a renamed key whose site still has / (the posterior parameter of to_datatree has the details).
9. innovations is called inside plates you open yourself; markov_series rejects an enclosing plate and takes plates=[(name, size), ...] instead, outermost first with distinct names: plates=[("store", 2), ("item", 3)] puts item at dim=-2 and store at dim=-3, so an elementwise transition returns a (2, 3, duration, obs) latent. A transition with an obs event (MultivariateNormal) needs a trailing size-1 batch axis, which the latent keeps: drop it with z[..., 0, :, :] before predict. The plate names join the model's site namespace and must not match a sample, deterministic or parameter site name. Autoguides need markov_series at the top level of the model, not inside another scan body.
10. ssoe registers only the <name>_future error site: write the likelihood against result.mu yourself and register numpyro.deterministic("forecast", result.y_future) when h.future > 0. Its mean and update functions must not call numpyro.sample.
11. backtest(..., log_density=True) and forecast_log_density read the sample site obs_future of a model call with a horizon: its distribution is the forecast distribution given the sampled path, and the forecast site is registered with the value of that site (the same array). predict does both. An additive ssoe model adds one line next to its forecast site: numpyro.sample("obs_future", dist.Normal(r.mu_future, sigma), obs=r.y_future), with the family and the scale of its obs line. The line adds no randomness and changes no forecast, a fit runs without a horizon, and the site is the marginal of each horizon step given simulated predecessors: never sum it over the horizon as a log likelihood. A transformed forecast (a clip) raises ValueError; stack such a model from its forecast draws.
12. Import the stacking functions from numpyro_forecast.stacking (stacking_cells, mixture_crps_terms, mixture_crps, crps_stacking_weights, stacking_weights, log_score, stack_forecasts): the package root does not re-export them. stacking_cells returns an xarray.Dataset (truth, draws, log_density, log_density_ess; dimensions sample, window, step, obs_dim, model). The six other functions have two modes: with xarray.DataArray inputs they match dimensions by name and return xarray objects backed by NumPy arrays in host memory (mixture_crps_terms returns a Dataset: read terms["a"] and terms["b"], do not unpack it), and with plain arrays they return jax arrays and work under jit and vmap. Never mix a DataArray with a plain array in one call. Plain arrays put the sample axis first, the model axis last and the cell axes (window, *batch, future, obs) between them, and weights are (models,) or broadcast to (*cells, models) without making it larger: write array weights per forecast step as (future, 1, models), because (future, models) is read along the last cell axis (labeled weights per step have the dimension step). Learn weights on some backtest windows and score them on later windows, with test blocks that do not overlap (stacking_cells raises otherwise; thin keeps every n-th window of a stride-1 run), show the score of each window, and show equal weights and the single models next to every stacking score. Compare candidates with mixture_crps (one-hot weights give one model), not with the crps of BacktestResult.metrics, which pairs all draws and is higher by a term of order 1/S. Stacking weights are not model probabilities and are not regularized: with few windows they can be worse than equal weights.
13. The log density of a backtest cell is an estimate: one future path per posterior draw, averaged. log_density_ess is its effective sample size per cell; a low value (a model whose future latent path spreads far more than its observation noise) means the estimate is noisy and too low, so add paths: fit_fn returns each draw repeated (jnp.repeat(value, r, axis=0) for every site) and a forecast_fn of your own forecasts from every r-th row (value[::r]), so the forecast keeps its number of draws; never mask the weak cells. A missing (NaN) realized value scores NaN: give it a cell weight of zero in stacking_weights, and take the mean of the terms of mixture_crps_terms without it (jnp.nanmean on arrays; the mean of xarray skips NaN).
14. innovations, ssoe and predict take distribution instances (dist.Normal(0.0, scale)), not distribution classes or thunks.
15. predict shifts the location of a loc=0 noise instance onto the predictor, and ssoe adds its draws to the step mean: the predictor is the mean for Normal, StudentT (df > 1), Laplace and MultivariateNormal noise, but the mode for Gumbel and AsymmetricLaplace, whose mean is offset (for AsymmetricLaplace unless asymmetry = 1; Cauchy has no mean). Center that noise yourself when the predictor must be the mean, e.g. dist.Gumbel(-np.euler_gamma * scale, scale).
16. A discrete observation family in predict (Poisson, NegativeBinomial, ...) needs integer-dtyped data (data.astype('int32')), while bool data for a Bernoulli fits and forecasts in predict; floating zero-one data is rejected. Cast boolean data with data.astype('int32') before scoring it with the metrics, evaluate_forecast, backtest or backtest_vectorized. Forecast draws of a count model are integers. Score integer draws as they are: every metric, evaluate_forecast, backtest, backtest_vectorized, make_mase, acf and pacf accept integer arrays and compute in the default float dtype, and a custom metric passed to evaluate_forecast, backtest or backtest_vectorized receives floating arrays; a custom metric called directly on the draws must cast them itself.
17. predict forecasts common scalar likelihoods without manual register_elementwise calls, including both Bernoulli and Binomial parameterizations, GammaPoisson, ZeroInflatedPoisson, Gamma and LogNormal. Time-axis surgery also follows Independent, truncated, masked and expanded wrappers recursively; the wrapped base must itself be supported, and a masked MultivariateNormal whose time axis is an event remains unsupported. Truncated noise moves its bounds with the predictor: predict(h, dist.TruncatedNormal(0.0, sigma, low=0.0), mu) truncates at mu, not at 0. For bounds fixed in data space, pass a link: lambda mu: dist.TruncatedNormal(mu, sigma, low=0.0).
18. Noise correlated over time is a MultivariateNormal over the time axis of one series (obs == 1): predict(h, dist.MultivariateNormal(jnp.zeros(h.duration), cov), prediction) with a (duration, 1) predictor; a panel puts the series in the batch, a (series, duration, 1) predictor for (series, t_obs, 1) data. Write the zero location as jnp.zeros(h.duration), not 0.0. obs then has event shape (t_obs, 1) and obs_future (future, 1): log_prob of the data is the joint density of each series, and forecast draws keep the observation axis. A bare MultivariateNormal with the (time,) event raises ValueError in predict (a 0-d predictor, or a link that returns one): a link returns numpyro_forecast.surgery.shift_loc(noise, mu) instead.
19. A MultivariateNormal across the series of a panel (its event is the observation axis, independent over time), as a link lambda mu: dist.MultivariateNormal(mu, cov) or as noise dist.MultivariateNormal(jnp.zeros((h.duration, n)), cov) with a (duration, n) predictor, trains and runs in predict_in_sample, but predict raises MVNLayoutError when it forecasts: the time-axis surgery reads every MultivariateNormal event as time. Replace the predict call with its sites: numpyro.sample('obs', dist.MultivariateNormal(mu[..., : h.t_obs, :], cov), obs=h.data) and, when h.future > 0, numpyro.deterministic('forecast', numpyro.sample('obs_future', dist.MultivariateNormal(mu[..., h.t_obs :, :], cov))); slice a time-varying cov along its time axis too, cov[..., : h.t_obs, :, :] in 'obs' and cov[..., h.t_obs :, :, :] in 'obs_future'.
20. predict_in_sample and to_datatree call the model with data=None, so anything the model needs at prediction time must travel through covariates, never through h.data.
21. A predictor shared by the n series of (time, n) data needs a size-n plate at dim=-1 around predict, or shape (duration, n) (jnp.broadcast_to(prediction, (h.duration, n))); the same holds for a batch axis of data. A (duration, 1) predictor alone scores every series but draws one forecast for all of them: forecast and to_datatree raise ValueError, but predict_in_sample has no data to check against and returns one column.
22. to_datatree names the obs axes of (*batch, time, obs) data obs_batch_0, ..., time, obs_dim by default. Pass obs_dims (one name per data axis, "time" at axis -2) to name them, reuse the covariate_dims name of a shared batch axis, and refer to these names in coords and posterior_dims; covariates with batch axes need covariate_dims.
23. add_forecast_groups lays the forecast out like the tree it extends: it splits forecast_samples into the (chain, draw) layout and labels of the tree's posterior and takes the axis names and non-time labels of observed_data obs and constant_data covariates, so the forecast needs one draw per posterior draw in tree["posterior"].stack(sample=("chain", "draw")) order (forecast() with the posterior that built the tree) and the in-sample size on every non-time axis; it raises ValueError otherwise, and to attach fewer draws, subset the tree with isel first.
24. time_reparam returns a wrapped model: hand the wrapped model, not the original, to the guide, SVI/MCMC, forecast, predict_in_sample, to_datatree and backtest, because only it has the <name>_haar or <name>_dct site that the posterior holds (to_datatree raises ValueError for a <name>_haar or <name>_dct key without <name> passed with the plain model, and likewise for a <name>_decentered key from LocScaleReparam passed with a model without that reparam, while forecast and predict_in_sample ignore the key, draw <name> from the prior and warn that <name> has no posterior key, with strict=True raising ValueError instead); nesting two time_reparam calls raises ValueError, and so does an innovations latent under a subsampled plate (a minibatched panel, also when the guide subsamples the plate through create_plates). The rotation acts on the unconstrained value, so NUTS and AutoNormal see the same potential energy, but for a positive or bounded innovations site (LogNormal, Beta) the wrapped model's log_density values and AutoDelta MAP estimates differ from the plain model's: compare those only for real-support sites, or sample the log of a positive innovation with a Normal prior and apply jnp.exp.
25. draw_posterior, forecast and predict_in_sample compile once per call (shared by every batch_size chunk) and cache nothing across calls (to_datatree runs the two drivers, so it compiles too): as with numpyro.infer.Predictive, a changed global or attribute the model reads takes effect on the next call and the model can be any callable, hashable or not, but each repeated call with the same model compiles again.
26. draw_posterior is for variational guides only; MCMC users pass mcmc.get_samples() and Pathfinder users the samples of a BlackRo run (blackro.multipathfinder(model, ...).run(...).samples) to the same drivers. For an AutoDelta guide it returns the MAP point of the latent sites, tiled to num_samples, without the deterministic sites, so the posterior group of to_datatree has none of them (a posterior_dims entry for one is ignored): to export them, first add to the posterior the output of Predictive(model, posterior, return_sites=[...]) called with the arguments of the fit (the in-sample covariates and data).
27. With backtest(..., fit_fn=...) both forecast_fn and in_sample_fn take the fitted state as the keyword-only fit argument, and without fit_fn neither may require it; backtest raises TypeError before the first fit when a closure does not match. fit_fn takes (rng_key, model, train_data, train_covariates) and gets no num_samples, so for SVI return the guide and its params and draw with draw_posterior in each closure. With log_density=True fit_fn is required and must return the posterior draws instead (mcmc.get_samples(), or draw_posterior(...) for SVI), because backtest scores them; other fitted states raise TypeError, and a mapping that lacks a latent site only warns (MissingPosteriorSiteWarning).
28. make_psis_fit needs a fit_fn that returns mcmc.get_samples() and a model that is a function of covariates and data alone; build a new closure for each backtest call and each model. It gains for an MCMC posterior whose sites do not depend on the training length (an additive ssoe model, a regression through predict) on small steps between windows (stride=1); a model with a latent per time step (innovations, markov_series) is fitted again at every window, and it is not for SVI. When every window is fitted again the wrapper costs more than the plain fit_fn: check history on a short run.
29. backtest_vectorized takes a fresh, unfitted autoguide (guide=AutoNormal(model)) and fits its own copy of it on the training data of each window, so supports, deterministic sites and the AutoLaplaceApproximation covariance come from that window; it leaves the instance unchanged and raises ValueError for an autoguide that was already run or fitted (for example on the full series).
30. A metric (evaluate_forecast, backtest, backtest_vectorized) maps (pred, truth) to one 0-d value: a bool, integer, float8 or float4 result becomes float, and anything else raises ValueError naming the metric (backtest_vectorized raises it before the fit). crps_empirical returns one value per cell and is not a metric: use eval_crps, its mean. The six metric functions (eval_mae, eval_rmse, eval_crps, eval_coverage, eval_pinball, eval_interval_score) take a keyword-only by (axes of truth, static under jit) and make_mase binds by when it builds the metric; with by set they return one value per slice over the by axes (eval_crps(pred, truth, by=-2) is one CRPS per forecast step), so they are not a metric: the drivers take no by and reject them (backtest before the first fit for a functools.partial that binds by). Score per step on kept predictions instead. Every built-in metric returns NaN when a truth value or a forecast draw is NaN (for example a missing observation), and the drivers keep the NaN; to score a test window with missing observations, drop the missing cells before scoring (pred[:, mask] and truth[mask] with mask = ~jnp.isnan(truth)), in backtest through transform=lambda p, t: (p[:, ~jnp.isnan(t)], t[~jnp.isnan(t)]). backtest_vectorized has no transform, and a metric that masks this way raises VectorizedMetricError (value-dependent shape under vmap). In a backtest the model itself must handle a gap that falls in a later training window. The rule covers NaN only, not inf.
31. Every package function checks its argument types at call time (beartype, jaxtyping.TypeCheckError on a mismatch). The callables that make_mase and var_step return are not checked themselves: make_mase's metric passes pred and truth to checked helpers (a shape mismatch raises its ValueError), and var_step's mean and update rely on var_mean and ssoe. The checks follow the PEP 484 numeric tower like ty, so an int passes a plain float parameter (BacktestResult(..., walltime=0)), but a float never passes an int parameter. A NumPy integer scalar (np.int64 from df["day"].max() or np.sum(mask)) passes an int or float parameter only when it is annotated IntScalar or RealScalar (fourier_features, periodic_repeat, pad_future): convert an integer count with operator.index(n) for the other int parameters (backtest windows, num_samples, batch_size); int(n) truncates a float silently.
32. A dynestyx model is a model function that calls state_space(h, name, y, dynamics, controls=...) from numpyro_forecast.contrib.dynestyx (extra dynestyx), with the observed window y read from the covariates (y = covariates[..., : h.t_obs, :1] for a series in column 0), never from h.data. The dynestyx handler goes around every call that runs the model: mcmc.run, svi.run, draw_posterior, forecast, predict_in_sample, to_datatree, backtest and plain Predictive or log_density calls. Fit under `with Filter(...)`, `with Smoother(...)` or `with LatentPathBuilder()`, and call the drivers under `with DiscreteTimeSimulator(n_simulations=1), Smoother(...): ...` (or with the LatentPathBuilder instance that fitted the model). The block registers "forecast" and "obs" itself and returns StateSpaceResult(x_in_sample, x_future) for a latent level site.
33. state_space raises ValueError when no dynestyx Filter, Smoother or LatentPathBuilder is around the call: dynestyx would otherwise pick a default inference method itself and only log the choice. Pass the handler and its config explicitly (KFConfig / KFSmootherConfig for linear-Gaussian models). A model call with data=None is not a prior predictive for a dynestyx model: the block still conditions on y from the covariates.
34. A Filter cannot serve the in-sample predictive (predict_in_sample, to_datatree): read the draws of a Filter fit under the Smoother that runs the same forward filter (the Kalman filter with the Kalman smoother; same marginal likelihood) instead. Filter, Smoother and LatentPathBuilder all forecast. Reuse the LatentPathBuilder instance of the fit around the drivers: a fresh one fails on traced observations, and a later fit with the same site name and shape and a different missingness pattern overwrites the cached layout, after which a traced call that evaluates the earlier model's likelihood (a refit, log_density) raises jax.errors.JaxRuntimeError; use one builder per fitted model when the patterns differ. Under a LatentPathBuilder the posterior must hold <name>_state_path_params from a builder fit; with a Filter or Smoother posterior the drivers draw the path from its prior and warn, naming <name>_state_path_params (strict=True raises ValueError instead), so export those fits under a Smoother.
35. Missing observations for a dynestyx model are NaN entries of y, the window the block reads from the covariates (NaN in data alone is ignored). LatentPathBuilder and the cuthbert Kalman and ensemble Kalman configs (KFConfig, EnKFConfig, KFSmootherConfig, EnRTSSmootherConfig with filter_source="cuthbert", and the default Filter()) skip them; the other configs reject them (including KFConfig's default cd_dynamax backend and the default Smoother()), and the particle filter returns a NaN log likelihood. The package's own building blocks have no missing-data support.
36. start_state(name, state_dim) returns the filtered state at the last step of the earlier window, from the output of end_state(samples, name) that the caller adds to the posterior. The resumed model function moves it one transition forward itself, because dynestyx puts the initial condition at the first observation time: for a LinearGaussianStateEvolution with A, B, bias=b and cov=Q the mean is A @ mean + B @ u + b, with u the control of the last step of the earlier window, and the covariance is A @ cov @ A.T + Q (leave out the terms that the evolution does not have). The resumed model function is for the predictive drivers (forecast, predict_in_sample, to_datatree) with a fixed posterior, not for MCMC or SVI. The sites <name>_filtered_states_mean and <name>_filtered_states_cov are a filtering distribution only under a Gaussian filter (KFConfig, EKFConfig): an ensemble Kalman filter (the default Filter(), EnKFConfig), an unscented Kalman filter (UKFConfig) and a particle filter (PFConfig) record them too, as moments of an approximation, and end_state does not reject them; resuming from them is not tested. dynestyx drops a site above 100_000 elements per draw (time * state**2 for the covariance) unless the filter configuration sets record_filtered_states_mean=True, record_filtered_states_cov=True. The start_state docstring holds the recipe and the other limits.
37. optax optimizers need the optax extra and numpyro.optim.optax_to_numpyro.
38. The wheel has no dataset files: load_victoria_electricity, load_us_inflation and load_state_employment download their CSV on first use into ~/.cache/numpyro_forecast/data (cache_dir sets the folder; a checkout reads its own copy), and load_m5 needs the data extra (polars). The data extra installs no data.

## Best practices

- Keep inference plain NumPyro: SVI with an autoguide or MCMC with any kernel; nothing in the package wraps svi.run or mcmc.run.
- Use LocScaleReparam(0) on innovations priors for SVI, and time_reparam(model, "dct") when the latent is a random-walk level.
- On a GPU, call numpyro.set_platform("cuda") before building the model and pass batch_size and device="host" to draw_posterior, forecast, predict_in_sample and to_datatree so the draws never sit on the accelerator at once; draws come back as jax Arrays on the CPU device or NumPy arrays.
- Score forecasts with eval_crps and eval_coverage on held-out data, and backtest over rolling origins rather than trusting a single split.
- Write integers with four or more digits with underscores (1_000, 10_000) and thread PRNG keys explicitly with jax.random.split.

## Resources

- [Full documentation](https://juanitorduz.github.io/numpyro_forecast/)
- [llms.txt](llms.txt) — Indexed API reference for LLMs
- [llms-full.txt](llms-full.txt) — Comprehensive documentation for LLMs
- [Source code](https://github.com/juanitorduz/numpyro_forecast)
