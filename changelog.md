# Changelog

This changelog is generated automatically from [GitHub Releases](https://github.com/juanitorduz/numpyro_forecast/releases).

## 0.7.0

*2027-01-01* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.7.0)

**New model-staking API** 🎉

### What's Changed

- Example: kernel-based time-varying regression (KTR), the Orbit model in NumPyro by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/380
- Run the newest Opus and Fable in the factory, and price models by family by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/387
- Example: unobserved components and the business cycle (Harvey and Jaeger) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/381
- Warn when a driver draws a latent site from the prior by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/388
- Examples: add a Dynestyx integration section by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/394
- Concatenate event-shaped innovations along the time axis by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/393
- Accept float16 and bfloat16 series in acf() and pacf() by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/396
- Model stacking: weights by CRPS and by log score, forecast log densities, reuse of MCMC fits, and an example notebook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/390
- Add the Apache 2.0 license header with the head_of_apache hook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/401
- README: restructure the backtesting and evaluation section by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/402
- Accept naive datetime lists in two-step forecast export by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/400
- Use fitted model parameters in vectorized backtest forecasts by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/398
- Bump version from 0.6.0 to 0.7.0 by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/403
- Report model parameters that the drivers keep at their initial value by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/406
- Set the fitted model params when draw_posterior computes deterministic sites by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/407
- README: say the project started as a Pyro port and has grown by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/408

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.6.0…0.7.0](https://github.com/juanitorduz/numpyro_forecast/compare/0.6.0...0.7.0)

## 0.6.0

*2026-12-26* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.6.0)

We have removed the internal `blackjax` contrib module; see:

- Remove the BlackJAX contrib module and use BlackRo in the inference notebook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/376

We have delegated that responsibility to https://github.com/juanitorduz/blackro : BlackJAX and NumPyro integration layer.

------------------------------------------------------------------------

### What's Changed

- Avoid float16 overflow in eval_rmse by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/361
- Reject a prefix longer than the series in prefix_condition() by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/355
- Reject empty patterns in periodic_repeat by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/357
- Reject infinite Minnesota prior tightness by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/359
- Bump anthropics/claude-code-action from 1.0.296 to 1.0.298 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/364
- Bump ty from 1.3.0 to 1.4.0 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/366
- Bump ruff from 0.17.6 to 0.17.7 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/367
- Reject non-positive Pathfinder ELBO sample counts by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/369
- Bump j178/prek-action from 3.1.2 to 3.1.3 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/370
- Bump ty from 1.4.0 to 1.5.0 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/371
- Bump ruff from 0.17.7 to 0.17.8 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/372
- Group the example notebooks into sections by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/375
- Remove the BlackJAX contrib module and use BlackRo in the inference notebook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/376
- Exclude docs from the sdist by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/377
- Keep the dataset files out of the wheel by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/378
- Example: forecasting related time series, Müller and Watson Models 0 to V ([\#297](https://github.com/juanitorduz/numpyro_forecast/issues/297)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/301
- Update pyproject.toml by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/379

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.5.1…0.6.0](https://github.com/juanitorduz/numpyro_forecast/compare/0.5.1...0.6.0)

## 0.5.1

*2026-12-14* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.5.1)

### What's Changed

- Refresh .test_durations for the current test suite by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/333
- Update the modeling software factory to upstream 054fba1: groom, model check and diagnostics by inference method by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/336
- Bump anthropics/claude-code-action from 1.0.291 to 1.0.296 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/341
- Bump great-docs from 0.17.0 to 0.18.0 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/342
- Bump ty from 0.0.115 to 1.3.0 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/343
- Preserve import errors from installed optional dependencies by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/340
- Reject a forecast with zero samples in every metric by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/338
- Skip the BlackJAX adaptation when a run continues from post_warmup_state by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/335
- Accept bool data for Bernoulli observations in predict() by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/334
- Publish each example notebook once on the Examples page by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/351
- Reject group names in predictions_to_datatree that do not name a direct child by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/346
- Reject zero-draw posteriors before predictive sampling by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/348
- Share one fit across backtest forecast and training scores by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/344
- Add `by` to the metric functions and `make_mase` for scores per step or per series by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/352
- Bump version from 0.5.0 to 0.5.1 by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/353

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.5.0…0.5.1](https://github.com/juanitorduz/numpyro_forecast/compare/0.5.0...0.5.1)

## 0.5.0

*2026-12-04* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.5.0)

### What's Changed

- Add an M5 example porting the Pyro starter kit models (top-down, bottom-up, middle-out) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/144
- Use a landscape thumbnail for the M5 notebook and enforce the aspect ratio by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/146
- Bump anthropics/claude-code-action from 1.0.231 to 1.0.237 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/147
- Bump anthropics/claude-code-action from 1.0.237 to 1.0.244 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/151
- Bump ruff from 0.16.9 to 0.16.10 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/150
- Bump j178/prek-action from 3.0.0 to 3.0.1 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/149
- Bump anthropics/claude-code-action from 1.0.244 to 1.0.248 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/152
- Bump ruff from 0.16.10 to 0.17.0 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/153
- Bump ty from 0.0.84 to 0.0.86 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/154
- Bump anthropics/claude-code-action from 1.0.248 to 1.0.255 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/155
- Bump j178/prek-action from 3.0.1 to 3.1.0 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/156
- Bump ty from 0.0.86 to 0.0.89 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/158
- Update jax requirement from \<0.11.3,\>=0.10.0 to \>=0.10.0,\<0.12.1 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/157
- Allow gh pr review in the Claude workflow by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/237
- Bump ruff from 0.17.0 to 0.17.1 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/159
- Validate load_bart_hierarchical train_days and test_weeks before the window check by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/217
- Validate num_chains in to_datatree by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/230
- Reject reserved group names in predictions_to_datatree by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/229
- Evaluate and metrics polish: crps_empirical docstring, to_dict views, TracerIntegerConversionError by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/231
- Validate num_samples in backtest() and backtest_vectorized() before any fit by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/232
- Type-check numpyro_forecast.contrib.blackjax with the jaxtyping import hook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/223
- Check truth.shape == pred.shape\[1:\] explicitly in every metric by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/226
- Document what the predictor is per noise family (Gumbel, AsymmetricLaplace are not mean zero) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/225
- Document what the backtest_vectorized() warm-up and SVI-init keys do by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/227
- Name the expected layout in shape errors at the driver entry points by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/228
- Warn once per multipathfinder_samples call, at the caller, about a high pareto_k by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/233
- Align small numeric and wording claims of the example notebooks with their outputs by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/221
- Fix the prose claims in the inference methods comparison notebook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/218
- Bump anthropics/claude-code-action from 1.0.255 to 1.0.264 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/240
- Bump ruff from 0.17.1 to 0.17.3 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/241
- Bump ty from 0.0.89 to 0.0.92 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/242
- Disclose the floor window and make the backtest closure reusable in the fresh retail notebook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/220
- Return NaN for a constant series in acf() and pacf() in every execution mode by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/243
- Describe the Minnesota prior shifts in the var notebook from its stored outputs by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/244
- Detect time_reparam nesting through NumPyro handlers and wrapper functions by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/219
- Drop stored environment warnings and make docs-site links relative in the example notebooks by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/224
- Give the eval_train in_sample_fn key an index that no forecast_fn split reaches by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/222
- Compile forecast() and predict_in_sample() once per call instead of caching on the model by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/245
- Reject markov_series xs that do not span the horizon and wrong-length draws in forecast() and predict_in_sample() by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/246
- Cache a host NumPy matrix in fourier_features() so a traced first call cannot leak a tracer by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/247
- Name the obs axes of (\*batch, time, obs) data in to_datatree() and accept batched forecasts in add_forecast_groups() by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/248
- Condition the base of an Independent wrapper in prefix_condition() by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/249
- Reject time_reparam time latents under a subsampled plate instead of dropping its scale by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/251
- Give add_forecast_groups() the chain layout and labels of the tree it extends by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/250
- Rename \_offload and \_validation to public modules and stop importing private names by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/252
- Carry BlackJAX tuned parameters in the sampler state so each chain and each re-run uses its own by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/253
- Set up a copy of the guide on each window in backtest_vectorized() by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/254
- Keep the observation axis on MultivariateNormal noise over time ([\#160](https://github.com/juanitorduz/numpyro_forecast/issues/160)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/258
- Reject posteriors that carry forecast-horizon sites in forecast(), predict_in_sample() and to_datatree() by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/257
- Reject a predict() predictor or observation distribution that puts time on the observation axis by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/256
- Check forecast width against data and stop an obs key from pinning predict_in_sample() by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/261
- Normalize the CRPS rank weights so float16 draws do not overflow ([\#184](https://github.com/juanitorduz/numpyro_forecast/issues/184)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/264
- Accept NumPy arrays and pandas indexes as coordinates in the DataTree export ([\#164](https://github.com/juanitorduz/numpyro_forecast/issues/164)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/263
- Accept NumPy arrays and pandas indexes as dimension names in the DataTree export ([\#265](https://github.com/juanitorduz/numpyro_forecast/issues/265)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/267
- Use a relative jitter in the MVN prefix_condition() so small-scale forecasts keep their variance by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/266
- Bump anthropics/claude-code-action from 1.0.264 to 1.0.267 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/269
- Bump ty from 0.0.92 to 0.0.96 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/270
- Add contrib.dynestyx.state_space and a getting started dynestyx notebook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/268
- Score integer count forecasts in every metric and cast before integer arithmetic ([\#163](https://github.com/juanitorduz/numpyro_forecast/issues/163)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/272
- Document that time_reparam changes the constrained density of positive or bounded sites by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/274
- Build the electricity GP priors from the maxent fits ([\#198](https://github.com/juanitorduz/numpyro_forecast/issues/198), item 1) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/276
- Raise early in to_datatree for posterior keys that contain "/" ([\#238](https://github.com/juanitorduz/numpyro_forecast/issues/238)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/271
- Check each metric result in every driver ([\#194](https://github.com/juanitorduz/numpyro_forecast/issues/194)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/275
- Follow the PEP 484 numeric tower in runtime checks and accept NumPy scalars in the seasonal builders by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/273
- Add an M5 hierarchical count state space notebook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/145
- Accept the params of AutoIAFNormal and AutoBNAFNormal in draw_posterior ([\#282](https://github.com/juanitorduz/numpyro_forecast/issues/282)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/284
- Fix the leftover review nits from [\#271](https://github.com/juanitorduz/numpyro_forecast/issues/271) to [\#276](https://github.com/juanitorduz/numpyro_forecast/issues/276) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/283
- Accept integer draws and observations in predictions_to_datatree ([\#278](https://github.com/juanitorduz/numpyro_forecast/issues/278)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/281
- Raise in to_datatree when a posterior key misses its model site ([\#277](https://github.com/juanitorduz/numpyro_forecast/issues/277)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/280
- Forbid print statements in example notebooks and show the numbers in figures by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/289
- Time SVI fits after their losses are ready and describe the U-shaped backtest CRPS ([\#190](https://github.com/juanitorduz/numpyro_forecast/issues/190), [\#193](https://github.com/juanitorduz/numpyro_forecast/issues/193)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/293
- Score the availability_tsb forecast on the on-shelf test cells ([\#201](https://github.com/juanitorduz/numpyro_forecast/issues/201)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/286
- Show the arma per-fold scores on the CRPS and coverage figures ([\#205](https://github.com/juanitorduz/numpyro_forecast/issues/205)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/287
- Return NaN from coverage and the interval score for a NaN truth or draw ([\#186](https://github.com/juanitorduz/numpyro_forecast/issues/186)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/292
- Reject a MultivariateNormal across the series when predict() forecasts ([\#262](https://github.com/juanitorduz/numpyro_forecast/issues/262)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/288
- Reject Fourier harmonics above the Nyquist frequency ([\#183](https://github.com/juanitorduz/numpyro_forecast/issues/183)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/285
- Mark nested functions no_type_check so driver calls keep the warning registries ([\#235](https://github.com/juanitorduz/numpyro_forecast/issues/235)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/290
- Nest the plates of markov_series instead of stacking them on one dim ([\#174](https://github.com/juanitorduz/numpyro_forecast/issues/174)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/295
- Keep library-owned site, plate, dim and group names as typed constants in names.py by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/296
- Mark a complete M5 extraction and verify an existing archive ([\#187](https://github.com/juanitorduz/numpyro_forecast/issues/187)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/299
- Bump j178/prek-action from 3.1.0 to 3.1.1 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/305
- Bump anthropics/claude-code-action from 1.0.267 to 1.0.278 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/306
- Bump ruff from 0.17.3 to 0.17.5 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/307
- Bump ty from 0.0.96 to 0.0.104 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/308
- Resume `state_space` from a filtered state with `end_state` and `start_state` ([\#309](https://github.com/juanitorduz/numpyro_forecast/issues/309)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/310
- Bump anthropics/claude-code-action from 1.0.278 to 1.0.289 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/311
- Bump ruff from 0.17.5 to 0.17.6 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/313
- Update jax requirement from \<0.12.1,\>=0.10.0 to \>=0.10.0,\<0.12.2 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/312
- Bump ty from 0.0.104 to 0.0.109 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/314
- Validate the window arguments of backtest() before any window runs by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/315
- Install the modeling software factory by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/318
- Check every concrete minnesota_prior() hyperparameter and require cross_shrinkage \> 0 by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/316
- Pass the make_mase() scale to the jitted kernel as an operand and reject a non-finite scale by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/317
- Continue or reject coords\["time"\] in to_datatree() when a forecast horizon is present by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/319
- Reject full-horizon covariates in fit_pathfinder() and fit_multipathfinder() by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/320
- Add job prune to delete merged factory jobs by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/321
- Bump j178/prek-action from 3.1.1 to 3.1.2 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/323
- Bump anthropics/claude-code-action from 1.0.289 to 1.0.291 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/324
- Bump ty from 0.0.109 to 0.0.115 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/325
- Draw AutoDelta posteriors for models with deterministic sites in draw_posterior() and backtest_vectorized() by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/322
- Forecast common observation families and truncated, masked and expanded distributions in predict() by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/326
- Example: trend inflation from four US price measures with stochastic volatility ([\#298](https://github.com/juanitorduz/numpyro_forecast/issues/298)) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/300
- Record the markov_series plates in the model trace so NumPyro autoguides fit plates= models by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/327
- Run multipathfinder_samples() PSIS once over the whole pool when batch_size chunks the draw by [@leninworld](https://github.com/leninworld) in https://github.com/juanitorduz/numpyro_forecast/pull/328
- Clean up the names and constants left after names.py by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/330
- Bump version to 0.5.0 and update dependencies by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/331

### New Contributors

- [@leninworld](https://github.com/leninworld) made their first contribution in https://github.com/juanitorduz/numpyro_forecast/pull/315

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.4.0…0.5.0](https://github.com/juanitorduz/numpyro_forecast/compare/0.4.0...0.5.0)

## 0.4.0

*2026-09-29* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.4.0)

### What's Changed

⚠️ API changes to make the API more functional and better integrated with JAX; see https://github.com/juanitorduz/numpyro_forecast/issues/116

We are converging to a more stable API 🚀

- Bump anthropics/claude-code-action from 1.0.195 to 1.0.206 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/113
- Bump ty from 0.0.72 to 0.0.74 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/114
- Bump ruff from 0.16.3 to 0.16.4 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/115
- Bump anthropics/claude-code-action from 1.0.206 to 1.0.213 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/117
- Bump ruff from 0.16.4 to 0.16.5 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/118
- Bump ty from 0.0.74 to 0.0.77 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/119
- Add vector autoregression components and a VAR example notebook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/120
- Bump anthropics/claude-code-action from 1.0.213 to 1.0.219 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/122
- Bump ty from 0.0.77 to 0.0.79 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/123
- Bump ruff from 0.16.5 to 0.16.6 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/124
- Bump anthropics/claude-code-action from 1.0.219 to 1.0.226 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/127
- Bump ruff from 0.16.6 to 0.16.7 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/128
- Bump ty from 0.0.79 to 0.0.81 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/129
- Design document: integrating numpyro_forecast with dynestyx by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/125
- Bump anthropics/claude-code-action from 1.0.226 to 1.0.231 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/132
- Update jax requirement from \<0.11.1,\>=0.10.0 to \>=0.10.0,\<0.11.3 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/131
- Bump ruff from 0.16.7 to 0.16.8 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/133
- Bump ty from 0.0.81 to 0.0.83 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/134
- Example notebook: Kalman-filtered state space models with dynestyx by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/126
- Use a smaller thumbnail for the dynestyx example card by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/136
- Add time_reparam: Haar/DCT time-axis reparameterization (port of Pyro's time_reparam) by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/135
- Address review [\#116](https://github.com/juanitorduz/numpyro_forecast/issues/116): pytree Horizon/SSOEResult, distribution instances, mean/update step protocol by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/137
- Re-execute all example notebooks ahead of the 0.4 release by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/138
- Restructure the README for the 0.4 release by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/139
- Agent skill, llms-full contrib section, .well-known deploy fix, AGENTS.md for 0.4 by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/140
- Pre-release cleanup for 0.4: driver signature consistency, stale docs, broken links by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/141
- Bump version from 0.3.0 to 0.4.0 by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/142

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.3.0…0.4.0](https://github.com/juanitorduz/numpyro_forecast/compare/0.3.0...0.4.0)

## 0.3.0

*2026-08-27* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.3.0)

# Major Change: Only Functional API ⚠️

We will now support only the functional API to improve compatibility with NumPyro and the broader JAX ecosystem.

- Functional API Refactor by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/101

### What's Changed

- Bump ruff from 0.15.22 to 0.16.0 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/80
- Bump actions/setup-python from 6 to 7 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/76
- Bump anthropics/claude-code-action from 1.0.176 to 1.0.181 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/77
- Bump ty from 0.0.60 to 0.0.63 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/78
- Add censored demand forecasting example by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/82
- Bump j178/prek-action from 2 to 2.0.6 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/83
- Bump anthropics/claude-code-action from 1.0.181 to 1.0.183 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/84
- Bump ty from 0.0.63 to 0.0.64 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/85
- Bump anthropics/claude-code-action from 1.0.183 to 1.0.185 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/86
- Bump ruff from 0.16.0 to 0.16.1 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/87
- Bump ty from 0.0.64 to 0.0.66 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/89
- Bump j178/prek-action from 2.0.6 to 3.0.0 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/88
- Bump anthropics/claude-code-action from 1.0.185 to 1.0.191 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/91
- Bump ty from 0.0.66 to 0.0.70 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/90
- Bump ruff from 0.16.1 to 0.16.2 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/92
- Bump anthropics/claude-code-action from 1.0.191 to 1.0.195 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/93
- Bump ty from 0.0.70 to 0.0.72 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/94
- Bump ruff from 0.16.2 to 0.16.3 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/95

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.2.3…0.3.0](https://github.com/juanitorduz/numpyro_forecast/compare/0.2.3...0.3.0)

## 0.2.3

*2026-07-21* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.2.3)

### What's Changed

- Bump codecov/codecov-action from 5 to 7 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/67
- Bump ty from 0.0.58 to 0.0.60 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/70
- Bump ruff from 0.15.21 to 0.15.22 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/69
- Bump anthropics/claude-code-action from 1.0.171 to 1.0.176 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/68
- Add ARMA(1,1) parameter-recovery and cross-validation example by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/57
- Croston method example by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/71
- TSB method example by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/72
- Availability-aware TSB example by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/73
- Bump version to 0.2.3 and update numpyro dependency by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/74

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.2.2…0.2.3](https://github.com/juanitorduz/numpyro_forecast/compare/0.2.2...0.2.3)

## 0.2.2

*2026-07-15* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.2.2)

### What's Changed

- \[Fix\] to_datatree OOMs on GPU: in-sample predictive materializes all draws in one allocation by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/65
- Bump version from 0.2.1 to 0.2.2 by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/66

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.2.1…0.2.2](https://github.com/juanitorduz/numpyro_forecast/compare/0.2.1...0.2.2)

## 0.2.1

*2026-07-12* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.2.1)

### What's Changed

- Bump ty from 0.0.56 to 0.0.58 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/58
- Bump ruff from 0.15.20 to 0.15.21 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/59
- Add Codecov configuration and README badge by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/61
- Fresh retail stockout example by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/62
- Bump version from 0.2.0 to 0.2.1 by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/63

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.2.0…0.2.1](https://github.com/juanitorduz/numpyro_forecast/compare/0.2.0...0.2.1)

## 0.2.0

*2026-07-08* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.2.0)

### What's Changed

- Prune dependencies by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/36
- Update package-ecosystem to 'uv' in dependabot config by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/37
- Bump astral-sh/setup-uv from 6 to 7 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/42
- Bump j178/prek-action from 1 to 2 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/41
- Bump actions/download-artifact from 4 to 8 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/40
- Bump actions/upload-artifact from 4 to 7 by [@dependabot](https://github.com/dependabot)\[bot\] in https://github.com/juanitorduz/numpyro_forecast/pull/39
- Make pre-commit env aware by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/44
- dummy by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/45
- Allow parallel=True in Predictive when forecasting by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/46
- Refactor by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/47
- Modularize functional.py into a functional/ package by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/50
- Redistribute the contents of util.py into meaningful modules by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/51
- Parallelize tests using pytest-split by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/52
- Example inference methods by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/53
- Add grid docs in examples by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/54
- Versioned docs: stable release at root, dev docs at /v/dev/ by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/55
- Bump version from 0.1.3 to 0.2.0 by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/56

### New Contributors

- [@dependabot](https://github.com/dependabot)\[bot\] made their first contribution in https://github.com/juanitorduz/numpyro_forecast/pull/42

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.1.3…0.2.0](https://github.com/juanitorduz/numpyro_forecast/compare/0.1.3...0.2.0)

## 0.1.3

*2026-07-03* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.1.3)

### What's Changed

- Rebuild docs on release so the version badge tracks the latest release by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/30
- Add exponential smoothing example by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/31
- Add references to notebooks by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/32
- Better prior plots by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/33
- Backtest improvement by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/35

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.1.2…0.1.3](https://github.com/juanitorduz/numpyro_forecast/compare/0.1.2...0.1.3)

## 0.1.2

*2026-06-30* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.1.2)

### What's Changed

- Improve the univariate forecasting notebook by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/25
- Use better ArviZ functions by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/27
- Bump version from 0.1.1 to 0.1.2 by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/28

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.1.1…0.1.2](https://github.com/juanitorduz/numpyro_forecast/compare/0.1.1...0.1.2)

## 0.1.1

*2026-06-26* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.1.1)

### What's Changed

- Add documentation site with great-docs by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/14
- Fix production docs deploy + prune old deployments by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/15
- Fix merge-time docs deploy cancellation + restore prune workflow by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/16
- Add .nojekyll so notebook figures load on GitHub Pages by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/17
- Add electricity demand forecasting example by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/19
- Add electricity forecasting calibration example by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/20
- Add coverage configuration to pyproject.toml by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/23
- Overall improvements after the MVP phase by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/21
- Bump version from 0.1.0 to 0.1.1 by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/24

**Full Changelog**: [https://github.com/juanitorduz/numpyro_forecast/compare/0.1.0…0.1.1](https://github.com/juanitorduz/numpyro_forecast/compare/0.1.0...0.1.1)

## 0.1.0

*2026-06-23* · [GitHub](https://github.com/juanitorduz/numpyro_forecast/releases/tag/0.1.0)

### What's Changed

- Initial configuration by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/1
- Add claude GitHub actions 1781548272346 by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/3
- Add examples by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/2
- more improvements by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/4
- Update project name to 'NumPyro Forecast' by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/5
- fix prek by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/6
- Additional cleanup by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/7
- Functional API by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/8
- Make the random generator array the first argument by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/9
- Improvements by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/10
- Improve notebooks storyline by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/11
- release workflow by [@juanitorduz](https://github.com/juanitorduz) in https://github.com/juanitorduz/numpyro_forecast/pull/13

### New Contributors

- [@juanitorduz](https://github.com/juanitorduz) made their first contribution in https://github.com/juanitorduz/numpyro_forecast/pull/1

**Full Changelog**: https://github.com/juanitorduz/numpyro_forecast/commits/0.1.0
