# API Reference

## Model building blocks

Plain model functions that register the train/forecast sites for you.

[models.Horizon](models.Horizon.md#numpyro_forecast.models.Horizon)  
The train/forecast split for a single model call.

[models.Transition](models.Transition.md#numpyro_forecast.models.Transition)  
`(carry, x_t) -> dist_t`: the distribution of the next latent given the carry. The wrapper owns the sample statement; see [Advance](../reference/models.Advance.md#numpyro_forecast.models.Advance) for the carry update.

[models.Advance](models.Advance.md#numpyro_forecast.models.Advance)  
`(carry, z_t, x_t) -> carry`: the next carry from the current carry, the *sampled* latent `z_t` and the exogenous row. Omit it when the carry is the latent itself (the AR(1) case); a lag window keeps the last `p` samples.

[models.innovations()](models.innovations.md#numpyro_forecast.models.innovations)  
Sample conditionally iid per-step innovations over the full horizon.

[models.markov_series()](models.markov_series.md#numpyro_forecast.models.markov_series)  
Sample a Markov (state-space) latent over the full horizon.

[models.ssoe()](models.ssoe.md#numpyro_forecast.models.ssoe)  
Run a single-source-of-error recursion over the full horizon.

[models.SSOEMean](models.SSOEMean.md#numpyro_forecast.models.SSOEMean)  
`(carry, x_t) -> mu_t`: the one-step-ahead mean of the current row, shape `(*batch, obs)` (a scalar state emits `mu[None]`). [ssoe()](../reference/models.ssoe.md#numpyro_forecast.models.ssoe) owns the error site: [mean](../reference/numpyro_forecast.typing.Array.mean.md) must not call `numpyro.sample` (that is [markov_series()](../reference/models.markov_series.md#numpyro_forecast.models.markov_series)).

[models.SSOEUpdate](models.SSOEUpdate.md#numpyro_forecast.models.SSOEUpdate)  
`(carry, y_t, eps_t, x_t) -> carry`: the next carry from the row's value and error. In-sample `eps_t = y_t - mu_t`; over the horizon `eps_t` is the drawn error and `y_t = mu_t + eps_t`. An update that needs the mean calls `mean(carry, x_t)` again (bit-identical, computed once by XLA) rather than reconstructing it as `y_t - eps_t`, which can differ by an ulp. Must preserve the carry's tree structure, shapes and dtypes. Like [mean](../reference/numpyro_forecast.typing.Array.mean.md), it must not call `numpyro.sample`.

[models.SSOEResult](models.SSOEResult.md#numpyro_forecast.models.SSOEResult)  
The means and sampled future values produced by [ssoe()](../reference/models.ssoe.md#numpyro_forecast.models.ssoe).

[models.predict()](models.predict.md#numpyro_forecast.models.predict)  
Register the observation and forecast sites for the model.

## Names

The site, plate, dimension, variable and group names the package creates in one module and reads in another, and the location of the dataset files, as plain `str` constants.

[names.Site](names.Site.md#numpyro_forecast.names.Site)  
NumPyro site names the building blocks register and the drivers read.

[names.Plate](names.Plate.md#numpyro_forecast.names.Plate)  
Names of the plates the building blocks open.

[names.Dim](names.Dim.md#numpyro_forecast.names.Dim)  
xarray dimension names of the trees [to_datatree()](../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) writes.

[names.Var](names.Var.md#numpyro_forecast.names.Var)  
Variables of the trees [to_datatree()](../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) writes.

[names.Group](names.Group.md#numpyro_forecast.names.Group)  
DataTree groups that [to_datatree()](../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) writes.

[names.DataLocation](names.DataLocation.md#numpyro_forecast.names.DataLocation)  
Where the dataset files of `numpyro_forecast.datasets` live in the repository.

[names.future_site()](names.future_site.md#numpyro_forecast.names.future_site)  
Return the name of the forecast-horizon site of the in-sample site `name`.

[names.FUTURE_SUFFIX](names.FUTURE_SUFFIX.md#numpyro_forecast.names.FUTURE_SUFFIX)  
Suffix of a forecast-horizon site, see [future_site()](../reference/names.future_site.md#numpyro_forecast.names.future_site).

[names.SAMPLE_DIMS](names.SAMPLE_DIMS.md#numpyro_forecast.names.SAMPLE_DIMS)  
The ArviZ sample dimensions shared by the posterior groups (stored in `tree.attrs`).

[names.DEFAULT_OBS_DIMS](names.DEFAULT_OBS_DIMS.md#numpyro_forecast.names.DEFAULT_OBS_DIMS)  
Default names of the trailing `(time, obs)` axes of every stored `obs` variable.

[names.DEFAULT_COVARIATE_DIMS](names.DEFAULT_COVARIATE_DIMS.md#numpyro_forecast.names.DEFAULT_COVARIATE_DIMS)  
Default dimension names for the stored covariates (the 2-D layout).

[names.RESERVED_PREDICTION_GROUPS](names.RESERVED_PREDICTION_GROUPS.md#numpyro_forecast.names.RESERVED_PREDICTION_GROUPS)  
The groups [predictions_to_datatree()](../reference/convert.predictions_to_datatree.md#numpyro_forecast.convert.predictions_to_datatree) always writes, so its `group` cannot name them.

## Vector autoregression

VAR components that compose with [ssoe](../reference/models.ssoe.md#numpyro_forecast.models.ssoe) and [markov_series](../reference/models.markov_series.md#numpyro_forecast.models.markov_series): conditional mean, step factory, companion matrix, impulse responses.

[var.var_mean()](var.var_mean.md#numpyro_forecast.var.var_mean)  
Compute the VAR conditional mean of the next row from a lag window.

[var.var_step()](var.var_step.md#numpyro_forecast.var.var_step)  
Build the [ssoe()](../reference/models.ssoe.md#numpyro_forecast.models.ssoe) mean and update of a VAR.

[var.companion_matrix()](var.companion_matrix.md#numpyro_forecast.var.companion_matrix)  
Stack the VAR coefficients into the companion form of a VAR(1).

[var.impulse_response()](var.impulse_response.md#numpyro_forecast.var.impulse_response)  
Compute the impulse responses (moving-average coefficients) of a VAR.

## Priors

Shrinkage prior moments for coefficient arrays.

[priors.minnesota_prior()](priors.minnesota_prior.md#numpyro_forecast.priors.minnesota_prior)  
Return the Minnesota (Litterman) prior moments for VAR coefficients.

## Distribution surgery

Time-axis operations on observation distributions, extensible via singledispatch.

[surgery.shift_loc()](surgery.shift_loc.md#numpyro_forecast.surgery.shift_loc)  
Shift the location parameter of a noise distribution by `loc`.

[surgery.slice_time()](surgery.slice_time.md#numpyro_forecast.surgery.slice_time)  
Slice an elementwise distribution along the time axis `-2`.

[surgery.prefix_condition()](surgery.prefix_condition.md#numpyro_forecast.surgery.prefix_condition)  
Condition a `(t+f)`-length distribution on a `t`-length data prefix.

[surgery.cell_log_prob()](surgery.cell_log_prob.md#numpyro_forecast.surgery.cell_log_prob)  
Return the log density of each cell of `value` under the family of `fn`.

[surgery.register_elementwise()](surgery.register_elementwise.md#numpyro_forecast.surgery.register_elementwise)  
Declare a distribution family elementwise (usable as a decorator).

## Reparameterization

Time-axis reparameterization of in-sample latents (Haar / DCT), after Pyro's [time_reparam](../reference/reparam.time_reparam.md#numpyro_forecast.reparam.time_reparam).

[reparam.time_reparam()](reparam.time_reparam.md#numpyro_forecast.reparam.time_reparam)  
Reparameterize every in-sample time latent of `model` along the time axis.

[reparam.TimeTransform](reparam.TimeTransform.md#numpyro_forecast.reparam.TimeTransform)  
The time-axis transform applied by [time_reparam()](../reference/reparam.time_reparam.md#numpyro_forecast.reparam.time_reparam): `"haar"` or `"dct"`.

## Producing draws

Drawing posterior samples and generating forecasts and in-sample predictions.

[predictive.draw_posterior()](predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)  
Draw `num_samples` posterior samples of the latent sites from a fitted guide.

[predictive.forecast()](predictive.forecast.md#numpyro_forecast.predictive.forecast)  
Sample forecasts for the steps in `[t, duration)` from a posterior.

[predictive.predict_in_sample()](predictive.predict_in_sample.md#numpyro_forecast.predictive.predict_in_sample)  
Sample the in-sample posterior predictive of the `obs` site.

[predictive.forecast_log_density()](predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density)  
Return the log density of `truth` under the forecast distribution of each draw.

[predictive.log_predictive_density()](predictive.log_predictive_density.md#numpyro_forecast.predictive.log_predictive_density)  
Reduce the per-draw log densities of [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density) over the draws.

## Steps of the forecast log density

The functions that [forecast_log_density](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density) is made of: one draw, one chunk of draws, and the rule that substitutes the posterior.

[predictive.draws_log_density()](predictive.draws_log_density.md#numpyro_forecast.predictive.draws_log_density)  
Return the log density of `truth` under the forecast distribution of each draw.

[predictive.draw_log_density()](predictive.draw_log_density.md#numpyro_forecast.predictive.draw_log_density)  
Return the log density of `truth` under the forecast distribution of one draw.

[predictive.posterior_site_value()](predictive.posterior_site_value.md#numpyro_forecast.predictive.posterior_site_value)  
Return the posterior value of the site of a NumPyro message, or `None`.

## Backtesting & evaluation

Rolling-window backtesting, a backtest that reuses MCMC fits between windows, and forecast metrics.

[evaluate.backtest()](evaluate.backtest.md#numpyro_forecast.evaluate.backtest)  
Backtest a forecasting model on a moving window of `(train, test)` data.

[evaluate.backtest_vectorized()](evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized)  
Rolling-window backtest with all windows fitted in one vmapped SVI run.

[evaluate.posterior_forecast()](evaluate.posterior_forecast.md#numpyro_forecast.evaluate.posterior_forecast)  
Forecast a test window from the posterior draws that a `fit_fn` returned.

[evaluate.run_window()](evaluate.run_window.md#numpyro_forecast.evaluate.run_window)  
Fit, forecast and score one window of a backtest.

[evaluate.make_psis_fit()](evaluate.make_psis_fit.md#numpyro_forecast.evaluate.make_psis_fit)  
Wrap the `fit_fn` of a [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) so that it fits only the windows that need a fit.

[evaluate.BacktestResult](evaluate.BacktestResult.md#numpyro_forecast.evaluate.BacktestResult)  
Per-window result of a [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) run.

[evaluate.VectorizedBacktestResult](evaluate.VectorizedBacktestResult.md#numpyro_forecast.evaluate.VectorizedBacktestResult)  
Result of a [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) run (all windows at once).

[evaluate.WindowType](evaluate.WindowType.md#numpyro_forecast.evaluate.WindowType)  
Backtest windowing strategy: an expanding (`t0=0`) or fixed-size rolling window.

[evaluate.DEFAULT_METRICS](evaluate.DEFAULT_METRICS.md#numpyro_forecast.evaluate.DEFAULT_METRICS)  
Default metrics used by [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) and [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized).

[evaluate.evaluate_forecast()](evaluate.evaluate_forecast.md#numpyro_forecast.evaluate.evaluate_forecast)  
Evaluate forecast samples against ground truth for several metrics at once.

[evaluate.results_to_dataframe()](evaluate.results_to_dataframe.md#numpyro_forecast.evaluate.results_to_dataframe)  
Flatten backtest results into a tidy one-row-per-window `DataFrame`.

[evaluate.eval_crps()](evaluate.eval_crps.md#numpyro_forecast.evaluate.eval_crps)  
Empirical CRPS averaged over all data elements, or over the axes not in `by`.

[evaluate.eval_mae()](evaluate.eval_mae.md#numpyro_forecast.evaluate.eval_mae)  
Mean absolute error using the forecast sample median as point estimate.

[evaluate.eval_rmse()](evaluate.eval_rmse.md#numpyro_forecast.evaluate.eval_rmse)  
Root mean squared error using the forecast sample mean as point estimate.

[evaluate.eval_coverage()](evaluate.eval_coverage.md#numpyro_forecast.evaluate.eval_coverage)  
Empirical coverage of the central `alpha` prediction interval.

[metrics.crps_empirical()](metrics.crps_empirical.md#numpyro_forecast.metrics.crps_empirical)  
Compute the empirical Continuous Ranked Probability Score (CRPS).

[metrics.eval_pinball()](metrics.eval_pinball.md#numpyro_forecast.metrics.eval_pinball)  
Mean pinball (quantile) loss of the forecast `quantile`.

[metrics.eval_interval_score()](metrics.eval_interval_score.md#numpyro_forecast.metrics.eval_interval_score)  
Mean Winkler interval score for the central `alpha` prediction interval.

[metrics.make_mase()](metrics.make_mase.md#numpyro_forecast.metrics.make_mase)  
Build a Mean Absolute Scaled Error metric scaled by `train_data`.

## Steps of the reuse of fits

The functions that [make_psis_fit](../reference/evaluate.make_psis_fit.md#numpyro_forecast.evaluate.make_psis_fit) is made of: the log joint density of a training window, Pareto smoothed importance weights, and the resampling of the draws.

[evaluate.PsisFit](evaluate.PsisFit.md#numpyro_forecast.evaluate.PsisFit)  
The `fit_fn` that [make_psis_fit()](../reference/evaluate.make_psis_fit.md#numpyro_forecast.evaluate.make_psis_fit) returns: it keeps the last fit between windows.

[evaluate.psis_weights()](evaluate.psis_weights.md#numpyro_forecast.evaluate.psis_weights)  
Turn the log importance ratios of posterior draws into Pareto smoothed weights.

[evaluate.systematic_resample()](evaluate.systematic_resample.md#numpyro_forecast.evaluate.systematic_resample)  
Draw the indices of a systematic resample of weighted draws.

[evaluate.window_log_joint()](evaluate.window_log_joint.md#numpyro_forecast.evaluate.window_log_joint)  
Return the log joint density of one training window for each draw.

[evaluate.compile_log_joint_terms()](evaluate.compile_log_joint_terms.md#numpyro_forecast.evaluate.compile_log_joint_terms)  
Build the compiled pass of `model` over the sample axis of posterior draws.

[evaluate.site_log_probs()](evaluate.site_log_probs.md#numpyro_forecast.evaluate.site_log_probs)  
Return the log density of every sample site of `model` at one posterior draw.

## Model stacking

Combine the forecasts of several models into one mixture: the cells of their backtests, weights by CRPS or by log score, and a sampler of the mixture.

[stacking.stacking_cells()](stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells)  
Stack the results of several backtests into one labeled Dataset.

[stacking.mixture_crps_terms()](stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms)  
Reduce forecast draws to the two terms of the CRPS of a mixture.

[stacking.mixture_crps()](stacking.mixture_crps.md#numpyro_forecast.stacking.mixture_crps)  
Evaluate the CRPS of a mixture of forecasts per cell.

[stacking.crps_stacking_weights()](stacking.crps_stacking_weights.md#numpyro_forecast.stacking.crps_stacking_weights)  
Find the weights that minimize the CRPS of a mixture of forecasts.

[stacking.stacking_weights()](stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights)  
Find the weights that maximize the log score of a mixture of forecasts.

[stacking.log_score()](stacking.log_score.md#numpyro_forecast.stacking.log_score)  
Evaluate the log density of a mixture of forecasts per cell.

[stacking.StackingSolution](stacking.StackingSolution.md#numpyro_forecast.stacking.StackingSolution)  
Weights of a stacking solver and the number that says how far it is from done.

[stacking.stack_forecasts()](stacking.stack_forecasts.md#numpyro_forecast.stacking.stack_forecasts)  
Draw sample paths from a mixture of forecasts.

## Steps of model stacking

The functions that the stacking functions are made of: the two terms of the CRPS of a mixture, the steps of the two solvers, the labeled mode, and the checks and the assembly of the cells.

[stacking.absolute_error_term()](stacking.absolute_error_term.md#numpyro_forecast.stacking.absolute_error_term)  
Return the first term of the CRPS of a mixture, $`a_k = \mathbb{E}|X_k - y|`$.

[stacking.model_distance_term()](stacking.model_distance_term.md#numpyro_forecast.stacking.model_distance_term)  
Return the second term of the CRPS of a mixture, $`B_{kl} = \mathbb{E}|X_k - X_l|`$.

[stacking.cross_mean_distance()](stacking.cross_mean_distance.md#numpyro_forecast.stacking.cross_mean_distance)  
Return the mean of `|first[k, i] - second[l, j]|` over all pairs of draws.

[stacking.half_mean_difference()](stacking.half_mean_difference.md#numpyro_forecast.stacking.half_mean_difference)  
Return half the mean of `|z[i] - z[j]|` over all pairs of draws, from one sort.

[stacking.solve_crps_weights()](stacking.solve_crps_weights.md#numpyro_forecast.stacking.solve_crps_weights)  
Run the solver of [crps_stacking_weights()](../reference/stacking.crps_stacking_weights.md#numpyro_forecast.stacking.crps_stacking_weights) on device arrays.

[stacking.pair_step_state()](stacking.pair_step_state.md#numpyro_forecast.stacking.pair_step_state)  
Return the state of the CRPS solver at `weights`.

[stacking.crps_pair_step()](stacking.crps_pair_step.md#numpyro_forecast.stacking.crps_pair_step)  
Move weight between one pair of models by the exact minimizer along that direction.

[stacking.solve_log_score_weights()](stacking.solve_log_score_weights.md#numpyro_forecast.stacking.solve_log_score_weights)  
Run the solver of [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) on device arrays.

[stacking.log_score_and_gradient()](stacking.log_score_and_gradient.md#numpyro_forecast.stacking.log_score_and_gradient)  
Return the weighted mean log score of a mixture and its gradient in the weights.

[stacking.squarem_step()](stacking.squarem_step.md#numpyro_forecast.stacking.squarem_step)  
Take one iteration of the solver of [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights).

[stacking.squarem_jump()](stacking.squarem_jump.md#numpyro_forecast.stacking.squarem_jump)  
Extrapolate from two fixed-point updates with the squared iterative method.

[stacking.window_results()](stacking.window_results.md#numpyro_forecast.stacking.window_results)  
List every `thin`-th window of a backtest as a [BacktestResult](../reference/evaluate.BacktestResult.md#numpyro_forecast.evaluate.BacktestResult).

[stacking.unstack_windows()](stacking.unstack_windows.md#numpyro_forecast.stacking.unstack_windows)  
List every `thin`-th window of a vectorized backtest as a [BacktestResult](../reference/evaluate.BacktestResult.md#numpyro_forecast.evaluate.BacktestResult).

[stacking.window_truths()](stacking.window_truths.md#numpyro_forecast.stacking.window_truths)  
Return the truth of every window of every model as NumPy arrays.

[stacking.require_cell_shapes()](stacking.require_cell_shapes.md#numpyro_forecast.stacking.require_cell_shapes)  
Raise `ValueError` unless the truth and the draws of every window have one shape.

[stacking.require_same_truth()](stacking.require_same_truth.md#numpyro_forecast.stacking.require_same_truth)  
Raise `ValueError` unless every model was scored on the truth of the first model.

[stacking.stack_windows()](stacking.stack_windows.md#numpyro_forecast.stacking.stack_windows)  
Stack the arrays `values[model][window]` along a window axis and a last model axis.

[stacking.cells_dataset()](stacking.cells_dataset.md#numpyro_forecast.stacking.cells_dataset)  
Name the dimensions of the stacked cells of several backtests.

## ArviZ export

Convert posteriors into ArviZ-schema xarray DataTrees for diagnostics and plotting.

[convert.to_datatree()](convert.to_datatree.md#numpyro_forecast.convert.to_datatree)  
Convert an already-drawn posterior into an ArviZ-schema `xarray.DataTree`.

[convert.add_forecast_groups()](convert.add_forecast_groups.md#numpyro_forecast.convert.add_forecast_groups)  
Attach out-of-sample forecast groups to a copy of `tree`.

[convert.predictions_to_datatree()](convert.predictions_to_datatree.md#numpyro_forecast.convert.predictions_to_datatree)  
Pack prediction draws into a DataTree laid out for per-series `plot_lm` faceting.

## Extensions (contrib)

Optional backends behind pyproject extras (the backend library loads only on first use).

[contrib.dynestyx.state_space()](contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space)  
Condition, forecast or predict in-sample a dynestyx model over the horizon.

[contrib.dynestyx.StateSpaceResult](contrib.dynestyx.StateSpaceResult.md#numpyro_forecast.contrib.dynestyx.StateSpaceResult)  
Latent state draws of one [state_space()](../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) call, `None` outside their mode.

[contrib.dynestyx.end_state()](contrib.dynestyx.end_state.md#numpyro_forecast.contrib.dynestyx.end_state)  
Take the filtered state at the last step as the start of the next window.

[contrib.dynestyx.start_state()](contrib.dynestyx.start_state.md#numpyro_forecast.contrib.dynestyx.start_state)  
Read the filtered state at the end of the earlier window inside a model.

## Typing

Public type contracts.

[typing.ForecastModel](typing.ForecastModel.md#numpyro_forecast.typing.ForecastModel)  
A NumPyro forecasting model: a callable `(covariates, data=None) -> None`.

[typing.ForecastFn](typing.ForecastFn.md#numpyro_forecast.typing.ForecastFn)  
A closure that forecasts a model's test horizon and may fit the model first.

[typing.FitFn](typing.FitFn.md#numpyro_forecast.typing.FitFn)  
A closure that fits a model on one backtest training window.

[typing.FitForecastFn](typing.FitForecastFn.md#numpyro_forecast.typing.FitForecastFn)  
A closure that forecasts a test horizon from a shared fitted state.

[typing.FitInSampleFn](typing.FitInSampleFn.md#numpyro_forecast.typing.FitInSampleFn)  
A closure that draws in-sample predictions from a shared fitted state.

[typing.Guide](typing.Guide.md#numpyro_forecast.typing.Guide)  
A NumPyro guide for a [ForecastModel](../reference/typing.ForecastModel.md#numpyro_forecast.typing.ForecastModel): a callable with the model's signature.

[typing.InSampleFn](typing.InSampleFn.md#numpyro_forecast.typing.InSampleFn)  
A closure that draws in-sample predictions and may fit the model first.

[typing.Metric](typing.Metric.md#numpyro_forecast.typing.Metric)  
A metric maps `(pred, truth)` forecast samples and ground truth to a scalar array.

[typing.ModelFactory](typing.ModelFactory.md#numpyro_forecast.typing.ModelFactory)  
A zero-argument callable returning a fresh [ForecastModel](../reference/typing.ForecastModel.md#numpyro_forecast.typing.ForecastModel) instance.

[typing.Array](typing.Array.md#numpyro_forecast.typing.Array)  
A JAX array (alias of `jax.Array`).

[typing.IntScalar](typing.IntScalar.md#numpyro_forecast.typing.IntScalar)  
A concrete integer scalar: a Python `int` or a NumPy integer scalar (`np.int64`, …).

[typing.RealScalar](typing.RealScalar.md#numpyro_forecast.typing.RealScalar)  
A concrete real scalar: a Python `float` or `int`, or a NumPy integer or floating scalar.

[typing.PosteriorDraws](typing.PosteriorDraws.md#numpyro_forecast.typing.PosteriorDraws)  
Posterior draws by site name, with the sample axis first.

[typing.ModelTrace](typing.ModelTrace.md#numpyro_forecast.typing.ModelTrace)  
A NumPyro model trace: site name to the message of the site.

[typing.LogJointTerms](typing.LogJointTerms.md#numpyro_forecast.typing.LogJointTerms)  
A compiled pass of a model over posterior draws: `(draws, covariates, data)` to site terms.

[typing.LogPredictiveDensity](typing.LogPredictiveDensity.md#numpyro_forecast.typing.LogPredictiveDensity)  
Estimate of the log predictive density of each cell and how many draws carry it.

[typing.MixtureCrpsTerms](typing.MixtureCrpsTerms.md#numpyro_forecast.typing.MixtureCrpsTerms)  
The two terms of the CRPS of a mixture of forecasts, per cell.

[typing.PairStepState](typing.PairStepState.md#numpyro_forecast.typing.PairStepState)  
State of the solver of [crps_stacking_weights()](../reference/stacking.crps_stacking_weights.md#numpyro_forecast.stacking.crps_stacking_weights).

[typing.ScoreGradient](typing.ScoreGradient.md#numpyro_forecast.typing.ScoreGradient)  
The mean log score of a mixture and its gradient in the weights.

[typing.SquaremState](typing.SquaremState.md#numpyro_forecast.typing.SquaremState)  
State of the solver of [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights).

[typing.PsisWeights](typing.PsisWeights.md#numpyro_forecast.typing.PsisWeights)  
Pareto smoothed importance weights of posterior draws and their two diagnostics.

[typing.PsisRecord](typing.PsisRecord.md#numpyro_forecast.typing.PsisRecord)  
What [make_psis_fit()](../reference/evaluate.make_psis_fit.md#numpyro_forecast.evaluate.make_psis_fit) records for one window.

## Autocorrelation

Batched autocorrelation and partial autocorrelation diagnostics.

[acf.acf()](acf.acf.md#numpyro_forecast.acf.acf)  
Compute the empirical autocorrelation function up to `max_lag`.

[acf.pacf()](acf.pacf.md#numpyro_forecast.acf.pacf)  
Compute the empirical partial autocorrelation function up to `max_lag`.

## Seasonal features

Fourier design matrices and seasonal tiling.

[features.fourier_features()](features.fourier_features.md#numpyro_forecast.features.fourier_features)  
Build a Fourier seasonality design matrix.

[features.periodic_repeat()](features.periodic_repeat.md#numpyro_forecast.features.periodic_repeat)  
Tile a seasonal pattern to cover `duration` time steps.

## Array helpers

Time-axis array shaping for the train/forecast split.

[arrays.zero_data_like()](arrays.zero_data_like.md#numpyro_forecast.arrays.zero_data_like)  
Return zeros shaped like `data` but extended to the covariate duration.

[arrays.concat_future()](arrays.concat_future.md#numpyro_forecast.arrays.concat_future)  
Concatenate in-sample and forecast-horizon arrays along the time axis.

[arrays.pad_future()](arrays.pad_future.md#numpyro_forecast.arrays.pad_future)  
Append `future` rows filled with `value` along the time axis.

## Datasets

Example datasets used in the tutorials.

[datasets.load_bart_weekly()](datasets.load_bart_weekly.md#numpyro_forecast.datasets.load_bart_weekly)  
Load total weekly BART ridership (log scale) for the univariate example.

[datasets.load_bart_hierarchical()](datasets.load_bart_hierarchical.md#numpyro_forecast.datasets.load_bart_hierarchical)  
Load the windowed hierarchical BART panel for the hierarchical example.

[datasets.load_victoria_electricity()](datasets.load_victoria_electricity.md#numpyro_forecast.datasets.load_victoria_electricity)  
Load hourly Victoria (Australia) electricity demand and temperature.

[datasets.bart_available()](datasets.bart_available.md#numpyro_forecast.datasets.bart_available)  
Return whether the BART dataset can be loaded (download succeeds).

[datasets.load_m5()](datasets.load_m5.md#numpyro_forecast.datasets.load_m5)  
Load the M5 competition data (download and cache once, then read the files).

[datasets.M5Data](datasets.M5Data.md#numpyro_forecast.datasets.M5Data)  
The M5 competition data as dense arrays plus the identifier and calendar tables.

[datasets.load_us_inflation()](datasets.load_us_inflation.md#numpyro_forecast.datasets.load_us_inflation)  
Load quarterly US inflation for CPI, core CPI, PCE and core PCE.

[datasets.USInflation](datasets.USInflation.md#numpyro_forecast.datasets.USInflation)  
Quarterly US inflation for four price measures.

[datasets.load_state_employment()](datasets.load_state_employment.md#numpyro_forecast.datasets.load_state_employment)  
Load monthly employment growth for the 50 US states and the District of Columbia.

[datasets.StateEmployment](datasets.StateEmployment.md#numpyro_forecast.datasets.StateEmployment)  
Monthly employment growth for the 50 US states and the District of Columbia.

## Optional dependencies

Lazy imports behind pyproject extras.

[optional.require()](optional.require.md#numpyro_forecast.optional.require)  
Import an optional dependency, or raise a targeted `ImportError`.

## Exceptions

Package exception hierarchy raised at validation boundaries, and the warning category of the missing-site check.

[exceptions.NumpyroForecastError](exceptions.NumpyroForecastError.md#numpyro_forecast.exceptions.NumpyroForecastError)  
Base class for all deliberate `numpyro_forecast` errors.

[exceptions.BacktestWindowError](exceptions.BacktestWindowError.md#numpyro_forecast.exceptions.BacktestWindowError)  
A backtest window configuration is invalid.

[exceptions.VectorizedMetricError](exceptions.VectorizedMetricError.md#numpyro_forecast.exceptions.VectorizedMetricError)  
A metric is not vmappable in the vectorized backtest.

[exceptions.CovariateDimsError](exceptions.CovariateDimsError.md#numpyro_forecast.exceptions.CovariateDimsError)  
Covariate dimension names are inconsistent or malformed.

[exceptions.MVNLayoutError](exceptions.MVNLayoutError.md#numpyro_forecast.exceptions.MVNLayoutError)  
A `MultivariateNormal` layout is unsupported for time-axis surgery.

[exceptions.DeviceMemoryError](exceptions.DeviceMemoryError.md#numpyro_forecast.exceptions.DeviceMemoryError)  
A memory pool ran out during posterior or predictive sampling.

[exceptions.HostMemoryKindError](exceptions.HostMemoryKindError.md#numpyro_forecast.exceptions.HostMemoryKindError)  
A device exposes no host memory kind for `device="pinned_host"`.

[exceptions.DevicePlatformError](exceptions.DevicePlatformError.md#numpyro_forecast.exceptions.DevicePlatformError)  
A `device` platform name has no initialized JAX backend.

[exceptions.MissingPosteriorSiteWarning](exceptions.MissingPosteriorSiteWarning.md#numpyro_forecast.exceptions.MissingPosteriorSiteWarning)  
A latent site of the model has no posterior key.
