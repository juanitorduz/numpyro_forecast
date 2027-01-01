# evaluate.backtest()

Backtest a forecasting model on a moving window of `(train, test)` data.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/evaluate.py#L1185-L1690)

``` python
evaluate.backtest(
    rng_key,
    model_fn,
    data,
    covariates,
    *,
    forecast_fn=None,
    in_sample_fn=None,
    fit_fn=None,
    metrics=None,
    per_window_metrics=None,
    transform=None,
    window_type=None,
    train_window=None,
    min_train_window=1,
    test_window=None,
    min_test_window=1,
    stride=1,
    num_samples=100,
    batch_size=None,
    eval_train=False,
    keep_predictions=False,
    reuse_model=True,
    log_density=False,
)
```

Fitting and forecasting are delegated entirely to user-supplied closures rather than an OOP forecaster. By default, `forecast_fn` and the optional `in_sample_fn` may each fit `model` themselves, preserving the original API. When `fit_fn` is set, it runs once per window and its return value is passed unchanged to both predictive closures as the keyword-only `fit` argument. The shared-fit mode gives both scores the same fitted state and avoids a second fit when `eval_train=True`. The closures own their inference backend (SVI, MCMC, or anything else), so [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) itself has no dependency on how a model is fit.

`forecast_fn` has the call signature (see [ForecastFn](../reference/typing.ForecastFn.md#numpyro_forecast.typing.ForecastFn)):

``` python
forecast_fn(
    rng_key, model, train_data, train_covariates, full_covariates,
    num_samples, *, batch_size=None,
) -> draws  # shape (num_samples, *batch, t2 - t1, obs)
```

where `full_covariates` spans the *full* window, `covariates[..., t0:t2, :]` (train followed by test), matching what the model needs to run the forecast horizon. The optional `in_sample_fn` has the call signature (see [InSampleFn](../reference/typing.InSampleFn.md#numpyro_forecast.typing.InSampleFn)):

``` python
in_sample_fn(
    rng_key, model, train_data, train_covariates, num_samples, *, batch_size=None,
) -> draws  # shape (num_samples, *batch, t1 - t0, obs)
```

With a shared fit, the closures instead have these signatures (see [FitFn](../reference/typing.FitFn.md#numpyro_forecast.typing.FitFn), [FitForecastFn](../reference/typing.FitForecastFn.md#numpyro_forecast.typing.FitForecastFn), and [FitInSampleFn](../reference/typing.FitInSampleFn.md#numpyro_forecast.typing.FitInSampleFn)):

``` python
fit_fn(rng_key, model, train_data, train_covariates) -> fit
forecast_fn(..., num_samples, *, fit, batch_size=None) -> draws
in_sample_fn(..., num_samples, *, fit, batch_size=None) -> draws
```

`batch_size` is forwarded unchanged into both closures so a chunked implementation can bound its own device memory. A closure may return draws committed to host memory (e.g. via `device="host"`, to cap peak accelerator usage): every metric in [DEFAULT_METRICS](../reference/evaluate.DEFAULT_METRICS.md#numpyro_forecast.evaluate.DEFAULT_METRICS) accepts a host-committed `pred` or `truth` (or both), in any mix and regardless of `batch_size`, moving a host-committed operand to device memory first where needed. Returning draws already on-device still avoids the extra host-to-device hop for metrics scored every window.

A minimal `forecast_fn` built on plain NumPyro (`AutoNormal` + `SVI.run` + `Predictive`):

``` python
import numpyro
from jax import random
from numpyro.infer import SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal


def forecast_fn(
    rng_key,
    model,
    train_data,
    train_covariates,
    full_covariates,
    num_samples,
    *,
    batch_size=None,
):
    guide = AutoNormal(model)
    svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    key_fit, key_post, key_pred = random.split(rng_key, 3)
    state = svi.run(key_fit, 1_000, train_covariates, train_data, progress_bar=False)
    posterior = guide.sample_posterior(
        key_post, state.params, train_covariates, train_data, sample_shape=(num_samples,)
    )
    predictive = Predictive(model, posterior, params=state.params, return_sites=["forecast"])
    return predictive(key_pred, full_covariates, train_data)["forecast"]
```

`params` sets the `numpyro.param` sites of the model. With [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) in place of `Predictive`, put the fitted values into the model, as its docstring shows.

Each window gets one value per metric. For one score per forecast step, per series or per column, keep the predictions and call a metric function with `by` on them. The truth of window `r` is `data[..., r.t1:r.t2, :]`, and `r.truth` holds it (after `transform`):

``` python
test_window = 8
results = backtest(..., test_window=test_window, stride=test_window, keep_predictions=True)
crps = np.stack(
    [eval_crps(r.prediction, data[..., r.t1 : r.t2, :], by=-2) for r in results]
)  # (window, step)
```

Position `i` along the time axis is step `i + 1` and scores `data[..., r.t1 + i, :]`. Set `test_window`: with `test_window=None` every window runs to the end of the data, so the arrays differ in length (`np.stack` raises), the late steps rest on few windows, and every test block ends on the same date. With a `transform`, `r.prediction` holds the transformed draws, so pass the truth through the same transformation (`r.truth` is that transformed truth) and count the `by` axes on the arrays that the transform returns. An aggregation that keeps time at axis `-2` gives one score per aggregated series with `by=-1`.

Three caveats apply to a step profile:

- the value of a step in one window on one series is one cell, so a profile from few windows is noisy;
- with `stride` below the step, nearby windows forecast that step over mostly the same dates, so their values are correlated;
- position `i` is scored on the dates `t1 + i` only, so with `stride` a multiple of the seasonal period each step sees one season.

For data with gaps, run without the masking `transform` of [DEFAULT_METRICS](../reference/evaluate.DEFAULT_METRICS.md#numpyro_forecast.evaluate.DEFAULT_METRICS), pass every axis of the truth as `by` (the per-cell values) and reduce with `numpy.nanmean()`; for RMSE, take the root of the `numpy.nanmean()` of the squares.

One scalar metric per step gives the same scores without kept predictions. Take the range from `test_window`: JAX clamps an index past the end of the window, so a longer range repeats the last step without an error.

``` python
metrics = {
    f"crps_{i + 1}": lambda p, t, i=i: eval_crps(p[..., i, :], t[..., i, :])
    for i in range(test_window)
}
```

With `eval_train=True` these per-step entries also land in `train_metrics`, where position `i` indexes the first training dates and has no meaning. A per-series or per-column entry is meaningful there.

## Parameters

`rng_key: Array`  
Base PRNG key, used for every window (matching Pyro). Each window splits it once, `forecast_key, train_key = random.split(rng_key)`: `forecast_fn` receives `forecast_key` and `in_sample_fn` receives `train_key`. The split does not depend on `eval_train`, so turning in-sample scoring on does not change the out-of-sample draws. In shared-fit mode, `fit_fn` receives `random.fold_in(rng_key, 2)`; deriving this key separately leaves both existing closure keys bit-identical to the original path. With `log_density=True` the density pass receives `random.fold_in(rng_key, 3)`, which changes none of the other keys.

`model_fn: ModelFactory`  
Factory returning a fresh [ForecastModel](../reference/typing.ForecastModel.md#numpyro_forecast.typing.ForecastModel) per window.

`data: Array`  
Dataset with time at axis `-2`.

`covariates: Array`  
Covariates with time at axis `-2` (same duration as `data`).

`forecast_fn: ForecastFn | FitForecastFn | None = None`  
Closure that forecasts the test horizon and may fit `model` on the training window (see [ForecastFn](../reference/typing.ForecastFn.md#numpyro_forecast.typing.ForecastFn) and the contract above). When `fit_fn` is set, it must instead follow [FitForecastFn](../reference/typing.FitForecastFn.md#numpyro_forecast.typing.FitForecastFn) and accept `fit`, and it may be left out: the default is [posterior_forecast()](../reference/evaluate.posterior_forecast.md#numpyro_forecast.evaluate.posterior_forecast), which draws the forecast from the posterior draws that `fit_fn` returns with [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast). The default needs `num_samples` to be the number of posterior draws. With `keep_predictions=True` and the default, the draws of a window move to host memory after the window is scored (as `device="host"` places them), so the kept windows of a long backtest do not fill an accelerator.

`in_sample_fn: InSampleFn | FitInSampleFn | None = None`  
Optional closure that draws the in-sample predictive and may fit `model` (see [InSampleFn](../reference/typing.InSampleFn.md#numpyro_forecast.typing.InSampleFn) and the contract above). Required when `eval_train=True`. When `fit_fn` is set, it must instead follow [FitInSampleFn](../reference/typing.FitInSampleFn.md#numpyro_forecast.typing.FitInSampleFn) and accept the same `fit` object as `forecast_fn`. It receives its own child of `rng_key` (see `rng_key`), never a key that `forecast_fn` can derive from its own.

`fit_fn: FitFn | None = None`  
Optional closure that fits `model` once per training window and returns any fitted state (see [FitFn](../reference/typing.FitFn.md#numpyro_forecast.typing.FitFn)). Its result is passed by identity to `forecast_fn` and, when `eval_train=True`, `in_sample_fn`. With `log_density=True` it is required and must return the posterior draws (see `log_density`).

`metrics: Mapping[str, Metric] | None = None`  
Mapping of metric name to function; defaults to [DEFAULT_METRICS](../reference/evaluate.DEFAULT_METRICS.md#numpyro_forecast.evaluate.DEFAULT_METRICS). Each function takes `(pred, truth)` and returns a scalar array (see [Metric](../reference/typing.Metric.md#numpyro_forecast.typing.Metric)); bind any metric-specific parameters with `functools.partial()`, e.g. `{**DEFAULT_METRICS, "coverage": partial(eval_coverage, alpha=0.8)}`. Each window is scored through [evaluate_forecast()](../reference/evaluate.evaluate_forecast.md#numpyro_forecast.evaluate.evaluate_forecast), so the integer draws of a count model need no cast and every metric receives floating arrays. `transform` receives the draws as `forecast_fn` returned them; `keep_predictions` stores them after `transform`. A metric function called with `by` returns one value per slice and is not a metric: see above for scores per step, and Raises for when it fails.

`per_window_metrics: Callable[[int, int, int], Mapping[str, Metric]] | None = None`  
Optional `(t0, t1, t2) -> Mapping[str, Metric]` callable producing extra metrics merged over `metrics` for each window. Use it for window-dependent metrics such as a MASE scaled by that window's training data ([numpyro_forecast.metrics.make_mase()](../reference/metrics.make_mase.md#numpyro_forecast.metrics.make_mase)). [make_mase()](../reference/metrics.make_mase.md#numpyro_forecast.metrics.make_mase) leaves out the pairs with a missing (NaN) value, so a gap from an earlier test window does not stop the backtest. It raises `ValueError` when the window gives no finite, nonzero scale, for example when every value is NaN (see its Raises section).

`transform: Callable[[Array, Array], tuple[Array, Array]] | None = None`  
Optional `(pred, truth) -> (pred, truth)` applied before metrics. It runs before the metrics and receives the forecast/in-sample closure's draws as-is, so a transform that does its own array math against a device-resident operand must convert a host-committed `pred` or `truth` first, e.g. with `numpy.asarray()` (or move it back onto a device explicitly).

`window_type: WindowType | None = None`  
Windowing strategy. If `None` (default) it is inferred from `train_window`: `"expanding"` when `train_window` is `None` and `"rolling"` when it is set, matching the historical behavior. Pass `"expanding"` to always train on all history from `t0 = 0`, or `"rolling"` to hold the training length fixed at `train_window` and slide it forward. `"expanding"` and `train_window` are mutually exclusive, and `"rolling"` requires `train_window` (both validated).

`train_window: int | None = None`  
Training window size (`>= 1`); if `None` the window expands from the start. Required for `window_type="rolling"`.

`min_train_window: int = 1`  
Minimum training window size for the expanding strategy (used when `train_window` is `None`). Must be `>= 1`.

`test_window: int | None = None`  
Test window size (`>= 1`); if `None` forecasts to the end of the data.

`min_test_window: int = 1`  
Minimum test window size when `test_window` is `None`. Must be `>= 1`.

`stride: int = 1`  
Step between successive train/test splits (`>= 1`).

`num_samples: int = 100`  
Number of forecast samples per window. Must be positive, and at least 2 when `metrics` contains [eval_crps()](../reference/evaluate.eval_crps.md#numpyro_forecast.evaluate.eval_crps) (as [DEFAULT_METRICS](../reference/evaluate.DEFAULT_METRICS.md#numpyro_forecast.evaluate.DEFAULT_METRICS) does) or a `functools.partial()` of it. Both rules are checked before the first window is fitted. A CRPS inside another wrapper (a `lambda` or a `jax.jit` function) or added by `per_window_metrics` is not checked up front: it fails only when it runs.

`batch_size: int | None = None`  
Optional chunk size forwarded to `forecast_fn` and `in_sample_fn` (see the contract above).

`eval_train: bool = False`  
If `True`, also score the in-sample posterior predictive over each training window with the same `metrics` and store them in `BacktestResult.train_metrics`. Requires `in_sample_fn`.

`keep_predictions: bool = False`  
If `True`, store each window's out-of-sample forecast samples on `BacktestResult.prediction` and the truth of its test window on `BacktestResult.truth`, both after `transform`. Defaults to `False` to avoid retaining large Monte Carlo arrays. The truth is also stored with `log_density=True`.

`reuse_model: bool = True`  
When `True` (default) and the windowing strategy is rolling, the model instance returned by the first `model_fn()` call is reused for every window, so `model_fn` runs once. Ignored for expanding windows and when `False` (`model_fn` then runs once per window). It does not cache compiled programs: each [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) or [predict_in_sample()](../reference/predictive.predict_in_sample.md#numpyro_forecast.predictive.predict_in_sample) call that `forecast_fn` or `in_sample_fn` makes compiles once per window, and so does an SVI fit; for a single fused fit and forecast over all windows use [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized). Kept for API stability: it only matters for a `model_fn` that is expensive or stateful.

`log_density: bool = False`  
If `True`, also score each realized value of every test window with its forecast log density, and store the estimate and its effective sample size on `BacktestResult.log_density` and `BacktestResult.log_density_ess`. The score of a cell is the density of the horizon marginal at the realized value: the density of the observation noise, averaged over the future paths of the posterior draws (see [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density)).

The model must meet the contract of [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density). The first window traces the model on its shapes before its fit, with no computation, so a model that cannot be scored raises before the first fit.

`fit_fn` must be set, and it must return the posterior of the window as a mapping of site name to draws with the sample axis first (`mcmc.get_samples()`, or [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) for an SVI fit, not the SVI `params`): [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) scores that mapping. A latent site of the model with no key in the mapping is drawn from its prior, so the densities are not those of the fit, and it is reported with a [MissingPosteriorSiteWarning](../reference/exceptions.MissingPosteriorSiteWarning.md#numpyro_forecast.exceptions.MissingPosteriorSiteWarning), as in [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast). A fit with NUTS, with the default `forecast_fn`:

``` python
def nuts_fit(rng_key, model, train_data, train_covariates):
    mcmc = MCMC(NUTS(model), num_warmup=500, num_samples=400, progress_bar=False)
    mcmc.run(rng_key, train_covariates, train_data)
    return mcmc.get_samples()


results = backtest(
    rng_key,
    model_fn,
    data,
    covariates,
    fit_fn=nuts_fit,
    min_train_window=140,
    test_window=14,
    stride=14,
    num_samples=400,
    log_density=True,
)
```

Every posterior draw gets its own future path, so more rows lower the error of the estimate. To add paths, repeat each draw in `fit_fn` and forecast from every `r`-th row in a `forecast_fn` of your own, so that the forecast keeps its number of draws:

``` python
fit = {name: jnp.repeat(value, r, axis=0) for name, value in posterior.items()}
once = {name: value[::r] for name, value in fit.items()}
```

The density pass and the default `forecast_fn` run the model that `model_fn` returns, so a model with its own `numpyro.param` sites needs their fitted values in the mapping, with the sample axis of the draws. This works for a parameter that is one array. For the weights of a network use [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized), which sets the fitted parameters itself:

``` python
level = fit.params["level"]
return {**draws, "level": jnp.broadcast_to(level, (num_draws, *level.shape))}
```

The density pass runs with `batch_size` and after the wall time of the window is taken, so `walltime` does not include it. `transform` applies to the sample metrics only: the density is on the scale of `data`, while `BacktestResult.truth` and `BacktestResult.prediction` are stored after `transform`.

## Returns

`list[BacktestResult]`  
One result per backtest window.

## Raises

`ValueError`  
If `data` or `covariates` has fewer than two axes (time must be at axis `-2`), if their durations differ, if `eval_train=True` but `in_sample_fn` is `None`, if `forecast_fn` and `fit_fn` are both `None`, if `num_samples` is too small (see `num_samples`), or if `data` is bool-dtyped and `transform` is `None`: the metrics take real truth, so cast with `data.astype('int32')`. With a `transform`, a bool truth that it does not cast fails when the first window is scored, after its fit. Also if a metric returns a value that is not 0-d or does not have a bool, integer or floating dtype (see [evaluate_forecast()](../reference/evaluate.evaluate_forecast.md#numpyro_forecast.evaluate.evaluate_forecast)): the error names the metric and comes when the first window is scored, after its fit, because a metric may run on the host here and so is not traced before the fit. A `functools.partial()` of one of the six metric functions ([eval_mae()](../reference/evaluate.eval_mae.md#numpyro_forecast.evaluate.eval_mae), [eval_rmse()](../reference/evaluate.eval_rmse.md#numpyro_forecast.evaluate.eval_rmse), [eval_crps()](../reference/evaluate.eval_crps.md#numpyro_forecast.evaluate.eval_crps), [eval_coverage()](../reference/evaluate.eval_coverage.md#numpyro_forecast.evaluate.eval_coverage), [eval_pinball()](../reference/metrics.eval_pinball.md#numpyro_forecast.metrics.eval_pinball), [eval_interval_score()](../reference/metrics.eval_interval_score.md#numpyro_forecast.metrics.eval_interval_score)) that binds `by` to a value other than `None` raises before the first fit, with the name of the metric; a `by` inside a `lambda`, in a [make_mase()](../reference/metrics.make_mase.md#numpyro_forecast.metrics.make_mase) metric or from `per_window_metrics` raises only when the first window is scored, after its fit. With `log_density=True`: before the first fit, if `fit_fn` is `None` or the model of the first window cannot be scored (see [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density)); after the first fit, if the posterior fails a check of that function. With the default `forecast_fn`, after the first fit, if the fit does not hold `num_samples` draws of every site.

`BacktestWindowError`  
If `window_type` and `train_window` disagree (`"rolling"` without a `train_window`, or `"expanding"` with one), if a window size or `stride` is below 1, or if there is no room for a single window.

`TypeError`  
Before the first fit, if `forecast_fn`, or `in_sample_fn` when `eval_train=True`, cannot take the arguments that [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) passes: with `fit_fn` set, both must accept the keyword-only `fit`; without it, neither may require `fit`. A callable without a readable signature is not checked. With `log_density=True` or the default `forecast_fn`, after the first fit and before the first forecast, if `fit_fn` does not return a mapping.
