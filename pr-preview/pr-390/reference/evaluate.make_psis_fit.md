# evaluate.make_psis_fit()

Wrap the `fit_fn` of a [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) so that it fits only the windows that need a fit.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L2030-L2181)

``` python
evaluate.make_psis_fit(
    fit_fn,
    *,
    k_threshold=0.7,
    min_ess_fraction=0.5,
    history=None,
)
```

A backtest fits the model once per window. The closure that this function returns calls `fit_fn` at the first window. At a later window it gives the draws of the last fit importance weights for the new training data and resamples them, and it calls `fit_fn` again only when the weights are not reliable. This is leave-future-out cross-validation with Pareto smoothed importance sampling (PSIS), the method of [Bürkner, Gabry and Vehtari (2020)](https://arxiv.org/abs/1902.06281), applied to the windows of [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest).

Let $`D`$ be the training data of a window. The posterior of window $`w`$ and the posterior of an earlier fitted window $`\star`$ differ by the ratio of the two joint densities:

``` math
p(\theta \mid D_w) \propto p(\theta \mid D_\star) \,
\frac{p(\theta, D_w)}{p(\theta, D_\star)} .
```

The draws of the fit at $`\star`$, with weights from this ratio, therefore stand in for a fit at $`w`$. Each joint density is one pass over the draws with the model on the training window ([window_log_joint()](../reference/evaluate.window_log_joint.md#numpyro_forecast.evaluate.window_log_joint)). It sums the terms of `numpyro.infer.util.log_density`: the log density of every sample site, latent and observed, times its `scale`. A prior that depends on the training data and a site under `numpyro.handlers.scale` are thus counted. The same ratio is valid for expanding windows and for rolling windows, where old observations also leave.

The weights come from [psis_weights()](../reference/evaluate.psis_weights.md#numpyro_forecast.evaluate.psis_weights), which smooths their tail and returns the Pareto shape estimate $`k`$. The closure keeps the last fit only when both guards pass:

- $`k`$ is at most `k_threshold`. A $`k`$ that is not a number (very wide log ratios, a window that adds no term such as a block of masked observations, fewer than 25 draws) fails this test, so the window is fitted again.
- The effective sample size of the weights, $`1 / \sum_s w_s^2`$, is at least `min_ess_fraction` times the number of draws. $`k`$ measures the tail of the weights and not how few draws carry them, so $`k`$ alone keeps a fit for too many windows.

A window whose latent sample sites have other names or shapes than those of the last fit is fitted again without a look at the weights.

The closure returns a mapping of the latent sample sites at every window: those of a new fit, or the draws of the last fit resampled with the weights ([systematic_resample()](../reference/evaluate.systematic_resample.md#numpyro_forecast.evaluate.systematic_resample)). It drops the deterministic sites of the fit, because they hold the values of the window of that fit; [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) and [predict_in_sample()](../reference/predictive.predict_in_sample.md#numpyro_forecast.predictive.predict_in_sample) compute them again from the returned draws.

The option can pay when a fit costs much more than a pass over the training window. Check `history` on a short run first: it shows how many windows keep the last fit.

- An MCMC posterior whose sites do not depend on the training length can gain: an additive [ssoe()](../reference/models.ssoe.md#numpyro_forecast.models.ssoe) model or a regression through [predict()](../reference/models.predict.md#numpyro_forecast.models.predict). A window that keeps the last fit costs one pass and one trace of the model, and the first window after a fit costs one pass more.
- When every window needs a new fit, the closure costs more than the plain fit: each such window adds up to two passes. A model with one latent per time step ([innovations()](../reference/models.innovations.md#numpyro_forecast.models.innovations), [markov_series()](../reference/models.markov_series.md#numpyro_forecast.models.markov_series)) is fitted again at every window. On expanding windows its shapes change, and a window then adds only the trace of the model.
- It is not for an SVI posterior. The weights correct for the new data and not for the error of the guide, and an SVI fit costs about as much as a pass. Use [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized).

The model must be a function of its two arguments, `covariates` and `data`, alone. The closure holds the last fit, so build a new closure for each [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) call and each model:

``` python
from numpyro.infer import MCMC, NUTS


def nuts_fit(rng_key, model, train_data, train_covariates):
    mcmc = MCMC(NUTS(model), num_warmup=500, num_samples=400, progress_bar=False)
    mcmc.run(rng_key, train_covariates, train_data)
    return mcmc.get_samples()


history = []
results = backtest(
    rng_key,
    model_fn,
    data,
    covariates,
    fit_fn=make_psis_fit(nuts_fit, history=history),
    min_train_window=140,
    test_window=14,
    stride=14,
    num_samples=400,
)
num_fits = sum(refit for _, _, refit in history)
```

## Parameters

`fit_fn: FitFn`  
The fit to wrap (see [FitFn](../reference/typing.FitFn.md#numpyro_forecast.typing.FitFn)). It must return the posterior mapping of an MCMC run, site name to array with the sample axis first, for example `mcmc.get_samples()`. The draws must be a sample of the posterior: a fit that did not converge is kept for the next windows, and the guards do not see it.

`k_threshold: float = 0.7`  
Largest Pareto $`k`$ at which the last fit is kept. `-inf` fits every window again.

`min_ess_fraction: float = 0.5`  
Smallest effective sample size of the weights, as a fraction of the number of draws, at which the last fit is kept. The default is the safe end; a lower value keeps a fit for more windows at a larger error.

`history: list[tuple[float, float, bool]] | None = None`  
Optional list that receives one [PsisRecord](../reference/typing.PsisRecord.md#numpyro_forecast.typing.PsisRecord) per window, in window order: a tuple `(pareto_k, ess, refit)`. A window with no weights (the first fit, and a new fit after a change of the latent sites) gets `(nan, nan, True)`.

## Returns

`FitFn`  
A [PsisFit](../reference/evaluate.PsisFit.md#numpyro_forecast.evaluate.PsisFit) for the `fit_fn` argument of [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest). The pass over the draws compiles once per model object and window shape: once for the rolling windows of `reuse_model=True`, and once per window for expanding windows.

## Raises

`TypeError`  
From the closure, at the window of the fit, if `fit_fn` does not return a mapping. Return `mcmc.get_samples()`.

`ValueError`  
From the closure, at the window of the fit, if the mapping lacks a latent sample site of the model or holds one whose shape is not the sample axis followed by the shape of the site. Return `mcmc.get_samples()`.
