# 

NumPyro Forecast

[![PyPI version](https://img.shields.io/pypi/v/numpyro_forecast.svg)](https://pypi.org/project/numpyro_forecast/) [![ci](https://github.com/juanitorduz/numpyro_forecast/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/juanitorduz/numpyro_forecast/actions/workflows/ci.yml?query=branch%3Amain) [![docs](https://github.com/juanitorduz/numpyro_forecast/actions/workflows/docs.yml/badge.svg?branch=main)](https://juanitorduz.github.io/numpyro_forecast/) [![codecov](https://codecov.io/gh/juanitorduz/numpyro_forecast/branch/main/graph/badge.svg)](https://codecov.io/gh/juanitorduz/numpyro_forecast) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**Bayesian time series forecasting with plain NumPyro models.** `numpyro_forecast` started as a functional, JAX-native port of the ideas in Pyro's [`pyro.contrib.forecast`](https://github.com/pyro-ppl/pyro/tree/dev/pyro/contrib/forecast) and has since grown in features and examples. You write the generative model as a NumPyro function `(covariates, data=None)` from a few building blocks, and the package handles the train/forecast split, prediction, backtesting and scoring. Inference is whatever NumPyro (`SVI`, `MCMC`) or BlackJAX you write, and the same code runs on CPU or GPU with one `numpyro.set_platform` call.

📖 **Documentation:** <https://juanitorduz.github.io/numpyro_forecast/>

📚 **Examples:** many worked notebooks, from univariate and hierarchical forecasting to intermittent demand, state space models and VAR: <https://juanitorduz.github.io/numpyro_forecast/docs/examples/>

Arrays follow Pyro's layout: time at axis `-2`, the observation dimension at `-1`, batch dimensions to the left. Univariate, multivariate and hierarchical models all fit that layout. It is not an AutoML library: there is no model zoo, you define the model and the package gives you a clean path from model to forecasts and scores.

**Related project:** [PyMC-Forecast](https://github.com/pymc-labs/pymc-forecast) carries the same ideas over to PyMC with a class-based API. Pick it when your models live in PyMC.

### Installation

Requires Python \>= 3.12.

``` bash
uv add numpyro_forecast
# or, with pip:
pip install numpyro_forecast
```

Optional extras:

- `dataframes`: pandas and polars, so [results_to_dataframe](./reference/evaluate.results_to_dataframe.md#numpyro_forecast.evaluate.results_to_dataframe) can flatten backtest results.
- `data`: polars, which [load_m5](./reference/datasets.load_m5.md#numpyro_forecast.datasets.load_m5) needs. The extra installs no data: the wheel has no dataset files, and the loaders of `numpyro_forecast.datasets` download them on first use.
- `optax`: optax optimizers for SVI, wrapped with `numpyro.optim.optax_to_numpyro`.
- `dynestyx`: the [state_space](./reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) building block in `numpyro_forecast.contrib.dynestyx`, which fits, forecasts and exports [dynestyx](https://github.com/BasisResearch/dynestyx) state space models with the drivers of the package; see [getting started with dynestyx](https://juanitorduz.github.io/numpyro_forecast/docs/examples/dynestyx_getting_started.html). dynestyx declares support for Python 3.12 and 3.13 only: on Python 3.14 pip refuses it (and the `docs` and [all](./reference/numpyro_forecast.typing.Array.all.md) extras, which include it), uv installs it.
- `cuda`: the CUDA jax plugin (Linux only), see [Scaling to GPU](#scaling-to-gpu).
- [all](./reference/numpyro_forecast.typing.Array.all.md): every extra above except `cuda`, plus the `dev` and `docs` tooling (`all_cuda` adds `cuda`).

### Quickstart

Define a model, fit it with SVI, and draw probabilistic forecasts:

``` python
>>> import jax.numpy as jnp
>>> import numpyro
>>> import numpyro.distributions as dist
>>> from jax import random
>>> from numpyro.infer import SVI, Trace_ELBO
>>> from numpyro.infer.autoguide import AutoNormal
>>> from numpyro.infer.reparam import LocScaleReparam
>>> from numpyro.optim import Adam
>>> from numpyro_forecast import (
...     Horizon, draw_posterior, eval_crps, forecast, innovations, predict
... )
>>> from numpyro_forecast.features import fourier_features
...
>>> def seasonal_model(covariates, data=None):
...     """Local-level random walk + Fourier seasonality, Student-T noise."""
...     h = Horizon.from_data(covariates, data)
...     num_features = covariates.shape[-1]
...     bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
...     weight = numpyro.sample(
...         "weight", dist.Normal(0.0, 0.1).expand([num_features]).to_event(1)
...     )
...     drift_scale = numpyro.sample("drift_scale", dist.LogNormal(-3.0, 1.0))
...     sigma = numpyro.sample("sigma", dist.LogNormal(-2.0, 1.0))
...     nu = numpyro.sample("nu", dist.Gamma(10.0, 2.0))
...     # In-sample innovations at "drift", the forecast suffix at "drift_future".
...     drift = innovations(h, "drift", dist.Normal(0.0, drift_scale), reparam=LocScaleReparam(0))
...     level = jnp.cumsum(drift, axis=-2)  # random-walk level
...     regression = (weight * covariates).sum(axis=-1, keepdims=True)
...     prediction = level + bias + regression
...     # Registers "obs" over the training window and "forecast" over the horizon.
...     predict(h, dist.StudentT(df=nu, loc=0.0, scale=sigma), prediction)
...
>>> # Synthetic weekly-seasonal series: time at axis -2, one observation dim at -1.
>>> period, t_obs, horizon = 52.0, 156, 26
>>> duration = t_obs + horizon
>>> covariates = fourier_features(duration, period=period, num_terms=3)
>>> t = jnp.arange(duration)[:, None]
>>> truth = jnp.sin(2 * jnp.pi * t / period) + 0.01 * t
>>> data = truth[:t_obs]
>>> key_fit, key_post, key_pred = random.split(random.PRNGKey(0), 3)
>>> guide = AutoNormal(seasonal_model)
>>> svi = SVI(seasonal_model, guide, Adam(step_size=0.01), Trace_ELBO())
>>> svi_result = svi.run(key_fit, 1_500, covariates[:t_obs], data, progress_bar=False)
>>> posterior = draw_posterior(key_post, guide, svi_result.params, num_samples=100)
>>> samples = forecast(key_pred, seasonal_model, posterior, data, covariates)
>>> samples.shape  # (draws, horizon, obs)
(100, 26, 1)
>>> bool(eval_crps(samples, truth[t_obs:]) < 1.0)
True
```

`samples` holds the forecast draws over the held-out horizon, shaped `(sample, *batch, future, obs)`: one row per posterior draw, ready for [eval_crps](./reference/evaluate.eval_crps.md#numpyro_forecast.evaluate.eval_crps) and the rest of the evaluation helpers. The horizon is whatever `covariates` has beyond `data`.

The examples on this page are executed by the test suite (`pytest --doctest-glob=README.md`), so they are always current.

### Model building blocks

A model is a plain NumPyro function `(covariates, data=None)` whose first line derives its [Horizon](./reference/models.Horizon.md#numpyro_forecast.models.Horizon) from the shapes. The building blocks are ordinary functions that call `numpyro.sample` and `numpyro.deterministic` for you against that horizon:

| Building block | What it does |
|----|----|
| `Horizon.from_data(covariates, data)` | Derives the train/forecast split (`t_obs`, `future`, `duration`) from the shapes |
| `innovations(h, name, prior)` | Samples iid per-step innovations outside any loop; you build the series from them (a random walk is `jnp.cumsum(drift, axis=-2)` for a scalar prior and `jnp.cumsum(drift, axis=-3)[..., 0, :]` for a vector prior such as `MultivariateNormal`) |
| `markov_series(h, name, init_carry, transition)` | Samples one step at a time inside `scan`, for per-step distributions that depend on the previous state |
| `ssoe(h, name, y, init_carry, mean, update, noise_dist)` | Single-source-of-error recursion (ARMA, exponential smoothing, Croston, TSB): an iid error plate driving a deterministic filter |
| `predict(h, obs_dist, prediction)` | Conditions the observation distribution on the training window (`obs`) and samples the horizon ([forecast](./reference/predictive.forecast.md#numpyro_forecast.predictive.forecast)) |

One model both trains and forecasts. In-sample latents live at `<name>` and the forecast horizon at a separate `<name>_future` site that the guide never sees, so `AutoNormal` never resizes and `Predictive` draws the suffix from the prior. A vector autoregression is an [ssoe](./reference/models.ssoe.md#numpyro_forecast.models.ssoe) recursion with the mean/update pair from `numpyro_forecast.var` and the Minnesota prior moments from `numpyro_forecast.priors`; see the [VAR example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/var.html).

### Inference

Nothing in the package wraps `svi.run` or `mcmc.run`. Fit the model with any of:

- **SVI** with any NumPyro autoguide (`AutoNormal`, `AutoMultivariateNormal`, …) and any NumPyro or optax optimizer.
- **MCMC** with any kernel: NumPyro's `NUTS`, or the BlackJAX samplers of [BlackRo](https://juanitorduz.github.io/blackro/), for example `blackro.nuts(model)` and `blackro.mclmc(model)`, which are plain `MCMCKernel`s you hand to `MCMC`.
- **Pathfinder** via `blackro.multipathfinder(model, ...).run(...)`, whose `samples` attribute is a plain dict of draws.

BlackRo is a separate package and not an extra of this one: install it yourself with `pip install blackro`.

Every driver ([forecast](./reference/predictive.forecast.md#numpyro_forecast.predictive.forecast), [predict_in_sample](./reference/predictive.predict_in_sample.md#numpyro_forecast.predictive.predict_in_sample), [to_datatree](./reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree), [backtest](./reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest)) takes a plain dict of posterior draws, so `mcmc.get_samples()`, [draw_posterior](./reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) for a variational guide and the `samples` of a Pathfinder run are interchangeable. The [inference methods comparison](https://juanitorduz.github.io/numpyro_forecast/docs/examples/inference_methods_comparison.html) fits one model with NUTS, SVI, Pathfinder and MCLMC and scores their forecasts side by side. The quickstart model, fitted with NUTS instead of SVI:

``` python
>>> from numpyro.infer import MCMC, NUTS
...
>>> mcmc = MCMC(
...     NUTS(seasonal_model), num_warmup=500, num_samples=500, num_chains=1, progress_bar=False
... )
>>> mcmc.run(key_fit, covariates[:t_obs], data)
>>> samples = forecast(key_pred, seasonal_model, mcmc.get_samples(), data, covariates)
>>> samples.shape
(500, 26, 1)
```

#### Time-axis reparameterization

`time_reparam(model, "haar" | "dct")` is the port of the [time_reparam](./reference/reparam.time_reparam.md#numpyro_forecast.reparam.time_reparam) option of Pyro's `Forecaster`. It wraps the model with `handlers.reparam` so every in-sample [innovations](./reference/models.innovations.md#numpyro_forecast.models.innovations) site is sampled in a Haar wavelet or discrete cosine basis. The rotation acts on the unconstrained value of each site and has unit Jacobian there, so the posterior and the unconstrained potential energy that NUTS and `AutoNormal` target are the same function of the rotated coordinates; only the geometry the guide or sampler sees changes, from strongly correlated increments to nearly independent coefficients, and for a positive or bounded site the `log_density` values and `AutoDelta` estimates are not comparable with the plain model's (see the [time_reparam](./reference/reparam.time_reparam.md#numpyro_forecast.reparam.time_reparam) Notes). Create the wrapped model once and hand that same object to the guide, to `SVI` or `MCMC` and to the drivers. On the random-walk level of the [univariate example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/forecasting_univariate.html), a mean-field `AutoNormal` reaches a lower ELBO loss in the DCT coordinates:

![ELBO loss of AutoNormal with and without the DCT time_reparam](https://raw.githubusercontent.com/juanitorduz/numpyro_forecast/main/docs/images/svi_elbo_time_reparam.png)

ELBO loss of AutoNormal with and without the DCT time_reparam

### Backtesting and evaluation

A backtest fits the model on a training window, forecasts the block after it, scores the forecast against the held-out data and repeats this for the next window. Two functions run it:

- `backtest(rng_key, model_fn, data, covariates, forecast_fn=...)` loops over rolling or expanding windows. You write `forecast_fn`, which fits the model and draws the forecast, so any inference method works.
- [backtest_vectorized](./reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) fits all rolling windows in one vmapped SVI run. It is the faster option for many windows of a small model.

To save refits in a [backtest](./reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) with MCMC and many windows, write the fit as a separate `fit_fn` and wrap it with [make_psis_fit](./reference/evaluate.make_psis_fit.md#numpyro_forecast.evaluate.make_psis_fit). The backtest then reuses a fit for the next windows while its importance weights are reliable.

![Rolling-origin backtest forecasts on weekly BART ridership](https://raw.githubusercontent.com/juanitorduz/numpyro_forecast/main/docs/images/backtest_univariate.png)

Rolling-origin backtest forecasts on weekly BART ridership

Rolling-origin backtest from the [univariate example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/forecasting_univariate.html): every window refits the model and forecasts the next block, shown with its $`50\%`$ and $`94\%`$ HDI bands.

Both functions compute one value per metric and window. Choose the metrics with the `metrics` argument:

- **Default metrics:** [eval_mae](./reference/evaluate.eval_mae.md#numpyro_forecast.evaluate.eval_mae), [eval_rmse](./reference/evaluate.eval_rmse.md#numpyro_forecast.evaluate.eval_rmse), [eval_crps](./reference/evaluate.eval_crps.md#numpyro_forecast.evaluate.eval_crps) and [eval_coverage](./reference/evaluate.eval_coverage.md#numpyro_forecast.evaluate.eval_coverage).
- **More metrics** in `numpyro_forecast.metrics`: [eval_pinball](./reference/metrics.eval_pinball.md#numpyro_forecast.metrics.eval_pinball), [eval_interval_score](./reference/metrics.eval_interval_score.md#numpyro_forecast.metrics.eval_interval_score) and [make_mase](./reference/metrics.make_mase.md#numpyro_forecast.metrics.make_mase), which builds a MASE metric from the training data.

You can also score forecast draws without a backtest:

- **All metrics at once:** `evaluate_forecast(pred, truth)` returns a dict with the default metrics, or with the ones you pass as `metrics`.
- **One score per step or series:** call a metric with `by`, the axes of `truth` to keep. For example, `eval_crps(pred, truth, by=-2)` returns one score per forecast step. `by` works in direct calls only: to use it on a backtest, run the backtest with `keep_predictions=True` and score the stored predictions against the stored `truth`.
- **One score per data point:** [crps_empirical](./reference/metrics.crps_empirical.md#numpyro_forecast.metrics.crps_empirical) returns the individual CRPS values that [eval_crps](./reference/evaluate.eval_crps.md#numpyro_forecast.evaluate.eval_crps) averages.

For diagnostics and plots, [to_datatree](./reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) exports the posterior, the in-sample predictions, the forecasts and the observed data as an ArviZ-schema `xarray.DataTree`.

### Model stacking

When several models are candidates, stacking combines their forecasts into one mixture, with weights learned from backtests, so you do not have to pick one model. The functions are in `numpyro_forecast.stacking`:

- [stacking_cells](./reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) collects the backtests of the models in one `xarray.Dataset`.
- [crps_stacking_weights](./reference/stacking.crps_stacking_weights.md#numpyro_forecast.stacking.crps_stacking_weights) (from the forecast draws) and [stacking_weights](./reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) (from the log densities that `backtest(..., log_density=True)` stores) return the weights of the mixture with the best mean score.
- [mixture_crps](./reference/stacking.mixture_crps.md#numpyro_forecast.stacking.mixture_crps) and [log_score](./reference/stacking.log_score.md#numpyro_forecast.stacking.log_score) score any weights on windows that the weights have not seen.
- [stack_forecasts](./reference/stacking.stack_forecasts.md#numpyro_forecast.stacking.stack_forecasts) draws sample paths from the stacked forecast.

![Backtest CRPS of four models, equal weights and CRPS stacking on weekly BART ridership](https://raw.githubusercontent.com/juanitorduz/numpyro_forecast/main/docs/images/stacking_backtest_crps.png)

Backtest CRPS of four models, equal weights and CRPS stacking on weekly BART ridership

Backtest CRPS from the [model stacking example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/model_stacking.html): four models of weekly BART ridership, a mixture with equal weights and the stacked forecast, on 20 test windows of 13 weeks. Each window is scored with weights that were learned from the windows before it. The stacked forecast has the lowest mean CRPS: 0.0251, against 0.0262 for the best single model and 0.0297 for equal weights. It stays close to the best model of each period, although the best model changes. The gain over the best single model is small next to the differences between windows.

### Scaling to GPU

Everything is plain JAX. Install the `cuda` extra and select the platform before fitting; the model, the inference code and the drivers do not change:

``` python
import numpyro

numpyro.set_platform("cuda")
```

On an accelerator the posterior draws are usually the largest allocation, so [draw_posterior](./reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior), [forecast](./reference/predictive.forecast.md#numpyro_forecast.predictive.forecast), [predict_in_sample](./reference/predictive.predict_in_sample.md#numpyro_forecast.predictive.predict_in_sample) and [to_datatree](./reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) take `batch_size` to chunk the sample axis and `device="host"` to move each chunk off the accelerator as it is drawn ([to_datatree](./reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) defaults to `"host"`; [backtest](./reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) forwards `batch_size` to your closures). The [stockout example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html) fits a 1,000-series retail panel with SVI and a custom optax optimizer; the [same model on the full 50,000-series dataset](https://juanitorduz.github.io/fresh_retail_stockout/) runs end to end in about 10 minutes on a GPU.

### Examples

All notebooks are on the [examples page](https://juanitorduz.github.io/numpyro_forecast/docs/examples/):

- **Introductory examples:** [univariate forecasting](https://juanitorduz.github.io/numpyro_forecast/docs/examples/forecasting_univariate.html), [comparing inference methods](https://juanitorduz.github.io/numpyro_forecast/docs/examples/inference_methods_comparison.html) (NUTS, SVI, Pathfinder, MCLMC), [model stacking](https://juanitorduz.github.io/numpyro_forecast/docs/examples/model_stacking.html) (weights for several models, learned from backtests), [hierarchical forecasting I](https://juanitorduz.github.io/numpyro_forecast/docs/examples/hierarchical_forecasting_1.html) and [II](https://juanitorduz.github.io/numpyro_forecast/docs/examples/hierarchical_forecasting_2.html).
- **Classical time series models:** [exponential smoothing](https://juanitorduz.github.io/numpyro_forecast/docs/examples/exponential_smoothing_state_space.html), [ARMA](https://juanitorduz.github.io/numpyro_forecast/docs/examples/arma.html), [VAR](https://juanitorduz.github.io/numpyro_forecast/docs/examples/var.html).
- **Retail and intermittent demand:** [Croston](https://juanitorduz.github.io/numpyro_forecast/docs/examples/croston.html), [TSB](https://juanitorduz.github.io/numpyro_forecast/docs/examples/tsb.html), [TSB with availability constraints](https://juanitorduz.github.io/numpyro_forecast/docs/examples/availability_tsb.html), [censored demand](https://juanitorduz.github.io/numpyro_forecast/docs/examples/censored_demand.html), [retail demand under stockouts](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html), [M5 top-down, bottom-up and middle-out](https://juanitorduz.github.io/numpyro_forecast/docs/examples/m5_forecasting.html) (the Pyro M5 starter kit on the full competition data) and a [hierarchical count state space model](https://juanitorduz.github.io/numpyro_forecast/docs/examples/m5_hierarchical_state_space.html) of all 30,490 M5 series with minibatch SVI.
- **Macroeconomics:** [trend inflation with stochastic volatility](https://juanitorduz.github.io/numpyro_forecast/docs/examples/trend_inflation.html), [related time series](https://juanitorduz.github.io/numpyro_forecast/docs/examples/related_time_series.html) (the Müller and Watson AR(12) ladder on employment growth in the 50 US states and DC: hierarchical priors, Student-t innovations, additive outliers and stochastic volatility).
- **Advanced models and extensions:** [electricity demand](https://juanitorduz.github.io/numpyro_forecast/docs/examples/electricity_forecast.html) with an HSGP temperature effect and its [prior calibration](https://juanitorduz.github.io/numpyro_forecast/docs/examples/electricity_forecast_calibration.html), [kernel-based time-varying regression](https://juanitorduz.github.io/numpyro_forecast/docs/examples/kernel_time_varying_regression.html) (the KTR model of Uber Orbit with time-varying coefficients).
- **Dynestyx integration:** [getting started](https://juanitorduz.github.io/numpyro_forecast/docs/examples/dynestyx_getting_started.html), [filtering, smoothing and backtesting](https://juanitorduz.github.io/numpyro_forecast/docs/examples/dynestyx_integration.html), [unobserved components](https://juanitorduz.github.io/numpyro_forecast/docs/examples/dynestyx_unobserved_components.html) (the statsmodels example on detrending and the business cycle, with a trend, a cycle and an irregular component).

### Development

This project uses [uv](https://docs.astral.sh/uv/) for environment management, [ruff](https://docs.astral.sh/ruff/) for linting/formatting, [ty](https://github.com/astral-sh/ty) for type checking, and [prek](https://github.com/j178/prek) to run the pre-commit hooks.

``` bash
uv sync --extra all        # create the environment
prek install               # install git hooks
prek run --all-files       # lint + format + type check
uv run pytest              # run the tests (README examples included)
```

To use the development version without a checkout, `uv add "numpyro_forecast @ git+https://github.com/juanitorduz/numpyro_forecast"` (or the same spec with `pip install`). See [`CONTRIBUTING.md`](https://github.com/juanitorduz/numpyro_forecast/blob/main/CONTRIBUTING.md) for the full workflow and guidelines.

### License

Apache-2.0.
