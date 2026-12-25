# Comparing inference methods: NUTS, SVI, Pathfinder, and MCLMC with `numpyro_forecast`

One advantage of writing a forecasting model once is that you can fit it with different inference engines without touching the model code. In this notebook we take the weekly BART ridership model from the [univariate forecasting example](forecasting_univariate.md) (a random-walk local level, Fourier seasonality, and a Student-T likelihood) and fit it four ways: with **NUTS** (Markov chain Monte Carlo), with **SVI** (stochastic variational inference, using a custom [optax](https://optax.readthedocs.io/en/latest/) optimizer), with **multi-path Pathfinder** (quasi-Newton variational inference run over several parallel L-BFGS paths), and with **MCLMC** (microcanonical Langevin Monte Carlo, a sampler that plugs into the same `MCMC` entry point as NUTS). Pathfinder and MCLMC come from [BlackRo](https://juanitorduz.github.io/blackro/), which runs the algorithms of [BlackJAX](https://blackjax-devs.github.io/blackjax/) on NumPyro models.

Every engine ends in the same shape: a dict of posterior samples with a leading sample axis, read straight off an `MCMC` run (`mcmc.get_samples()`), drawn from a fitted guide ([draw_posterior](../../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)), or returned by the Pathfinder run (`result.samples`). A single [to_datatree](../../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) call then turns any of them into an ArviZ `DataTree` holding both the in-sample posterior predictive and the forecast over the test horizon, which powers the plots and the evaluation alike. We compare the four engines on the continuous ranked probability score (CRPS) over the training and test windows, and on wall-clock time. A good score does not prove a good posterior, so we also check the diagnostics of each fit; for Pathfinder and MCLMC they change how the scores must be read.

## Prepare notebook

``` python
from collections.abc import Mapping
from time import perf_counter

import arviz as az
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import optax
import pandas as pd
import xarray as xr
from arviz_stats.base import array_stats
from jax import random
from numpyro.diagnostics import effective_sample_size
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO, init_to_value
from numpyro.infer.autoguide import AutoNormal
from numpyro.infer.reparam import LocScaleReparam
from numpyro.optim import optax_to_numpyro

from numpyro_forecast import (
    Horizon,
    draw_posterior,
    eval_crps,
    innovations,
    predict,
    time_reparam,
    to_datatree,
)
from numpyro_forecast.datasets import load_bart_weekly
from numpyro_forecast.features import fourier_features
from numpyro_forecast.typing import Array, ForecastModel

# Importing blackro starts the JAX backend, which fixes the number of devices, so set it first.
numpyro.set_host_device_count(n=4)

import blackro

az.style.use("arviz-darkgrid")
plt.rcParams["figure.figsize"] = [10, 6]
plt.rcParams["figure.dpi"] = 100
plt.rcParams["figure.facecolor"] = "white"

rng_key = random.PRNGKey(seed=42)

%load_ext autoreload
%autoreload 2
%load_ext jaxtyping
%jaxtyping.typechecker beartype.beartype
%config InlineBackend.figure_format = "retina"
```

## Read data

We work with total weekly BART ridership on the log scale, exactly as in the univariate example. Throughout the package, time lives at axis `-2` and the observation dimension at axis `-1`, so the series has shape `(weeks, 1)`.

``` python
data = load_bart_weekly()  # (weeks, 1), log scale
duration = data.shape[0]
print("data shape:", data.shape)
```

    data shape: (469, 1)

## Train-test split

We hold out the last `52` weeks (one full year) as the test set and train on the preceding `417` weeks, so the test window covers a complete seasonal cycle.

``` python
T0 = 0
T2 = duration  # 469
T1 = T2 - 52  # 417: train / test split

y_train = data[T0:T1]
y_test = data[T1:T2]

time = np.arange(T2)
time_train = time[T0:T1]
time_test = time[T1:T2]
print("train:", y_train.shape, "test:", y_test.shape)

fig, ax = plt.subplots()
ax.plot(time_train, np.asarray(y_train[:, 0]), color="C0", label="train")
ax.plot(time_test, np.asarray(y_test[:, 0]), color="C1", label="test")
ax.axvline(T1, color="gray", ls="--", label="train/test split")
ax.legend()
ax.set(title="Train / test split", xlabel="week", ylabel="log(# rides)");
```

    train: (417, 1) test: (52, 1)

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-4-output-2.png)

## Seasonal features

The annual cycle enters through a Fourier design matrix built with [fourier_features](../../reference/features.fourier_features.md#numpyro_forecast.features.fourier_features): `26` harmonics (so `52` sine and cosine columns) at a period of `365.25 / 7` weeks.

``` python
num_terms = 26
covariates = fourier_features(duration, period=365.25 / 7, num_terms=num_terms)
covariates_train = covariates[T0:T1]
print("covariates shape:", covariates.shape)
```

    covariates shape: (469, 52)

## Model specification

The model is the same *local level with seasonality* as in the [univariate forecasting example](forecasting_univariate.md): a global bias, a random-walk level, and a Fourier regression for the annual cycle, with a heavy-tailed Student-T likelihood to absorb outlier weeks. See that notebook for the full mathematical specification, the priors, and a rendering of the model graph. Here we only restate the code, written once as a plain `(covariates, data=None)` function, so all four inference engines below consume exactly the same object.

``` python
def univariate_model(covariates: Array, data: Array | None = None) -> None:
    """Local level + Fourier regression with Student-T observations."""
    h = Horizon.from_data(covariates, data)
    num_features = covariates.shape[-1]

    bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    weight = numpyro.sample("weight", dist.Normal(0.0, 0.1).expand([num_features]).to_event(1))
    drift_scale = numpyro.sample("drift_scale", dist.LogNormal(-20.0, 5.0))
    nu = numpyro.sample("nu", dist.Gamma(10.0, 2.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-5.0, 5.0))
    centered = numpyro.sample("centered", dist.Uniform(0.0, 1.0))

    drift = innovations(
        h,
        "drift",
        dist.Normal(0.0, drift_scale),
        reparam=LocScaleReparam(centered=centered),
    )
    level = jnp.cumsum(drift, axis=-2)
    regression = (weight * covariates).sum(axis=-1, keepdims=True)
    prediction = level + bias + regression

    predict(h, dist.StudentT(df=nu, loc=0.0, scale=sigma), prediction)
```

## Inference

We now fit the same model four times, once per inference engine, using plain NumPyro (`MCMC`/`SVI`) or BlackRo directly against `univariate_model`; nothing about the model changes, only how we draw a posterior from it. In brief:

- **NUTS** (the No-U-Turn Sampler) is gradient-based Markov chain Monte Carlo. It draws asymptotically exact samples from the posterior, which makes it our reference here, usually at the highest computational cost of the four, as is the case here.
- **SVI** (stochastic variational inference) turns inference into optimization: it fits the parameters of an approximating guide distribution (here `AutoNormal`, a diagonal Gaussian) by maximizing the evidence lower bound (ELBO). It is much faster than NUTS, and its accuracy is bounded by how well the guide family can match the true posterior.
- **Multi-path Pathfinder** is quasi-Newton variational inference, run several times over. Each of several independent L-BFGS paths (vectorized under `vmap`) turns its own optimization trajectory into a normal approximation and an ELBO estimate. The draws of all paths go into one pool, and the posterior draws are resampled from that pool with Pareto-smoothed importance sampling (PSIS) weights. The `pareto_k` diagnostic says whether those weights can be trusted. Pathfinder is often used for fast approximate posteriors or to initialize MCMC.
- **MCLMC** (microcanonical Langevin Monte Carlo) is MCMC of a different flavor: it simulates energy-preserving isokinetic dynamics with stochastic momentum refreshment and skips the Metropolis accept/reject correction entirely. Every draw costs a fixed two gradient evaluations, far below the cost of a NUTS trajectory, in exchange for a small step-size-controlled bias in the stationary distribution.

Each engine below ends in posterior samples of the same shape: `mcmc.get_samples()` for NUTS and MCLMC, [draw_posterior](../../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) on the fitted guide for SVI, and `result.samples` for Pathfinder. [to_datatree](../../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) accepts all of them, so the export below is one call whichever engine produced the posterior.

### NUTS

We run `4` chains in parallel with `2_000` warmup steps and `1_000` posterior draws each. The posterior includes one drift increment per training week (417 of them), so this is an expensive fit: none of the other three engines below takes as long.

``` python
rng_key, rng_subkey = random.split(rng_key)

start = perf_counter()
nuts_mcmc = MCMC(
    NUTS(univariate_model),
    num_warmup=2_000,
    num_samples=1_000,
    num_chains=4,
    chain_method="parallel",
    progress_bar=False,
)
nuts_mcmc.run(rng_subkey, covariates_train, y_train, extra_fields=("num_steps",))
nuts_samples = nuts_mcmc.get_samples()
jax.block_until_ready(nuts_samples)
nuts_seconds = perf_counter() - start
print(f"NUTS: 4 chains x 1_000 draws in {nuts_seconds:.1f}s")
```

    NUTS: 4 chains x 1_000 draws in 26.0s

### NUTS with time-axis reparameterization

The `417` drift increments are the expensive part of this posterior, and not only because there are many of them: the level is their cumulative sum, so the data constrain sums of neighboring increments far more tightly than any single one, and the posterior over the block is a long thin ellipse along the time axis. [time_reparam](../../reference/reparam.time_reparam.md#numpyro_forecast.reparam.time_reparam) wraps the model with a `numpyro.handlers.reparam` handler that rotates every in-sample latent under the `time` plate into an orthonormal basis, here the discrete cosine basis (`"dct"`; `"haar"` picks a wavelet basis instead). The rotation leaves the log density unchanged and only changes the coordinates inference sees: the sampler now draws the auxiliary site `drift_decentered_dct`, and both `drift_decentered` and `drift` become deterministic sites recomputed from it. We build the wrapped model once and reuse it in every cell below that needs it, including the ArviZ export: only the wrapped model has the auxiliary site that the posterior holds.

The run uses the same `MCMC(NUTS(...))` configuration as above. We collect `num_steps`, the number of leapfrog steps per iteration, for both runs and compare wall time, mean leapfrog steps per draw, the number of divergent transitions (draws whose simulated trajectory became numerically unstable), and the smallest bulk effective sample size over the `417` drift increments, computed with `numpyro.diagnostics.effective_sample_size` from the chain-grouped samples.

``` python
univariate_model_dct = time_reparam(univariate_model, "dct")

rng_key, rng_subkey = random.split(rng_key)

start = perf_counter()
nuts_dct_mcmc = MCMC(
    NUTS(univariate_model_dct),
    num_warmup=2_000,
    num_samples=1_000,
    num_chains=4,
    chain_method="parallel",
    progress_bar=False,
)
nuts_dct_mcmc.run(rng_subkey, covariates_train, y_train, extra_fields=("num_steps",))
nuts_dct_samples = nuts_dct_mcmc.get_samples()
jax.block_until_ready(nuts_dct_samples)
nuts_dct_seconds = perf_counter() - start
print(f"NUTS + DCT: 4 chains x 1_000 draws in {nuts_dct_seconds:.1f}s")
```

    NUTS + DCT: 4 chains x 1_000 draws in 59.7s

``` python
def nuts_report(mcmc: MCMC, seconds: float) -> dict[str, float]:
    """Wall time, leapfrog steps per draw, divergences, and min bulk ESS over ``drift``."""
    drift = mcmc.get_samples(group_by_chain=True)["drift"]
    extra_fields = mcmc.get_extra_fields()
    return {
        "walltime (s)": seconds,
        "leapfrog / draw": float(extra_fields["num_steps"].mean()),
        "divergences": float(extra_fields["diverging"].sum()),
        "min ESS (drift)": float(effective_sample_size(drift).min()),
    }


nuts_comparison = pd.DataFrame(
    {
        "NUTS": nuts_report(nuts_mcmc, nuts_seconds),
        "NUTS + DCT": nuts_report(nuts_dct_mcmc, nuts_dct_seconds),
    }
).T
nuts_comparison.round(1)
```

|            | walltime (s) | leapfrog / draw | divergences | min ESS (drift) |
|------------|--------------|-----------------|-------------|-----------------|
| NUTS       | 26.0         | 348.4           | 0.0         | 712.3           |
| NUTS + DCT | 59.7         | 383.3           | 7.0         | 519.6           |

On this run the rotation does not pay off. The smallest bulk ESS over the drift increments is about `520` with the DCT basis and about `712` without it, and each draw needs a few more leapfrog steps (`383` against `348`). Each leapfrog step is also more expensive, because the DCT and its gradient are part of every density evaluation. The run therefore takes `60` seconds instead of `26`, and its effective sample size per second is about three times lower. It also has `7` divergent transitions among its `4_000` draws, while the run without the rotation has none.

One run per version is not enough to rank them. We repeated both with other seeds outside this notebook: the smallest ESS changed by more than an order of magnitude from seed to seed for both versions, and neither was ahead every time. The table is therefore a check of this run, not a general comparison.

### SVI

NumPyro's `SVI` accepts an optax `GradientTransformation` as is and wraps it with `numpyro.optim.optax_to_numpyro` itself. The SVI cells of this notebook call that wrapper explicitly, which is optional and gives the same result. We use this to run a custom optimizer built from two pieces:

- A **one-cycle** learning-rate schedule (`optax.linear_onecycle_schedule`): a linear warmup to a peak followed by a long annealing phase. The warmup lets the optimizer pass through a much higher mid-run learning rate than a fixed setting could tolerate, and the final annealing polishes the optimum.
- **Reduce-on-plateau** (`optax.contrib.reduce_on_plateau`): an adaptive safeguard that scales the updates down by `factor=0.8` whenever the ELBO, averaged over `accumulation_size=100` steps, stops improving for `patience=20` consecutive windows. NumPyro forwards the per-step ELBO value to the optimizer chain, which is exactly the signal this transformation monitors.

The univariate example needs `50_000` steps at a fixed `Adam(0.005)`; cycling up to a peak of `0.01` reaches a comparable ELBO in `20_000` steps, less than half the budget.

``` python
num_steps = 20_000

scheduler = optax.linear_onecycle_schedule(
    transition_steps=num_steps,
    peak_value=0.01,
    pct_start=0.3,
    pct_final=0.85,
    div_factor=2,
    final_div_factor=3,
)

optimizer = optax.chain(
    optax.adam(learning_rate=scheduler),
    optax.contrib.reduce_on_plateau(
        factor=0.8,
        patience=20,
        accumulation_size=100,
    ),
)
optim = optax_to_numpyro(optimizer)

fig, ax = plt.subplots()
ax.plot(np.asarray(jax.vmap(scheduler)(jnp.arange(num_steps))), color="C0")
ax.set(title="One-cycle learning rate schedule", xlabel="SVI step", ylabel="learning rate");
```

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-10-output-1.png)

``` python
guide = AutoNormal(univariate_model)
svi = SVI(univariate_model, guide, optim, Trace_ELBO())

rng_key, rng_subkey = random.split(rng_key)

start = perf_counter()
svi_result = svi.run(rng_subkey, num_steps, covariates_train, y_train, progress_bar=False)
jax.block_until_ready(svi_result.losses)
svi_seconds = perf_counter() - start
print(f"SVI: {num_steps:_} steps in {svi_seconds:.1f}s")

fig, ax = plt.subplots()
ax.plot(svi_result.losses)
ax.set(title="ELBO loss", xlabel="SVI step", ylabel="loss");
```

    SVI: 20_000 steps in 3.3s

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-11-output-2.png)

`SVI.run` fits `guide`, but a guide by itself is not yet a set of posterior samples: [draw_posterior](../../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) draws `2_000` samples of the latent sites from the fitted `guide`/`params` pair, in the same leading-sample-axis shape [to_datatree](../../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) and [forecast](../../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) expect.

``` python
rng_key, rng_subkey = random.split(rng_key)
svi_posterior = draw_posterior(rng_subkey, guide, svi_result.params, 2_000)
```

### SVI with time-axis reparameterization

A diagonal-Gaussian guide is exactly the approximation that the long thin drift posterior defeats: `AutoNormal` has no off-diagonal terms with which to represent the coupling between neighboring increments, so it either shrinks every marginal to fit the ridge or overstates the joint uncertainty. In the DCT basis that coupling is largely gone, so the same guide family is fitted to a rotated posterior that is closer to diagonal. `univariate_model_dct` is the model handed to `AutoNormal`, to `SVI`, and later to the export, and [draw_posterior](../../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) returns a posterior dict that now carries the sampled `drift_decentered_dct` alongside the deterministic `drift_decentered` and `drift`, which [to_datatree](../../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) and [forecast](../../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) consume unchanged.

We first reuse the baseline's optimizer, one-cycle schedule, and `20_000` step budget unchanged, so that the two runs differ only in the coordinates the guide sees.

``` python
guide_dct_same = AutoNormal(univariate_model_dct)
svi_dct_same = SVI(univariate_model_dct, guide_dct_same, optim, Trace_ELBO())

rng_key, rng_subkey = random.split(rng_key)
svi_dct_same_result = svi_dct_same.run(
    rng_subkey, num_steps, covariates_train, y_train, progress_bar=False
)
print(f"final ELBO loss, SVI + DCT (peak 0.01): {np.mean(svi_dct_same_result.losses[-100:]):.1f}")
```

    final ELBO loss, SVI + DCT (peak 0.01): 197.1

The rotated run descends far faster over the first few thousand steps and then stalls well above the baseline. It has not converged to a different optimum: run for longer at a fixed learning rate it keeps descending and ends below the baseline (the [univariate example](forecasting_univariate.md) shows this under a fixed `Adam(0.005)` for `50_000` steps). What stalls it is the intercept. Early in the run the level holds part of the intercept and `bias` has to take it over, and in the original coordinates that hand-over is a two-parameter ridge between `bias` and the first increment, whereas in the DCT basis a level offset is spread over all `417` cosine coefficients, so Adam moves it one small per-coordinate step at a time. The one-cycle schedule, whose peak of `0.01` was tuned for the original coordinates, starts annealing at $`30\%`$ of the budget, long before that hand-over is complete.

The rotated posterior is better conditioned, so it tolerates a larger step. Tripling the peak to `0.03` and keeping everything else identical lets the run finish within the same `20_000` steps, and it does so for every seed we tried (a peak of `0.02` finishes only for some seeds, and the baseline itself gets worse at higher peaks, so the re-tuning is specific to the new coordinates). This second fit is the `SVI + DCT` column in the comparison below.

``` python
scheduler_dct = optax.linear_onecycle_schedule(
    transition_steps=num_steps,
    peak_value=0.03,
    pct_start=0.3,
    pct_final=0.85,
    div_factor=2,
    final_div_factor=3,
)
optim_dct = optax_to_numpyro(
    optax.chain(
        optax.adam(learning_rate=scheduler_dct),
        optax.contrib.reduce_on_plateau(factor=0.8, patience=20, accumulation_size=100),
    )
)

guide_dct = AutoNormal(univariate_model_dct)
svi_dct = SVI(univariate_model_dct, guide_dct, optim_dct, Trace_ELBO())

rng_key, rng_subkey = random.split(rng_key)

start = perf_counter()
svi_dct_result = svi_dct.run(rng_subkey, num_steps, covariates_train, y_train, progress_bar=False)
jax.block_until_ready(svi_dct_result.losses)
svi_dct_seconds = perf_counter() - start
print(f"SVI + DCT: {num_steps:_} steps in {svi_dct_seconds:.1f}s")

fig, ax = plt.subplots()
ax.plot(svi_result.losses, color="C0", label="SVI (peak 0.01)")
ax.plot(svi_dct_same_result.losses, color="C2", label="SVI + DCT (peak 0.01)")
ax.plot(svi_dct_result.losses, color="C3", label="SVI + DCT (peak 0.03)")
ax.set_yscale("symlog")
ax.legend()
ax.set(title="ELBO loss", xlabel="SVI step", ylabel="loss");
```

    SVI + DCT: 20_000 steps in 2.2s

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-14-output-2.png)

``` python
def svi_report(losses: Array, median: Mapping[str, Array]) -> dict[str, float]:
    """Report the final ELBO loss (mean over the last ``100`` steps) and scalar guide medians."""
    return {
        "final ELBO loss": float(jnp.mean(losses[-100:])),
        "bias": float(median["bias"]),
        "drift_scale": float(median["drift_scale"]),
        "centered": float(median["centered"]),
    }


svi_comparison = pd.DataFrame(
    {
        "SVI (peak 0.01)": svi_report(svi_result.losses, guide.median(svi_result.params)),
        "SVI + DCT (peak 0.01)": svi_report(
            svi_dct_same_result.losses, guide_dct_same.median(svi_dct_same_result.params)
        ),
        "SVI + DCT (peak 0.03)": svi_report(
            svi_dct_result.losses, guide_dct.median(svi_dct_result.params)
        ),
    }
).T
svi_comparison.round(4)
```

|                       | final ELBO loss | bias    | drift_scale | centered |
|-----------------------|-----------------|---------|-------------|----------|
| SVI (peak 0.01)       | -435.7538       | 14.5341 | 0.0014      | 0.0761   |
| SVI + DCT (peak 0.01) | 197.1445        | 5.6523  | 0.1576      | 0.7438   |
| SVI + DCT (peak 0.03) | -499.3814       | 14.5140 | 0.0039      | 0.0707   |

The guide medians show the mechanism directly. The stalled run still carries part of the intercept in the level (a lower `bias` and a `drift_scale` two orders of magnitude larger than the baseline's, which inflates every increment's marginal and, through the cumulative sum, the whole in-sample band), while the re-tuned run recovers the baseline's `bias` and a small `drift_scale` and ends at a lower ELBO loss than the baseline. The model's log density is unchanged by the rotation; what changed is the optimization problem the guide solves, and its schedule has to be re-tuned for the new coordinates rather than carried over.

``` python
rng_key, rng_subkey = random.split(rng_key)
svi_dct_posterior = draw_posterior(rng_subkey, guide_dct, svi_dct_result.params, 2_000)
```

### Pathfinder

`blackro.multipathfinder` takes the model and the settings, and its `run` method fits the paths and returns the posterior draws in one call. BlackRo is a separate package, installed with `pip install blackro`. The settings are:

- `num_paths=8`: the number of independent L-BFGS paths. They run vectorized under `vmap`, so all eight share one compilation and advance together.
- `maxiter=500`: the L-BFGS iteration budget. The default (`30`) suits posteriors with a handful of parameters. Ours has one drift increment per training week, `474` parameters in total, and needs a few hundred iterations to approach the high-density region.
- `maxcor=100`: the L-BFGS history size. It caps the rank of the covariance correction of each normal approximation at twice its value, so the default (`10`) allows a rank of `20` for `474` parameters. Of the values we tried, this one gave the highest ELBO on the best path.
- `num_samples=10`: the number of draws per path. They estimate the ELBO at every L-BFGS iterate, and they are also the share of each path in the pool, which holds `8 * 10 = 80` draws. The fit evaluates the draws of all iterates of all paths at once, so the memory use grows with this setting, and we keep it small so that the fit runs on a laptop.
- `num_draws=2_000`: the number of returned draws. They are picked from the pool with replacement, so at most `80` of them can be distinct.

The starting point matters as well. By default, every site starts from a uniform draw on $`(-2, 2)`$ in the unconstrained space, which is far from a `bias` near `14.5`. We therefore start `bias` at the mean of the training data, `sigma` at `0.05` and `drift_scale` at `0.01`, and leave the other sites at the default start. These values use the training window only, and they move the starting point, not the priors.

This section also owns its own `PRNGKey`, built from a fixed seed rather than threaded through the notebook's running `rng_key`, so edits earlier in the notebook cannot reshuffle its random stream.

``` python
# Start near the level of the series; the sites that are not listed keep the uniform start.
data_start = init_to_value(values={"bias": y_train.mean(), "sigma": 0.05, "drift_scale": 0.01})

pathfinder = blackro.multipathfinder(
    univariate_model,
    num_paths=8,
    num_samples=10,
    maxiter=500,
    maxcor=100,
    num_draws=2_000,
    init_strategy=data_start,
)

start = perf_counter()
pathfinder_result = pathfinder.run(random.PRNGKey(seed=2_025), covariates_train, y_train)
pathfinder_posterior = pathfinder_result.samples
jax.block_until_ready(pathfinder_posterior)
pathfinder_seconds = perf_counter() - start
```

Before we use these draws, we check three values:

- The **ELBO of each path**. It says how well the normal approximation of the path matches the posterior (higher is better), and paths that agree suggest that the optimizer converged.
- **`pareto_k`**, the estimated tail index of the importance ratios between the model density and the approximation over the pool. The PSIS weights are reliable below `0.5`, borderline up to `0.7`, and not valid above it. BlackRo does not return this value, so we compute it with ArviZ from the log densities that the run keeps.
- The **number of distinct draws** among the `2_000` returned ones. When a few pool draws hold nearly all the weight, the resampling step returns copies of those few.

The figure shows the ELBO of each path, with the other two values in the title.

``` python
elbos = np.asarray(pathfinder_result.state.path_states.elbo)  # (paths,)

# Log importance ratio of every pool draw, in float64: (paths, draws per path).
log_ratios = np.asarray(pathfinder_result.state.logp, dtype=np.float64) - np.asarray(
    pathfinder_result.state.logq, dtype=np.float64
)
# psislw takes log likelihoods and negates them, so it gets the negative log ratios.
_, pareto_k = array_stats.psislw(-log_ratios.ravel())

# Two returned draws are the same pool draw when their whole drift path is equal.
pathfinder_drift = np.asarray(pathfinder_posterior["drift"])[..., 0]  # (draws, weeks)
num_distinct = np.unique(pathfinder_drift, axis=0).shape[0]

fig, ax = plt.subplots()
bars = ax.bar(np.arange(1, elbos.size + 1), elbos, color="C0")
ax.bar_label(bars, fmt="%.1f", padding=3)
ax.axhline(0.0, color="black", lw=0.8)
ax.margins(y=0.1)
ax.set(
    title=(
        f"Pathfinder: {elbos.size} paths in {pathfinder_seconds:.1f} s\n"
        f"pareto_k: {float(pareto_k):.2f}, "
        f"distinct draws: {num_distinct} of {pathfinder_drift.shape[0]:_}"
    ),
    xlabel="path",
    ylabel="ELBO",
);
```

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-18-output-1.png)

The three values say that this fit is not a good approximation of the posterior:

- **ELBO of each path:** path 8 has the best value, `193.2`, followed by path 7 with `33.6`. The other six lie between `-889.0` and `-323.6`. The paths end in very different approximations, so they did not converge to a common one. Even the best path is a worse approximation than plain SVI, whose ELBO is about `436` (the negative of the loss above).
- **`pareto_k`:** the value is `58.95`, far above `0.7`. PSIS resampling is not valid here, and BlackRo has no other resampling option.
- **Distinct draws:** the `2_000` returned draws are copies of `1` distinct draw. One pool draw holds nearly all the weight.

We keep the fit to show what this failure looks like downstream, and two points follow for the rest of the notebook. First, the forecast bands of Pathfinder show the observation noise and the innovations over the horizon, and none of the posterior uncertainty, because every forecast path uses the same parameter values. Second, its CRPS scores a single point of the posterior, so a good value is not evidence of a good approximation.

### MCLMC

The `MCMC` entry point used for NUTS accepts any NumPyro-compatible kernel, and `blackro.mclmc(univariate_model)` is one. Its warmup tunes the step size and the trajectory length $`L`$, and every MCMC step after the warmup is a single MCLMC step with the tuned values. `num_warmup` is therefore the tuning budget and must be positive. We spend `10_000` steps on it, which costs little because a tuning step is as cheap as a sampling step. As for NUTS, we run `4` chains in parallel, so that we can compare the chains with one another.

The flip side of skipping the Metropolis correction is that nothing rejects a bad step. The draws carry a small discretization bias controlled by the tuned step size, and a failed tuning run raises no error. When the step size collapses, the chain is **frozen**: it repeats one draw until the end. If the step size is zero or NaN, BlackRo flags every draw in the `diverging` extra field, which we collect. It does not flag a step size that is tiny but positive, so a count of zero does not rule out a frozen chain. Two settings lower that risk here:

- The chains start from the same `data_start` values as Pathfinder, for the same reason.
- `diagonal_preconditioning=False` turns off the per-parameter rescaling that the warmup estimates by default. With it, some chains froze on this model in our trial runs; without it, none did.

``` python
rng_key, rng_subkey = random.split(rng_key)

start = perf_counter()
mclmc_mcmc = MCMC(
    blackro.mclmc(
        univariate_model,
        init_strategy=data_start,
        diagonal_preconditioning=False,
    ),
    num_warmup=10_000,
    num_samples=10_000,
    num_chains=4,
    chain_method="parallel",
    progress_bar=False,
)
mclmc_mcmc.run(rng_subkey, covariates_train, y_train, extra_fields=("diverging",))
mclmc_samples = mclmc_mcmc.get_samples()
jax.block_until_ready(mclmc_samples)
mclmc_seconds = perf_counter() - start
```

We read the number of flagged draws first, because two other values can look good for a frozen chain: ArviZ gives a single constant chain a high bulk effective sample size (ESS), and its forecast can still have a good CRPS. The traces and the $`\hat{R}`$ over the `4` chains cover the case that the flag misses: a frozen chain is a flat line, and it does not agree with the chains that move. When no chain is frozen, the ESS and $`\hat{R}`$ say how well the chains explore the posterior. The figure shows the traces of the four scalar parameters that shape the forecast, next to their NUTS posterior means. The title gives the smallest ESS and the largest $`\hat{R}`$ over these four, `weight` and `drift`. It gives the values of `centered` apart, because the posterior of that site is flat by construction, as *NUTS diagnostics* explains below.

``` python
num_flagged = int(mclmc_mcmc.get_extra_fields()["diverging"].sum())

# Worst bulk ESS and R-hat of every site over its elements, from (chain, draw, ...) arrays.
scalar_sites = ["bias", "drift_scale", "nu", "sigma"]
checked_sites = [*scalar_sites, "weight", "drift"]
mclmc_chains = mclmc_mcmc.get_samples(group_by_chain=True)
mclmc_draws = az.from_dict(
    {"posterior": {name: np.asarray(mclmc_chains[name]) for name in [*checked_sites, "centered"]}}
)
min_ess = az.ess(mclmc_draws, method="bulk").min()
max_rhat = az.rhat(mclmc_draws).max()

fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 8), sharex=True, layout="constrained")

for ax, name in zip(axes.flat, scalar_sites, strict=True):
    draws = np.asarray(mclmc_chains[name])  # (chains, draws)
    nuts_mean = float(nuts_samples[name].mean())
    chain_lines = ax.plot(draws.T, lw=0.8, alpha=0.8)
    nuts_line = ax.axhline(nuts_mean, color="black", ls="--")
    ax.set(
        title=(
            f"{name}: mean {draws.mean():.4f} (NUTS: {nuts_mean:.4f})\n"
            f"bulk ESS: {float(min_ess[name]):.0f}, "
            rf"$\hat{{R}}$: {float(max_rhat[name]):.2f}"
        )
    )

axes[1, 0].set_xlabel("draw")
axes[1, 1].set_xlabel("draw")
fig.legend(
    [*chain_lines, nuts_line],
    [*(f"chain {i}" for i in range(1, len(chain_lines) + 1)), "NUTS posterior mean"],
    loc="outside lower center",
    ncols=5,
)
fig.suptitle(
    f"MCLMC: 4 chains x 10_000 draws in {mclmc_seconds:.1f} s, flagged draws: {num_flagged}\n"
    f"smallest bulk ESS: {min(float(min_ess[name]) for name in checked_sites):.0f}, "
    rf"largest $\hat{{R}}$: {max(float(max_rhat[name]) for name in checked_sites):.2f} "
    f"(centered: {float(min_ess['centered']):.0f} and {float(max_rhat['centered']):.2f})",
    fontweight="bold",
);
```

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-20-output-1.png)

No draw is flagged and all four traces move, so no chain is frozen. The chains still mix poorly:

- **ESS and $`\hat{R}`$:** the smallest bulk ESS is `10` from `40_000` draws, and the largest $`\hat{R}`$ is `1.34`. The fit misses the usual limits (an ESS above `400` and an $`\hat{R}`$ below `1.01`) by a wide margin. The traces show the reason: `drift_scale`, `nu` and `sigma` move slowly, and a chain needs thousands of draws to cross the range of its values. Only `bias` mixes well among the four, with an ESS of `1_216`.
- **`centered`:** its ESS is `5` and its $`\hat{R}`$ is `2.00`. This is the flat direction of the model, and NUTS does not explore it well either.
- **Posterior means:** `bias` agrees with NUTS (`14.5140` against `14.5144`). The other three do not: `drift_scale` is `0.0031` against `0.0044`, `nu` is `1.95` against `1.57`, and `sigma` is `0.0207` against `0.0172`. In this run, the MCLMC draws have a smoother level and a larger noise scale than those of NUTS. With an ESS of `10` to `12` for these three parameters, the poor mixing alone can explain the gap, so it does not show that MCLMC is biased on this model.

We therefore claim no more than the agreement on `bias` for this posterior. Whether the forecasts agree is a separate question, which the CRPS below answers.

## Exporting fits to ArviZ

[to_datatree](../../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) is posterior-first: it never fits anything itself, so every engine above hands it a plain dict of latent-site draws with a leading sample axis, `mcmc.get_samples()` for the two MCMC engines, the [draw_posterior](../../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) output for SVI, and `result.samples` for Pathfinder. The `num_chains` argument reshapes that flat sample axis into `(chain, draw)`: `4` for NUTS and MCLMC (matching their `4` parallel chains) and the default `1` (a single pseudo chain) for the two variational engines, whose draws carry no chain structure of their own. Because we pass the full-length covariates (longer than the training data, the package-wide shape convention for a forecast horizon), the same call also draws the forecast over the held-out year and stores it in the `predictions` and `predictions_constant_data` groups, continuing the in-sample time coordinate. If you need finer control over the forecast draws, [add_forecast_groups](../../reference/convert.add_forecast_groups.md#numpyro_forecast.convert.add_forecast_groups) attaches them step by step.

The export is one call, identical for the four posteriors. The only post-processing we add is cosmetic, for plotting: this series is univariate, so we drop the singleton observation dimension and expose the week index as a variable that `az.plot_lm` can use as the x axis.

``` python
def build_tree(
    rng_key: Array,
    posterior: Mapping[str, Array | np.ndarray],
    *,
    num_chains: int = 1,
    model: ForecastModel = univariate_model,
) -> xr.DataTree:
    """Export a posterior to an ArviZ ``DataTree`` with in-sample and forecast groups."""
    tree = to_datatree(
        rng_key,
        model,
        posterior,
        y_train,
        covariates,
        num_chains=num_chains,
        posterior_dims={"drift": ["time"]},
    )

    for group in ("posterior_predictive", "observed_data", "predictions"):
        tree[group] = tree[group].dataset.isel(obs_dim=0)

    tree["constant_data"] = tree["constant_data"].dataset.assign(
        week=("time", time_train.astype(float))
    )
    tree["predictions_constant_data"] = tree["predictions_constant_data"].dataset.assign(
        week=("time", time_test.astype(float))
    )
    return tree


rng_key, key_nuts, key_svi, key_pf, key_mclmc = random.split(rng_key, 5)
nuts_tree = build_tree(key_nuts, nuts_samples, num_chains=4)
svi_tree = build_tree(key_svi, svi_posterior)
pathfinder_tree = build_tree(key_pf, pathfinder_posterior)
mclmc_tree = build_tree(key_mclmc, mclmc_samples, num_chains=4)

rng_key, key_nuts_dct, key_svi_dct = random.split(rng_key, 3)
nuts_dct_tree = build_tree(
    key_nuts_dct, nuts_dct_samples, num_chains=4, model=univariate_model_dct
)
svi_dct_tree = build_tree(key_svi_dct, svi_dct_posterior, model=univariate_model_dct)

nuts_tree
```

``` xr-text-repr-fallback
<xarray.DataTree>
Group: /
│   Attributes:
│       inference_library:  numpyro
│       creation_library:   numpyro_forecast
│       sample_dims:        ['chain', 'draw']
├── Group: /posterior
│       Dimensions:                 (chain: 4, draw: 1000, time: 417, drift_dim_0: 1,
│                                    drift_decentered_dim_0: 417,
│                                    drift_decentered_dim_1: 1, weight_dim_0: 52)
│       Coordinates:
│         * chain                   (chain) int64 32B 0 1 2 3
│         * draw                    (draw) int64 8kB 0 1 2 3 4 5 ... 995 996 997 998 999
│         * time                    (time) int64 3kB 0 1 2 3 4 5 ... 412 413 414 415 416
│         * drift_dim_0             (drift_dim_0) int64 8B 0
│         * drift_decentered_dim_0  (drift_decentered_dim_0) int64 3kB 0 1 2 ... 415 416
│         * drift_decentered_dim_1  (drift_decentered_dim_1) int64 8B 0
│         * weight_dim_0            (weight_dim_0) int64 416B 0 1 2 3 4 ... 48 49 50 51
│       Data variables:
│           bias                    (chain, draw) float32 16kB 14.52 14.52 ... 14.51
│           centered                (chain, draw) float32 16kB 0.2338 0.2431 ... 0.0513
│           drift                   (chain, draw, time, drift_dim_0) float32 7MB 0.00...
│           drift_decentered        (chain, draw, drift_decentered_dim_0, drift_decentered_dim_1) float32 7MB ...
│           drift_scale             (chain, draw) float32 16kB 0.004851 ... 0.003865
│           nu                      (chain, draw) float32 16kB 1.464 1.688 ... 1.636
│           sigma                   (chain, draw) float32 16kB 0.01577 ... 0.01867
│           weight                  (chain, draw, weight_dim_0) float32 832kB -0.0103...
│       Attributes:
│           created_at:                 2026-12-25T20:29:47.707616+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.4.0
│           creation_library_language:  Python
│           sample_dims:                ['chain', 'draw']
├── Group: /posterior_predictive
│       Dimensions:  (chain: 4, draw: 1000, time: 417)
│       Coordinates:
│         * chain    (chain) int64 32B 0 1 2 3
│         * draw     (draw) int64 8kB 0 1 2 3 4 5 6 7 ... 993 994 995 996 997 998 999
│         * time     (time) int64 3kB 0 1 2 3 4 5 6 7 ... 410 411 412 413 414 415 416
│           obs_dim  int64 8B 0
│       Data variables:
│           obs      (chain, draw, time) float32 7MB 14.39 14.45 14.42 ... 14.67 14.26
│       Attributes:
│           created_at:                 2026-12-25T20:29:48.128896+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.4.0
│           creation_library_language:  Python
│           sample_dims:                ['chain', 'draw']
├── Group: /observed_data
│       Dimensions:  (time: 417)
│       Coordinates:
│         * time     (time) int64 3kB 0 1 2 3 4 5 6 7 ... 410 411 412 413 414 415 416
│           obs_dim  int64 8B 0
│       Data variables:
│           obs      (time) float32 2kB 14.41 14.45 14.42 14.53 ... 14.71 14.65 14.04
│       Attributes:
│           created_at:                 2026-12-25T20:29:48.129145+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.4.0
│           creation_library_language:  Python
│           sample_dims:                []
├── Group: /constant_data
│       Dimensions:        (time: 417, covariate_dim: 52)
│       Coordinates:
│         * time           (time) int64 3kB 0 1 2 3 4 5 6 ... 411 412 413 414 415 416
│         * covariate_dim  (covariate_dim) int64 416B 0 1 2 3 4 5 ... 46 47 48 49 50 51
│       Data variables:
│           covariates     (time, covariate_dim) float32 87kB 0.0 0.0 ... -0.2375
│           week           (time) float64 3kB 0.0 1.0 2.0 3.0 ... 414.0 415.0 416.0
│       Attributes:
│           created_at:                 2026-12-25T20:29:48.129339+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.4.0
│           creation_library_language:  Python
│           sample_dims:                []
├── Group: /predictions
│       Dimensions:  (chain: 4, draw: 1000, time: 52)
│       Coordinates:
│         * chain    (chain) int64 32B 0 1 2 3
│         * draw     (draw) int64 8kB 0 1 2 3 4 5 6 7 ... 993 994 995 996 997 998 999
│         * time     (time) int64 416B 417 418 419 420 421 422 ... 464 465 466 467 468
│           obs_dim  int64 8B 0
│       Data variables:
│           obs      (chain, draw, time) float32 832kB 14.57 14.63 14.55 ... 14.69 14.43
│       Attributes:
│           created_at:                 2026-12-25T20:29:48.479659+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.4.0
│           creation_library_language:  Python
│           sample_dims:                ['chain', 'draw']
└── Group: /predictions_constant_data
        Dimensions:        (time: 52, covariate_dim: 52)
        Coordinates:
          * time           (time) int64 416B 417 418 419 420 421 ... 464 465 466 467 468
          * covariate_dim  (covariate_dim) int64 416B 0 1 2 3 4 5 ... 46 47 48 49 50 51
        Data variables:
            covariates     (time, covariate_dim) float32 11kB -0.05158 -0.103 ... 0.3139
            week           (time) float64 416B 417.0 418.0 419.0 ... 466.0 467.0 468.0
        Attributes:
            created_at:                 2026-12-25T20:29:48.479911+00:00
            creation_library:           ArviZ
            creation_library_version:   1.4.0
            creation_library_language:  Python
            sample_dims:                []
```

xarray.DataTree

/posterior(20)

Dimensions:

- chain: 4
- draw: 1000
- time: 417
- drift_dim_0: 1
- drift_decentered_dim_0: 417
- drift_decentered_dim_1: 1
- weight_dim_0: 52

Coordinates: (7)

chain

(chain)

int64

0 1 2 3

&nbsp;

    array([0, 1, 2, 3])

draw

(draw)

int64

0 1 2 3 4 5 ... 995 996 997 998 999

&nbsp;

    array([  0,   1,   2, ..., 997, 998, 999], shape=(1000,))

time

(time)

int64

0 1 2 3 4 5 ... 412 413 414 415 416

&nbsp;

    array([  0,   1,   2, ..., 414, 415, 416], shape=(417,))

drift_dim_0

(drift_dim_0)

int64

0

&nbsp;

    array([0])

drift_decentered_dim_0

(drift_decentered_dim_0)

int64

0 1 2 3 4 5 ... 412 413 414 415 416

&nbsp;

    array([  0,   1,   2, ..., 414, 415, 416], shape=(417,))

drift_decentered_dim_1

(drift_decentered_dim_1)

int64

0

&nbsp;

    array([0])

weight_dim_0

(weight_dim_0)

int64

0 1 2 3 4 5 6 ... 46 47 48 49 50 51

&nbsp;

    array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51])

Data variables: (8)

bias

(chain, draw)

float32

14.52 14.52 14.52 ... 14.53 14.51

&nbsp;

    array([[14.519464 , 14.521616 , 14.519658 , ..., 14.510569 , 14.515257 ,14.511025 ],[14.507061 , 14.511165 , 14.514396 , ..., 14.507967 , 14.502982 ,14.504291 ],[14.516607 , 14.5060005, 14.517297 , ..., 14.522417 , 14.532755 ,14.523549 ],[14.516523 , 14.526212 , 14.509465 , ..., 14.515641 , 14.528588 ,14.511187 ]], shape=(4, 1000), dtype=float32)

centered

(chain, draw)

float32

0.2338 0.2431 ... 0.04877 0.0513

&nbsp;

    array([[0.23380168, 0.24307005, 0.2668291 , ..., 0.17903054, 0.1974479 ,0.18407518],[0.28794643, 0.2806623 , 0.28247082, ..., 0.27261335, 0.30855182,0.28869686],[0.0418823 , 0.03357499, 0.01492246, ..., 0.05534083, 0.05566726,0.05689356],[0.02185538, 0.01858073, 0.03469457, ..., 0.06434728, 0.04877151,0.05129551]], shape=(4, 1000), dtype=float32)

drift

(chain, draw, time, drift_dim_0)

float32

0.0007909 -0.009651 ... 0.0009136

&nbsp;

    array([[[[ 7.9086324e-04],[-9.6510686e-03],[ 2.5122587e-04],...,[ 5.4940814e-03],[-1.1239585e-03],[ 1.8076051e-03]],[[-3.7331069e-03],[ 3.2189344e-03],[-3.1151264e-03],...,[-5.3989491e-03],[-1.3629876e-03],[-2.1621573e-03]],[[ 6.8320045e-03],[-7.0396839e-03],[ 1.3461873e-03],...,......,[-7.7724219e-03],[ 2.4327027e-04],[-4.3278765e-03]],[[-4.7147176e-05],[-6.1899899e-03],[ 8.9373277e-04],...,[-5.0311163e-03],[-9.9177321e-04],[-1.2951500e-03]],[[ 8.1534783e-04],[ 4.2733033e-03],[-5.2430958e-04],...,[ 3.8876229e-03],[ 9.2590059e-04],[ 9.1356615e-04]]]], shape=(4, 1000, 417, 1), dtype=float32)

drift_decentered

(chain, draw, drift_decentered_dim_0, drift_decentered_dim_1)

float32

0.0469 -0.5724 ... 0.1802 0.1778

&nbsp;

    array([[[[ 0.04690301],[-0.57236725],[ 0.01489923],...,[ 0.32583255],[-0.0666576 ],[ 0.10720202]],[[-0.24874505],[ 0.21448462],[-0.20756766],...,[-0.35974374],[-0.09081884],[-0.14406925]],[[ 0.3926105 ],[-0.40454507],[ 0.0773605 ],...,......,[-1.3513808 ],[ 0.04229708],[-0.7524822 ]],[[-0.00864687],[-1.1352538 ],[ 0.16391198],...,[-0.9227146 ],[-0.18189275],[-0.23753253]],[[ 0.15866168],[ 0.8315585 ],[-0.10202742],...,[ 0.7565075 ],[ 0.18017456],[ 0.17777435]]]], shape=(4, 1000, 417, 1), dtype=float32)

drift_scale

(chain, draw)

float32

0.004851 0.003897 ... 0.003865

&nbsp;

    array([[0.00485119, 0.00389658, 0.00398353, ..., 0.00379392, 0.00372883,0.00384816],[0.00520581, 0.00406286, 0.00402322, ..., 0.00467593, 0.00440938,0.00392861],[0.00454974, 0.00616156, 0.00565758, ..., 0.00446995, 0.00602701,0.00385381],[0.0051383 , 0.0056851 , 0.00464365, ..., 0.00403379, 0.00417395,0.00386456]], shape=(4, 1000), dtype=float32)

nu

(chain, draw)

float32

1.464 1.688 1.417 ... 1.717 1.636

&nbsp;

    array([[1.4644936, 1.6877934, 1.4173753, ..., 1.5498235, 1.757528 ,1.6326729],[1.6991163, 1.1945333, 1.1999478, ..., 1.9966521, 1.7689531,1.7071098],[1.8323208, 1.5385394, 1.7379802, ..., 1.291154 , 1.5764639,1.3197223],[1.5830042, 1.4907484, 1.3860474, ..., 1.6720965, 1.7167346,1.6359315]], shape=(4, 1000), dtype=float32)

sigma

(chain, draw)

float32

0.01577 0.01648 ... 0.01957 0.01867

&nbsp;

    array([[0.01576662, 0.01647865, 0.01784179, ..., 0.01901493, 0.0175013 ,0.01684196],[0.01557783, 0.01567409, 0.014198  , ..., 0.019612  , 0.01901777,0.02138723],[0.01749876, 0.01937766, 0.01980315, ..., 0.01577147, 0.01705981,0.01556135],[0.01679235, 0.01663649, 0.01396316, ..., 0.01936771, 0.01957049,0.01866811]], shape=(4, 1000), dtype=float32)

weight

(chain, draw, weight_dim_0)

float32

-0.01033 0.01211 ... -0.003259

&nbsp;

    array([[[-0.01033356,  0.01211342,  0.02117025, ...,  0.00189754,0.00068284, -0.00202517],[-0.00813049,  0.01653445,  0.01880753, ..., -0.00041261,0.00106134, -0.00051807],[-0.00884391,  0.01564055,  0.02171626, ...,  0.00019714,-0.00023157, -0.00205726],...,[-0.00317129,  0.01112027,  0.02102591, ...,  0.00319363,-0.00154962, -0.00093082],[-0.00318855,  0.01173442,  0.01908511, ...,  0.00100238,0.00341072, -0.00162283],[-0.00245197,  0.00966605,  0.02132354, ...,  0.00352118,0.00270266, -0.00300643]],[[-0.00160308,  0.01502907,  0.0209899 , ...,  0.00253266,0.00415379,  0.00030952],[-0.0073726 ,  0.0147839 ,  0.02644682, ..., -0.00143533,-0.00093253, -0.00178923],[-0.0034753 ,  0.01177365,  0.02257678, ...,  0.00069984,-0.00010661, -0.00297898],...[-0.00407126,  0.01666497,  0.02120151, ..., -0.00101072,0.00182746, -0.0037852 ],[-0.0038065 ,  0.01642108,  0.01583917, ...,  0.00206838,-0.00395763, -0.00250038],[-0.00914645,  0.01103757,  0.02066579, ...,  0.00387298,-0.00031665, -0.00140131]],[[-0.0049858 ,  0.01458708,  0.0192001 , ...,  0.00132415,-0.00083504, -0.00099909],[-0.00796434,  0.01579876,  0.01748462, ...,  0.00110994,-0.00202933, -0.00584915],[-0.00597182,  0.01481288,  0.0215958 , ...,  0.00328815,0.00405476,  0.0004864 ],...,[-0.00471454,  0.01600862,  0.02291713, ...,  0.00315665,-0.00264086, -0.00551349],[-0.00392107,  0.01366601,  0.01950439, ...,  0.0013211 ,-0.00026673, -0.00838965],[-0.00471818,  0.01440519,  0.02093936, ...,  0.00146401,0.00091175, -0.00325873]]], shape=(4, 1000, 52), dtype=float32)

Attributes: (5)

created_at  
2026-12-25T20:29:47.707616+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

sample_dims  
\['chain', 'draw'\]

/posterior_predictive(10)

Dimensions:

- chain: 4
- draw: 1000
- time: 417

Coordinates: (4)

chain

(chain)

int64

0 1 2 3

&nbsp;

    array([0, 1, 2, 3])

draw

(draw)

int64

0 1 2 3 4 5 ... 995 996 997 998 999

&nbsp;

    array([  0,   1,   2, ..., 997, 998, 999], shape=(1000,))

time

(time)

int64

0 1 2 3 4 5 ... 412 413 414 415 416

&nbsp;

    array([  0,   1,   2, ..., 414, 415, 416], shape=(417,))

obs_dim

()

int64

0

&nbsp;

    array(0)

Data variables: (1)

obs

(chain, draw, time)

float32

14.39 14.45 14.42 ... 14.67 14.26

&nbsp;

    array([[[14.390901 , 14.454827 , 14.41754  , ..., 14.707878 ,14.636322 , 14.277252 ],[14.396068 , 14.349997 , 14.439475 , ..., 14.696136 ,14.679356 , 14.337217 ],[14.370299 , 14.498457 , 14.474778 , ..., 14.727364 ,14.617115 , 14.193109 ],...,[14.385926 , 14.422889 , 14.388203 , ..., 14.709992 ,14.648558 , 14.383543 ],[14.465479 , 14.514792 , 14.42943  , ..., 14.638079 ,14.658047 , 14.22454  ],[14.379566 , 14.536588 , 14.394836 , ..., 14.6767235,14.6532345, 14.326979 ]],[[14.506967 , 14.473362 , 14.446184 , ..., 14.6639595,14.648613 , 14.252435 ],[14.38418  , 14.5295925, 14.428223 , ..., 14.677599 ,14.666339 , 14.214545 ],[14.334849 , 14.441853 , 14.428666 , ..., 14.695785 ,14.671707 , 14.235748 ],...[14.399704 , 14.445095 , 14.425418 , ..., 14.700408 ,14.683541 , 14.214385 ],[14.4240265, 14.461436 , 14.445231 , ..., 14.671227 ,14.654111 , 14.203781 ],[14.309658 , 14.468884 , 14.311776 , ..., 14.625964 ,15.078541 , 14.22794  ]],[[14.461876 , 14.464668 , 14.3879385, ..., 14.636332 ,14.666123 , 14.223959 ],[14.375613 , 14.43958  , 14.413495 , ..., 14.541215 ,14.647037 , 14.183375 ],[14.3997   , 14.575631 , 14.4132805, ..., 14.696076 ,14.692922 , 14.265069 ],...,[14.425691 , 14.457542 , 14.435082 , ..., 14.643619 ,14.619857 , 14.188087 ],[14.263004 , 14.48072  , 14.364226 , ..., 14.771858 ,14.686494 , 14.2264385],[14.392253 , 14.429788 , 14.351368 , ..., 14.713892 ,14.670993 , 14.255249 ]]], shape=(4, 1000, 417), dtype=float32)

Attributes: (5)

created_at  
2026-12-25T20:29:48.128896+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

sample_dims  
\['chain', 'draw'\]

/observed_data(8)

Dimensions:

- time: 417

Coordinates: (2)

time

(time)

int64

0 1 2 3 4 5 ... 412 413 414 415 416

&nbsp;

    array([  0,   1,   2, ..., 414, 415, 416], shape=(417,))

obs_dim

()

int64

0

&nbsp;

    array(0)

Data variables: (1)

obs

(time)

float32

14.41 14.45 14.42 ... 14.65 14.04

&nbsp;

    array([14.409758 , 14.452444 , 14.424588 , 14.529594 , 14.516827 ,14.536647 , 14.499719 , 14.4457035, 14.527379 , 14.518174 ,14.519266 , 14.47356  , 14.518399 , 14.548611 , 14.561788 ,14.541207 , 14.522805 , 14.558051 , 14.555797 , 14.568521 ,14.525397 , 14.405628 , 14.540501 , 14.553799 , 14.578104 ,14.609343 , 14.459167 , 14.550219 , 14.573015 , 14.563639 ,14.562765 , 14.5578785, 14.563554 , 14.593687 , 14.603224 ,14.490224 , 14.611021 , 14.611185 , 14.620996 , 14.626419 ,14.458051 , 14.415224 , 14.610413 , 14.592795 , 14.480232 ,14.593957 , 14.303107 , 14.579532 , 14.612829 , 14.589255 ,14.540648 , 14.176248 , 14.456273 , 14.5345335, 14.47762  ,14.570745 , 14.594236 , 14.585068 , 14.618121 , 14.574687 ,14.586572 , 14.613272 , 14.572606 , 14.588731 , 14.553821 ,14.5904255, 14.563532 , 14.630408 , 14.615726 , 14.62211  ,14.620018 , 14.618416 , 14.624354 , 14.512324 , 14.596832 ,14.567822 , 14.646883 , 14.707247 , 14.48131  , 14.611531 ,14.633596 , 14.633275 , 14.637484 , 14.629257 , 14.650006 ,14.651123 , 14.643528 , 14.567774 , 14.684897 , 14.69442  ,14.6914215, 14.719228 , 14.768465 , 14.693457 , 14.704176 ,14.74647  , 14.589776 , 14.6485615, 14.389623 , 14.626623 ,...14.597787 , 14.71515  , 14.708497 , 14.736562 , 14.680824 ,14.651695 , 14.675075 , 14.653225 , 14.702647 , 14.725265 ,14.718654 , 14.693803 , 14.711188 , 14.700039 , 14.549411 ,14.695086 , 14.724124 , 14.708156 , 14.764582 , 14.474372 ,14.704191 , 14.723518 , 14.716631 , 14.713915 , 14.701516 ,14.693797 , 14.703767 , 14.690833 , 14.546381 , 14.709186 ,14.721344 , 14.725226 , 14.729357 , 14.716863 , 14.718071 ,14.71469  , 14.698227 , 14.706976 , 14.716086 , 14.366756 ,14.698102 , 14.730522 , 14.7270155, 14.644983 , 14.120207 ,14.40623  , 14.6119   , 14.546069 , 14.697077 , 14.683383 ,14.685147 , 14.677837 , 14.569544 , 14.668326 , 14.667568 ,14.6571865, 14.660634 , 14.7006445, 14.631047 , 14.679982 ,14.703481 , 14.698523 , 14.701732 , 14.696913 , 14.689038 ,14.693262 , 14.552782 , 14.688538 , 14.706831 , 14.689468 ,14.773753 , 14.48263  , 14.706127 , 14.70885  , 14.714022 ,14.68153  , 14.675425 , 14.6790285, 14.703018 , 14.654665 ,14.550027 , 14.735775 , 14.730156 , 14.714912 , 14.726917 ,14.707603 , 14.7097645, 14.720431 , 14.708797 , 14.707592 ,14.594886 , 14.177667 , 14.655781 , 14.69477  , 14.711192 ,14.645604 , 14.038745 ], dtype=float32)

Attributes: (5)

created_at  
2026-12-25T20:29:48.129145+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

sample_dims  
\[\]

/constant_data(9)

Dimensions:

- time: 417
- covariate_dim: 52

Coordinates: (2)

time

(time)

int64

0 1 2 3 4 5 ... 412 413 414 415 416

&nbsp;

    array([  0,   1,   2, ..., 414, 415, 416], shape=(417,))

covariate_dim

(covariate_dim)

int64

0 1 2 3 4 5 6 ... 46 47 48 49 50 51

&nbsp;

    array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51])

Data variables: (2)

covariates

(time, covariate_dim)

float32

0.0 0.0 0.0 ... -0.4002 -0.2375

&nbsp;

    array([[ 0.        ,  0.        ,  0.        , ...,  1.        ,1.        ,  1.        ],[ 0.12012617,  0.23851258,  0.35344467, ..., -0.968519  ,-0.9914097 , -0.9999422 ],[ 0.23851258,  0.4632579 ,  0.66126347, ...,  0.8760579 ,0.9657866 ,  0.9997688 ],...,[-0.401229  , -0.7350337 , -0.94532007, ..., -0.8852253 ,-0.62421006, -0.25829974],[-0.28829065, -0.5521013 , -0.76903087, ...,  0.74156004,0.5166653 ,  0.24789836],[-0.17117706, -0.33730108, -0.49346814, ..., -0.55120456,-0.40024394, -0.23746832]], shape=(417, 52), dtype=float32)

week

(time)

float64

0.0 1.0 2.0 ... 414.0 415.0 416.0

&nbsp;

    array([  0.,   1.,   2.,   3.,   4.,   5.,   6.,   7.,   8.,   9.,  10.,11.,  12.,  13.,  14.,  15.,  16.,  17.,  18.,  19.,  20.,  21.,22.,  23.,  24.,  25.,  26.,  27.,  28.,  29.,  30.,  31.,  32.,33.,  34.,  35.,  36.,  37.,  38.,  39.,  40.,  41.,  42.,  43.,44.,  45.,  46.,  47.,  48.,  49.,  50.,  51.,  52.,  53.,  54.,55.,  56.,  57.,  58.,  59.,  60.,  61.,  62.,  63.,  64.,  65.,66.,  67.,  68.,  69.,  70.,  71.,  72.,  73.,  74.,  75.,  76.,77.,  78.,  79.,  80.,  81.,  82.,  83.,  84.,  85.,  86.,  87.,88.,  89.,  90.,  91.,  92.,  93.,  94.,  95.,  96.,  97.,  98.,99., 100., 101., 102., 103., 104., 105., 106., 107., 108., 109.,110., 111., 112., 113., 114., 115., 116., 117., 118., 119., 120.,121., 122., 123., 124., 125., 126., 127., 128., 129., 130., 131.,132., 133., 134., 135., 136., 137., 138., 139., 140., 141., 142.,143., 144., 145., 146., 147., 148., 149., 150., 151., 152., 153.,154., 155., 156., 157., 158., 159., 160., 161., 162., 163., 164.,165., 166., 167., 168., 169., 170., 171., 172., 173., 174., 175.,176., 177., 178., 179., 180., 181., 182., 183., 184., 185., 186.,187., 188., 189., 190., 191., 192., 193., 194., 195., 196., 197.,198., 199., 200., 201., 202., 203., 204., 205., 206., 207., 208.,209., 210., 211., 212., 213., 214., 215., 216., 217., 218., 219.,220., 221., 222., 223., 224., 225., 226., 227., 228., 229., 230.,231., 232., 233., 234., 235., 236., 237., 238., 239., 240., 241.,242., 243., 244., 245., 246., 247., 248., 249., 250., 251., 252.,253., 254., 255., 256., 257., 258., 259., 260., 261., 262., 263.,264., 265., 266., 267., 268., 269., 270., 271., 272., 273., 274.,275., 276., 277., 278., 279., 280., 281., 282., 283., 284., 285.,286., 287., 288., 289., 290., 291., 292., 293., 294., 295., 296.,297., 298., 299., 300., 301., 302., 303., 304., 305., 306., 307.,308., 309., 310., 311., 312., 313., 314., 315., 316., 317., 318.,319., 320., 321., 322., 323., 324., 325., 326., 327., 328., 329.,330., 331., 332., 333., 334., 335., 336., 337., 338., 339., 340.,341., 342., 343., 344., 345., 346., 347., 348., 349., 350., 351.,352., 353., 354., 355., 356., 357., 358., 359., 360., 361., 362.,363., 364., 365., 366., 367., 368., 369., 370., 371., 372., 373.,374., 375., 376., 377., 378., 379., 380., 381., 382., 383., 384.,385., 386., 387., 388., 389., 390., 391., 392., 393., 394., 395.,396., 397., 398., 399., 400., 401., 402., 403., 404., 405., 406.,407., 408., 409., 410., 411., 412., 413., 414., 415., 416.])

Attributes: (5)

created_at  
2026-12-25T20:29:48.129339+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

sample_dims  
\[\]

/predictions(10)

Dimensions:

- chain: 4
- draw: 1000
- time: 52

Coordinates: (4)

chain

(chain)

int64

0 1 2 3

&nbsp;

    array([0, 1, 2, 3])

draw

(draw)

int64

0 1 2 3 4 5 ... 995 996 997 998 999

&nbsp;

    array([  0,   1,   2, ..., 997, 998, 999], shape=(1000,))

time

(time)

int64

417 418 419 420 ... 465 466 467 468

&nbsp;

    array([417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430,431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444,445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458,459, 460, 461, 462, 463, 464, 465, 466, 467, 468])

obs_dim

()

int64

0

&nbsp;

    array(0)

Data variables: (1)

obs

(chain, draw, time)

float32

14.57 14.63 14.55 ... 14.69 14.43

&nbsp;

    array([[[14.568918 , 14.633759 , 14.54927  , ..., 14.69404  ,14.676691 , 14.246064 ],[14.367079 , 14.565058 , 14.5328245, ..., 14.659977 ,14.7231045, 14.290333 ],[14.389634 , 14.55647  , 14.539514 , ..., 14.628019 ,14.612136 , 14.24294  ],...,[14.370973 , 14.595515 , 14.536125 , ..., 14.761134 ,14.752379 , 14.367018 ],[14.3488865, 14.594326 , 14.424725 , ..., 14.6051035,14.675723 , 14.274437 ],[14.40999  , 14.610627 , 14.549041 , ..., 14.612453 ,14.681693 , 14.278673 ]],[[14.391368 , 14.596984 , 14.63386  , ..., 14.699787 ,14.656952 , 14.308307 ],[14.35859  , 14.562277 , 14.5671   , ..., 14.632782 ,14.637106 , 14.238093 ],[14.387461 , 14.596226 , 14.581274 , ..., 14.708794 ,14.723931 , 14.406765 ],...[14.415434 , 14.624794 , 14.661142 , ..., 14.642859 ,14.605173 , 14.24891  ],[14.483872 , 14.580901 , 14.5715   , ..., 14.656037 ,14.691371 , 14.244582 ],[14.362036 , 14.5763645, 14.541646 , ..., 14.653073 ,13.105266 , 14.232664 ]],[[14.438192 , 14.640047 , 14.566496 , ..., 14.652856 ,14.70884  , 14.284498 ],[14.3799305, 14.541548 , 14.580408 , ..., 14.690597 ,14.753341 , 14.363554 ],[14.3575735, 14.601974 , 14.545302 , ..., 14.743241 ,14.764216 , 14.397911 ],...,[14.426848 , 14.640672 , 14.583428 , ..., 14.642048 ,14.661397 , 14.211713 ],[14.39545  , 14.604064 , 14.643521 , ..., 14.673075 ,14.712911 , 14.28449  ],[14.427456 , 14.631875 , 14.562481 , ..., 14.707162 ,14.685347 , 14.4338045]]], shape=(4, 1000, 52), dtype=float32)

Attributes: (5)

created_at  
2026-12-25T20:29:48.479659+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

sample_dims  
\['chain', 'draw'\]

/predictions_constant_data(9)

Dimensions:

- time: 52
- covariate_dim: 52

Coordinates: (2)

time

(time)

int64

417 418 419 420 ... 465 466 467 468

&nbsp;

    array([417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430,431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444,445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458,459, 460, 461, 462, 463, 464, 465, 466, 467, 468])

covariate_dim

(covariate_dim)

int64

0 1 2 3 4 5 6 ... 46 47 48 49 50 51

&nbsp;

    array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51])

Data variables: (2)

covariates

(time, covariate_dim)

float32

-0.05158 -0.103 ... 0.1255 0.3139

&nbsp;

    array([[-0.05158437, -0.10303138, -0.15420404, ...,  0.32614416,0.27694622,  0.22701082],[ 0.06875541,  0.13718541,  0.20496611, ..., -0.080549  ,-0.14889039, -0.21652709],[ 0.18809941,  0.36948368,  0.53767735, ..., -0.17011768,0.01827656,  0.20601831],...,[-0.420831  , -0.7635045 , -0.9643785 , ..., -0.5403941 ,-0.13612033,  0.29343396],[-0.30881247, -0.5874373 , -0.8086377 , ...,  0.313921  ,0.00537573, -0.30369502],[-0.19232151, -0.37746248, -0.5485105 , ..., -0.06768277,0.12546124,  0.313921  ]], shape=(52, 52), dtype=float32)

week

(time)

float64

417.0 418.0 419.0 ... 467.0 468.0

&nbsp;

    array([417., 418., 419., 420., 421., 422., 423., 424., 425., 426., 427.,428., 429., 430., 431., 432., 433., 434., 435., 436., 437., 438.,439., 440., 441., 442., 443., 444., 445., 446., 447., 448., 449.,450., 451., 452., 453., 454., 455., 456., 457., 458., 459., 460.,461., 462., 463., 464., 465., 466., 467., 468.])

Attributes: (5)

created_at  
2026-12-25T20:29:48.479911+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

sample_dims  
\[\]

Attributes: (3)

inference_library  
numpyro

creation_library  
numpyro_forecast

sample_dims  
\['chain', 'draw'\]

### NUTS diagnostics

Because the NUTS tree keeps its `4` chains, the standard MCMC diagnostics apply directly to it: `az.summary` reports posterior summaries, effective sample sizes, and $`\hat{R}`$ for the scalar parameters. Values of $`\hat{R}`$ below `1.01`, together with a bulk effective sample size (`ess_bulk`) above `400` for `4` chains, indicate that the chains mixed well (Vehtari et al. 2021). The interval columns (`eti89_lb` and `eti89_ub`) are the bounds of ArviZ's default $`89\%`$ equal-tailed interval, not of the $`94\%`$ HDI that the forecast bands below use.

``` python
az.summary(nuts_tree, var_names=["bias", "drift_scale", "nu", "sigma", "centered"])
```

|  | mean | sd | eti89_lb | eti89_ub | ess_bulk | ess_tail | r_hat | mcse_mean | mcse_sd |
|----|----|----|----|----|----|----|----|----|----|
| bias | 14.5144 | 0.0105 | 14 | 15 | 957 | 1358 | 1.00 | 0.00034 | 0.00024 |
| drift_scale | 0.00444 | 0.00073 | 0.0034 | 0.0057 | 555 | 1069 | 1.00 | 3.1e-05 | 1.8e-05 |
| nu | 1.57 | 0.22 | 1.2 | 1.9 | 355 | 611 | 1.02 | 0.011 | 0.0055 |
| sigma | 0.0172 | 0.002 | 0.014 | 0.02 | 314 | 447 | 1.02 | 0.00011 | 5.2e-05 |
| centered | 0.2 | 0.13 | 0.018 | 0.38 | 5 | 39 | 2.07 | 0.058 | 0.017 |

The comparison table in *NUTS with time-axis reparameterization* shows that this run has no divergent transitions. Of the scalar parameters that shape the forecast, `bias` and `drift_scale` meet the usual standard, with an $`\hat{R}`$ of `1.00` and a bulk effective sample size of `957` and `555`. `nu` and `sigma` miss it by a small margin: their $`\hat{R}`$ is `1.02`, and their bulk effective sample size is `355` and `314` from `4_000` draws. Their summaries are therefore approximate, and longer chains would make them more reliable. The parameter that does not mix at all is `centered`, with an $`\hat{R}`$ of `2.07`, for a structural reason: this site only selects the drift's parameterization, so the joint density over the data is the same for every value of `centered` and its exact posterior equals its $`\text{Uniform}(0, 1)`$ prior. NUTS explores that flat direction slowly, which is exactly what the large $`\hat{R}`$ flags, but none of it leaks into the forecasts, which consume only the implied drift.

## CRPS on train and test

We score each engine with the **continuous ranked probability score** (CRPS), a proper scoring rule that compares a single observed value against the whole forecast distribution, rewarding forecasts that are both sharp and calibrated (lower is better). The in-sample score comes from the `posterior_predictive` group and the out-of-sample score from the `predictions` group, so the metrics are computed from the very same draws the plots below display.

``` python
def compute_crps(tree: xr.DataTree) -> dict[str, float]:
    """Score the in-sample and forecast draws in ``tree`` against the observed data."""
    pred_train = jnp.asarray(tree["posterior_predictive"]["obs"].values).reshape(-1, T1 - T0)
    pred_test = jnp.asarray(tree["predictions"]["obs"].values).reshape(-1, T2 - T1)
    return {
        "train": float(eval_crps(pred_train, y_train[:, 0])),
        "test": float(eval_crps(pred_test, y_test[:, 0])),
    }


crps_results = {
    "NUTS": compute_crps(nuts_tree),
    "SVI": compute_crps(svi_tree),
    "Pathfinder": compute_crps(pathfinder_tree),
    "MCLMC": compute_crps(mclmc_tree),
    "NUTS + DCT": compute_crps(nuts_dct_tree),
    "SVI + DCT": compute_crps(svi_dct_tree),
}
walltimes = {
    "NUTS": nuts_seconds,
    "SVI": svi_seconds,
    "Pathfinder": pathfinder_seconds,
    "MCLMC": mclmc_seconds,
    "NUTS + DCT": nuts_dct_seconds,
    "SVI + DCT": svi_dct_seconds,
}

comparison = pd.DataFrame(crps_results).T
comparison.columns = ["train CRPS", "test CRPS"]
comparison["walltime (s)"] = [walltimes[method] for method in comparison.index]
comparison.round(4)
```

|            | train CRPS | test CRPS | walltime (s) |
|------------|------------|-----------|--------------|
| NUTS       | 0.0242     | 0.0301    | 25.9711      |
| SVI        | 0.0271     | 0.0371    | 3.3247       |
| Pathfinder | 0.0283     | 0.0284    | 11.5296      |
| MCLMC      | 0.0244     | 0.0304    | 3.4024       |
| NUTS + DCT | 0.0242     | 0.0301    | 59.7204      |
| SVI + DCT  | 0.0258     | 0.0304    | 2.2131       |

## Forecast visualization

For each engine we overlay the in-sample posterior predictive (blue) and the forecast over the held-out year (orange), each with $`50\%`$ and $`94\%`$ HDI bands, on the observed series. The `DataTree` layout makes this a two-call `az.plot_lm` pattern: one call for the `posterior_predictive` group and one for the `predictions` group, sharing a single plot collection.

``` python
def crps_title(name: str) -> str:
    """Format a plot title with the method's train and test CRPS."""
    scores = crps_results[name]
    return f"{name} (train CRPS: {scores['train']:.4f}, test CRPS: {scores['test']:.4f})"


def plot_forecast(tree: xr.DataTree, title: str) -> None:
    """Overlay the in-sample and forecast HDI bands on the observed series."""
    pc = az.plot_lm(
        tree,
        y="obs",
        x="week",
        group="posterior_predictive",
        ci_kind="hdi",
        ci_prob=(0.5, 0.94),
        smooth=False,
        visuals={"ci_band": {"color": "C0"}, "observed_scatter": False, "pe_line": False},
        figure_kwargs={"figsize": (10, 6)},
    )
    train_bands = pc.viz["ci_band"]["week"]
    band_train_94 = train_bands.sel(prob=0.94).item()
    band_train_50 = train_bands.sel(prob=0.5).item()
    az.plot_lm(
        tree,
        y="obs",
        x="week",
        group="predictions",
        plot_collection=pc,
        ci_kind="hdi",
        ci_prob=(0.5, 0.94),
        smooth=False,
        visuals={"ci_band": {"color": "C1"}, "observed_scatter": False, "pe_line": False},
    )
    test_bands = pc.viz["ci_band"]["week"]
    band_test_94 = test_bands.sel(prob=0.94).item()
    band_test_50 = test_bands.sel(prob=0.5).item()
    ax = pc.viz["figure"].item().axes[0]
    band_train_94.set_label(r"in-sample $94\%$ HDI")
    band_train_50.set_label(r"in-sample $50\%$ HDI")
    band_test_94.set_label(r"forecast $94\%$ HDI")
    band_test_50.set_label(r"forecast $50\%$ HDI")
    (obs_line,) = ax.plot(time, np.asarray(data[:, 0]), color="black", lw=1, label="observed")
    split_line = ax.axvline(T1, color="gray", ls="--", label="train/test split")
    ax.legend(
        handles=[band_train_94, band_train_50, band_test_94, band_test_50, obs_line, split_line],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=3,
    )
    ax.set(title=title, ylabel="log(# rides)")


plot_forecast(nuts_tree, title=crps_title("NUTS"))
```

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-24-output-1.png)

``` python
plot_forecast(svi_tree, title=crps_title("SVI"))
```

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-25-output-1.png)

``` python
plot_forecast(svi_dct_tree, title=crps_title("SVI + DCT"))
```

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-26-output-1.png)

``` python
plot_forecast(pathfinder_tree, title=crps_title("Pathfinder"))
```

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-27-output-1.png)

``` python
plot_forecast(mclmc_tree, title=crps_title("MCLMC"))
```

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-28-output-1.png)

## Trade-offs

The summary plot puts the four engines side by side, together with the two runs that fit the same model through the DCT time-axis reparameterization.

``` python
methods = list(crps_results)
train_scores = [crps_results[m]["train"] for m in methods]
test_scores = [crps_results[m]["test"] for m in methods]

x = np.arange(len(methods))
fig, ax = plt.subplots()
ax.bar(x - 0.2, train_scores, width=0.4, color="C0", label="train CRPS")
ax.bar(x + 0.2, test_scores, width=0.4, color="C1", label="test CRPS")
ax.set_xticks(x, methods)
ax.legend()
ax.set(title="CRPS by inference method", xlabel="inference method", ylabel="CRPS");
```

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-29-output-1.png)

Scores alone hide the cost side, so we also chart the wall time each engine needed to produce its posterior (the fit for the variational methods and the sampling run for the MCMC ones, measured on the same laptop CPU, one run each, so treat small differences as noise).

``` python
fig, ax = plt.subplots()
bars = ax.bar(methods, [walltimes[m] for m in methods], color="C0")
ax.bar_label(bars, fmt="%.1f s")
ax.set(title="Training time by inference method", xlabel="inference method", ylabel="seconds");
```

![](inference_methods_comparison_files/figure-html/_src-inference_methods_comparison-cell-30-output-1.png)

NUTS sets the reference score on both windows (train CRPS `0.0242`, test CRPS `0.0301`) in `26.0`s across its `4` chains. The other three engines are faster, and their scores need their diagnostics to be read correctly:

- **SVI** (`3.3`s) scores `0.0271` on the training window and `0.0371` on the test window, the worst test score of the table. The diagonal-Gaussian guide cannot follow the shape of the true posterior as well as sampling does.
- **Pathfinder** (`11.5`s) has the lowest test CRPS of the table, `0.0284`, and the highest train CRPS, `0.0283`. This is not a win over NUTS. All its draws are copies of one draw, as the `pareto_k` of `58.95` warns, so the score belongs to one set of parameter values that happens to suit this test year. Its $`94\%`$ HDI bands are also visibly narrower than those of NUTS, and they carry no posterior uncertainty.
- **MCLMC** (`3.4`s) scores `0.0244` and `0.0304`, close to NUTS on both windows. The two engines agree on the forecast, but not on `drift_scale`, `nu` and `sigma`, so the CRPS does not detect the poor mixing.

The wall times need the same care. MCLMC takes about one eighth of the time of NUTS, but its draws are strongly correlated. For `sigma`, NUTS gives about `12` effective draws per second (`314` in `26.0`s) and MCLMC about `3` (`10` in `3.4`s). Pathfinder takes less than half the time of NUTS, but it would need a different resampling step or better paths before that time buys a usable posterior.

The two DCT columns show what [time_reparam](../../reference/reparam.time_reparam.md#numpyro_forecast.reparam.time_reparam) changes. NUTS + DCT reproduces the NUTS scores (`0.0242` and `0.0301`), as it must for a unit-Jacobian change of coordinates. It is not more efficient on this run: it takes `59.7`s, with `383` leapfrog steps per draw instead of `348` and a smallest bulk ESS over the drift increments of `520` instead of `712`. SVI + DCT gains more. Once its learning-rate peak is re-tuned for the rotated coordinates, it scores `0.0258` and `0.0304` in `2.2`s, close to the NUTS reference and well ahead of the `0.0371` test score of plain SVI, at a final ELBO loss of `-499` against `-436`. The same fit with the baseline's schedule stalled at an ELBO loss of `197`, so for a variational fit the rotation is a change of optimization problem, and its schedule has to be re-tuned rather than carried over.

For this model we would use NUTS when the posterior itself matters and SVI + DCT when a fast forecast is enough. The Pathfinder and MCLMC fits are drafts until their diagnostics pass, however good their scores look.

## Next steps

A single train/test split is only one view of forecasting skill; the [univariate example](forecasting_univariate.md) shows how to score these same models with rolling-origin backtesting, including a fully vectorized variant. From here you can also swap guides (`AutoMultivariateNormal` captures posterior correlations that `AutoNormal` ignores, at the cost of an `O(n^2)` covariance), or swap kernels (`blackro.nuts` runs BlackJAX's own NUTS through the same `MCMC` entry point) without touching `univariate_model` or the [to_datatree](../../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) export itself.

## References

- Orduz, J. [*Univariate time series forecasting with NumPyro*](https://juanitorduz.github.io/numpyro_forecasting-univariate/).
- Pyro. [*Forecasting I: Univariate, Heavy Tailed*](https://pyro.ai/examples/forecasting_i.html).
- Hoffman, M. D., & Gelman, A. (2014). [*The No-U-Turn Sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo*](https://jmlr.org/papers/v15/hoffman14a.html). JMLR.
- Hoffman, M. D., Blei, D. M., Wang, C., & Paisley, J. (2013). [*Stochastic variational inference*](https://jmlr.org/papers/v14/hoffman13a.html). JMLR.
- Zhang, L., Carpenter, B., Gelman, A., & Vehtari, A. (2022). [*Pathfinder: Parallel quasi-Newton variational inference*](https://jmlr.org/papers/v23/21-0889.html). JMLR.
- Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). [*Pareto smoothed importance sampling*](https://jmlr.org/papers/v25/19-556.html). JMLR.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). [*Rank-normalization, folding, and localization: An improved $`\hat{R}`$ for assessing convergence of MCMC*](https://doi.org/10.1214/20-BA1221). Bayesian Analysis.
- Robnik, J., De Luca, G. B., Silverstein, E., & Seljak, U. (2023). [*Microcanonical Hamiltonian Monte Carlo*](https://jmlr.org/papers/v24/22-1450.html). JMLR.
- Robnik, J., & Seljak, U. (2024). [*Fluctuation without dissipation: Microcanonical Langevin Monte Carlo*](https://arxiv.org/abs/2303.18221).
- Smith, L. N., & Topin, N. (2019). [*Super-convergence: Very fast training of neural networks using large learning rates*](https://arxiv.org/abs/1708.07120).
