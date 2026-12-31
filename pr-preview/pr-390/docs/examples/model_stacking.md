# Model stacking with `numpyro_forecast`

This notebook shows how to combine the forecasts of several models into one forecast distribution. The [univariate forecasting example](forecasting_univariate.md) fits one model to the weekly BART ridership series. In practice there are often several reasonable models, and we do not know in advance which one forecasts best. **Stacking** does not pick one model. It forecasts with the mixture

``` math
p(y) = \sum_{k=1}^{K} w_k \, p_k(y), \qquad w_k \ge 0, \quad \sum_k w_k = 1,
```

where $`p_k`$ is the forecast distribution of model $`k`$ and the weights $`w`$ are learned from **backtests**: from how well each model forecast data that it had not seen (Yao et al. 2018).

We go through the workflow on the series of the univariate example:

- three candidate models and a backtest that stores what stacking needs;
- weights that minimize the CRPS of the mixture, from the forecast draws;
- weights that maximize the log score of the mixture, from the log densities of the realized values;
- a bootstrap over the backtest windows that shows how uncertain the scores and the weights are;
- a backtest that reuses MCMC fits between windows, to make a backtest with many windows cheaper;
- the stacked forecast.

Two rules hold wherever we score the stacked forecast by the CRPS or by the log score. We learn the weights on one set of backtest windows and score them on later windows. And we show every score next to the score of equal weights and of the single models, because learned weights are not always better.

## Prepare notebook

``` python
import warnings

# preliz warns at import time that PyMC is not installed.
warnings.filterwarnings("ignore", message="PyMC not installed", category=UserWarning)
# tqdm warns at import that ipywidgets is not installed; this notebook shows no progress bars.
warnings.filterwarnings("ignore", message="IProgress not found")

from time import perf_counter

import arviz as az
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import preliz as pz
from jax import random
from numpyro.diagnostics import split_gelman_rubin
from numpyro.infer import MCMC, NUTS, Predictive

from numpyro_forecast import (
    BacktestResult,
    Horizon,
    backtest,
    eval_coverage,
    forecast,
    innovations,
    make_psis_fit,
    predict,
    ssoe,
)
from numpyro_forecast.arrays import pad_future
from numpyro_forecast.datasets import load_bart_weekly
from numpyro_forecast.features import fourier_features
from numpyro_forecast.stacking import (
    crps_stacking_weights,
    log_score,
    mixture_crps,
    mixture_crps_terms,
    stack_forecasts,
    stacking_cells,
    stacking_weights,
)
from numpyro_forecast.typing import Array, FitFn, ForecastModel

az.style.use("arviz-darkgrid")
plt.rcParams["figure.figsize"] = [10, 6]
plt.rcParams["figure.dpi"] = 100
plt.rcParams["figure.facecolor"] = "white"

numpyro.set_host_device_count(n=4)

rng_key = random.PRNGKey(seed=42)

%load_ext autoreload
%autoreload 2
%load_ext jaxtyping
%jaxtyping.typechecker beartype.beartype
%config InlineBackend.figure_format = "retina"
```

## Read data

We use the series of the univariate example: the total weekly BART ridership on the log scale. The package puts time at axis `-2` and the observation dimension at axis `-1`, so one series has shape `(weeks, 1)`.

``` python
data = load_bart_weekly()  # (weeks, 1), log scale
duration = data.shape[0]  # 469
time = np.arange(duration)

fig, ax = plt.subplots()
ax.plot(time, np.asarray(data[:, 0]), color="black", lw=1)
ax.set(
    title="Total weekly BART ridership (log scale)",
    xlabel="week",
    ylabel="log(# rides)",
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-3-output-1.png)

The series has three features that a model must handle:

- **A level that changes its direction.** The level rises from about `14.4` to about `14.75` in the first `250` weeks. After that it is flat and then falls a little.
- **A yearly pattern.** Every year ends with a sharp drop in the holiday weeks, and smaller drops come back at the same weeks of each year.
- **Outliers.** Week `130` falls to about `13.4`, far below every other week.

The candidate models below differ in how they treat the level and the yearly pattern. Before we define them, we define how we score a forecast, because the scores are what stacking learns from.

## Two scores

A backtest forecasts a block of weeks from the data before the block, and then compares the forecast with the values that came. We call each compared value a **cell**: one realized value $`y`$ of one test window at one forecast step. We score the forecast distribution $`F`$ of a cell with two scores:

- The **continuous ranked probability score** (CRPS) compares $`y`$ with draws $`X`$ and $`X'`$ of the forecast:

  ``` math
  \text{CRPS}(F, y) = \mathbb{E}|X - y| - \tfrac{1}{2} \, \mathbb{E}|X - X'| .
  ```

  It is in the units of the data (here log rides) and lower is better. It needs only forecast draws, so every model has it.

- The **log score** is the log density of the forecast at the realized value, $`\log p(y)`$. It is in nats and higher is better. It needs the density of the forecast, which not every model can give.

Both scores are proper: a forecaster gets the best expected score by reporting the distribution that it believes (Gneiting and Raftery 2007). Stacking uses them in the same way. It takes the mean score of the mixture over the cells of a backtest as a function of the weights $`w`$, and it chooses the weights with the best mean score. The sections *Weights from forecast draws* and *Weights from log densities* do this for the two scores. First we need the candidates and their backtests.

## Covariates

A model function of the package takes `(covariates, data=None)`, and the forecast horizon is the number of covariate rows past the data. So everything that a model knows about the future goes into the covariates. Our three candidates read four kinds of columns, which the function `build_covariates` stacks into one array:

- the series itself, for the candidate that conditions each week on the weeks before it (it reads the observed rows only);
- the series `52` weeks before, which is already observed for every week of a horizon shorter than a year;
- a linear trend;
- the `52` Fourier features of the yearly cycle from the univariate example.

A forecast is `13` weeks long (one quarter) in the whole notebook. We build the covariates twice: over the weeks of the data, for the backtests, and with `13` more weeks, for the forecast of the next quarter in *The stacked forecast*.

``` python
NUM_TERMS = 26  # harmonics of the yearly cycle, as in the univariate example
HORIZON = 13  # weeks in one forecast: a quarter
YEAR = 52  # weeks between a week and the same week of the year before


def build_covariates(series: Array, num_weeks: int) -> Array:
    """Stack the series, its value a year before, a linear trend and the Fourier features."""
    # Column 0: the series, with NaN in the rows past its end. Only the seasonal
    # difference model reads it, and only over the observed window.
    series_column = pad_future(series, num_weeks - series.shape[-2], value=np.nan)  # (weeks, 1)
    # Column 1: the series 52 weeks before, with NaN in the first year. The horizon is
    # shorter than a year, so every forecast row holds a value that is already observed.
    first_year = jnp.full((YEAR, 1), np.nan)  # (52, 1)
    last_year = jnp.concatenate([first_year, series[: num_weeks - YEAR]])  # (weeks, 1)
    # Column 2: the week index in units of the length of the data, so the slope is the
    # change of the level over the whole series.
    trend = (jnp.arange(num_weeks) / duration)[:, None]  # (weeks, 1)
    # Columns 3 to 54: sine and cosine pairs of the yearly cycle.
    seasonal = fourier_features(num_weeks, period=365.25 / 7, num_terms=NUM_TERMS)  # (weeks, 52)
    return jnp.concatenate([series_column, last_year, trend, seasonal], axis=-1)  # (weeks, 55)


covariates = build_covariates(data, duration)  # (469, 55)
covariates_future = build_covariates(data, duration + HORIZON)  # (482, 55)
```

## The candidates

The three candidates treat the level and the yearly pattern in three different ways. All three use Student-T noise with $`\nu`$ degrees of freedom and scale $`\sigma`$, because of the outliers. We write $`x_t`$ for the Fourier features of week $`t`$ and $`\gamma`$ for their coefficients.

**Local level.** This is the model of the univariate example, with a different prior for the step scale. The level $`\ell_t`$ is a random walk with steps of scale $`\sigma_\delta`$, and the yearly pattern is a regression on the Fourier features:

``` math
\begin{align*}
y_t &\sim \text{StudentT}(\nu, \ \beta_0 + \ell_t + \gamma^\top x_t, \ \sigma), \\
\ell_t &= \ell_{t-1} + \sigma_\delta \, z_t, \qquad z_t \sim \text{Normal}(0, 1) .
\end{align*}
```

The level follows the data wherever they go, and a forecast keeps the last level.

**Seasonal trend.** The level is a straight line in the scaled week index $`\tau_t = t / 469`$, with the same yearly regression:

``` math
y_t \sim \text{StudentT}(\nu, \ \beta_0 + \beta_1 \tau_t + \gamma^\top x_t, \ \sigma) .
```

A forecast extends the line. This is right while the growth is steady and wrong after the growth changes.

**Seasonal difference.** This candidate has no Fourier features. It starts from the value of the same week one year before, $`y_{t-52}`$, and adds a yearly growth $`g`$. With $`d_t = y_t - y_{t-52}`$ the change over one year,

``` math
y_t \sim \text{StudentT}(\nu, \ y_{t-52} + g + \phi \, (d_{t-1} - g), \ \sigma) .
```

The coefficient $`\phi`$ carries a part of last week's deviation from the growth $`g`$ to this week, so the forecast follows a recent change of the growth. The yearly pattern comes from the data of the year before and not from a smooth curve, so this model can copy a sharp holiday drop.

### Priors

The intercept, the Fourier coefficients, the degrees of freedom and the noise scale have the same prior in every candidate that has them. These four are the priors of the univariate example:

``` math
\begin{align*}
\beta_0 &\sim \text{Normal}(0, 10), \\
\gamma_j &\sim \text{Normal}(0, 0.1), \\
\nu &\sim \text{Gamma}(10, 2), \\
\sigma &\sim \text{LogNormal}(-5, 5) .
\end{align*}
```

Each candidate adds its own parameters:

``` math
\begin{align*}
\sigma_\delta &\sim \text{LogNormal}(-5, 1) && \text{(local level)}, \\
\beta_1 &\sim \text{Normal}(0, 1) && \text{(seasonal trend)}, \\
g &\sim \text{Normal}(0, 0.1) && \text{(seasonal difference)}, \\
\phi &\sim \text{Uniform}(-1, 1) && \text{(seasonal difference)} .
\end{align*}
```

The data are on the log scale, so a difference of `0.1` is a change of about $`10\%`$. The prior on $`\gamma_j`$ therefore lets each Fourier term move the series by about $`10\%`$, and the prior on $`g`$ puts the yearly growth within about $`\pm 20\%`$. The prior on $`\beta_1`$ allows the level to change by a factor of $`e^{\pm 2}`$ over the whole series, which is far more than the data show. The prior of the noise scale $`\sigma`$ is normal on the log scale with a standard deviation of `5`, so it covers many orders of magnitude and leaves the scale to the data. The prior of the step scale $`\sigma_\delta`$ is tighter: it puts a weekly step of the level between about $`0.1\%`$ and $`5\%`$. The figure shows the three priors that are not a normal or a uniform distribution, the two scales on the log scale.

``` python
fig, axes = plt.subplots(ncols=3, figsize=(12, 3.5), layout="constrained")
pz.Normal(-5.0, 1.0).plot_pdf(ax=axes[0], color="C0", legend=None)
axes[0].set(title=r"$\log \sigma_\delta \sim \text{Normal}(-5, 1)$")
pz.Normal(-5.0, 5.0).plot_pdf(ax=axes[1], color="C1", legend=None)
axes[1].set(title=r"$\log \sigma \sim \text{Normal}(-5, 5)$")
pz.Gamma(10.0, 2.0).plot_pdf(ax=axes[2], color="C2", legend=None)
axes[2].set(title=r"$\nu \sim \text{Gamma}(10, 2)$")

for ax in axes:
    ax.lines[0].remove()  # the zero line of preliz is gray, like the background

fig.suptitle("Priors of the two scales and of the degrees of freedom", fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-5-output-1.png)

The prior of $`\log \sigma`$ has most of its mass between `-15` and `5`, so the noise scale can be anything from a millionth of a log unit to more than a hundred. The prior of $`\log \sigma_\delta`$ has most of its mass between `-7` and `-3`, which is a step scale between `0.001` and `0.05`. The degrees of freedom are mostly between `2.5` and `9`, which gives tails that are clearly heavier than those of a normal distribution.

### Model functions

Each candidate is one model function. Three points about the code:

- The local level and the seasonal trend end with [`predict`](../../reference/models.predict.md), which registers the likelihood of the training weeks at the site `obs` and the forecast at the sites `obs_future` and [forecast](../../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast).
- The seasonal difference is a recursion on the observed series, which is the job of [`ssoe`](../../reference/models.ssoe.md). The recursion keeps the yearly change of the last week. The first year has no value of the year before: these rows keep the growth $`g`$ as their change, and a mask takes them out of the likelihood. A model with [ssoe](../../reference/models.ssoe.md#numpyro_forecast.models.ssoe) writes its own sites. The line with `obs_future` gives the forecast distribution of each step, observed at the sampled path. It adds no randomness, and it is what lets the package compute the log score of this model in *The backtest*.
- The local level differs from the univariate example in two points, because we fit with NUTS and the example fits with a variational guide. First, the example gives the step scale the prior $`\text{LogNormal}(-20, 5)`$, which also allows a level that does not move at all. Our prior keeps the step scale away from zero. Second, the example wraps the steps in a `LocScaleReparam` with a centering that the variational fit learns. With NUTS the centering is one more quantity to sample, so our model fixes it: it samples the standard normal $`z_t`$ and multiplies it by $`\sigma_\delta`$.

``` python
def local_level(covariates: Array, data: Array | None = None) -> None:
    """Random-walk level and Fourier regression with Student-T observations."""
    h = Horizon.from_data(covariates, data)
    seasonal = covariates[..., 3:]  # (weeks, 52)

    bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    gamma = numpyro.sample("gamma", dist.Normal(0.0, 0.1).expand([2 * NUM_TERMS]).to_event(1))
    step_scale = numpyro.sample("step_scale", dist.LogNormal(-5.0, 1.0))
    nu = numpyro.sample("nu", dist.Gamma(10.0, 2.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-5.0, 5.0))

    step = innovations(h, "step", dist.Normal(0.0, 1.0))  # (weeks, 1): the z_t
    level = step_scale * jnp.cumsum(step, axis=-2)  # (weeks, 1)
    regression = (gamma * seasonal).sum(axis=-1, keepdims=True)  # (weeks, 1)

    predict(h, dist.StudentT(df=nu, loc=0.0, scale=sigma), bias + level + regression)


def seasonal_trend(covariates: Array, data: Array | None = None) -> None:
    """Linear trend and Fourier regression with Student-T observations."""
    h = Horizon.from_data(covariates, data)
    trend, seasonal = covariates[..., 2:3], covariates[..., 3:]  # (weeks, 1), (weeks, 52)

    bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 1.0))
    gamma = numpyro.sample("gamma", dist.Normal(0.0, 0.1).expand([2 * NUM_TERMS]).to_event(1))
    nu = numpyro.sample("nu", dist.Gamma(10.0, 2.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-5.0, 5.0))

    regression = (gamma * seasonal).sum(axis=-1, keepdims=True)  # (weeks, 1)

    predict(h, dist.StudentT(df=nu, loc=0.0, scale=sigma), bias + slope * trend + regression)


def seasonal_difference(covariates: Array, data: Array | None = None) -> None:
    """Start from the same week of the year before, add a growth and AR(1) yearly changes."""
    h = Horizon.from_data(covariates, data)
    y = covariates[..., : h.t_obs, :1]  # (t_obs, 1): the observed window of the series
    last_year = covariates[..., 1:2]  # (weeks, 1): the series 52 weeks before
    known = ~jnp.isnan(last_year)  # (weeks, 1): False in the first year

    growth = numpyro.sample("growth", dist.Normal(0.0, 0.1))
    phi = numpyro.sample("phi", dist.Uniform(-1.0, 1.0))
    nu = numpyro.sample("nu", dist.Gamma(10.0, 2.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-5.0, 5.0))

    def mean(change, x_t):
        last_year_t, _ = x_t
        # (1,): the value of the year before, the growth and a share phi of the last
        # deviation of the yearly change from the growth
        return last_year_t + growth + phi * (change - growth)

    def update(change, y_t, eps_t, x_t):
        last_year_t, known_t = x_t
        # (1,): the yearly change of this week; the first year has none and keeps the growth
        return jnp.where(known_t, y_t - last_year_t, growth)

    r = ssoe(
        h,
        "eps",
        y,
        jnp.broadcast_to(growth, (1,)),
        mean,
        update,
        dist.StudentT(df=nu, loc=0.0, scale=sigma),
        xs=(jnp.nan_to_num(last_year), known),
    )
    # The first year has no value of the year before: its rows do not enter the likelihood.
    obs_dist = dist.StudentT(df=nu, loc=r.mu, scale=sigma).mask(known[..., : h.t_obs, :])
    numpyro.sample("obs", obs_dist, obs=h.data)
    if h.future > 0:
        # The forecast distribution of each step given the sampled path, observed at that path.
        numpyro.sample(
            "obs_future", dist.StudentT(df=nu, loc=r.mu_future, scale=sigma), obs=r.y_future
        )
        numpyro.deterministic("forecast", r.y_future)
```

### Model graphs

Before we draw from the models, we look at their structure. `numpyro.render_model` draws a model function as a graph: each sample site is a node, an arrow goes from a site to the site that depends on it, a shaded node is observed, and a box is a plate, which repeats the sites inside it. The list next to the graph gives the distribution family of each site. We render each candidate on the whole series, which is the call of a fit: it has no forecast horizon, so the graphs show no forecast sites.

``` python
numpyro.render_model(local_level, model_args=(covariates, data), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-7-output-1.svg)

The local level has six latent sites, and each of them points to the observed site `obs`. The site `step` is the only one in a plate: the `time` plate repeats it for every week, so this candidate has one latent value per week next to its five other sites. No arrow goes from `step_scale` to `step`, because the model samples standard normal steps and multiplies them by the step scale. The node `gamma` holds the `52` Fourier coefficients.

``` python
numpyro.render_model(seasonal_trend, model_args=(covariates, data), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-8-output-1.svg)

The seasonal trend has five latent sites and no plate: the site `slope` takes the place of `step_scale` and `step`. The number of its latent values therefore does not grow with the length of the series.

``` python
numpyro.render_model(seasonal_difference, model_args=(covariates, data), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-9-output-1.svg)

The seasonal difference is the smallest candidate, with four scalar sites. It has no `gamma`, because its yearly pattern comes from the observed value of the year before, which is an input and not a site. The recursion of [ssoe](../../reference/models.ssoe.md#numpyro_forecast.models.ssoe) adds no latent site in a fit: the errors of the training weeks follow from the data and the four parameters.

The graphs show which sites each candidate has. The next step shows what the priors of these sites imply for the series.

### Prior predictive check

Before we fit, we draw the series from the priors of each candidate. For the local level and the seasonal trend this is a draw of the whole series. The seasonal difference reads the observed series, so its draw of a week is a one-week prediction from the observed weeks before it. The panels start at week `52`, the first week that has a value of the year before. Each panel uses the color of its candidate, and we use this color wherever a figure shows one line, band or panel per candidate. The bands are **highest density intervals** (HDI): the narrowest intervals that hold $`94\%`$ and $`50\%`$ of the draws.

``` python
candidates: dict[str, ForecastModel] = {
    "local level": local_level,
    "seasonal trend": seasonal_trend,
    "seasonal difference": seasonal_difference,
}
colors = dict(zip(candidates, ["C0", "C1", "C2"], strict=True))  # one color per candidate
HDI_PROBS = (0.94, 0.5)
HDI_ALPHAS = (0.2, 0.4)


def plot_bands(
    ax: plt.Axes, x: np.ndarray, draws: Array | np.ndarray, *, color: str, label: str
) -> None:
    """Shade the HDI bands of ``draws``, shape ``(sample, time)``, over ``x``."""
    for prob, alpha in zip(HDI_PROBS, HDI_ALPHAS, strict=True):
        hdi = az.hdi(np.asarray(draws).T, prob=prob)  # (time, 2)
        band_label = rf"{label} ${100 * prob:.0f}\%$ HDI"
        ax.fill_between(x, hdi[:, 0], hdi[:, 1], color=color, alpha=alpha, label=band_label)


fig, axes = plt.subplots(ncols=3, figsize=(14, 4.5), sharey=True, layout="constrained")

for ax, (name, model) in zip(axes, candidates.items(), strict=True):
    rng_key, rng_subkey = random.split(rng_key)
    prior_predictive = Predictive(model, num_samples=1_000, return_sites=["obs"])
    prior_obs = prior_predictive(rng_subkey, covariates)["obs"][:, YEAR:, 0]  # (1_000, weeks - 52)
    plot_bands(ax, time[YEAR:], prior_obs, color=colors[name], label="prior")
    ax.plot(time[YEAR:], np.asarray(data[YEAR:, 0]), color="black", lw=1, label="observed")
    ax.set(title=name, xlabel="week")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=3)
axes[0].set(ylabel="log(# rides)")
fig.suptitle("Prior predictive check", fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-10-output-1.png)

The priors allow far more than the data show. The $`94\%`$ bands of the local level and the seasonal trend go from about `-25` to `25`, and the observed series is an almost flat line near `14.6` inside them. Two priors make these bands: the intercept $`\beta_0`$, with its standard deviation of `10`, and the long right tail of the noise scale $`\sigma`$. The seasonal difference has no intercept, and each of its predictions starts from the value of the year before. Its $`50\%`$ band is therefore too narrow to see behind the observed series, and its $`94\%`$ band, from about `0` to `30`, comes from the tail of $`\sigma`$ alone. So the priors rule out nothing that the series could do, and the data decide the fits.

## One fit of each candidate

Before we fit each candidate many times in a backtest, we fit it once on the whole series and check the sampler. We use NUTS with `500` warmup steps. This check runs `4` chains of `400` draws, so that we can compare the chains. The function `run_nuts` returns the `MCMC` object, which holds the draws and the divergent transitions, and `largest_r_hat` reduces a fit to one number: the largest $`\hat{R}`$ over all the sites of the model. We keep these three fits: *The stacked forecast* uses them for the forecast of the next quarter.

We check each fit with `az.plot_trace_dist`, which the function `plot_fit` calls on the four scalar sites of a candidate (the Fourier coefficients and the weekly steps are vectors and would need one row per entry). Each row is one site: the left panel shows the posterior density of each chain, the right panel shows the draws of each chain in order, and the line style tells the chains apart. The title gives the number of divergent transitions, the largest $`\hat{R}`$ over all the sites, the smallest effective sample size (ESS) of the four sites that are shown and the wall time of the fit. We start with the local level.

``` python
def run_nuts(
    rng_key: Array,
    model: ForecastModel,
    data: Array,
    covariates: Array,
    *,
    num_chains: int,
    num_samples: int,
) -> MCMC:
    """Run NUTS with 500 warmup steps and ``num_samples`` draws per chain."""
    mcmc = MCMC(
        NUTS(model),
        num_warmup=500,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=False,
    )
    mcmc.run(rng_key, covariates, data)
    return mcmc


def largest_r_hat(mcmc: MCMC) -> float:
    """Return the largest split R-hat over all the sites of a fit."""
    by_chain = mcmc.get_samples(group_by_chain=True)  # site -> (chain, draw, *site shape)
    return max(float(np.max(split_gelman_rubin(value))) for value in by_chain.values())


full_fits: dict[str, MCMC] = {}
fit_seconds: dict[str, float] = {}

for name, model in candidates.items():
    rng_key, rng_subkey = random.split(rng_key)
    start_seconds = perf_counter()
    full_fits[name] = run_nuts(rng_subkey, model, data, covariates, num_chains=4, num_samples=400)
    jax.block_until_ready(full_fits[name].get_samples())
    fit_seconds[name] = perf_counter() - start_seconds

# the scalar sites of each candidate: its own two, then the two of the noise
scalar_sites = {
    "local level": ["bias", "step_scale", "nu", "sigma"],
    "seasonal trend": ["bias", "slope", "nu", "sigma"],
    "seasonal difference": ["growth", "phi", "nu", "sigma"],
}


def plot_fit(name: str) -> None:
    """Plot the densities and the traces of the scalar sites of the full fit of ``name``."""
    mcmc = full_fits[name]
    tree = az.from_numpyro(mcmc)
    divergences = int(tree["sample_stats"]["diverging"].sum())
    ess = az.ess(tree, var_names=scalar_sites[name])  # bulk effective sample size per site
    smallest_ess = min(float(value) for value in ess.data_vars.values())
    pc = az.plot_trace_dist(
        tree,
        var_names=scalar_sites[name],
        color=[colors[name]] * len(scalar_sites[name]),  # every row in the color of the candidate
        figure_kwargs={"figsize": (12, 8)},
    )
    pc.viz["figure"].item().suptitle(
        f"{name}: {divergences} divergences, largest $\\hat{{R}}$ {largest_r_hat(mcmc):.2f}, "
        f"smallest ESS {smallest_ess:,.0f} of {mcmc.num_chains * mcmc.num_samples:,}, "
        f"{fit_seconds[name]:.0f} s",
        fontweight="bold",
    )


plot_fit("local level")
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-11-output-1.png)

The fit of the local level is sound. It has no divergent transition, the densities of the four chains lie on top of each other for every site, and no trace drifts or stays in one place. The largest $`\hat{R}`$ over all sites is `1.01`. The smallest effective sample size of the four sites is `542` of `1,600` draws, which is enough for the means and the intervals that we use. The four chains took `10` s.

The posterior also says how this candidate reads the series. The step scale is near `0.004`, so the level moves by about $`0.4\%`$ per week. The degrees of freedom are near `1.4`, below most of the mass of their prior, so the noise has very heavy tails. The next figure shows the same check for the seasonal trend.

``` python
plot_fit("seasonal trend")
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-12-output-1.png)

The seasonal trend also mixes well: no divergent transition, a largest $`\hat{R}`$ of `1.01` and a smallest effective sample size of `747`. The fit took `1` s, because this candidate has no latent value per week.

The slope is near `0.09`, a growth of about $`9\%`$ over the whole series. The noise scale is near `0.053`, more than three times that of the local level (`0.016`): a straight line explains less of the series than a level that moves, and the noise takes the rest. The last figure shows the seasonal difference.

``` python
plot_fit("seasonal difference")
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-13-output-1.png)

The seasonal difference is the third sound fit: no divergent transition, a largest $`\hat{R}`$ of `1.01`, a smallest effective sample size of `895` and a fit time of `1` s. The yearly growth $`g`$ is near `0.013`, about $`1.3\%`$ per year. The coefficient $`\phi`$ is near `0.5`: about half of last week's deviation from the growth carries over to this week.

All three fits are sound, so we can now fit each candidate on many shorter windows.

## The backtest

Now we run the backtest that gives stacking its cells. [`backtest`](../../reference/evaluate.backtest.md) moves a forecast origin over the series. At each origin it fits the model on the weeks before the origin and forecasts the `13` weeks after it. We set it up as follows:

- **Windows.** The training window expands: it starts with the first `208` weeks (four years) and grows by `13` weeks at each step. The test blocks are `13` weeks long and do not overlap, so every realized value is one cell and counts once. We do not start earlier, because the seasonal trend has `54` regression coefficients and needs the data. A later start makes a poor fit less likely and does not exclude it, so we check every fit.
- **Fit.** `make_nuts_fit` returns the `fit_fn` of the backtest. It runs two chains of `400` draws on the training window and returns the `800` posterior draws, which the backtest hands to `forecast_fn` and also uses for the log densities. It appends the largest $`\hat{R}`$ of the fit to a list, so that we can check all the fits afterwards. We use two chains and not one, because the CRPS terms of the next section compare the first half of the draws with the second half, and the two halves are independent when each of them is one chain.
- **Forecast.** `forecast_fn` draws the forecast of the test block from that posterior with [`forecast`](../../reference/predictive.forecast.md).
- **What the backtest stores.** `keep_predictions=True` keeps the forecast draws and the realized values of each window, which the CRPS needs. `log_density=True` adds the log density of each realized value under the forecast distribution, which the log score needs. The forecast density of a model has no closed form, so the backtest estimates it: for each posterior draw of the fit it simulates one path over the horizon, and it averages the density of the realized value over the paths (see [`forecast_log_density`](../../reference/predictive.forecast_log_density.md)). It also stores the effective sample size of each average, which we check in *Weights from log densities*.

All three candidates get the same key and the same windows. [`stacking_cells`](../../reference/stacking.stacking_cells.md) then stacks the three results along a last axis, one entry per candidate. It raises an error if the candidates did not score the same test blocks.

``` python
NUM_DRAWS = 800  # posterior draws of one backtest fit: two chains of 400


def make_nuts_fit(r_hats: list[float]) -> FitFn:
    """Return a ``fit_fn`` that appends the largest R-hat of each fit to ``r_hats``."""

    def nuts_fit(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        """Fit ``model`` on one training window and return the posterior draws."""
        mcmc = run_nuts(
            rng_key, model, train_data, train_covariates, num_chains=2, num_samples=NUM_DRAWS // 2
        )
        r_hats.append(largest_r_hat(mcmc))
        return mcmc.get_samples()  # the two chains, one after the other along the sample axis

    return nuts_fit


def forecast_fn(
    rng_key: Array,
    model: ForecastModel,
    train_data: Array,
    train_covariates: Array,
    full_covariates: Array,
    num_samples: int,
    *,
    fit: dict[str, Array],
    batch_size: int | None = None,
) -> Array | np.ndarray:
    """Forecast the test block from the posterior draws of the fit."""
    return forecast(rng_key, model, fit, train_data, full_covariates, batch_size=batch_size)


def run_backtest(rng_key: Array, model: ForecastModel, fit_fn: FitFn) -> list[BacktestResult]:
    """Backtest ``model`` on expanding windows with test blocks that do not overlap."""
    return backtest(
        rng_key,
        lambda: model,
        data,
        covariates,
        fit_fn=fit_fn,
        forecast_fn=forecast_fn,
        min_train_window=4 * YEAR,
        test_window=HORIZON,
        stride=HORIZON,  # the test blocks do not overlap
        num_samples=NUM_DRAWS,
        keep_predictions=True,  # the forecast draws, for the CRPS
        log_density=True,  # the log density of each realized value, for the log score
    )


rng_key, backtest_key = random.split(rng_key)
fit_r_hats: dict[str, list[float]] = {name: [] for name in candidates}
results = {
    name: run_backtest(backtest_key, model, make_nuts_fit(fit_r_hats[name]))
    for name, model in candidates.items()
}
cells = stacking_cells(results)
num_windows = cells.truth.shape[0]
# the backtests kept both, so the cells hold the draws and the log densities
assert cells.draws is not None and cells.log_density is not None
assert cells.draws.shape == (NUM_DRAWS, num_windows, HORIZON, 1, len(candidates))
assert cells.log_density.shape == (num_windows, HORIZON, 1, len(candidates))
```

The cells have one axis per thing that varies: the draws have shape `(sample, window, step, 1, model)`, and the log densities have the same shape without the sample axis. The first use of the cells is a look at the candidates one by one. For the CRPS we use the two functions that the next section explains: [`mixture_crps_terms`](../../reference/stacking.mixture_crps_terms.md) reduces the draws to two arrays, and [`mixture_crps`](../../reference/stacking.mixture_crps.md) gives the CRPS of any weights from them. A weight vector with a one for a single candidate gives the CRPS of that candidate. The figure shows the mean CRPS of each candidate in each test window. Its legend also gives the largest $`\hat{R}`$ of each candidate over all the fits of the backtest.

``` python
# a: (window, step, 1, K), b: (window, step, 1, K, K)
a, b = mixture_crps_terms(cells.draws, cells.truth)
one_hot = jnp.eye(len(candidates))  # row k puts all the weight on candidate k
window_axes = (1, 2)  # step, obs: the cell axes of one window


def window_crps(weights: Array) -> np.ndarray:
    """Mean CRPS of the mixture with ``weights`` in each window, shape ``(window,)``."""
    return np.asarray(mixture_crps(a, b, weights).mean(axis=window_axes))


single_crps = {name: window_crps(one_hot[k]) for k, name in enumerate(candidates)}
split_weeks = np.array([r.t1 for r in results["local level"]])  # first week of each test block
fig, ax = plt.subplots(figsize=(12, 5))

for name, crps in single_crps.items():
    label = (
        f"{name}: mean {crps.mean():.4f}\n"
        f"largest $\\hat{{R}}$ of its {len(fit_r_hats[name])} fits: {max(fit_r_hats[name]):.2f}"
    )
    ax.plot(split_weeks, crps, "o-", color=colors[name], label=label)

ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title=f"CRPS of the candidates in the {num_windows} test windows of {HORIZON} weeks",
    xlabel="first week of the test window",
    ylabel="CRPS",
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-15-output-1.png)

The fits of the backtest are sound: the largest $`\hat{R}`$ over the `20` fits is `1.03` for the local level, `1.02` for the seasonal trend and `1.01` for the seasonal difference.

The local level has the lowest mean CRPS, `0.0265`, against `0.0514` for the seasonal trend and `0.0382` for the seasonal difference. The order changes over time:

- **Local level.** It is the best or close to the best candidate in most windows.
- **Seasonal trend.** Up to about week `260` its curve stays close to the curve of the local level. After that the growth of the series stops, the straight line keeps rising, and this candidate is the worst in most windows.
- **Seasonal difference.** It is between the other two in most windows. It is the best in the windows that start at weeks `221`, `390` and `403`, and it has its two worst scores, above `0.08`, in the windows that start at weeks `312` and `455`.

So no candidate is the best everywhere, and one of them gets worse in the second half of the series. Stacking has to turn such a record into weights.

## Weights from forecast draws

The first way to learn the weights uses only the forecast draws. For draws $`X_k`$ of candidate $`k`$ and the realized value $`y`$ of one cell, the CRPS of the mixture with weights $`w`$ is

``` math
\text{CRPS}(w) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k, l} w_k w_l B_{kl},
\qquad a_k = \mathbb{E}|X_k - y|, \quad B_{kl} = \mathbb{E}|X_k - X_l| .
```

The term $`a_k`$ is the mean absolute error of candidate $`k`$, and $`B_{kl}`$ is the mean distance between a draw of candidate $`k`$ and a draw of candidate $`l`$. [mixture_crps_terms](../../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms) estimates $`B_{kl}`$ from pairs with one draw from each half of the sample axis, which is why the backtest fits two chains. The second sum rewards a mixture of candidates that disagree: for such a mixture the CRPS is lower than the weighted mean of the single scores. This is where a gain of stacking comes from.

The arrays `a` and `b` that [mixture_crps_terms](../../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms) returned hold $`a_k`$ and $`B_{kl}`$ for every cell. The CRPS is linear in them, so the mean CRPS over a set of cells needs only their mean over these cells. [`crps_stacking_weights`](../../reference/stacking.crps_stacking_weights.md) takes the two means and returns the weights with the lowest mean CRPS, together with a `gap` that is below its tolerance when the solver is done.

We learn the weights on the first half of the windows and keep the second half to score them.

``` python
num_fit = num_windows // 2
fit_windows, held_out = slice(0, num_fit), slice(num_fit, None)
cell_axes = (0, 1, 2)  # window, step, obs

crps_solution = crps_stacking_weights(
    a[fit_windows].mean(axis=cell_axes), b[fit_windows].mean(axis=cell_axes)
)
crps_weights = crps_solution.weights  # (K,)
equal_weights = jnp.full_like(crps_weights, 1 / len(candidates))
assert float(crps_solution.gap) <= 1e-6


def plot_weights(ax: plt.Axes, weights: dict[str, Array]) -> None:
    """Draw one group of bars per weight vector, one bar per candidate."""
    width = 0.8 / len(weights)

    for i, (label, w) in enumerate(weights.items()):
        positions = np.arange(len(candidates)) + (i - (len(weights) - 1) / 2) * width
        bars = ax.bar(positions, np.asarray(w), width=width, label=label, color=f"C{i + 3}")
        ax.bar_label(bars, fmt="%.2f", fontsize=12)

    ax.set(xticks=np.arange(len(candidates)), xticklabels=list(candidates), ylabel="weight")


fit_crps = {name: crps[fit_windows].mean() for name, crps in single_crps.items()}
fig, ax = plt.subplots(figsize=(10, 4.5))
plot_weights(ax, {"CRPS stacking": crps_weights})
ax.set(
    title=f"CRPS stacking weights from the first {num_fit} windows",
    xticklabels=[f"{name}\nfit-window CRPS {crps:.4f}" for name, crps in fit_crps.items()],
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-16-output-1.png)

The local level gets almost all of the weight, `0.95`. The seasonal difference gets `0.05` and the seasonal trend `0.00`. The labels show the CRPS of each candidate in the fit windows: the local level has `0.0232`, far below the `0.0385` of the seasonal trend and the `0.0387` of the seasonal difference. The two weaker candidates have almost the same score, and only one of them gets weight. The weights do not rank the candidates one by one. A candidate gets weight when its forecasts differ from those of the best candidate in a way that lowers the CRPS of the mixture, which is what the second term measures.

The fit windows are also the windows that produced these weights, so their scores say little about the future. We therefore score on the held-out half. We compare five forecasts there: the three candidates alone, the mixture with equal weights, and the stacked mixture.

A mean over `10` windows is uncertain, and we show this with a **window bootstrap**. It gives every window a random weight and computes the weighted mean of the window scores. We do this `1,000` times, and each result is one **replicate** of the mean. The window is the unit that we resample, and not the cell, because the `13` cells of one window come from one forecast and are not independent. We draw the window weights from a flat Dirichlet distribution (the Bayesian bootstrap).

The replicates show somewhat less uncertainty than there is, for two reasons:

- With $`n`$ windows, the standard deviation of the replicates is $`\sqrt{(n - 1) / (n + 1)}`$ times the usual standard error of the mean. For $`n = 10`$ this factor is `0.90`. A $`94\%`$ interval from `10` values also needs a wider quantile, `2.15` from a Student-T distribution with `9` degrees of freedom in place of `1.88` from a normal distribution. The $`94\%`$ interval of the replicates is therefore about `0.79` times as wide as the usual interval.
- The bootstrap treats the windows as exchangeable (their order does not matter), and ours follow each other in time. If the scores of windows that are next to each other are positively correlated, the mean is less certain than the replicates show.

The function `plot_window_bootstrap` shows the replicates as a forest plot. Each row is one forecast: the point is the mean of its replicates, the thick line is their $`50\%`$ HDI and the thin line is their $`94\%`$ HDI. The label of a row gives the mean of the window scores and, in brackets, the $`94\%`$ HDI of the replicates. The first figure shows the mean CRPS of the five forecasts.

``` python
NUM_BOOTSTRAP = 1_000
rng_key, rng_subkey = random.split(rng_key)
# (NUM_BOOTSTRAP, 10): each row gives ten windows weights that sum to one
window_weights = random.dirichlet(rng_subkey, jnp.ones(num_fit), (NUM_BOOTSTRAP,))
# the two halves have ten windows each, so the same weights serve both
assert num_windows - num_fit == num_fit
# the color of each forecast in the forest plots: the candidates keep theirs
score_colors = colors | {"equal weights": "black", "CRPS stacking": "C3"}


def plot_window_bootstrap(
    values: dict[str, np.ndarray], row_colors: list[str], *, fmt: str, title: str, xlabel: str
) -> plt.Axes:
    """Forest plot of the bootstrap replicates of the mean over windows of each entry."""
    # (1, NUM_BOOTSTRAP, 10): ArviZ expects a chain axis before the draw axis
    weights = np.asarray(window_weights)[None]
    replicates = {}

    for name, value in values.items():
        means = weights @ value  # (1, NUM_BOOTSTRAP): one weighted mean per replicate
        low, high = az.hdi(means[0], prob=0.94)
        # the label has the plain mean over the windows, which has no bootstrap noise
        replicates[f"{name}\n{value.mean():{fmt}} [{low:{fmt}}, {high:{fmt}}]"] = means

    pc = az.plot_forest(
        az.from_dict({"posterior": replicates}),
        combined=True,
        point_estimate="mean",
        ci_kind="hdi",
        ci_probs=(0.5, 0.94),
        aes={"color": ["__variable__"]},
        color=row_colors,
        figure_kwargs={"figsize": (11, 1 + 0.9 * len(values))},
    )
    fig = pc.viz["figure"].item()
    fig.suptitle(title, fontweight="bold")
    fig.axes[0].set_xticks([])  # the panel with the row labels needs no tick
    ax = fig.axes[-1]  # the panel with the intervals
    ax.set(xlabel=xlabel)
    return ax


held_out_crps = {name: crps[held_out] for name, crps in single_crps.items()} | {
    "equal weights": window_crps(equal_weights)[held_out],
    "CRPS stacking": window_crps(crps_weights)[held_out],
}
plot_window_bootstrap(
    held_out_crps,
    [score_colors[name] for name in held_out_crps],
    fmt=".4f",
    title=f"Mean CRPS in the last {num_windows - num_fit} windows (lower is better)",
    xlabel="CRPS",
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-17-output-1.png)

The stacked forecast has the lowest mean CRPS of the five, `0.0294`, and the local level follows at `0.0299`. Equal weights (`0.0363`) and the seasonal difference (`0.0376`) come next, and the seasonal trend is the worst by far, at `0.0643`. Its $`94\%`$ HDI, from `0.0568` to `0.0720`, is the only one that does not overlap the $`94\%`$ HDI of the stacked forecast, which goes from `0.0239` to `0.0353`.

The other intervals overlap, so this figure alone cannot say that stacking is better than the local level or than equal weights. A large part of the width of each interval is common to all five forecasts: a window that is hard to forecast is hard for each of them, and it moves the five means together. We therefore compare two forecasts inside each window. The **gain** of the stacked forecast over another forecast is the difference of their CRPS values in the same window, positive where stacking is better. The next figure shows the same bootstrap for the mean gain over each of the four other forecasts, with a vertical line at zero.

``` python
crps_gains = {
    f"over {name}": crps - held_out_crps["CRPS stacking"]  # (window,): positive if stacking wins
    for name, crps in held_out_crps.items()
    if name != "CRPS stacking"
}
ax = plot_window_bootstrap(
    crps_gains,
    [score_colors[name] for name in held_out_crps if name != "CRPS stacking"],
    fmt=".4f",
    title="Gain of CRPS stacking over each forecast, paired by window",
    xlabel="difference of CRPS (positive: stacking is better)",
)
ax.axvline(0.0, color="black", lw=1);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-18-output-1.png)

Paired by window, every mean gain is positive:

- **Over the local level:** `0.0005`, with a $`94\%`$ HDI from `0.0002` to `0.0009`. The gain is small, and only the pairing shows it: the means of the two forecasts differ by much less than the width of their own intervals.
- **Over the seasonal trend:** `0.0350` (`0.0315` to `0.0388`).
- **Over the seasonal difference:** `0.0083` (`0.0002` to `0.0168`). This interval is the widest.
- **Over equal weights:** `0.0069` (`0.0038` to `0.0098`).

The gains over the seasonal trend and over equal weights are clear: their intervals are well above zero. The gains over the local level and over the seasonal difference are not settled. Their intervals start just above zero, and the intervals are somewhat too narrow, for the two reasons above.

The weights did two things. They kept the seasonal trend out of the mixture: this candidate is the worst by far in the held-out windows, and equal weights give it a third. And the small weight of the seasonal difference gave a small gain over the best single candidate in these windows.

## Weights from log densities

The second way to learn the weights uses the log densities. With $`L_{ck}`$ the log density of the realized value of cell $`c`$ under candidate $`k`$, the log score of the mixture at that cell is $`\log \sum_k w_k \exp L_{ck}`$, and [`stacking_weights`](../../reference/stacking.stacking_weights.md) returns the weights with the highest mean over the cells. This is the stacking of Yao et al. (2018), with the cells of a backtest in the place of leave-one-out predictions.

The log score looks at other things than the CRPS. It rewards a forecast that puts a high density at the realized value, and it punishes hard a forecast that calls a realized value almost impossible. The CRPS only measures distances.

The log densities are estimates, as *The backtest* explains, so we first check them. The estimate of a cell averages over the `800` simulated paths, and its effective sample size says how many of these paths carry the average. A value near `800` means that all paths count. A value of a few paths means that the estimate is noisy and too low, which happens when the future paths of a model spread far more than its observation noise.

``` python
ess = cells.log_density_ess  # (window, step, 1, K)
steps = np.arange(1, HORIZON + 1)
fig, ax = plt.subplots(figsize=(12, 5))

for k, name in enumerate(candidates):
    weak = float((ess[..., k] < 5).mean())
    label = rf"{name}: ${100 * weak:.1f}\%$ of the cells below 5"
    ax.plot(steps, np.median(ess[..., 0, k], axis=0), "o-", color=colors[name], label=label)

ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title=f"Effective sample size of the density estimates (of {NUM_DRAWS} paths)",
    xlabel="forecast step (weeks ahead)",
    ylabel="median over the windows",
    ylim=(0, NUM_DRAWS),
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-19-output-1.png)

The estimates rest on many paths. The median effective sample size is about `450` or more of `800` at every forecast step for every candidate, and the share of the cells below `5` rounds to $`0.0\%`$ for all three. The local level has the lowest values at the late steps, where its simulated level has spread the most. The seasonal trend has no latent path over the horizon and stays between about `580` and `670` at all steps. When a candidate has many cells with a low effective sample size, the fix is more paths. Its `fit_fn` must then return the posterior with each draw repeated `r` times (`jnp.repeat(value, r, axis=0)` on the draws `value` of every site), and each copy gets its own path. Its `forecast_fn` must forecast from every `r`-th row (`value[::r]`), so that the forecast keeps its number of draws. No candidate needs this here. Cells with a low value must stay in the score, because they are the cells where the model does badly.

The estimates are good enough to learn from. We now solve for the log-score weights on the fit windows and plot them next to the CRPS weights.

``` python
log_solution = stacking_weights(cells.log_density[fit_windows])
log_weights = log_solution.weights  # (K,)
assert float(log_solution.gap) <= 2e-6

fig, ax = plt.subplots(figsize=(11, 4.5))
plot_weights(ax, {"CRPS stacking": crps_weights, "log-score stacking": log_weights})
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(title=f"Stacking weights from the first {num_fit} windows, by the two scores");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-20-output-1.png)

The two scores agree. The log score gives the local level `0.96`, the seasonal difference `0.04` and the seasonal trend `0.00`, each within `0.01` of the CRPS weight. We score both weight vectors on the held-out windows with [`log_score`](../../reference/stacking.log_score.md), next to the single candidates and equal weights. The first figure shows the bootstrap of the mean log score of the six forecasts.

``` python
def window_log_score(weights: Array) -> np.ndarray:
    """Mean log score of the mixture with ``weights`` in each held-out window."""
    return np.asarray(log_score(cells.log_density[held_out], weights).mean(axis=window_axes))


held_out_log = {name: window_log_score(one_hot[k]) for k, name in enumerate(candidates)} | {
    "equal weights": window_log_score(equal_weights),
    "CRPS stacking": window_log_score(crps_weights),
    "log-score stacking": window_log_score(log_weights),
}
score_colors["log-score stacking"] = "C4"
plot_window_bootstrap(
    held_out_log,
    [score_colors[name] for name in held_out_log],
    fmt=".3f",
    title=f"Mean log score in the last {num_windows - num_fit} windows (higher is better)",
    xlabel="nats per cell",
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-21-output-1.png)

The log score orders the forecasts as the CRPS does. The two stacked forecasts are the best, with `1.675` nats per cell for the CRPS weights and `1.672` for the log-score weights. The local level follows at `1.638`, then equal weights at `1.403` and the seasonal difference at `1.294`. The seasonal trend is again the worst by far, at `0.504`. After the growth stops, the realized values fall in the tail of the forecasts of this candidate, and the log score punishes that harder than the CRPS does.

The intervals of the best forecasts overlap here as well, so the next figure shows the gain of log-score stacking over each of the five other forecasts, paired by window.

``` python
log_gains = {
    f"over {name}": held_out_log["log-score stacking"] - score  # (window,)
    for name, score in held_out_log.items()
    if name != "log-score stacking"
}
ax = plot_window_bootstrap(
    log_gains,
    [score_colors[name] for name in held_out_log if name != "log-score stacking"],
    fmt=".3f",
    title="Gain of log-score stacking over each forecast, paired by window",
    xlabel="difference of log score in nats per cell (positive: stacking is better)",
)
ax.axvline(0.0, color="black", lw=1);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-22-output-1.png)

The gains agree with those of the CRPS:

- **Over the local level:** `0.034` nats per cell, with a $`94\%`$ HDI from `0.009` to `0.062`.
- **Over the seasonal trend:** `1.167` (`1.063` to `1.264`).
- **Over the seasonal difference:** `0.378` (`0.241` to `0.512`).
- **Over equal weights:** `0.269` (`0.193` to `0.344`).
- **Over CRPS stacking:** `-0.004` (`-0.007` to just below zero). This is the only negative gain: the CRPS weights score a very small amount better than the log-score weights. The two weight vectors are almost the same, and so are their scores.

Both scores therefore give the same result: stacking is much better than equal weights, and a little better than the best single candidate in these windows. The gain over the local level is again uncertain, because its interval starts close to zero. The gain over the seasonal difference, which the CRPS left open, is clear under the log score. The weights depend little on the score that we use to learn them. They may depend more on the windows, which is the next question.

## How uncertain the weights are

The weights come from only `10` windows, so we ask how much they depend on which windows we had. The window bootstrap answers this question as well. Each replicate now gives the `10` fit windows the random weights of one Dirichlet draw and solves for the stacking weights again. Both solvers work under `jax.vmap`, so all replicates run in one call:

- For the CRPS, the objective is linear in the terms. We average them over the cells of each window once, and each replicate is a weighted mean of the `10` window means.
- The log-score solver takes weights for the cells through `cell_weights`. One weight per window has shape `(window, 1, 1)`.

The figure shows the replicates as a forest plot with one row per candidate and one line per score. The point is again the mean of the replicates. The label of a row gives the $`94\%`$ HDI of the weight under each score.

``` python
a_window = a[fit_windows].mean(axis=window_axes)  # (num_fit, K)
b_window = b[fit_windows].mean(axis=window_axes)  # (num_fit, K, K)
crps_bootstrap = jax.vmap(
    lambda pi: crps_stacking_weights(
        jnp.tensordot(pi, a_window, 1), jnp.tensordot(pi, b_window, 1)
    )
)(window_weights).weights  # (NUM_BOOTSTRAP, K)

fit_log_density = jnp.asarray(cells.log_density[fit_windows])  # (num_fit, step, 1, K)
log_bootstrap = jax.vmap(
    lambda pi: stacking_weights(fit_log_density, cell_weights=pi[:, None, None])
)(window_weights).weights  # (NUM_BOOTSTRAP, K)

# (1, NUM_BOOTSTRAP, K) per score: ArviZ expects a chain axis before the draw axis
bootstraps = {
    "CRPS stacking": np.asarray(crps_bootstrap)[None],
    "log-score stacking": np.asarray(log_bootstrap)[None],
}


def weight_label(k: int) -> str:
    """Name candidate ``k`` and give the 94% HDI of its weight under each score."""
    lines = [list(candidates)[k]]

    for label, replicates in bootstraps.items():
        low, high = az.hdi(replicates[0, :, k], prob=0.94)
        lines.append(f"{label}: [{low:.2f}, {high:.2f}]")

    return "\n".join(lines)


rows = [weight_label(k) for k in range(len(candidates))]
pc = az.plot_forest(
    {
        label: az.from_dict({"posterior": {row: replicates[..., k] for k, row in enumerate(rows)}})
        for label, replicates in bootstraps.items()
    },
    combined=True,
    point_estimate="mean",
    ci_kind="hdi",
    ci_probs=(0.5, 0.94),
    color=["C3", "C4"],  # the colors of the two stacked forecasts
    figure_kwargs={"figsize": (11, 5)},
)
pc.add_legend("model", loc="outside lower center", ncols=2, title="")
fig = pc.viz["figure"].item()
fig.axes[0].set_xticks([])  # the panel with the row labels needs no tick
fig.axes[-1].set(xlabel="weight")
fig.suptitle(
    f"Window bootstrap of the weights: {NUM_BOOTSTRAP:,} replicates of the {num_fit} fit "
    r"windows, with the $50\%$ and $94\%$ HDI",
    fontweight="bold",
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-23-output-1.png)

The weights are uncertain. Each range is the $`94\%`$ HDI of the replicates:

- **Local level:** `0.79` to `1.00` for the CRPS and `0.83` to `1.00` for the log score.
- **Seasonal trend:** `0.00` to `0.06` and `0.00` to `0.12`.
- **Seasonal difference:** `0.00` to `0.19` and `0.00` to `0.12`.

So `10` windows say that the local level gets most of the weight: the $`94\%`$ HDI of its weight starts at `0.79` for the CRPS and at `0.83` for the log score. They do not say whether the other two candidates should get any weight, because both of their intervals start at zero.

The replicates pile up at the two ends of the scale, so the mean of a weight is outside of its $`50\%`$ HDI. The thick lines of the local level end at `1`, and those of the seasonal difference start at `0`. The $`50\%`$ HDI of the seasonal trend has no visible width: at least half of the replicates give this candidate a weight of zero.

The bootstrap has two more limits. It treats the fit windows as a sample of the windows to come, so it cannot show a change that comes after them. And it describes the variation between windows only, not the noise of the sampler, which gives other draws and other scores with another random key. Before we forecast with the weights, we look at the cost of the backtest itself.

## A faster backtest

Every window of a backtest costs one MCMC fit, and this cost limits the number of forecast origins that we can score. The package has an option that removes most of these fits for some models. Its idea is that the posterior of a window with a few more weeks of data is close to the posterior of the window before. **Pareto smoothed importance sampling** (PSIS) uses this: it gives each draw of the last fit a weight, the ratio of the joint density of the model on the new training window to its joint density on the window of the fit, and the weighted draws stand in for a new fit (Bürkner et al. 2020).

[`make_psis_fit`](../../reference/evaluate.make_psis_fit.md) wraps a `fit_fn` with this logic. At each window it keeps the last fit only if two guards pass, and it calls the wrapped `fit_fn` again if one of them fails:

- the Pareto $`k`$ of the weights, a diagnostic of their tail, is at most `0.7`;
- the effective sample size of the weights is at least half of the number of draws.

The option needs a posterior with the same parameters in every window, and it works best when there are few of them. Of our candidates, this is the seasonal difference, which has four parameters. The local level has one latent value per week, so its posterior changes its shape with every window, and the wrapper would fit it again at every window.

The weights can only bridge a small change of the data. So we do not repeat the backtest above, where each window adds `13` weeks. We run a backtest with a forecast origin at every week of the held-out period, which has many more windows and adds one week at a time. The function `run_weekly_backtest` runs it with a given `fit_fn` and returns the results and the wall time. We call it twice, so that we can compare the cost: first with the wrapped fit, where the list `history` receives the two diagnostics and the decision of each window, and then with the plain fit, which fits the model at every origin. The figure shows the two diagnostics of the run with reuse at each origin: the Pareto $`k`$ in the upper panel and the effective sample size of the weights in the lower panel. The dashed lines are the two guards, and a vertical line marks each new fit. The title gives the cost of both runs.

``` python
fast_name = "seasonal difference"


def run_weekly_backtest(fit_fn: FitFn) -> tuple[list[BacktestResult], float]:
    """Backtest the seasonal difference at every held-out week; return results and seconds."""
    start_seconds = perf_counter()
    weekly_results = backtest(
        backtest_key,
        lambda: candidates[fast_name],
        data,
        covariates,
        fit_fn=fit_fn,
        forecast_fn=forecast_fn,
        min_train_window=int(split_weeks[num_fit]),  # the first held-out window
        test_window=HORIZON,
        stride=1,  # a forecast origin every week
        num_samples=NUM_DRAWS,
        keep_predictions=True,
    )
    return weekly_results, perf_counter() - start_seconds


history: list[tuple[float, float, bool]] = []
reuse_r_hats: list[float] = []
# a new fit only where a guard fails; its largest R-hat goes to reuse_r_hats
weekly_results, weekly_seconds = run_weekly_backtest(
    make_psis_fit(make_nuts_fit(reuse_r_hats), history=history)
)
# the baseline: a fit at every origin; only its wall time is used
plain_results, plain_seconds = run_weekly_backtest(make_nuts_fit([]))
num_origins = len(weekly_results)

k_hat, weight_ess, refit = (np.array(values) for values in zip(*history, strict=True))
origins = np.array([r.t1 for r in weekly_results])
gaps = np.diff(origins[refit])  # weeks between two fits
fig, axes = plt.subplots(nrows=2, figsize=(12, 7), sharex=True, layout="constrained")
axes[0].plot(origins, k_hat, ".-", color=colors[fast_name])
axes[0].axhline(0.7, color="black", ls="--", label="guard")
axes[0].set(ylabel=r"Pareto $k$")
axes[1].plot(origins, weight_ess, ".-", color=colors[fast_name])
axes[1].axhline(0.5 * NUM_DRAWS, color="black", ls="--")
axes[1].set(ylabel="ESS of the weights", xlabel="forecast origin (week)")

for ax in axes:
    for i, week in enumerate(origins[refit]):
        ax.axvline(week, color="black", lw=0.8, label="new fit" if i == 0 else None)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2)
fig.suptitle(
    f"{fast_name} at {num_origins} weekly origins: {refit.sum()} fits in "
    f"{weekly_seconds:.0f} s with reuse ({plain_seconds / weekly_seconds:.1f} times faster), "
    f"{len(plain_results)} fits in {plain_seconds:.0f} s without\n"
    f"{weekly_seconds / num_origins:.1f} s per origin with reuse, "
    f"{plain_seconds / num_origins:.1f} s without\n"
    f"a new fit every {gaps.min()} to {gaps.max()} weeks, largest Pareto $k$ "
    f"{np.nanmax(k_hat):.2f}, largest $\\hat{{R}}$ of the {len(reuse_r_hats)} fits "
    f"{max(reuse_r_hats):.2f}",
    fontweight="bold",
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-24-output-1.png)

With reuse of fits, the backtest makes its `119` forecasts with `7` fits in `71` s. The plain backtest fits the model at all `119` origins and takes `142` s, so reuse makes this backtest `2.0` times faster. The gain in time is much smaller than the gain in fits, which is `17` times fewer. The cost per origin shows why: `1.2` s with a fit at every origin and `0.6` s with reuse. An origin that keeps a fit still pays for its forecast and for the importance weights, which is about half of the cost of an origin with a fit. The option gains more for a model whose fit costs much more than a forecast.

The lower panel shows when a new fit comes. The effective sample size of the weights tends to fall as weeks are added, and the model is fitted again when it is below the guard of `400`, which happens every `7` to `35` weeks. The largest Pareto $`k`$ is `0.37`, below its guard of `0.7`, so here the effective sample size alone decides. The `7` new fits are sound: their largest $`\hat{R}`$ is `1.02`.

Fewer fits help only if the forecasts stay the same, so we check them against the backtest of *The backtest*, which has a fit at every window. Every `13`th weekly origin is the origin of one of its held-out windows. [stacking_cells](../../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) selects these windows with `thin`: without it the function raises an error, because the test blocks of weekly origins overlap. The figure compares the CRPS of the two backtests in these windows.

``` python
weekly_cells = stacking_cells({fast_name: weekly_results}, thin=HORIZON)
a_weekly, b_weekly = mixture_crps_terms(weekly_cells.draws, weekly_cells.truth)
reuse_crps = np.asarray(mixture_crps(a_weekly, b_weekly, jnp.ones(1)).mean(axis=window_axes))
refit_crps = single_crps[fast_name][held_out]
assert np.array_equal(weekly_cells.truth, cells.truth[held_out])

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(split_weeks[held_out], refit_crps, "o-", color="black", label="a fit at every window")
ax.plot(split_weeks[held_out], reuse_crps, "x--", color=colors[fast_name], label="reuse of fits")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title=(
        f"{fast_name}: CRPS in the held-out windows from the two backtests\n"
        f"mean {refit_crps.mean():.4f} with a fit at every window, {reuse_crps.mean():.4f} with "
        f"reuse of fits, largest difference {np.abs(refit_crps - reuse_crps).max():.4f}"
    ),
    xlabel="first week of the test window",
    ylabel="CRPS",
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-25-output-1.png)

The two backtests agree. The mean CRPS over the `10` windows is `0.0376` with a fit at every window and `0.0377` with reuse of fits, and the largest difference in one window is `0.0006`, less than $`2\%`$ of the mean score. A window that kept an old fit forecasts as well as a window with a new fit.

The weekly backtest scores `119` forecasts of this candidate with `7` fits. Their test blocks overlap, so they are not `119` independent windows, and they add no cells for the weights of a `13`-week forecast: [stacking_cells](../../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) took every `13`th of them. The option is for a backtest with many origins that are close together, such as this one or a backtest of one-step forecasts at every week. We now go back to the weights and forecast with them.

## The stacked forecast

The last step uses the weights to draw a stacked forecast. [`stack_forecasts`](../../reference/stacking.stack_forecasts.md) draws sample paths from the mixture: it takes the forecast draws of the candidates, stacked along a last axis, and gives each sample path to one candidate, with the shares of the weights. A sample path of the stacked forecast is therefore a whole path of one candidate, and the paths stay plausible over the `13` weeks.

We first look at the forecasts that we have already scored: the held-out windows, with the CRPS weights from the fit windows. The backtest kept their draws, so we need no new fit. The test blocks follow each other without a gap, and the figure joins them along the time axis.

The draws also give a third score, the **coverage**: the share of the realized values inside an interval of the forecast. The function `central_coverage` computes it with [`eval_coverage`](../../reference/evaluate.eval_coverage.md) for the central $`50\%`$ and $`94\%`$ intervals. These intervals are close to the HDI bands of the figure, but they are not the same intervals. Here we compare the stacked forecast only with equal weights and with the local level.

``` python
def central_coverage(draws: Array | np.ndarray) -> str:
    """Coverage of the central 50% and 94% intervals of ``draws`` in the held-out windows."""
    truth = cells.truth[held_out]
    half, wide = (float(eval_coverage(draws, truth, alpha=prob)) for prob in (0.5, 0.94))
    return f"{half:.2f} and {wide:.2f}"


rng_key, stacked_key, equal_key = random.split(rng_key, 3)
held_out_draws = cells.draws[:, held_out]  # (800, held-out windows, step, 1, K)
# (800, held-out windows, step, 1): each sample path of a window comes from one candidate
stacked = stack_forecasts(stacked_key, held_out_draws, crps_weights)
equal_stacked = stack_forecasts(equal_key, held_out_draws, equal_weights)
first_week = int(split_weeks[num_fit])
held_out_weeks = np.arange(first_week, first_week + stacked.shape[1] * HORIZON)
stacked_path = np.asarray(stacked).reshape(stacked.shape[0], -1)  # (800, held-out weeks)
shown = slice(first_week - 2 * HORIZON, None)

fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
plot_bands(ax, held_out_weeks, stacked_path, color="C3", label="stacked forecast")
ax.plot(time[shown], np.asarray(data[shown, 0]), color="black", lw=1, label="observed")

for i, week in enumerate(split_weeks[held_out]):
    ax.axvline(week, color="black", lw=0.6, ls=":", label="forecast origin" if i == 0 else None)

fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4)
ax.set(
    title=(
        f"Stacked {HORIZON}-week forecasts of the held-out windows\n"
        r"coverage of the central $50\%$ and $94\%$ intervals: "
        f"{central_coverage(stacked)}\n"
        f"(equal weights {central_coverage(equal_stacked)}, "
        f"local level {central_coverage(held_out_draws[..., 0])})"
    ),
    xlabel="week",
    ylabel="log(# rides)",
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-26-output-1.png)

The stacked forecast follows the series through the held-out period, with the yearly drops, which all three candidates forecast. The values outside the wide band are mostly sharp one-week drops, such as the one near week `411`.

The coverage is close to nominal for all three forecasts. For the stacked forecast, `0.52` of the realized values are in the central $`50\%`$ interval and `0.93` are in the $`94\%`$ interval. The $`94\%`$ interval of the local level covers `0.90`, which is a little low, and the interval of equal weights covers `0.95`.

### The next quarter

We end with the forecast that we would use: the `13` weeks after the end of the data. Nothing is held out now, so we learn the weights from all the windows. Each candidate forecasts from its fit on the whole series (the fits of *One fit of each candidate*) with the covariates that extend `13` weeks past the data, and [stack_forecasts](../../reference/stacking.stack_forecasts.md#numpyro_forecast.stacking.stack_forecasts) mixes the three sets of draws.

``` python
final_weights = crps_stacking_weights(a.mean(axis=cell_axes), b.mean(axis=cell_axes)).weights
future_weeks = np.arange(duration, duration + HORIZON)
future_draws = {}

for name, model in candidates.items():
    rng_key, rng_subkey = random.split(rng_key)
    posterior = full_fits[name].get_samples()
    future_draws[name] = forecast(rng_subkey, model, posterior, data, covariates_future)

rng_key, rng_subkey = random.split(rng_key)
# (1_600, step, 1, K) -> (1_600, step, 1)
stacked_future = stack_forecasts(
    rng_subkey, jnp.stack(list(future_draws.values()), axis=-1), final_weights
)

fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
plot_bands(ax, future_weeks, stacked_future[..., 0], color="C3", label="stacked forecast")

for k, (name, draws) in enumerate(future_draws.items()):
    median = np.median(np.asarray(draws[..., 0]), axis=0)  # (step,)
    label = f"{name} median (weight {float(final_weights[k]):.2f})"
    ax.plot(future_weeks, median, color=colors[name], ls="--", label=label)

ax.plot(time[-YEAR:], np.asarray(data[-YEAR:, 0]), color="black", lw=1, label="observed")
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
ax.set(
    title=(
        f"Stacked forecast of the next {HORIZON} weeks, "
        f"with CRPS weights from all {num_windows} windows"
    ),
    xlabel="week",
    ylabel="log(# rides)",
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-27-output-1.png)

With all `20` windows the weights are `0.82` for the local level, `0.18` for the seasonal difference and `0.00` for the seasonal trend. The seasonal difference gets more weight than from the first `10` windows alone, where it had `0.05`. The medians show how the candidates differ. The seasonal trend extends the old growth and forecasts the highest values. The local level starts from the last level and forecasts the lowest values after the first week. The stacked forecast is mostly the local level, and the seasonal difference widens its upper side.

## Discussion

We combined three models of weekly ridership with weights learned from a backtest, and we scored the result on windows that the weights had not seen.

What the results say:

- **Stacking was much better than equal weights.** The mean gain on the held-out windows was `0.0069` of CRPS, with a $`94\%`$ HDI from `0.0038` to `0.0098`, and `0.269` nats per cell of log score, with a $`94\%`$ HDI from `0.193` to `0.344`.
- **Stacking was a little better than the best candidate in these windows.** The local level was the best candidate in the fit windows and in the held-out windows. The stacked forecast gained `0.0005` of CRPS and `0.034` nats per cell over it, from a weight of about `0.05` on the seasonal difference. The $`94\%`$ HDIs of these two gains, `0.0002` to `0.0009` and `0.009` to `0.062`, start just above zero and are somewhat too narrow, so `10` windows do not settle this gain.
- **Stacking left out the candidate that failed.** The seasonal trend got a weight of zero from the fit windows. It was the worst candidate in the held-out windows, where equal weights gave it a third.
- **The two scores agree.** The CRPS and the log score gave weights within `0.01` of each other and the same order of the forecasts.

On this series the stacking weights are close to the choice of one model, and the gain over that model is small. A mixture gains over its best member only when the different errors of the other members make up for their worse scores, and in the held-out windows only the seasonal difference did that, by a little. The value of stacking is that the backtest gave this answer, with no choice by hand and with no loss in the held-out scores.

The open weaknesses:

- **Few windows.** The bootstrap shows that `10` windows leave a range about `0.2` wide for the weight of the local level. The weights are not regularized, so with few windows and similar candidates they can be worse than equal weights. This is why every score above stands next to the score of equal weights.
- **One weight vector for all time.** The best weights move as windows are added: the seasonal difference got `0.05` from the first `10` windows and `0.18` from all `20`. More recent windows can count more: the CRPS solver takes any weighted mean of the terms over the windows, and [stacking_weights](../../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) takes weights for the cells.
- **The log densities are estimates.** They were reliable here, as the effective sample sizes show. For a model whose future paths spread far more than its observation noise, they are too low, and the weights then lean against that model.
- **The faster backtest works for few models.** It needs a posterior with the same parameters in every window and small steps between the windows. A model with one latent value per week, such as the local level, is fitted again at every window. For the seasonal difference it halved the time of the weekly backtest, with `17` times fewer fits.
- **The scores carry the noise of the sampler.** The window bootstrap describes the variation between windows. It does not include the variation between two runs of MCMC with different random keys.

The comparison is fair to the three candidates in what they know about the horizon. Each candidate reads only values that are known at the forecast origin:

- The local level reads the Fourier features of the future weeks, which are a function of the calendar.
- The seasonal trend reads the Fourier features and the week index.
- The seasonal difference reads the observed series before the origin and the value of the same week one year before. That value is observed at the origin, because the horizon is shorter than a year.

During a backtest the series column of the covariates also holds the realized values of the test block. The seasonal difference reads only the rows of this column before the origin, and the other two candidates do not read the column. No candidate sees a realized value of the weeks that it forecasts.

## References

- Bürkner, P.-C., Gabry, J., & Vehtari, A. (2020). [*Approximate leave-future-out cross-validation for Bayesian time series models*](https://doi.org/10.1080/00949655.2020.1783262). Journal of Statistical Computation and Simulation.
- Gneiting, T., & Raftery, A. E. (2007). [*Strictly proper scoring rules, prediction, and estimation*](https://doi.org/10.1198/016214506000001437). Journal of the American Statistical Association.
- Yao, Y., Vehtari, A., Simpson, D., & Gelman, A. (2018). [*Using stacking to average Bayesian predictive distributions*](https://doi.org/10.1214/17-BA1091). Bayesian Analysis.
