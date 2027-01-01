# Model Stacking with `numpyro_forecast`

Suppose that we have to forecast the weekly ridership of the BART train network of the San Francisco Bay Area for the next quarter. The [univariate forecasting example](forecasting_univariate.md) fits one model to this series. In practice, we can often write several reasonable models: one follows a level that moves, another one extends a trend, and a third one repeats the pattern of the year before. We do not know in advance which one forecasts best.

The usual answer is to compare the models on past data and to keep the best one. This is not trivial. The best model can change over time, because a model that extends a trend is good only while the trend lasts. In addition, when the models make different errors, a combination of them can forecast better than each one alone.

**Stacking** combines the models instead of choosing one. Let $`K`$ be the number of models, and let $`p_k(y)`$ be the density that model $`k`$ forecasts for a future value $`y`$. We give each model a weight $`w_k`$, where the weights are not negative and sum to one. The stacked forecast is the mixture

``` math
p(y) = \sum_{k=1}^{K} w_k \, p_k(y) .
```

To draw from this mixture, we choose model $`k`$ with probability $`w_k`$ and then draw from its forecast. We learn the weights from **backtests**, in which each model forecasts past weeks that it has not seen. The best weights are the ones whose mixture forecasts these weeks best.

The key references are:

- [Yao, Vehtari, Simpson and Gelman (2018)](https://doi.org/10.1214/17-BA1091) introduce stacking for Bayesian predictive distributions.
- [Gneiting and Raftery (2007)](https://doi.org/10.1198/016214506000001437) describe the two metrics that we use to compare forecast distributions.
- [Yao, Pirš, Vehtari and Gelman (2022)](https://doi.org/10.1214/21-BA1287) treat the weights as the parameters of a Bayesian model.
- [Bürkner, Gabry and Vehtari (2020)](https://doi.org/10.1080/00949655.2020.1783262) show how to reuse one fit for several windows of a backtest.

We go through the following steps:

1.  **Read Data.** We look at the series and at the patterns that a model has to capture.
2.  **Metrics: CRPS and Log Score.** We define the two metrics that measure the quality of a forecast distribution.
3.  **Covariates.** We build the inputs of the models.
4.  **Candidate Models.** We specify four candidate models and their priors.
5.  **Model Fitting.** We fit each candidate once on the whole series.
6.  **Model Diagnostics.** We check the sampler of each fit with ArviZ.
7.  **Posterior Predictive Checks.** We check that each fitted candidate reproduces the series.
8.  **Backtest.** We forecast many past quarters with each candidate.
9.  **CRPS Stacking.** We learn the weights that give the mixture the best CRPS.
10. **Log Score Stacking.** We learn the weights that give the mixture the best log score.
11. **Weight Uncertainty.** We sample the weights from a posterior to see how uncertain they are.
12. **Stacked Forecast.** We forecast the next quarter with the stacked model.
13. **Faster Backtests.** We reuse fits between windows to make a backtest cheaper.

We keep three things simple on purpose:

- **One series.** We forecast one univariate series. The [hierarchical forecasting example](hierarchical_forecasting_1.md) works with many series.
- **Constant weights.** Each candidate has one weight for all the weeks and for all the steps of a forecast. Yao et al. (2022) describe weights that change with the inputs.
- **Small candidates.** Each candidate is a short model function. For example, our exponential smoothing candidate has no trend, unlike the model of the [exponential smoothing example](exponential_smoothing_state_space.md).

We assume that you know how to write a NumPyro model and how the package turns a model function into a forecast. The univariate forecasting example introduces both.

## Prepare Notebook

``` python
import warnings

# preliz warns at import time that PyMC is not installed.
warnings.filterwarnings("ignore", message="PyMC not installed", category=UserWarning)
# tqdm warns at import that ipywidgets is not installed. This notebook shows no progress bars.
warnings.filterwarnings("ignore", message="IProgress not found")
# arviz-plots warns when the opacity of a band depends on its probability.
warnings.filterwarnings("ignore", message="When multiple credible intervals are plotted")

from enum import StrEnum
from itertools import accumulate, pairwise
from typing import NamedTuple

import arviz as az
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpyro
import numpyro.distributions as dist
import polars as pl
import preliz as pz
import seaborn as sns
import xarray as xr
from IPython.display import display
from jax import random
from matplotlib.ticker import PercentFormatter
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
    predict_in_sample,
    predictions_to_datatree,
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
from numpyro_forecast.typing import Array, FitFn, ForecastModel, PsisRecord

az.style.use("arviz-darkgrid")
az.rcParams["stats.ci_kind"] = "hdi"
az.rcParams["stats.ci_prob"] = 0.94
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

## Read Data

We use the series of the univariate example: the total number of rides per week in the BART network, on the log scale. Recall that the package expects time at axis `-2` and the observation dimension at axis `-1`, so our series has the shape `(weeks, 1)`.

Let's load the series and plot it.

``` python
data = load_bart_weekly()  # (weeks, 1), log scale
duration = data.shape[-2]  # 469
time = jnp.arange(duration)  # (weeks,): the week index

fig, ax = plt.subplots()
ax.plot(time, data[:, 0], color="black")
ax.set(xlabel="week", ylabel="log(# rides)")
ax.set_title("Weekly BART Ridership", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-3-output-1.png)

The series has three patterns that a model must handle:

- **A level that changes its direction.** The level rises in the first $`250`$ weeks. After that it is flat, and then it falls a little.
- **A yearly pattern.** Every year ends with a sharp drop in the holiday weeks. Smaller drops come back in the same weeks of each year.
- **Outliers.** Week $`130`$ is far below every other week.

Now that we know the patterns, we need a way to say when a forecast of this series is good.

## Metrics: CRPS and Log Score

We want to compare forecasts on data that the model has not seen. A **backtest** does this with the data that we already have:

1.  We choose one week of the series as the **forecast origin**.
2.  We fit the model on the weeks before the origin.
3.  We forecast the $`13`$ weeks that start at the origin, which is one quarter.
4.  We compare the forecast with the values that we observed in these $`13`$ weeks.
5.  We move the origin to a later week and repeat the steps.

A forecast is a distribution and not one number. The comparison of the fourth step therefore needs a metric that compares a distribution with one observed value. Let $`y`$ be the observed value of one week, and let $`p`$ be the density that the model forecasts for this week. We use two metrics:

- **Continuous ranked probability score (CRPS).** Let $`Y`$ and $`Y'`$ be two independent draws from the forecast. The CRPS is

  ``` math
  \text{CRPS}(p, y) = \text{E}|Y - y| - \frac{1}{2} \, \text{E}|Y - Y'| .
  ```

  The first term is the mean distance between a draw and the observed value. The second term is half the mean distance between two draws. Without it, the best forecast would put all its mass on one value.

  For a forecast with all its mass on one value, the second term is zero, and the CRPS is the absolute error. The CRPS has the units of the data, and lower is better. We can estimate it from draws of the forecast.

- **Log score.** The log score is the log density of the forecast at the observed value, $`\log p(y)`$. Higher is better. For example, a forecast with a density of $`1`$ at the observed value has a log score of $`0`$, and a density of $`0.1`$ gives $`\log 0.1 \approx -2.3`$. The log score needs the density of the forecast, and draws are not enough.

Both metrics are **proper**: a forecaster gets the best expected value by reporting the distribution that they believe ([Gneiting and Raftery, 2007](https://doi.org/10.1198/016214506000001437)). In other words, neither metric rewards a forecast that is narrower or wider than what we know.

Stacking can learn the weights with either metric. We do it with the CRPS in the *CRPS Stacking* section and with the log score in the *Log Score Stacking* section. Before that, we need the candidates, and we start with their inputs.

## Covariates

Recall that NumPyro-Forecast models are functions with the signature `(covariates, data=None)`. The array `covariates` has one row per week. It can have more rows than `data`, and the model then forecasts the weeks of the extra rows.

We can try different covariates. The plot of the series suggests four features:

- **Fourier features.** The drops of the series come back in the same weeks of every year. Sine and cosine waves with a period of one year, and of a fraction of one year, can add up to such a pattern. We use the $`26`$ pairs of waves of the univariate example.
- **Linear trend.** The level rises at a steady rate in the first half of the series. With the time in years as a feature, a model can fit a straight line.
- **Series one year before.** The drop of the holiday weeks is sharp, and a sum of smooth waves can follow it only roughly. The value of the same week one year before already has this drop. A forecast of $`13`$ weeks is shorter than one year, so this value is observed for every week of the forecast.
- **Series itself.** The level stops rising in the second half of the series, so a line that fits the first half is wrong there. A model can follow such a change when it updates its state with the last observed weeks. A model of this kind reads the series as a covariate, because the package calls the model with `data=None` when it draws from the prior or predicts the observed weeks. The rows after the last observed week hold `NaN`, and a model must not read them.

We write one function per feature. The function `build_covariates` calls the four functions and concatenates their outputs. It also returns the columns of each feature in a `Columns` tuple. A model can then read a feature by its name, for example `covariates[..., columns.trend]`, and it does not depend on the order of the columns.

``` python
YEAR = 52  # weeks between a week and the same week of the year before
NUM_TERMS = 26  # pairs of waves of the yearly cycle, as in the univariate example


class Columns(NamedTuple):
    """The columns of each feature in the covariate array."""

    series: slice
    last_year: slice
    trend: slice
    seasonal: slice


def padded_series(series: Array, num_weeks: int) -> Array:
    """Return the series with NaN in the rows after its last week, shape ``(num_weeks, 1)``."""
    return pad_future(series, num_weeks - series.shape[-2], value=jnp.nan)


def series_last_year(series: Array, num_weeks: int) -> Array:
    """Return the series 52 weeks before, with NaN in the first year, shape ``(num_weeks, 1)``."""
    first_year = jnp.full((YEAR, 1), jnp.nan)  # (52, 1)
    return jnp.concatenate([first_year, series[: num_weeks - YEAR]])


def linear_trend(num_weeks: int) -> Array:
    """Return the time since the first week in years, shape ``(num_weeks, 1)``."""
    return (jnp.arange(num_weeks) / YEAR)[:, None]


def yearly_fourier(num_weeks: int) -> Array:
    """Return the sine and cosine waves of the yearly cycle, shape ``(num_weeks, 52)``."""
    return fourier_features(num_weeks, period=365.25 / 7, num_terms=NUM_TERMS)


def build_covariates(series: Array, num_weeks: int) -> tuple[Array, Columns]:
    """Concatenate the four features and return them with the columns of each feature."""
    features = {
        "series": padded_series(series, num_weeks),  # (weeks, 1)
        "last_year": series_last_year(series, num_weeks),  # (weeks, 1)
        "trend": linear_trend(num_weeks),  # (weeks, 1)
        "seasonal": yearly_fourier(num_weeks),  # (weeks, 52)
    }
    # the first column of each feature and the column after its last one: 0, 1, 2, 3, 55
    edges = accumulate((feature.shape[-1] for feature in features.values()), initial=0)
    slices = [slice(start, stop) for start, stop in pairwise(edges)]
    columns = Columns(**dict(zip(features, slices, strict=True)))
    return jnp.concatenate(list(features.values()), axis=-1), columns  # (weeks, 55)


covariates, columns = build_covariates(data, duration)  # (469, 55)
assert covariates[..., columns.seasonal].shape == (duration, 2 * NUM_TERMS)
```

Now that we have the covariates, we can describe the candidates.

## Candidate Models

We compare four candidates. They differ in how they treat the level and the yearly pattern of the series. Let's first give each candidate a name and a color, which we keep in every figure.

``` python
class Candidate(StrEnum):
    """The names of the candidate models."""

    LOCAL_LEVEL = "local level"
    SEASONAL_TREND = "seasonal trend"
    SEASONAL_DIFFERENCE = "seasonal difference"
    EXPONENTIAL_SMOOTHING = "exponential smoothing"


colors = dict(zip(Candidate, ["C0", "C1", "C2", "C3"], strict=True))
```

### Model Specification

Let $`y_t`$ be the log number of rides in week $`t`$. All four candidates have Student-T noise with $`\nu`$ degrees of freedom and scale $`\sigma`$. The heavy tails of this distribution make a fit less sensitive to outliers such as week $`130`$.

#### Local Level

We start with the model of the univariate example, with one change: the prior of the scale of its steps, which we give in the *Priors* section. Its level $`\ell_t`$ is a random walk, so it can follow the series in any direction.

Let $`\beta_0`$ be the intercept, $`x_t`$ the vector of the Fourier features of week $`t`$, $`\gamma`$ the vector of their coefficients, and $`\sigma_\delta`$ the scale of the weekly steps of the level. The model is

``` math
\begin{align*}
y_t &\sim \text{StudentT}(\nu, \ \beta_0 + \ell_t + \gamma^\top x_t, \ \sigma), \\
\ell_t &= \ell_{t-1} + \sigma_\delta \, z_t, \\
z_t &\sim \text{Normal}(0, 1) .
\end{align*}
```

A forecast keeps the last level and adds the yearly pattern. The steps of the level have a mean of zero, so this candidate cannot extend a growth into the future.

#### Seasonal Trend

The second candidate replaces the random walk with a straight line. Let $`\tau_t`$ be the time of week $`t`$ in years, and let $`\beta_1`$ be the growth per year. The model is

``` math
y_t \sim \text{StudentT}(\nu, \ \beta_0 + \beta_1 \tau_t + \gamma^\top x_t, \ \sigma) .
```

A forecast extends the line. We expect good forecasts while the growth is steady and poor forecasts after the growth changes.

#### Seasonal Difference

The first two candidates describe the yearly pattern with smooth waves. The third candidate has no Fourier features. It starts from the value of the same week one year before, $`y_{t-52}`$, which already has the sharp drops. Let $`d_t = y_t - y_{t-52}`$ be the change over one year, $`g`$ the mean growth per year, and $`\phi`$ a coefficient between $`-1`$ and $`1`$. The model is

``` math
y_t \sim \text{StudentT}(\nu, \ y_{t-52} + g + \phi \, (d_{t-1} - g), \ \sigma) .
```

The coefficient $`\phi`$ carries a share of the last deviation from the growth $`g`$ over to the next week. A forecast therefore starts from the recent change of the series and returns to the growth $`g`$ step by step. This candidate also copies an unusual week into the forecast of the same week one year later.

#### Exponential Smoothing

The fourth candidate also learns the yearly pattern from the data, but it can average over several years instead of copying the last one. It has a level $`\ell_t`$ and a seasonal term $`s_t`$ that repeats every $`52`$ weeks.

Each week it compares the observed value with its prediction. Then it gives a share of the error to the level and a share to the seasonal term. Let $`\varepsilon_t`$ be the error of week $`t`$, and let $`\alpha`$ and $`\kappa`$ be two shares between $`0`$ and $`1`$. The model is

``` math
\begin{align*}
y_t &\sim \text{StudentT}(\nu, \ \ell_{t-1} + s_{t-52}, \ \sigma), \\
\varepsilon_t &= y_t - \ell_{t-1} - s_{t-52}, \\
\ell_t &= \ell_{t-1} + \alpha \, \varepsilon_t, \\
s_t &= s_{t-52} + \kappa \, (1 - \alpha) \, \varepsilon_t .
\end{align*}
```

The level gets the share $`\alpha`$ of the error, and the seasonal term gets the share $`\kappa`$ of the rest. With $`\alpha`$ near $`0`$ the level almost does not move, and with $`\alpha`$ near $`1`$ it follows every observed value. In the same way, a small $`\kappa`$ averages the yearly pattern over many years, and a large $`\kappa`$ follows the last year.

This is exponential smoothing in innovations state space form. For more details, see the [exponential smoothing example](exponential_smoothing_state_space.md).

The recursion needs a start: an initial level $`\ell_0`$ and the $`52`$ values of the seasonal term before the first week. We write these $`52`$ values as a sum of two sine and cosine pairs with a period of $`52`$ weeks. Let $`u_t`$ be the vector of these four waves at week $`t`$, and let $`\eta`$ be the vector of their coefficients. Then

``` math
s_{t-52} = \eta^\top u_t, \qquad t = 1, \dots, 52 .
```

The waves have a mean of zero over one year, so the initial season cannot move the initial level. Four coefficients cannot describe a sharp drop. The seasonal term learns the drops from the errors of the first years.

A forecast keeps the last level and repeats the last $`52`$ values of the seasonal term.

**Remark:** The model of the exponential smoothing example also has a damped trend and one free parameter for each of the $`52`$ initial values of the season. We use a smaller model here, because we fit each candidate many times on short parts of the series.

### Priors

The intercept, the Fourier coefficients, the degrees of freedom and the noise scale have the same prior in every candidate that has them. These are the priors of the univariate example, where $`\gamma_j`$ is one of the $`52`$ Fourier coefficients:

``` math
\begin{align*}
\beta_0 &\sim \text{Normal}(0, 10), \\
\gamma_j &\sim \text{Normal}(0, 0.1), \\
\nu &\sim \text{Gamma}(10, 2), \\
\sigma &\sim \text{LogNormal}(-5, 5) .
\end{align*}
```

The local level adds the scale of its steps:

``` math
\sigma_\delta \sim \text{LogNormal}(-5, 1) .
```

The univariate example has a much wider prior for this scale. We use a prior on the scale of the data. Its median is $`e^{-5} \approx 0.007`$, which is a step of about $`0.7\%`$ per week.

The seasonal trend adds the growth per year:

``` math
\beta_1 \sim \text{Normal}(0, 0.1) .
```

The seasonal difference adds its growth per year and its coefficient:

``` math
\begin{align*}
g &\sim \text{Normal}(0, 0.1), \\
\phi &\sim \text{Uniform}(-1, 1) .
\end{align*}
```

Exponential smoothing adds its two shares and its initial state. Here $`\bar{y}`$ is the mean of the first $`52`$ weeks of the series, and $`\eta_j`$ is one of the four coefficients of the initial season:

``` math
\begin{align*}
\alpha &\sim \text{Beta}(2, 2), \\
\kappa &\sim \text{Beta}(2, 2), \\
\ell_0 &\sim \text{Normal}(\bar{y}, 0.1), \\
\eta_j &\sim \text{Normal}(0, 0.1) .
\end{align*}
```

Let's think about what these priors mean. The series is on the log scale, so a difference of $`0.1`$ is a change of about $`10\%`$.

- **Intercept.** The prior of $`\beta_0`$ is wide on purpose. The series is near $`14.6`$, which is within two standard deviations of the prior mean.
- **Waves.** Each wave can move the series by about $`10\%`$. This holds for the Fourier coefficients $`\gamma_j`$ and for the coefficients $`\eta_j`$ of the initial season.
- **Growth.** The priors of $`\beta_1`$ and $`g`$ put the growth per year within about $`\pm 20\%`$.
- **Coefficient of the seasonal difference.** Every value of $`\phi`$ between $`-1`$ and $`1`$ is equally likely.
- **Initial level.** The seasonal term has a mean of zero over one year, so the mean of the first year is a good guess for the initial level. The prior puts the initial level within about $`\pm 20\%`$ of it.

Let's plot the other four priors: the two scales, the shares and the degrees of freedom. We show the noise scale $`\sigma`$ on the log scale, because its prior covers many orders of magnitude.

``` python
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 7), layout="constrained")
axes = axes.flatten()
# preliz draws its zero line in gray, like the background, so we leave it out
pdf_kwargs = {"baseline": False, "legend": None}

pz.LogNormal(-5.0, 1.0).plot_pdf(
    ax=axes[0], support=(0.0, 0.05), color=colors[Candidate.LOCAL_LEVEL], **pdf_kwargs
)
axes[0].set(title=r"$\sigma_\delta \sim \text{LogNormal}(-5, 1)$")
pz.Beta(2.0, 2.0).plot_pdf(ax=axes[1], color=colors[Candidate.EXPONENTIAL_SMOOTHING], **pdf_kwargs)
axes[1].set(title=r"$\alpha, \kappa \sim \text{Beta}(2, 2)$")
pz.Gamma(10.0, 2.0).plot_pdf(ax=axes[2], color="black", **pdf_kwargs)
axes[2].set(title=r"$\nu \sim \text{Gamma}(10, 2)$")
pz.Normal(-5.0, 5.0).plot_pdf(ax=axes[3], color="black", **pdf_kwargs)
axes[3].set(title=r"$\log \sigma \sim \text{Normal}(-5, 5)$")

fig.suptitle("Priors", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-6-output-1.png)

The figure shows what the four priors allow:

- **Step scale.** The prior of $`\sigma_\delta`$ has its mode below $`0.005`$ and a long right tail. It favors a level that moves by less than $`1\%`$ per week, and it still allows a few percent.
- **Shares.** The prior of $`\alpha`$ and $`\kappa`$ is symmetric around $`0.5`$ and flat near it, so it has no strong preference between a slow and a fast update. Its density goes to zero at $`0`$ and at $`1`$, where a component either never moves or follows only the last error.
- **Degrees of freedom.** Most of the mass of $`\nu`$ is between $`2`$ and $`9`$. In this range the Student-T distribution has clearly heavier tails than a normal distribution.
- **Noise scale.** Most of the mass of $`\log \sigma`$ is between $`-15`$ and $`5`$. The prior therefore does not fix the size of the noise.

### Model Functions

Each candidate is one model function. We start with the local level. It samples the standard normal steps $`z_t`$ with [`innovations`](../../reference/models.innovations.md), and the level is their cumulative sum times the step scale. The last line calls [`predict`](../../reference/models.predict.md), which registers the likelihood of the observed weeks at the site `obs` and the forecast at the sites `obs_future` and [forecast](../../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast).

``` python
def local_level(covariates: Array, data: Array | None = None) -> None:
    """Random-walk level and Fourier regression with Student-T observations."""
    h = Horizon.from_data(covariates, data)
    seasonal = covariates[..., columns.seasonal]  # (weeks, 52)

    bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    gamma = numpyro.sample("gamma", dist.Normal(0.0, 0.1).expand([2 * NUM_TERMS]).to_event(1))
    step_scale = numpyro.sample("step_scale", dist.LogNormal(-5.0, 1.0))
    nu = numpyro.sample("nu", dist.Gamma(10.0, 2.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-5.0, 5.0))

    step = innovations(h, "step", dist.Normal(0.0, 1.0))  # (weeks, 1): the z_t
    level = step_scale * jnp.cumsum(step, axis=-2)  # (weeks, 1)
    regression = (gamma * seasonal).sum(axis=-1, keepdims=True)  # (weeks, 1)

    predict(h, dist.StudentT(df=nu, loc=0.0, scale=sigma), bias + level + regression)
```

The seasonal trend is the same function with the line $`\beta_1 \tau_t`$ in the place of the level.

``` python
def seasonal_trend(covariates: Array, data: Array | None = None) -> None:
    """Linear trend and Fourier regression with Student-T observations."""
    h = Horizon.from_data(covariates, data)
    trend = covariates[..., columns.trend]  # (weeks, 1)
    seasonal = covariates[..., columns.seasonal]  # (weeks, 52)

    bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 0.1))
    gamma = numpyro.sample("gamma", dist.Normal(0.0, 0.1).expand([2 * NUM_TERMS]).to_event(1))
    nu = numpyro.sample("nu", dist.Gamma(10.0, 2.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-5.0, 5.0))

    regression = (gamma * seasonal).sum(axis=-1, keepdims=True)  # (weeks, 1)

    predict(h, dist.StudentT(df=nu, loc=0.0, scale=sigma), bias + slope * trend + regression)
```

The seasonal difference is a recursion on the observed series: the mean of a week depends on the observed value of the week before. The building block [`ssoe`](../../reference/models.ssoe.md) runs such a recursion from two functions that we write:

- **[mean](../../reference/numpyro_forecast.typing.Array.mean.md)** returns the mean of one week from the state of the recursion.
- **`update`** returns the next state from the observed value of the week.

Here the state is the yearly change of the last week, $`d_{t-1}`$. The first $`52`$ weeks have no value of the year before. In these weeks the state keeps the growth $`g`$, and a mask takes them out of the likelihood.

A model with [ssoe](../../reference/models.ssoe.md#numpyro_forecast.models.ssoe) writes its own sites. Over the forecast weeks, [ssoe](../../reference/models.ssoe.md#numpyro_forecast.models.ssoe) simulates a path of the series, which we register at the site [forecast](../../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast). The site `obs_future` holds the forecast distribution of each week given this path. With it, the package can compute the log score of the candidate.

``` python
def seasonal_difference(covariates: Array, data: Array | None = None) -> None:
    """Start from the same week of the year before, add a growth and AR(1) yearly changes."""
    h = Horizon.from_data(covariates, data)
    y = covariates[..., : h.t_obs, columns.series]  # (t_obs, 1): the observed weeks
    last_year = covariates[..., columns.last_year]  # (weeks, 1): the series 52 weeks before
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
        # The forecast distribution of each week given the simulated path, observed at that path.
        numpyro.sample(
            "obs_future", dist.StudentT(df=nu, loc=r.mu_future, scale=sigma), obs=r.y_future
        )
        numpyro.deterministic("forecast", r.y_future)
```

Exponential smoothing uses [ssoe](../../reference/models.ssoe.md#numpyro_forecast.models.ssoe) in the same way. Its state has two parts: the level and the $`52`$ values of the seasonal term, with the value of the current week first. The function [mean](../../reference/numpyro_forecast.typing.Array.mean.md) adds the level and this first value. The function `update` moves the level, updates the first value and puts it at the end, because we need it again in $`52`$ weeks.

``` python
SEASON_TERMS = 2  # pairs of waves of the initial season


def exponential_smoothing(covariates: Array, data: Array | None = None) -> None:
    """Level and yearly season updated by the one-step error, with Student-T observations."""
    h = Horizon.from_data(covariates, data)
    y = covariates[..., : h.t_obs, columns.series]  # (t_obs, 1): the observed weeks

    alpha = numpyro.sample("alpha", dist.Beta(2.0, 2.0))
    kappa = numpyro.sample("kappa", dist.Beta(2.0, 2.0))
    level_init = numpyro.sample("level_init", dist.Normal(y[:YEAR].mean(), 0.1))
    season_coef = numpyro.sample(
        "season_coef", dist.Normal(0.0, 0.1).expand([2 * SEASON_TERMS]).to_event(1)
    )
    nu = numpyro.sample("nu", dist.Gamma(10.0, 2.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-5.0, 5.0))

    # (52,): the initial season, a sum of waves with a period of 52 weeks and a mean of zero
    season_init = fourier_features(YEAR, period=YEAR, num_terms=SEASON_TERMS) @ season_coef
    season_share = kappa * (1 - alpha)  # the share of the error that goes to the season

    def mean(state, x_t):
        level, season = state
        return (level + season[0])[None]  # (1,): the level and the season of this week

    def update(state, y_t, eps_t, x_t):
        level, season = state
        error = eps_t[0]  # the error of this week
        season_t = season[0] + season_share * error  # the season of this week, updated
        # the updated value goes to the end: the recursion reads it again in 52 weeks
        return level + alpha * error, jnp.concatenate([season[1:], season_t[None]])

    r = ssoe(
        h,
        "eps",
        y,
        (level_init, season_init),
        mean,
        update,
        dist.StudentT(df=nu, loc=0.0, scale=sigma),
    )
    numpyro.sample("obs", dist.StudentT(df=nu, loc=r.mu, scale=sigma), obs=h.data)

    if h.future > 0:
        # The forecast distribution of each week given the simulated path, observed at that path.
        numpyro.sample(
            "obs_future", dist.StudentT(df=nu, loc=r.mu_future, scale=sigma), obs=r.y_future
        )
        numpyro.deterministic("forecast", r.y_future)
```

### Model Graphs

Before we draw from the models, let's look at their structure. In a model graph, each node is a sample site, and an arrow goes from a site to a site that depends on it. A shaded node is observed, and a box is a plate, which repeats the sites inside it. We render each candidate on the whole series and start with the local level.

``` python
numpyro.render_model(local_level, model_args=(covariates, data), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-11-output-1.svg)

The site `step` is inside the `time` plate, so the local level has one latent value per week. A level that can move every week needs them.

Next, let's look at the seasonal trend.

``` python
numpyro.render_model(seasonal_trend, model_args=(covariates, data), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-12-output-1.svg)

The seasonal trend has no plate: the site `slope` takes the place of `step_scale` and `step`. The number of its latent values does not grow with the length of the series.

The third graph shows the seasonal difference.

``` python
numpyro.render_model(seasonal_difference, model_args=(covariates, data), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-13-output-1.svg)

The seasonal difference is the smallest candidate. It has no `gamma`, because its yearly pattern is the observed value of the year before, which is an input and not a site.

Finally, let's look at exponential smoothing.

``` python
numpyro.render_model(
    exponential_smoothing, model_args=(covariates, data), render_distributions=True
)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-14-output-1.svg)

The level and the seasonal term of each week are not in the graph of exponential smoothing. In a fit they are functions of the data and of the six latent sites, so the recursion adds no latent value per week.

The graphs show which sites each candidate has. Next, we look at what the priors of these sites imply for the series.

### Prior Predictive Checks

Before we fit, let's draw the series from the priors of each candidate. For the local level and the seasonal trend, a draw is a whole series. The seasonal difference and exponential smoothing read the observed series, so their draw of one week is a prediction from the observed weeks before it.

We show the draws as **highest density intervals** (HDI): the narrowest intervals that hold $`50\%`$ and $`94\%`$ of the draws. The panels start at week $`52`$, the first week that has a value of the year before.

``` python
candidates: dict[Candidate, ForecastModel] = {
    Candidate.LOCAL_LEVEL: local_level,
    Candidate.SEASONAL_TREND: seasonal_trend,
    Candidate.SEASONAL_DIFFERENCE: seasonal_difference,
    Candidate.EXPONENTIAL_SMOOTHING: exponential_smoothing,
}


def plot_predictive_checks(draws: list[Array], *, kind: str) -> None:
    """Plot the HDI of the ``kind`` predictive ``draws`` of each candidate over the series.

    ``draws`` has one array per candidate with shape ``(draws, 417)``: the weeks from week 52.
    """
    group = f"{kind}_predictive"
    tree = predictions_to_datatree(
        jnp.stack(draws, axis=-1),  # (draws, 417, 4)
        time[YEAR:],
        list(candidates),
        group=group,
    )
    pc = az.plot_lm(
        tree,
        y="obs",
        x="t",
        plot_dim="time",
        group=group,
        ci_prob=(0.5, 0.94),
        smooth=False,
        col_wrap=2,
        visuals={
            "observed_scatter": False,
            "pe_line": False,
            "xlabel": False,
            "ylabel": False,
        },
        aes={"color": ["series"], "alpha": ["prob"]},
        color=list(colors.values()),
        alpha=[0.4, 0.2],
        figure_kwargs={
            "figsize": (12, 8),
            "sharex": True,
            "sharey": True,
            "layout": "constrained",
        },
    )

    for name in candidates:
        ax = pc.get_target("t", {"series": name})
        (observed_line,) = ax.plot(time[YEAR:], data[YEAR:, 0], color="black", label="observed")
        ax.set(title=name.title(), xlabel="week", ylabel="log(# rides)")
        ax.label_outer()

    # the legend shows the two bands of the first panel, and the other panels differ only in color
    bands = pc.viz["ci_band"]["t"].sel(series=Candidate.LOCAL_LEVEL)
    band_94, band_50 = bands.sel(prob=0.94).item(), bands.sel(prob=0.5).item()
    band_94.set_label(rf"{kind} $94\%$ HDI")
    band_50.set_label(rf"{kind} $50\%$ HDI")

    fig = pc.viz["figure"].item()
    fig.legend(handles=[band_50, band_94, observed_line], loc="outside lower center", ncols=3)
    fig.suptitle(f"{kind.title()} Predictive Checks", fontsize=18, fontweight="bold")


prior_draws = []

for model in candidates.values():
    rng_key, rng_subkey = random.split(rng_key)
    prior_predictive = Predictive(model, num_samples=1_000, return_sites=["obs"])
    prior_obs = prior_predictive(rng_subkey, covariates)["obs"]  # (1_000, 469, 1)
    prior_draws.append(prior_obs[:, YEAR:, 0])  # (1_000, 417)

plot_predictive_checks(prior_draws, kind="prior");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-15-output-1.png)

The priors allow far more than the data show. For the local level and the seasonal trend, the $`94\%`$ band goes from about $`-25`$ to $`25`$, and the observed series is an almost flat line near $`14.6`$ inside it. Most of this spread comes from the prior of the intercept $`\beta_0`$, which has a standard deviation of $`10`$.

The seasonal difference and exponential smoothing have no intercept, and each of their predictions starts from observed values. Their $`50\%`$ band is therefore too narrow to see behind the observed series. Their $`94\%`$ band is wide because of the long right tail of the noise scale $`\sigma`$.

In other words, the priors are weak, and we expect the data to dominate the posteriors. Now that we know what the candidates assume, we can fit them.

## Model Fitting

Before we fit each candidate many times in a backtest, we fit it once on the whole series. We sample with NUTS.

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
    """Run NUTS with 1_000 warmup steps and ``num_samples`` draws per chain."""
    mcmc = MCMC(
        NUTS(model),
        num_warmup=1_000,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=False,
    )
    mcmc.run(rng_key, covariates, data, extra_fields=("energy",))
    return mcmc


full_fits: dict[Candidate, MCMC] = {}

for name, model in candidates.items():
    rng_key, rng_subkey = random.split(rng_key)
    full_fits[name] = run_nuts(
        rng_subkey, model, data, covariates, num_chains=4, num_samples=1_000
    )

fit_trees = {name: az.from_numpyro(mcmc) for name, mcmc in full_fits.items()}
```

We now have the draws of the four fits. Before we use them, we check the sampler.

## Model Diagnostics

NUTS can fail without an error message, so we check every fit. We use four standard checks:

- **Divergent transitions.** A divergent transition is a step where the sampler could not follow the shape of the posterior. We want none.
- **$`\hat{R}`$.** This statistic compares the draws of the chains with each other ([Vehtari et al., 2021](https://doi.org/10.1214/20-BA1221)). A value above $`1.01`$ is a sign that the chains may not have converged.
- **Effective sample size (ESS).** Successive draws are correlated. The ESS is the number of independent draws that have the same information. We want at least $`100`$ per chain.
- **E-BFMI.** This statistic compares the energy changes between successive draws with the spread of the energy ([Betancourt, 2016](https://arxiv.org/abs/1604.00695)). A value below $`0.3`$, the threshold of ArviZ, is a sign that the sampler explores the posterior slowly.

The function `az.diagnose` runs these four checks on every site of a fit, which includes the $`469`$ weekly steps of the local level. It returns `True` when a check fails. Let's run it on the four fits.

``` python
ESS_PER_CHAIN = 100  # the smallest effective sample size per chain that we accept

for name, mcmc in full_fits.items():
    ess_threshold = ESS_PER_CHAIN * mcmc.num_chains
    failed = az.diagnose(fit_trees[name], ess_threshold=ess_threshold, show_diagnostics=False)
    assert not failed, name
```

No check fails for any candidate, which is good!

Next, let's look at the scalar sites of each candidate. The table of `az.summary` has the bulk and the tail ESS, $`\hat{R}`$ and the Monte Carlo standard error of the posterior mean and standard deviation.

``` python
scalar_sites = {
    Candidate.LOCAL_LEVEL: ["bias", "step_scale", "nu", "sigma"],
    Candidate.SEASONAL_TREND: ["bias", "slope", "nu", "sigma"],
    Candidate.SEASONAL_DIFFERENCE: ["growth", "phi", "nu", "sigma"],
    Candidate.EXPONENTIAL_SMOOTHING: ["alpha", "kappa", "level_init", "nu", "sigma"],
}

for name in candidates:
    summary = az.summary(fit_trees[name], var_names=scalar_sites[name], kind="diagnostics")
    display(summary.rename_axis(name))
```

|             | ess_bulk | ess_tail | r_hat | mcse_mean | mcse_sd |
|-------------|----------|----------|-------|-----------|---------|
| local level |          |          |       |           |         |
| bias        | 3752     | 2938     | 1.00  | 0.00018   | 0.00016 |
| step_scale  | 1462     | 2215     | 1.00  | 1.8e-05   | 1.1e-05 |
| nu          | 1670     | 2900     | 1.00  | 0.0042    | 0.0023  |
| sigma       | 1174     | 2394     | 1.00  | 5.1e-05   | 2.5e-05 |

|                | ess_bulk | ess_tail | r_hat | mcse_mean | mcse_sd |
|----------------|----------|----------|-------|-----------|---------|
| seasonal trend |          |          |       |           |         |
| bias           | 4187     | 2585     | 1.00  | 9.9e-05   | 0.00012 |
| slope          | 4246     | 2711     | 1.00  | 1.9e-05   | 1.9e-05 |
| nu             | 2524     | 2358     | 1.00  | 0.013     | 0.012   |
| sigma          | 2401     | 2739     | 1.00  | 6.2e-05   | 4.8e-05 |

|                     | ess_bulk | ess_tail | r_hat | mcse_mean | mcse_sd |
|---------------------|----------|----------|-------|-----------|---------|
| seasonal difference |          |          |       |           |         |
| growth              | 3956     | 2519     | 1.00  | 6.8e-05   | 7.3e-05 |
| phi                 | 3103     | 2980     | 1.00  | 0.001     | 0.00084 |
| nu                  | 2901     | 3038     | 1.00  | 0.0039    | 0.0032  |
| sigma               | 2909     | 2742     | 1.00  | 4.1e-05   | 3.4e-05 |

|                       | ess_bulk | ess_tail | r_hat | mcse_mean | mcse_sd |
|-----------------------|----------|----------|-------|-----------|---------|
| exponential smoothing |          |          |       |           |         |
| alpha                 | 3436     | 2973     | 1.00  | 7.9e-05   | 8.5e-05 |
| kappa                 | 2813     | 1967     | 1.00  | 0.00068   | 0.00057 |
| level_init            | 2970     | 2445     | 1.00  | 0.00019   | 0.00016 |
| nu                    | 2478     | 2680     | 1.00  | 0.0037    | 0.0027  |
| sigma                 | 2327     | 2541     | 1.00  | 4.2e-05   | 2.8e-05 |

Every scalar site of every candidate has an $`\hat{R}`$ of $`1.00`$ and more than $`1{,}000`$ effective draws.

Let's also look at the draws, starting with the local level. In a trace plot, each row is one site. The left panel shows the posterior density of each chain, and the right panel shows the draws of each chain in order. The line style identifies the chain.

``` python
def plot_trace(name: Candidate) -> None:
    """Plot the densities and the traces of the scalar sites of the fit of ``name``."""
    pc = az.plot_trace_dist(
        fit_trees[name],
        var_names=scalar_sites[name],
        color=[colors[name]] * len(scalar_sites[name]),  # every row in the color of the candidate
        figure_kwargs={"figsize": (12, 2 * len(scalar_sites[name])), "layout": "constrained"},
    )
    pc.viz["figure"].item().suptitle(name.title(), fontsize=18, fontweight="bold")


plot_trace(Candidate.LOCAL_LEVEL);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-19-output-1.png)

The four chains have almost the same density for every site, and the traces show no trend.

The posterior also tells us how this candidate reads the series. The step scale is near $`0.004`$, so the level moves by about $`0.4\%`$ per week. The degrees of freedom are near $`1.4`$, below most of the mass of their prior. This is consistent with the sharp drops of the series, which the smooth waves cannot follow.

Next, let's look at the seasonal trend.

``` python
plot_trace(Candidate.SEASONAL_TREND);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-20-output-1.png)

The chains agree for every site. The slope is near $`0.01`$, a growth of about $`1\%`$ per year over the whole series. The noise scale is near $`0.053`$, more than three times that of the local level. A straight line explains less of the series than a level that moves, and the noise takes the rest.

The third candidate is the seasonal difference.

``` python
plot_trace(Candidate.SEASONAL_DIFFERENCE);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-21-output-1.png)

Again, the densities of the four chains are hard to tell apart. The growth $`g`$ is near $`0.013`$, about $`1.3\%`$ per year. The coefficient $`\phi`$ is near $`0.5`$, so about half of the last deviation from the growth carries over to the next week.

Finally, let's look at exponential smoothing.

``` python
plot_trace(Candidate.EXPONENTIAL_SMOOTHING);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-22-output-1.png)

The chains of the last fit agree as well. The share $`\alpha`$ is near $`0.04`$, so the level takes only about $`4\%`$ of each error and moves slowly. The share $`\kappa`$ is near $`0.88`$, so the seasonal term takes most of the rest.

Recall that a large $`\kappa`$ follows the last year. The seasonal term of a week therefore comes mostly from the same week of the year before, and this candidate averages little over the years. In this respect, exponential smoothing is close to the seasonal difference.

All four fits pass the checks. Next, we check that each fitted candidate can reproduce the series that it was fitted to.

## Posterior Predictive Checks

A **posterior predictive check** draws the observed weeks again from the fitted model and compares the draws with the data. The function [`predict_in_sample`](../../reference/predictive.predict_in_sample.md) makes these draws from the posterior of each candidate. As in the prior predictive check, a draw of the seasonal difference and of exponential smoothing for one week is a prediction from the observed weeks before it.

We expect bands that are far narrower than the prior bands and that follow the series.

``` python
posterior_draws = []
# a side stream of keys, so that this check does not change the keys of the sections below
predictive_keys = random.split(random.fold_in(rng_key, 1_000), len(candidates))

for (name, model), predictive_key in zip(candidates.items(), predictive_keys, strict=True):
    # (4_000, 469, 1): one draw of the observed weeks per posterior draw
    in_sample = predict_in_sample(predictive_key, model, full_fits[name].get_samples(), covariates)
    posterior_draws.append(in_sample[:, YEAR:, 0])  # (4_000, 417)

plot_predictive_checks(posterior_draws, kind="posterior");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-23-output-1.png)

As expected, the posterior bands are far narrower than the prior bands, and they follow the series with its yearly drops:

- **Local level.** It has the narrowest bands, because its level follows the series week by week.
- **Seasonal trend.** It has the widest bands. A straight line leaves more of the series to the noise.
- **Seasonal difference and exponential smoothing.** Their bands have a spike near week $`182`$, one year after the outlier of week $`130`$. Both candidates carry the unusual week over to the next year.

Some sharp drops, such as week $`130`$, are below the bands of every candidate. The two candidates that read the series cover the drops near weeks $`416`$ and $`468`$, and the other two do not.

This check uses weeks that the candidates have seen. Now we can test them on weeks that they have not seen, many times, on shorter parts of the series.

## Backtest

Now we run the backtest of the *Metrics: CRPS and Log Score* section for each candidate. The function [`backtest`](../../reference/evaluate.backtest.md) moves the forecast origin over the series, fits the model on the weeks before each origin and forecasts the weeks after it. Let's go through our setup:

- **Windows.** The first origin is week $`208`$, so the first fit has four years of data. Every fit uses all the weeks before its origin. The origin then moves by $`13`$ weeks at a time, so the test windows do not overlap and every observed value counts once.
- **Fit.** The function `make_nuts_fit` returns the `fit_fn` of the backtest. It runs NUTS on the weeks before the origin and returns the posterior draws, and [backtest](../../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) draws the forecast from them. Each fit has two chains, so that we can compare them.
- **Diagnostics.** We cannot look at the trace plot of every fit. The `fit_fn` therefore stores two numbers for each fit: the largest $`\hat{R}`$ over its sites and its number of divergent transitions.
- **Forecast draws.** With `keep_predictions=True`, the backtest keeps the forecast draws of every window. The CRPS needs them.
- **Log densities.** With `log_density=True`, the backtest adds the log density of each observed value under the forecast. The log score needs them.
- **No look ahead.** A candidate reads only values that we know at the forecast origin. The Fourier features and the trend are functions of the calendar. The value of the same week one year before is observed, because a forecast is shorter than one year. The two candidates that read the series itself read only the rows before the origin.

All four candidates get the same key and the same windows.

``` python
HORIZON = 13  # weeks in one forecast: a quarter
NUM_DRAWS = 1_000  # posterior draws of one backtest fit: two chains of 500


def make_nuts_fit(
    diagnostics: list[xr.Dataset], *, num_chains: int = 2, num_samples: int = NUM_DRAWS // 2
) -> FitFn:
    """Return a ``fit_fn`` that appends the sampler diagnostics of each fit to ``diagnostics``."""

    def nuts_fit(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        """Fit ``model`` on one training window and return the posterior draws."""
        mcmc = run_nuts(
            rng_key,
            model,
            train_data,
            train_covariates,
            num_chains=num_chains,
            num_samples=num_samples,
        )
        tree = az.from_numpyro(mcmc)
        diagnostics.append(
            xr.Dataset(
                {
                    "rhat": az.rhat(tree).to_dataset().to_dataarray("site").max(),
                    "divergences": tree["sample_stats"]["diverging"].sum(),
                }
            )
        )
        return mcmc.get_samples()

    return nuts_fit


def run_backtest(rng_key: Array, model: ForecastModel, fit_fn: FitFn) -> list[BacktestResult]:
    """Backtest ``model`` on expanding windows with test windows that do not overlap."""
    return backtest(
        rng_key,
        lambda: model,
        data,
        covariates,
        fit_fn=fit_fn,
        min_train_window=4 * YEAR,
        test_window=HORIZON,
        stride=HORIZON,  # the test windows do not overlap
        num_samples=NUM_DRAWS,
        keep_predictions=True,  # the forecast draws, for the CRPS
        log_density=True,  # the log density of each observed value, for the log score
    )


rng_key, backtest_key = random.split(rng_key)
fit_diagnostics: dict[Candidate, list[xr.Dataset]] = {name: [] for name in candidates}
results = {
    name: run_backtest(backtest_key, model, make_nuts_fit(fit_diagnostics[name]))
    for name, model in candidates.items()
}
cells = stacking_cells(results)
cells
```

``` xr-text-repr-fallback
<xarray.Dataset> Size: 4MB
Dimensions:          (window: 20, step: 13, obs_dim: 1, sample: 1000, model: 4)
Coordinates:
  * window           (window) int64 160B 0 1 2 3 4 5 6 ... 13 14 15 16 17 18 19
    t1               (window) int64 160B 208 221 234 247 260 ... 416 429 442 455
    t2               (window) int64 160B 221 234 247 260 273 ... 429 442 455 468
  * step             (step) int64 104B 0 1 2 3 4 5 6 7 8 9 10 11 12
  * obs_dim          (obs_dim) int64 8B 0
  * model            (model) <U21 336B 'local level' ... 'exponential smoothing'
Dimensions without coordinates: sample
Data variables:
    truth            (window, step, obs_dim) float32 1kB 14.33 14.65 ... 14.67
    draws            (sample, window, step, obs_dim, model) float32 4MB 14.32...
    log_density      (window, step, obs_dim, model) float32 4kB 2.44 ... 1.721
    log_density_ess  (window, step, obs_dim, model) float32 4kB 747.4 ... 863.9
```

xarray.Dataset

Dimensions:

- window: 20
- step: 13
- obs_dim: 1
- sample: 1000
- model: 4

Coordinates: (6)

window

(window)

int64

0 1 2 3 4 5 6 ... 14 15 16 17 18 19

&nbsp;

    array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,
           18, 19])

t1

(window)

int64

208 221 234 247 ... 416 429 442 455

&nbsp;

    array([208, 221, 234, 247, 260, 273, 286, 299, 312, 325, 338, 351, 364,
           377, 390, 403, 416, 429, 442, 455])

t2

(window)

int64

221 234 247 260 ... 429 442 455 468

&nbsp;

    array([221, 234, 247, 260, 273, 286, 299, 312, 325, 338, 351, 364, 377,
           390, 403, 416, 429, 442, 455, 468])

step

(step)

int64

0 1 2 3 4 5 6 7 8 9 10 11 12

&nbsp;

    array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12])

obs_dim

(obs_dim)

int64

0

&nbsp;

    array([0])

model

(model)

\<U21

'local level' ... 'exponential s...

&nbsp;

    array(['local level', 'seasonal trend', 'seasonal difference',
           'exponential smoothing'], dtype='<U21')

Data variables: (4)

truth

(window, step, obs_dim)

float32

14.33 14.65 14.67 ... 14.71 14.67

&nbsp;

    array([[[14.325217 ],
            [14.646851 ],
            [14.665135 ],
            [14.619392 ],
            [14.724262 ],
            [14.698706 ],
            [14.701874 ],
            [14.632978 ],
            [14.725186 ],
            [14.73332  ],
            [14.7369175],
            [14.744501 ],
            [14.718037 ]],

           [[14.693035 ],
            [14.709328 ],
            [14.752664 ],
            [14.760645 ],
            [14.723478 ],
            [14.721636 ],
    ...
            [14.684774 ],
            [14.680433 ],
            [14.683941 ],
            [14.551286 ],
            [14.717251 ],
            [14.718182 ]],

           [[14.69992  ],
            [14.725002 ],
            [14.678417 ],
            [14.6835985],
            [14.67596  ],
            [14.650684 ],
            [14.705737 ],
            [14.648534 ],
            [14.710859 ],
            [14.240156 ],
            [14.629374 ],
            [14.705699 ],
            [14.669233 ]]], dtype=float32)

draws

(sample, window, step, obs_dim, model)

float32

14.32 14.38 14.4 ... 14.34 14.62

&nbsp;

    array([[[[[14.321353 , 14.381371 , 14.4029455, 14.429114 ]],

             [[14.599529 , 14.63566  , 14.629926 , 14.653583 ]],

             [[14.617654 , 14.679446 , 14.687851 , 14.720185 ]],

             ...,

             [[14.642419 , 14.77441  , 14.772273 , 14.878325 ]],

             [[14.686385 , 14.758794 , 14.759074 , 14.795322 ]],

             [[14.666366 , 14.723875 , 14.716076 , 14.7278385]]],


            [[[14.662237 , 14.675631 , 14.640692 , 14.632053 ]],

             [[14.721278 , 14.790328 , 14.744867 , 14.739573 ]],

             [[14.697995 , 14.760267 , 14.760389 , 14.772657 ]],
    ...

             [[14.648985 , 14.6263685, 14.128556 , 14.217286 ]],

             [[14.712044 , 14.780706 , 14.407325 , 14.693601 ]]],


            [[[14.66967  , 14.723449 , 14.691976 , 14.678502 ]],

             [[14.715577 , 14.800335 , 14.833022 , 14.815848 ]],

             [[14.719587 , 14.7877655, 14.748106 , 14.674477 ]],

             ...,

             [[14.711495 , 14.758997 , 14.639222 , 14.673028 ]],

             [[14.658341 , 14.640765 , 14.1454735, 14.207367 ]],

             [[14.701312 , 14.789537 , 14.342791 , 14.617993 ]]]]],
          shape=(1000, 20, 13, 1, 4), dtype=float32)

log_density

(window, step, obs_dim, model)

float32

2.44 1.835 -0.2253 ... 1.929 1.721

&nbsp;

    array([[[[ 2.4397492 ,  1.8350806 , -0.2252593 , -0.61715126]],

            [[ 1.8152795 ,  2.406859  ,  2.266252  ,  2.0524554 ]],

            [[ 1.39817   ,  2.391478  ,  2.2785182 ,  1.9971786 ]],

            ...,

            [[ 1.4309554 ,  2.4331107 ,  2.2604747 ,  2.0372176 ]],

            [[ 1.5197597 ,  2.4178462 ,  2.2967792 ,  2.0026345 ]],

            [[ 1.8793702 ,  2.308146  ,  2.2061238 ,  1.9916472 ]]],


           [[[ 2.584682  ,  2.3806968 ,  2.3015008 ,  2.1813207 ]],

            [[ 1.6084199 ,  1.3398347 ,  1.3750205 ,  1.6405435 ]],

            [[ 2.3902764 ,  2.4395404 ,  2.023355  ,  1.9692531 ]],
    ...

            [[ 1.5883117 ,  1.8848901 ,  1.7009339 ,  2.4071631 ]],

            [[ 2.4790921 ,  0.87787867,  1.7899222 ,  2.3480153 ]]],


           [[[ 2.5790124 ,  1.133676  ,  2.2509665 ,  2.5392432 ]],

            [[ 2.7117991 ,  1.263411  ,  2.1052117 ,  2.2898993 ]],

            [[ 1.4002252 ,  0.3119521 ,  1.5812526 ,  2.3777938 ]],

            ...,

            [[ 0.46348143, -1.0141244 ,  0.73173666,  0.74180937]],

            [[ 1.8385434 ,  1.8898044 ,  1.8885665 ,  2.4430337 ]],

            [[ 2.0341716 ,  0.09833765,  1.9286265 ,  1.7209582 ]]]],
          shape=(20, 13, 1, 4), dtype=float32)

log_density_ess

(window, step, obs_dim, model)

float32

747.4 691.0 974.3 ... 784.3 863.9

&nbsp;

    array([[[[747.40674, 690.9733 , 974.2924 , 928.10126]],

            [[526.59955, 909.564  , 947.4978 , 991.1356 ]],

            [[395.4945 , 905.8538 , 934.8458 , 987.8951 ]],

            ...,

            [[392.09912, 926.6857 , 941.2717 , 975.1797 ]],

            [[398.8405 , 911.7482 , 944.35846, 970.38715]],

            [[514.0699 , 877.73914, 924.82904, 968.0763 ]]],


           [[[839.70233, 897.60516, 991.3247 , 992.5176 ]],

            [[525.8804 , 686.95746, 835.14856, 976.38574]],

            [[748.40106, 918.18085, 892.0242 , 988.54816]],
    ...

            [[454.5199 , 977.1309 , 716.7985 , 960.4529 ]],

            [[796.6946 , 804.79535, 739.9486 , 951.54736]]],


           [[[849.5891 , 842.5251 , 995.5046 , 995.90625]],

            [[875.6005 , 855.8117 , 873.6054 , 993.0923 ]],

            [[546.583  , 732.65295, 694.0767 , 988.00433]],

            ...,

            [[329.60956, 759.9145 , 466.6833 , 770.6277 ]],

            [[512.41254, 982.04114, 773.7826 , 964.09985]],

            [[585.34973, 773.0029 , 784.3056 , 863.86414]]]],
          shape=(20, 13, 1, 4), dtype=float32)

The function [`stacking_cells`](../../reference/stacking.stacking_cells.md) collects the four backtests into one `xarray.Dataset`. We call one observed value of one test window a **cell**. The backtest has $`20`$ windows of $`13`$ weeks, which gives $`260`$ cells ($`20 \times 13`$).

For each cell the Dataset holds the observed value `truth`, and for each cell and candidate it holds the $`1{,}000`$ forecast `draws` and the `log_density`. The coordinate `t1` is the forecast origin of a window.

Before we look at the forecasts, we check the sampler. Recall from the *Model Diagnostics* section that we want no divergent transition and an $`\hat{R}`$ of at most $`1.01`$. An `assert` checks the divergent transitions. For $`\hat{R}`$, let's plot the largest value of each fit.

``` python
# (model, window): the largest R-hat and the number of divergent transitions of each fit
backtest_diagnostics = xr.concat(
    [xr.concat(fits, dim="window") for fits in fit_diagnostics.values()], dim=cells["model"]
)
assert backtest_diagnostics["divergences"].sum() == 0

fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")

for name in candidates:
    rhat = backtest_diagnostics["rhat"].sel(model=name)
    ax.plot(cells["t1"], rhat, "o-", color=colors[name], label=name)

ax.axhline(1.01, color="black", ls="--", label="threshold")
fig.legend(loc="outside lower center", ncols=5)
ax.set(xlabel="forecast origin (week)", ylabel=r"largest $\hat{R}$")
ax.set_title("Sampler Diagnostics of the Backtest", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-25-output-1.png)

No fit has a divergent transition. The largest $`\hat{R}`$ differs by candidate:

- **Seasonal difference and exponential smoothing.** Almost all of their fits are below the threshold, and the largest value is about $`1.015`$.
- **Seasonal trend.** Most of its fits are just above the threshold, and the largest values are about $`1.03`$.
- **Local level.** Most of its fits are near $`1.02`$. The fits at the origins $`416`$ and $`455`$ are near $`1.15`$.

Values a little above $`1.01`$ are not surprising here. A fit of the backtest has $`1{,}000`$ draws, a quarter of the draws of a fit in the *Model Fitting* section, so its $`\hat{R}`$ is noisier. In addition, we plot the largest value over all the sites, and the local level has more than $`250`$ of them (the $`52`$ Fourier coefficients, one step per week and four scalars).

The two fits of the local level near $`1.15`$ are a different case. In these two fits the chains do not agree, so their draws are less reliable than the others. In the *Appendix* we fit the local level again at these two origins, with four chains of $`1{,}000`$ draws:

- **Origin $`416`$.** The scores of the window almost do not change.
- **Origin $`455`$.** The second fit has a CRPS of $`0.0416`$ against $`0.0395`$ in the backtest, and a mean log score of $`1.184`$ against $`1.396`$.

We keep the fits of the backtest. We did not fix a rule for second fits in advance, and a choice after we have seen the scores would favor some results. Keep two facts in mind for the sections below:

- **Weights.** We learn the weights from the first $`10`$ windows. Both origins are later, so these weights do not depend on the two fits. Only the weights of the *Next Quarter* section, which use all the windows, do.
- **Held-out scores.** In the last window, the kept fit favors the local level and the stacked forecasts, which put most of their weight on it. In a mean over $`10`$ windows, the difference to the second fit is about $`0.0002`$ for the CRPS ($`0.0021 / 10`$) and about $`0.02`$ for the log score ($`0.212 / 10`$).

Next, let's look at the forecasts. The package computes the CRPS in two steps. First, [`mixture_crps_terms`](../../reference/stacking.mixture_crps_terms.md) reduces the draws and the observed values to two terms per cell. Then [`mixture_crps`](../../reference/stacking.mixture_crps.md) combines the two terms with a weight for each candidate.

We explain the two terms in the *CRPS Stacking* section. For now we need only one fact: with all the weight on one candidate, the result is the CRPS of this candidate.

``` python
def plot_by_window(
    ax: plt.Axes, scores: xr.DataArray, palette: dict[str, str], *, thick: tuple[str, ...] = ()
) -> None:
    """Draw ``scores``, shape ``(window, forecast)``, as one line per forecast.

    The forecasts named in ``thick`` get a thicker line.
    """
    for name in scores["forecast"].values:
        lw = 3 if name in thick else None
        ax.plot(
            scores["t1"], scores.sel(forecast=name), "o-", color=palette[name], lw=lw, label=name
        )

    ax.set(xlabel="forecast origin (week)")


terms = mixture_crps_terms(cells["draws"], cells["truth"])  # Dataset with the two terms
# (forecast, model): one row per candidate, with all the weight on this candidate
single_weights = (cells["model"].rename(model="forecast") == cells["model"]).astype(float)
# (window, forecast): the mean CRPS of each candidate over the 13 weeks of a window
window_crps = mixture_crps(terms["a"], terms["b"], single_weights).mean(["step", "obs_dim"])

fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
plot_by_window(ax, window_crps, colors)
fig.legend(loc="outside lower center", ncols=4)
ax.set(ylabel="CRPS")
ax.set_title("CRPS of the Candidates", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-26-output-1.png)

The order of the candidates changes over time:

- **Local level.** It has the lowest CRPS, or is close to it, in most windows of the first half.
- **Seasonal trend.** It is close to the other candidates in the first windows. After about week $`280`$ it is the worst candidate in most windows. This is what we expected: the growth of the series stops, and the straight line keeps rising.
- **Seasonal difference.** It is between the other candidates in most windows.
- **Exponential smoothing.** It has two poor windows in the first half. In the second half it has the lowest CRPS in most windows.

In the last window, three candidates have a CRPS above $`0.075`$, and only the local level stays near $`0.04`$.

No candidate is the best in every window. Now we can ask whether a mixture of them does better.

## CRPS Stacking

The first way to learn the weights needs only the forecast draws. Let's write the CRPS of a mixture. Let $`y`$ be the observed value of one cell. Let $`Y_k`$ be a draw from the forecast of candidate $`k`$ for this cell, and let $`Y_l'`$ be an independent draw from the forecast of candidate $`l`$. We define two terms:

``` math
\begin{align*}
a_k &= \text{E}|Y_k - y|, \\
b_{kl} &= \text{E}|Y_k - Y_l'| .
\end{align*}
```

The term $`a_k`$ is the mean absolute error of candidate $`k`$. The term $`b_{kl}`$ is the mean distance between a draw of candidate $`k`$ and a draw of candidate $`l`$.

Recall that a draw from the mixture is a draw of candidate $`k`$ with probability $`w_k`$. We put this into the definition of the CRPS in the *Metrics: CRPS and Log Score* section, and we get the CRPS of the mixture as a function of the weights:

``` math
\text{CRPS}(w) = \sum_{k=1}^{K} w_k \, a_k - \frac{1}{2} \sum_{k=1}^{K} \sum_{l=1}^{K} w_k \, w_l \, b_{kl} .
```

The first sum is the weighted mean of the errors of the candidates. The second sum is large when candidates with weight forecast different values. In this way a mixture can have a lower CRPS than each of its members.

These are the two terms of [mixture_crps_terms](../../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms): the variables `a` and `b` of `terms`. The CRPS is linear in them, so the mean CRPS over a set of cells needs only the means of `a` and `b` over these cells. The function [`crps_stacking_weights`](../../reference/stacking.crps_stacking_weights.md) takes the two means and returns the weights with the lowest mean CRPS.

Weights always look good on the windows that they come from. We therefore learn the weights on the first $`10`$ windows, and we keep the last $`10`$ windows to check them.

``` python
NUM_FIT = 10  # windows that the weights learn from
fit_windows, held_out = slice(0, NUM_FIT), slice(NUM_FIT, None)
cell_dims = ["window", "step", "obs_dim"]


def plot_weights(weights: xr.DataArray, *, title: str) -> None:
    """Plot ``weights``, shape ``(model,)``, as one bar per candidate."""
    _, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=weights.to_dataframe(),
        x="model",
        y="weights",
        hue="model",
        palette=colors,
        saturation=1,
        errorbar=None,
        ax=ax,
    )

    for bars in ax.containers:
        ax.bar_label(bars, fmt="{:.2f}")

    ax.set(xlabel=None, ylabel="weight")
    ax.set_title(title, fontsize=18, fontweight="bold")


fit_terms = terms.isel(window=fit_windows).mean(cell_dims)  # a: (model,), b: (model, model_other)
crps_solution = crps_stacking_weights(fit_terms["a"], fit_terms["b"])
crps_weights = crps_solution["weights"]  # (model,)
assert crps_solution["gap"] <= 1e-6  # the solver stops when this gap is below its tolerance

plot_weights(crps_weights, title="CRPS Stacking Weights");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-27-output-1.png)

The local level gets most of the weight, $`0.84`$, and exponential smoothing gets the other $`0.16`$. The seasonal trend and the seasonal difference get no weight.

Note that the weights do not rank the candidates one by one. A candidate gets weight only when it lowers the CRPS of the mixture, either with a low error of its own or with forecasts that differ from those of the other candidates.

Next, let's compare the stacked forecast with each candidate in the windows that the weights have not seen. We compare six forecasts in the held-out windows: the four candidates, the mixture with **equal weights** and the mixture with the weights of CRPS stacking. Most of the weight is on the local level, so we expect the stacked forecast to be close to it.

The CRPS of a forecast is an expectation over its draws, so a window gives one number for each forecast and not an interval. The upper panel shows this number for each held-out window, and the lower panel shows its mean over the windows.

``` python
class Mixture(StrEnum):
    """The names of the mixtures of the candidates."""

    EQUAL_WEIGHTS = "equal weights"
    CRPS_STACKING = "CRPS stacking"
    LOG_SCORE_STACKING = "log-score stacking"


forecast_colors = colors | dict(zip(Mixture, ["black", "C4", "C8"], strict=True))
stacked = (Mixture.CRPS_STACKING, Mixture.LOG_SCORE_STACKING)

equal_weights = xr.full_like(crps_weights, 1 / len(candidates))
# (forecast, model): the weights of the six forecasts that we compare
forecast_weights = xr.concat(
    [
        single_weights,
        equal_weights.expand_dims(forecast=[Mixture.EQUAL_WEIGHTS]),
        crps_weights.expand_dims(forecast=[Mixture.CRPS_STACKING]),
    ],
    dim="forecast",
)


def plot_held_out_scores(scores: xr.DataArray, *, title: str, score_label: str, fmt: str) -> None:
    """Plot ``scores``, shape ``(window, forecast)``, by window and their means over windows."""
    fig, (ax_windows, ax_means) = plt.subplots(
        nrows=2, figsize=(12, 9), height_ratios=[3, 2], layout="constrained"
    )
    plot_by_window(ax_windows, scores, forecast_colors, thick=stacked)
    ax_windows.set(ylabel=score_label)

    sns.barplot(
        data=scores.mean("window").to_dataframe(name="score"),
        x="score",
        y="forecast",
        hue="forecast",
        palette=forecast_colors,
        saturation=1,
        errorbar=None,
        ax=ax_means,
    )

    for bars in ax_means.containers:
        ax_means.bar_label(bars, fmt=fmt, padding=3)

    ax_means.margins(x=0.1)  # room for the labels of the longest bars
    ax_means.set(xlabel=f"mean {score_label} over the windows", ylabel=None)
    fig.legend(*ax_windows.get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig.suptitle(title, fontsize=18, fontweight="bold")


held_out_terms = terms.isel(window=held_out)
# (window, forecast): the mean CRPS of each forecast in each held-out window
held_out_crps = mixture_crps(held_out_terms["a"], held_out_terms["b"], forecast_weights).mean(
    ["step", "obs_dim"]
)
# the counts of windows that the text below quotes
smoothing_crps = held_out_crps.sel(forecast=Candidate.EXPONENTIAL_SMOOTHING)
stacking_crps = held_out_crps.sel(forecast=Mixture.CRPS_STACKING)
assert (smoothing_crps < stacking_crps).sum() == 6
assert (smoothing_crps < 0.7 * stacking_crps).sum() == 4

plot_held_out_scores(held_out_crps, title="Held-Out CRPS", score_label="CRPS", fmt="{:.4f}");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-28-output-1.png)

The stacked forecast does not have the lowest mean CRPS. It is the second best of the six forecasts:

- **Against the best candidate.** Exponential smoothing alone has the lowest mean CRPS, $`0.0265`$, and the stacked forecast has $`0.0269`$.
- **Against the local level.** The stacked forecast is about $`8\%`$ lower than the local level ($`0.0292`$), the candidate with most of the weight.
- **Against equal weights.** The stacked forecast is about $`15\%`$ lower than equal weights ($`0.0315`$).

The first two means are close, but the two forecasts behave differently. Exponential smoothing has the lower CRPS in $`6`$ of the $`10`$ windows, and in $`4`$ of them it is lower by about a third or more. In the last window it fails: its CRPS is about $`0.082`$, twice that of the stacked forecast ($`0.041`$). This one window brings the two means together.

The order of the candidates changed between the two halves of the backtest. The local level was the best candidate in most of the windows that the weights come from, and exponential smoothing is the best candidate in most of the held-out windows. We learn the weights before this change, so they do not reflect it.

The stacked forecast improved on the local level in most windows, and it gave no weight to the seasonal trend, which is the worst candidate by far in the held-out windows. Equal weights give the seasonal trend a quarter of the weight.

In other words, $`10`$ windows cannot tell us whether exponential smoothing or the stacked forecast is better. Recall that the last window is also the one where the fit of the local level is less reliable. Next, we learn the weights with the second metric.

## Log Score Stacking

The second way to learn the weights uses the log densities. Let $`p_{ck}`$ be the density that candidate $`k`$ forecasts at the observed value of cell $`c`$. The log score of the mixture in this cell is

``` math
\log \sum_{k=1}^{K} w_k \, p_{ck} .
```

The function [`stacking_weights`](../../reference/stacking.stacking_weights.md) returns the weights with the highest mean of this log score over the cells. This is the stacking of [Yao et al. (2018)](https://doi.org/10.1214/17-BA1091), with the cells of a backtest in the place of their leave-one-out predictions.

The two metrics use a forecast in different ways. The CRPS depends on distances. The log score depends only on the density at the observed value, so one very low density can dominate the mean.

Before we use the log densities, we check them, because they are estimates. The forecast density of a candidate is an average over its posterior, and it has no closed form. For each posterior draw, the backtest simulates one path of the model over the $`13`$ weeks. It then averages the density of the observed value over the $`1{,}000`$ paths (see [`forecast_log_density`](../../reference/predictive.forecast_log_density.md)).

The **effective sample size** of this average is the number of paths that carry it. A value near $`1{,}000`$ means that all the paths count. A value of a few paths means that the estimate is noisy and too low.

Let's plot the median effective sample size over the windows at each forecast step.

``` python
# (step, model): the median over the windows of the effective sample size of a cell
median_ess = cells["log_density_ess"].median(["window", "obs_dim"])
assert (cells["log_density_ess"] < 50).mean() < 0.01  # less than 1% of the estimates are weak

fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")

for name in candidates:
    ax.plot(
        median_ess["step"] + 1, median_ess.sel(model=name), "o-", color=colors[name], label=name
    )

fig.legend(loc="outside lower center", ncols=4)
ax.set(xlabel="forecast step (weeks ahead)", ylabel="median ESS", ylim=(0, NUM_DRAWS))
ax.set_title("Effective Sample Size of the Density Estimates", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-29-output-1.png)

The estimates rest on many paths, which is good! The median is above $`500`$ of $`1{,}000`$ at every step for every candidate, and less than $`1\%`$ of all the estimates have a value below $`50`$.

The local level has the lowest values at the late steps, where its simulated level has spread the most. Exponential smoothing stays near $`1{,}000`$. This is consistent with its small share $`\alpha`$: its level moves little over $`13`$ weeks, so its paths stay close to each other.

The estimates are good enough to learn from. Let's solve for the weights on the first $`10`$ windows and compare them with the weights of CRPS stacking.

``` python
fit_density = cells["log_density"].isel(window=fit_windows)  # (window, step, obs_dim, model)
log_solution = stacking_weights(fit_density)
log_weights = log_solution["weights"]  # (model,)
assert log_solution["gap"] <= 2e-6  # the solver stops when this gap is below its tolerance

# (forecast, model): the two weight vectors, one row per metric
stacking_solutions = xr.concat(
    [
        crps_weights.expand_dims(forecast=[Mixture.CRPS_STACKING]),
        log_weights.expand_dims(forecast=[Mixture.LOG_SCORE_STACKING]),
    ],
    dim="forecast",
)

fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
sns.barplot(
    data=stacking_solutions.to_dataframe(),
    x="model",
    y="weights",
    hue="forecast",
    palette=forecast_colors,
    saturation=1,
    errorbar=None,
    legend=False,
    ax=ax,
)

for bars, label in zip(ax.containers, stacking_solutions["forecast"].values, strict=True):
    bars.set_label(label)
    ax.bar_label(bars, fmt="{:.2f}")

fig.legend(loc="outside lower center", ncols=2)
ax.set(xlabel=None, ylabel="weight")
ax.set_title("Stacking Weights by Metric", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-30-output-1.png)

The two metrics agree. The log score gives the local level $`0.86`$ and exponential smoothing $`0.14`$, each within $`0.02`$ of the weights of CRPS stacking. The other two candidates get no weight from either metric.

Next, we score the forecasts in the held-out windows with [`log_score`](../../reference/stacking.log_score.md). We now compare seven forecasts, because we have two stacked forecasts. Since the weights are almost the same, we expect the two stacked forecasts to have almost the same log score.

``` python
forecast_weights = xr.concat(
    [forecast_weights, log_weights.expand_dims(forecast=[Mixture.LOG_SCORE_STACKING])],
    dim="forecast",
)
# (window, forecast): the mean log score of each forecast in each held-out window
held_out_log_score = log_score(cells["log_density"].isel(window=held_out), forecast_weights).mean(
    ["step", "obs_dim"]
)
# the count of windows that the text below quotes
smoothing_score = held_out_log_score.sel(forecast=Candidate.EXPONENTIAL_SMOOTHING)
stacking_score = held_out_log_score.sel(forecast=Mixture.CRPS_STACKING)
assert (smoothing_score > stacking_score).sum() == 5

plot_held_out_scores(
    held_out_log_score, title="Held-Out Log Score", score_label="log score", fmt="{:.3f}"
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-31-output-1.png)

The log score orders the forecasts as the CRPS does, where now higher is better:

- **Best candidate.** Exponential smoothing alone is again the best forecast, with a mean log score of $`1.814`$.
- **Stacked forecasts.** The two stacked forecasts follow, with $`1.791`$ for the weights of CRPS stacking and $`1.783`$ for the weights of log-score stacking. As expected, they are close to each other. As with the CRPS, the pattern behind the means is uneven: exponential smoothing has the higher log score in $`5`$ of the $`10`$ windows, and a much lower one in the last window.
- **Local level and equal weights.** The local level has $`1.662`$ and equal weights have $`1.564`$.
- **Seasonal trend.** It is the worst forecast by far, with $`0.511`$. This is consistent with forecasts that are too high after the growth stops, so that the observed values are in their tail.

What does a difference in the log score mean? The forecast of log-score stacking is $`0.12`$ above the local level ($`1.783`$ against $`1.662`$). A difference of $`0.12`$ in the mean log score is a factor of $`e^{0.12} \approx 1.13`$ in the density.

This stacked forecast therefore gives an observed value about $`13\%`$ more density than the local level does, in the geometric mean over the held-out weeks.

The two solvers return one weight vector each, and nothing about how certain it is. With only $`10`$ windows behind the weights, this is the next question.

## Weight Uncertainty

We saw that the best candidate changed from the first $`10`$ windows to the last $`10`$. How well do $`10`$ windows determine the weights?

[Yao et al. (2022)](https://doi.org/10.1214/21-BA1287) treat stacking as a problem of Bayesian inference: the log score of the mixture is the log likelihood of the weights, and the weights get a prior. In their model, the weights change with the inputs and have a hierarchical prior.

We keep one weight vector for all the cells and give it a flat prior, so every weight vector is equally likely before we see the backtest. The posterior then shows which weights the backtest supports.

Before we write the model, let's think about how much information the backtest has. The $`13`$ weeks of a window come from one fit and one forecast origin. A forecast that starts too high is too high for many weeks, so the $`13`$ weeks are not $`13`$ independent observations.

We therefore count one observation per window: a window adds its mean log score over the $`13`$ weeks to the log likelihood.

This is a choice, and it is a conservative one. With the sum in the place of the mean, every week would count as one observation, and the posterior would be narrower.

Let $`C_i`$ be the set of the $`13`$ cells of window $`i`$. The model for the first $`10`$ windows is

``` math
\begin{align*}
w &\sim \text{Dirichlet}(1, \dots, 1), \\
\log p(\text{backtest} \mid w) &= \sum_{i=1}^{10} \frac{1}{13} \sum_{c \in C_i} \log \sum_{k=1}^{K} w_k \, p_{ck} .
\end{align*}
```

In the model function, `numpyro.factor` adds the term of each window to the log density. The function [log_score](../../reference/stacking.log_score.md#numpyro_forecast.stacking.log_score) also takes plain arrays and then returns a JAX array, which is what a model needs. Let's write the model and look at its graph.

``` python
def stacking_model(log_density: Array) -> None:
    """Flat prior on the weights, with the mean log score of each window as the likelihood."""
    num_windows, num_models = log_density.shape[0], log_density.shape[-1]
    weights = numpyro.sample("weights", dist.Dirichlet(jnp.ones(num_models)))
    # (window,): the mean log score of the mixture over the 13 weeks of each window
    window_score = log_score(log_density, weights).mean(axis=(-2, -1))

    with numpyro.plate("window", num_windows):
        numpyro.factor("log_score", window_score)


fit_density_array = jnp.asarray(fit_density)  # (window, step, obs_dim, model)
numpyro.render_model(stacking_model, model_args=(fit_density_array,), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-32-output-1.svg)

The model has one latent site, `weights`, with one entry per candidate. The site [log_score](../../reference/stacking.log_score.md#numpyro_forecast.stacking.log_score) is inside the `window` plate: it holds the $`10`$ terms of the log likelihood, one per window.

Next, we sample the weights with NUTS and check the sampler as in the *Model Diagnostics* section.

``` python
rng_key, rng_subkey = random.split(rng_key)
weights_mcmc = MCMC(
    NUTS(stacking_model),
    num_warmup=1_000,
    num_samples=1_000,
    num_chains=4,
    progress_bar=False,
)
weights_mcmc.run(rng_subkey, fit_density_array, extra_fields=("energy",))
weights_tree = az.from_numpyro(
    weights_mcmc, coords={"model": cells["model"].values}, dims={"weights": ["model"]}
)
assert not az.diagnose(
    weights_tree, ess_threshold=ESS_PER_CHAIN * weights_mcmc.num_chains, show_diagnostics=False
)

az.summary(weights_tree, var_names=["weights"], kind="stats", round_to=2)
```

|                                  | mean | sd   | hdi94_lb | hdi94_ub |
|----------------------------------|------|------|----------|----------|
| weights\[local level\]           | 0.42 | 0.21 | 0.01     | 0.76     |
| weights\[seasonal trend\]        | 0.17 | 0.14 | 0.00     | 0.42     |
| weights\[seasonal difference\]   | 0.16 | 0.14 | 0.00     | 0.42     |
| weights\[exponential smoothing\] | 0.26 | 0.19 | 0.00     | 0.60     |

The sampler passes the four checks. The posterior means are far from the solutions of the solvers: the local level has a mean weight of $`0.42`$, and the two candidates without weight in the solutions have $`0.17`$ and $`0.16`$. The prior mean of each weight is $`0.25`$ ($`1 / 4`$), and $`10`$ windows move the posterior only part of the way from it.

Let's plot the posterior of each weight together with the two solutions. In each panel, the point is the posterior mean and the horizontal line is the $`94\%`$ HDI.

``` python
posterior_weights = weights_tree["posterior"].to_dataset()["weights"]  # (chain, draw, model)

pc = az.plot_dist(
    posterior_weights.to_dataset(dim="model"),  # one variable per candidate
    kind="hist",
    col_wrap=2,
    aes={"color": ["__variable__"]},
    color=list(colors.values()),
    visuals={
        "credible_interval": {"color": "black"},
        "point_estimate": {"color": "black"},
        "point_estimate_text": False,
    },
    figure_kwargs={"figsize": (12, 7), "sharex": True, "layout": "constrained"},
)

for name in candidates:
    ax = pc.get_target(name, {})
    ax.set_title(name.title())

    for solution in stacking_solutions["forecast"].values:
        weight = stacking_solutions.sel(forecast=solution, model=name).item()
        ax.axvline(weight, color=forecast_colors[solution], lw=3, label=solution)

fig = pc.viz["figure"].item()
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
fig.suptitle("Posterior of the Stacking Weights", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-34-output-1.png)

The posterior is wide. The $`94\%`$ HDI of the weight of the local level goes from $`0.01`$ to $`0.76`$, and the intervals of the other three candidates start at zero. The local level tends to get the most weight, but the intervals overlap.

At first sight, the position of the two solutions looks strange: for the local level they are in the upper tail of the posterior. The reason is that a solver and the posterior mean answer different questions. The prior is flat, so the weights with the highest log score are the mode of the posterior. This mode is at the edge of the set of valid weights, where two weights are zero.

The posterior mean is another point. It averages over all the weights that the $`10`$ windows cannot tell apart, and most of them give every candidate some weight.

We can check the claim about the mode. No posterior draw of the weights should have a higher mean log score in the first $`10`$ windows than the solution of [stacking_weights](../../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights).

``` python
# (chain, draw): the mean log score in the fit windows of each posterior draw of the weights
draw_objective = log_score(fit_density, posterior_weights).mean(cell_dims)
solver_objective = log_score(fit_density, log_weights).mean()
assert draw_objective.max() <= solver_objective + log_solution["gap"]
```

The check passes: the solver found the maximum.

Next, let's see what such uncertain weights mean for the forecast. Each posterior draw of the weights is one stacked forecast. We compute the mean CRPS and the mean log score of each draw in the held-out windows, and we plot the distribution of the two scores. The dashed lines are the scores of the seven forecasts with fixed weights.

``` python
# the mean scores in the held-out windows of each posterior draw of the weights: (chain, draw)
posterior_scores = xr.Dataset(
    {
        "CRPS": mixture_crps(held_out_terms["a"], held_out_terms["b"], posterior_weights).mean(
            cell_dims
        ),
        "log score": log_score(cells["log_density"].isel(window=held_out), posterior_weights).mean(
            cell_dims
        ),
    }
)
# the same two scores of the seven forecasts with fixed weights: (forecast,)
fixed_scores = xr.Dataset(
    {
        "CRPS": mixture_crps(held_out_terms["a"], held_out_terms["b"], forecast_weights).mean(
            cell_dims
        ),
        "log score": held_out_log_score.mean("window"),
    }
)
POSTERIOR_COLOR = "C7"

pc = az.plot_dist(
    posterior_scores,
    visuals={
        "dist": {"color": POSTERIOR_COLOR},
        "credible_interval": {"color": POSTERIOR_COLOR},
        "point_estimate": {"color": POSTERIOR_COLOR},
        "point_estimate_text": False,
    },
    figure_kwargs={"figsize": (12, 5), "layout": "constrained"},
)
forecast_names = fixed_scores["forecast"].values
az.add_lines(
    pc,
    values={name: scores.values for name, scores in fixed_scores.items()},
    ref_dim="forecast",
    aes_by_visuals={"ref_line": ["color"]},
    color=[forecast_colors[name] for name in forecast_names],
)
reference_lines = pc.viz["ref_line"]["CRPS"].values

for line, name in zip(reference_lines, forecast_names, strict=True):
    line.set_label(name)

(posterior_line,) = pc.viz["dist"]["CRPS"].values.flat
posterior_line.set_label("posterior of the weights")

fig = pc.viz["figure"].item()
fig.legend(handles=[*reference_lines, posterior_line], loc="outside lower center", ncols=4)
fig.suptitle("Held-Out Scores of the Posterior Weights", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-36-output-1.png)

The next table gives the mean and the $`94\%`$ HDI of the two distributions.

``` python
az.summary(posterior_scores, kind="stats", round_to=3)
```

|           | mean  | sd    | hdi94_lb | hdi94_ub |
|-----------|-------|-------|----------|----------|
| CRPS      | 0.030 | 0.004 | 0.025    | 0.037    |
| log score | 1.647 | 0.129 | 1.407    | 1.835    |

The uncertainty of the weights matters for the forecast. The $`94\%`$ HDI of the held-out CRPS goes from $`0.025`$ to $`0.037`$. The lower end is below the best candidate, and the upper end is above equal weights and close to the seasonal difference. The interval of the log score is wide as well.

The two solutions of the solvers are in the good part of both distributions. The mean of a posterior draw is close to the local level and better than equal weights.

Here are two important remarks on what this posterior leaves out:

- **Variation between windows.** The posterior describes how well the first $`10`$ windows determine the weights. The held-out scores are means over $`10`$ other windows. With only $`10`$ held-out windows, these means are uncertain too.
- **Weights of CRPS stacking.** The CRPS is not a log density, so it gives no such likelihood. We do not show the uncertainty of the weights of CRPS stacking.

For a forecast we need one weight vector. We use CRPS stacking, because its weights scored better in the held-out windows than the mean over the posterior draws ($`0.0269`$ against $`0.030`$). The posterior tells us how uncertain such a vector is.

## Stacked Forecast

The function [`stack_forecasts`](../../reference/stacking.stack_forecasts.md) draws sample paths from the mixture. It gives each sample path to one candidate, and the shares of the candidates follow the weights. A sample path of the stacked forecast is therefore a whole path of one candidate over the $`13`$ weeks, and not a path that changes its candidate from week to week.

First, we look at the forecasts that we have already scored: the held-out windows, with the weights of CRPS stacking from the first $`10`$ windows. The backtest kept the draws, so we need no new fit. The test windows follow each other without a gap, so we show them along one time axis.

``` python
def plot_stacked_bands(draws: xr.DataArray, weeks: xr.DataArray) -> tuple[plt.Figure, plt.Axes]:
    """Plot the HDI bands of stacked ``draws``, shape ``(sample, weeks, 1)``, over ``weeks``."""
    name = Mixture.CRPS_STACKING
    pc = az.plot_lm(
        predictions_to_datatree(draws.values, weeks.values, [name]),
        y="obs",
        x="t",
        plot_dim="time",
        ci_prob=(0.5, 0.94),
        smooth=False,
        visuals={
            "ci_band": {"color": forecast_colors[name]},
            "observed_scatter": False,
            "pe_line": False,
            "xlabel": False,
            "ylabel": False,
        },
        aes={"alpha": ["prob"]},
        alpha=[0.4, 0.2],
        figure_kwargs={"figsize": (12, 6), "layout": "constrained"},
    )
    bands = pc.viz["ci_band"]["t"].sel(series=name)
    bands.sel(prob=0.94).item().set_label(r"$94\%$ HDI")
    bands.sel(prob=0.5).item().set_label(r"$50\%$ HDI")
    ax = pc.get_target("t", {"series": name})
    ax.set(xlabel="week", ylabel="log(# rides)")
    return pc.viz["figure"].item(), ax


rng_key, stacking_key = random.split(rng_key)
held_out_draws = cells["draws"].isel(window=held_out)  # (sample, window, step, obs_dim, model)
# (sample, window, step, obs_dim): each sample path of a window comes from one candidate
stacked_draws = stack_forecasts(stacking_key, held_out_draws, crps_weights)
held_out_weeks = (cells["t1"] + cells["step"]).isel(window=held_out)  # (window, step)

fig, ax = plot_stacked_bands(
    stacked_draws.stack(time=["window", "step"]).transpose("sample", "time", "obs_dim"),
    held_out_weeks.stack(time=["window", "step"]),
)
# the observed series from two quarters before the first held-out week to the last one
shown = slice(held_out_weeks.min().item() - 2 * HORIZON, held_out_weeks.max().item() + 1)
ax.plot(time[shown], data[shown, 0], color="black", label="observed")

for origin in cells["t1"].isel(window=held_out).values:
    origin_line = ax.axvline(origin, color="black", ls=":")

origin_line.set_label("forecast origin")
fig.legend(loc="outside lower center", ncols=4)
ax.set_title("Stacked Forecasts of the Held-Out Windows", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-38-output-1.png)

The stacked forecast follows the series through the held-out weeks, and it has the yearly drops. The observed values outside the $`94\%`$ band are mostly sharp drops of one week.

Let's measure this with the **coverage**: the share of the observed values inside an interval of the forecast. The function [`eval_coverage`](../../reference/evaluate.eval_coverage.md) uses the central interval. For example, the central $`94\%`$ interval goes from the $`3\%`$ quantile to the $`97\%`$ quantile of the draws. For a well calibrated forecast, the coverage is close to the nominal value of the interval.

Mixing adds the disagreement between the candidates to the spread of each candidate. If every candidate is calibrated, the mixture is therefore too wide: its intervals cover more than their nominal share ([Gneiting and Ranjan, 2013](https://doi.org/10.1214/13-EJS823)). Our candidates are not all calibrated, so we have to check.

``` python
rng_key, equal_key = random.split(rng_key)
equal_draws = stack_forecasts(equal_key, held_out_draws, equal_weights)
# (sample, window, step, obs_dim, forecast): the draws of the six forecasts
forecast_draws = xr.concat(
    [
        held_out_draws.rename(model="forecast"),
        equal_draws.expand_dims(forecast=[Mixture.EQUAL_WEIGHTS], axis=-1),
        stacked_draws.expand_dims(forecast=[Mixture.CRPS_STACKING], axis=-1),
    ],
    dim="forecast",
)
INTERVAL_PROBS = (0.5, 0.94)


def coverage(draws: xr.DataArray, truth: xr.DataArray, prob: float) -> xr.DataArray:
    """Share of ``truth`` inside the central interval of ``draws``, for each forecast."""
    return xr.apply_ufunc(
        eval_coverage,
        draws,
        truth,
        input_core_dims=[["sample", *cell_dims], cell_dims],
        vectorize=True,  # one call of eval_coverage per forecast
        kwargs={"alpha": prob},
    )


fig, axes = plt.subplots(ncols=2, figsize=(12, 5), sharey=True, layout="constrained")

for ax, prob in zip(axes, INTERVAL_PROBS, strict=True):
    held_out_coverage = coverage(forecast_draws, cells["truth"].isel(window=held_out), prob)
    sns.barplot(
        data=held_out_coverage.to_dataframe(name="coverage"),
        x="coverage",
        y="forecast",
        hue="forecast",
        palette=forecast_colors,
        saturation=1,
        errorbar=None,
        ax=ax,
    )

    for bars in ax.containers:
        # inside the bars, so that the labels do not touch the line of the nominal coverage
        ax.bar_label(bars, fmt="{:.0%}", label_type="center", color="white", fontweight="bold")

    nominal_line = ax.axvline(prob, color="black", ls="--", label="nominal coverage")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set(title=rf"${prob:.0%}$ interval".replace("%", r"\%"), xlabel="coverage", ylabel=None)

fig.legend(handles=[nominal_line], loc="outside lower center")
fig.suptitle("Coverage in the Held-Out Windows", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-39-output-1.png)

The wide interval of the stacked forecast is well calibrated: it covers $`95\%`$ of the observed values, against a nominal $`94\%`$. Its $`50\%`$ interval covers $`58\%`$, so the center of the stacked forecast is somewhat too wide. Both mixtures are at or above the nominal values.

The candidates differ more. The intervals of the local level are close to nominal at $`50\%`$ and a little too narrow at $`94\%`$. Exponential smoothing and equal weights have the widest centers, with $`68\%`$. The $`50\%`$ interval of the seasonal trend covers only $`10\%`$, which is consistent with forecasts that are too high after the growth stops.

### Next Quarter

Finally, we make the forecast that we would use: the $`13`$ weeks after the end of the data. Nothing is held out now, so we learn the weights from all $`20`$ windows.

``` python
all_terms = terms.mean(cell_dims)  # a: (model,), b: (model, model_other)
final_weights = crps_stacking_weights(all_terms["a"], all_terms["b"])["weights"]  # (model,)

plot_weights(final_weights, title="CRPS Stacking Weights from All Windows");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-40-output-1.png)

With all the windows, the weight of exponential smoothing rises from $`0.16`$ to $`0.41`$, and the local level keeps $`0.59`$. This is what we expect after the held-out comparison, where exponential smoothing was the best candidate. A change of this size from $`10`$ more windows also agrees with the wide posterior of the *Weight Uncertainty* section.

For the forecast, each candidate uses its fit on the whole series from the *Model Fitting* section, and covariates that go $`13`$ weeks past the data. Then [stack_forecasts](../../reference/stacking.stack_forecasts.md#numpyro_forecast.stacking.stack_forecasts) mixes the four sets of draws. The dashed lines show the median forecast of each candidate.

``` python
covariates_future, _ = build_covariates(data, duration + HORIZON)  # (482, 55)
future_forecasts = []

for name, model in candidates.items():
    rng_key, rng_subkey = random.split(rng_key)
    posterior = full_fits[name].get_samples()
    # (4_000, 13, 1): one forecast path per posterior draw
    future_forecasts.append(forecast(rng_subkey, model, posterior, data, covariates_future))

future_draws = xr.DataArray(
    jnp.stack(future_forecasts, axis=-1),  # (4_000, 13, 1, 4)
    dims=["sample", "step", "obs_dim", "model"],
    coords={"model": cells["model"]},
)
rng_key, rng_subkey = random.split(rng_key)
future_stacked = stack_forecasts(rng_subkey, future_draws, final_weights)  # (4_000, 13, 1)
future_weeks = duration + future_stacked["step"]  # (13,)

fig, ax = plot_stacked_bands(future_stacked, future_weeks)
candidate_medians = future_draws.median("sample").isel(obs_dim=0)  # (step, model)

for name in candidates:
    ax.plot(
        future_weeks, candidate_medians.sel(model=name), color=colors[name], ls="--", label=name
    )

ax.plot(time[-YEAR:], data[-YEAR:, 0], color="black", label="observed")
fig.legend(loc="outside lower center", ncols=4)
ax.set_title("Stacked Forecast of the Next Quarter", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-41-output-1.png)

The last observed week has a sharp drop, as at the end of other years. All four candidates forecast a low first week and a return to the usual level in the second week.

After that, the medians show how the candidates differ. The seasonal trend extends the old growth and forecasts the highest values. The local level forecasts the lowest values in most weeks.

The stacked forecast is a mixture of the local level and exponential smoothing, so its bands lie around the medians of these two.

This completes the stacking workflow. In the last section we come back to the cost of a backtest.

## Faster Backtests

Every window of a backtest costs one MCMC fit, and this cost limits the number of forecast origins that we can score. For some models, the package can skip most of these fits. Here is the idea: the posterior with a few more weeks of data is close to the posterior before.

[Bürkner et al. (2020)](https://doi.org/10.1080/00949655.2020.1783262) use this with **Pareto smoothed importance sampling** (PSIS, [Vehtari et al., 2024](https://jmlr.org/papers/v25/19-556.html)). Each draw of the last fit gets a weight: the ratio of the joint density of the model on the new training weeks to its joint density on the weeks of the fit. The weighted draws then stand in for a new fit.

The function [`make_psis_fit`](../../reference/evaluate.make_psis_fit.md) wraps a `fit_fn` with this logic. At each origin it keeps the last fit only when two guards pass, and it calls the wrapped `fit_fn` again when one of them fails:

- **Pareto $`\hat{k}`$.** This diagnostic measures how heavy the tail of the weights is. It must be at most $`0.7`$.
- **Effective sample size.** The effective sample size of the weights must be at least half of the number of draws, which is $`500`$ here.

The method needs a posterior with the same sites at every origin, and it works best with few sites. Of our candidates, we choose the seasonal difference, which has four scalar sites. The local level has one latent value per week, so it would be fitted again at every origin.

The reuse saves most when the origins are close together. We therefore run a backtest with a forecast origin at every week of the held-out period. We run it twice, to compare the cost: first with the reuse of fits, and then with a fit at every origin.

``` python
def run_weekly_backtest(fit_fn: FitFn) -> list[BacktestResult]:
    """Backtest the seasonal difference with a forecast origin at every held-out week."""
    return backtest(
        backtest_key,
        lambda: seasonal_difference,
        data,
        covariates,
        fit_fn=fit_fn,
        min_train_window=cells["t1"].isel(window=NUM_FIT).item(),  # the first held-out origin
        test_window=HORIZON,
        stride=1,  # a forecast origin at every week
        num_samples=NUM_DRAWS,
        keep_predictions=True,
    )


K_GUARD = 0.7  # largest Pareto k at which the last fit is kept
ESS_FRACTION = 0.5  # smallest effective sample size of the weights, as a share of the draws

psis_history: list[PsisRecord] = []  # the two diagnostics and the decision at each origin
reuse_diagnostics: list[xr.Dataset] = []
reuse_results = run_weekly_backtest(
    make_psis_fit(
        make_nuts_fit(reuse_diagnostics),
        k_threshold=K_GUARD,
        min_ess_fraction=ESS_FRACTION,
        history=psis_history,
    )
)
refit_results = run_weekly_backtest(make_nuts_fit([]))

# the new fits of the run with reuse pass the two checks of the Backtest section
new_fit_diagnostics = xr.concat(reuse_diagnostics, dim="fit")
assert new_fit_diagnostics["divergences"].sum() == 0
assert new_fit_diagnostics["rhat"].max() <= 1.01
```

The list `psis_history` has one record per origin: the Pareto $`\hat{k}`$, the effective sample size of the weights and whether the model was fitted again. Let's plot the two diagnostics over the origins, with the two guards as dashed lines and a dotted line at each new fit.

``` python
# the color of the seasonal difference for the run with reuse
run_colors = {
    "reuse of fits": colors[Candidate.SEASONAL_DIFFERENCE],
    "a fit at every origin": "C9",
}

# one row per forecast origin
psis = pl.DataFrame(psis_history).with_columns(
    origin=pl.Series([result.t1 for result in reuse_results])
)
new_fits = psis.filter(pl.col("refit"))

fig, (ax_k, ax_ess) = plt.subplots(
    nrows=2, ncols=1, figsize=(12, 7), sharex=True, layout="constrained"
)
reuse_color = run_colors["reuse of fits"]
ax_k.plot(psis["origin"], psis["pareto_k"], "o-", color=reuse_color, label="reuse of fits")
ax_k.axhline(K_GUARD, color="black", ls="--", label="guard")
ax_k.set(ylabel=r"Pareto $\hat{k}$")
ax_ess.plot(psis["origin"], psis["ess"], "o-", color=reuse_color)
ax_ess.axhline(ESS_FRACTION * NUM_DRAWS, color="black", ls="--")
ax_ess.set(xlabel="forecast origin (week)", ylabel="ESS of the weights")

for ax in (ax_k, ax_ess):
    for origin in new_fits["origin"]:
        fit_line = ax.axvline(origin, color="black", ls=":")

fit_line.set_label("new fit")
fig.legend(loc="outside lower center", ncols=3)
fig.suptitle("Diagnostics of the Reuse of Fits", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-43-output-1.png)

The lower panel shows when a new fit comes. After a fit, the effective sample size of the weights starts near $`1{,}000`$ and falls as weeks are added. When it is below the guard of $`500`$, the model is fitted again. The Pareto $`\hat{k}`$ stays far below its guard at every origin, so here the effective sample size alone decides.

The distance between two fits changes a lot: some fits last for less than $`10`$ weeks, and one lasts for more than $`30`$ weeks. Next, let's compare the cost of the two runs: the number of fits and the time of the fits and the forecasts.

``` python
cost = pl.DataFrame(
    {
        "run": list(run_colors),
        "fits": [len(new_fits), len(refit_results)],
        "seconds": [
            sum(result.walltime for result in reuse_results),
            sum(result.walltime for result in refit_results),
        ],
    }
)

fig, axes = plt.subplots(ncols=2, figsize=(12, 4), sharey=True, layout="constrained")

for ax, quantity in zip(axes, ["fits", "seconds"], strict=True):
    sns.barplot(
        data=cost.to_dict(as_series=False),
        x=quantity,
        y="run",
        hue="run",
        palette=run_colors,
        saturation=1,
        errorbar=None,
        ax=ax,
    )

    for bars in ax.containers:
        ax.bar_label(bars, fmt="{:,.0f}", padding=3)

    ax.margins(x=0.1)  # room for the label of the longest bar
    ax.set(xlabel=quantity, ylabel=None)

fig.suptitle("Cost of the Two Weekly Backtests", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-44-output-1.png)

The reuse of fits needs $`7`$ fits for the $`119`$ origins, which is $`17`$ times fewer than a fit at every origin. The time falls less, from $`160`$ to $`69`$ seconds, a factor of a little more than $`2`$.

An origin that keeps the last fit still pays for its forecast and for the importance weights. The method gains more for a model whose fit costs much more than a forecast.

Fewer fits help only if the forecasts stay the same. Every $`13`$th weekly origin is the origin of one held-out window, and [stacking_cells](../../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) selects these windows with `thin`. Let's compare the CRPS of the two runs in these $`10`$ windows.

``` python
# every 13th origin of the two runs: the ten held-out windows, which do not overlap
weekly_cells = stacking_cells(
    dict(zip(run_colors, [reuse_results, refit_results], strict=True)), thin=HORIZON
)
weekly_terms = mixture_crps_terms(weekly_cells["draws"], weekly_cells["truth"])
# (forecast, model): one row per run, with all the weight on this run
run_weights = (weekly_cells["model"].rename(model="forecast") == weekly_cells["model"]).astype(
    float
)
# (window, forecast): the mean CRPS of each run in each window
weekly_crps = mixture_crps(weekly_terms["a"], weekly_terms["b"], run_weights).mean(
    ["step", "obs_dim"]
)
assert abs(weekly_crps.diff("forecast")).max() < 1e-3

fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
plot_by_window(ax, weekly_crps, run_colors)
fig.legend(loc="outside lower center", ncols=2)
ax.set(ylabel="CRPS")
ax.set_title("CRPS of the Two Weekly Backtests", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-45-output-1.png)

The two runs agree. The two lines are on top of each other, and the `assert` checks that the CRPS of a window differs by less than $`0.001`$ between the runs. A window that kept an old fit forecasts as well as a window with a new fit.

Note that the weekly origins add no cells for the stacking weights. Their test windows overlap, so [stacking_cells](../../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) took only every $`13`$th of them.

## Conclusion

We combined four models of weekly ridership with weights that we learned from a backtest, and we checked the result on windows that the weights had not seen.

### Key Findings

- **Stacking as a hedge.** The model that looks best when we learn the weights can lose its lead later. Stacking needs no choice of one model. Here it did better than that model. Its mean score was close to that of the best model of the held-out windows, because that model failed in one window.
- **Protection against a failing model.** Stacking gave no weight to a model that had stopped working, and equal weights kept a quarter of their weight on it. Equal weights are a strong baseline only when no model is far off.
- **Agreement of the two metrics.** The CRPS and the log score gave almost the same weights and the same order of the forecasts. The CRPS needs only forecast draws, so it works for every model.
- **Uncertain weights.** A few windows determine the weights only loosely. The posterior of the weights was wide, and the weights changed a lot with more windows. The uncertainty of the weights belongs next to the weights.
- **Wide mixtures.** A mixture adds the disagreement between its models to their spread, so its intervals can be too wide. The coverage of a stacked forecast needs its own check.
- **Cheaper backtests.** For a small model, the reuse of fits removed most of the fits of a weekly backtest with almost no change in the scores. The gain in time is smaller than the gain in fits.

### Model Limitations

- **Few windows.** We learned the weights from $`10`$ windows and checked them on $`10`$ others. Both numbers are small, and one window can change the order of the best forecasts.
- **Constant weights.** We used one weight vector for all the weeks and all the forecast steps. The best candidate changed over time, and constant weights cannot follow such a change.
- **Sampler.** The scores carry the noise of MCMC, and every fit of the backtest has only $`1{,}000`$ draws. In two fits of the local level the chains did not agree, and a second fit changed the scores of one of the two windows (see the *Appendix*). The held-out scores are therefore less certain than their digits suggest.
- **Estimated log densities.** The log densities are estimates from simulated paths. They were reliable here. For a model whose paths spread far more than its noise, they are too low, and the weights then lean against this model.

### Recommendations

1.  **Held-out check.** Score a stacked forecast on windows that the weights have not seen, next to equal weights and next to every single model.
2.  **Different models.** Stack models that differ in their structure. A model adds to a mixture only when its forecasts differ from those of the others.
3.  **CRPS first.** Start with CRPS stacking, which needs only forecast draws. Add log-score stacking when the models can give log densities, and check the effective sample size of the estimates.
4.  **Weight uncertainty.** Look at the uncertainty of the weights before you interpret them.
5.  **Sampler checks.** Check the sampler of every fit of a backtest, and not only of the fit on the whole series.

## Next Steps

1.  **Weights that favor recent windows.** The CRPS solver takes any weighted mean of the two terms over the windows, and [stacking_weights](../../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) takes one weight per cell through `cell_weights`. More weight on the recent windows lets the weights follow a change of the best model.
2.  **Weights by forecast step.** The weights can have a `step` dimension, so that the mixture can prefer one model for the next week and another one for the end of the quarter.
3.  **Hierarchical stacking.** With many series, the weights can differ by series and share a prior, as in [Yao et al. (2022)](https://doi.org/10.1214/21-BA1287). The [hierarchical forecasting example](hierarchical_forecasting_1.md) has such a panel of series.
4.  **More candidates.** A candidate with other inputs, such as holidays, would differ more from the four candidates here. For more model ideas, see the [unobserved components example](unobserved_components.md).

## Appendix

In the *Backtest* section, two fits of the local level have a largest $`\hat{R}`$ near $`1.15`$. Here we fit the local level again at the origin of every fit with a value above $`1.1`$, now with four chains of $`1{,}000`$ draws as in the *Model Fitting* section.

The data up to the end of a test window give a backtest with this window only, so [backtest](../../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) returns the scores of the second fit. The table compares the two fits of each window.

``` python
RHAT_ALARM = 1.1  # a fit above this value gets a second fit
local_rhat = backtest_diagnostics["rhat"].sel(model=Candidate.LOCAL_LEVEL)  # (window,)
fit_comparison = []

for window in local_rhat["window"].values[local_rhat.values > RHAT_ALARM]:
    first = results[Candidate.LOCAL_LEVEL][window]
    second_diagnostics: list[xr.Dataset] = []
    (second,) = backtest(
        random.fold_in(backtest_key, window),
        lambda: local_level,
        data[: first.t2],  # the training weeks and the test window, and nothing after it
        covariates[: first.t2],
        fit_fn=make_nuts_fit(second_diagnostics, num_chains=4, num_samples=1_000),
        min_train_window=first.t1,
        test_window=HORIZON,
        stride=HORIZON,
        num_samples=4_000,
        log_density=True,
    )
    two_fits = {
        "backtest": (first, local_rhat.isel(window=window)),
        "second": (second, second_diagnostics[0]["rhat"]),
    }

    for fit, (result, rhat) in two_fits.items():
        fit_comparison.append(
            {
                "origin": result.t1,
                "fit": fit,
                "largest R-hat": rhat.item(),
                "CRPS": result.metrics["crps"],
                "log score": result.log_density.mean().item(),
            }
        )

pl.DataFrame(fit_comparison).with_columns(
    pl.col("largest R-hat", "log score").round(3), pl.col("CRPS").round(4)
)
```

shape: (4, 5)

| origin | fit        | largest R-hat | CRPS   | log score |
|--------|------------|---------------|--------|-----------|
| i64    | str        | f64           | f64    | f64       |
| 416    | "backtest" | 1.144         | 0.0343 | 1.435     |
| 416    | "second"   | 1.01          | 0.0344 | 1.435     |
| 455    | "backtest" | 1.15          | 0.0395 | 1.396     |
| 455    | "second"   | 1.007         | 0.0416 | 1.184     |

The second fits pass the check, with a largest $`\hat{R}`$ of at most $`1.01`$. At origin $`416`$, the two fits have almost the same scores. At origin $`455`$, the fit of the backtest has the lower CRPS and the higher log score.

The chains of the backtest fit may have explored different regions of the posterior. Four chains that agree can still miss a region, so this check does not show which of the two fits is right.

## References

- Betancourt, M. (2016). [*Diagnosing suboptimal cotangent disintegrations in Hamiltonian Monte Carlo*](https://arxiv.org/abs/1604.00695). arXiv:1604.00695.
- Bürkner, P.-C., Gabry, J., & Vehtari, A. (2020). [*Approximate leave-future-out cross-validation for Bayesian time series models*](https://doi.org/10.1080/00949655.2020.1783262). Journal of Statistical Computation and Simulation, 90(14), 2499-2523.
- Gneiting, T., & Raftery, A. E. (2007). [*Strictly proper scoring rules, prediction, and estimation*](https://doi.org/10.1198/016214506000001437). Journal of the American Statistical Association, 102(477), 359-378.
- Gneiting, T., & Ranjan, R. (2013). [*Combining predictive distributions*](https://doi.org/10.1214/13-EJS823). Electronic Journal of Statistics, 7, 1747-1782.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). [*Rank-normalization, folding, and localization: An improved $`\hat{R}`$ for assessing convergence of MCMC*](https://doi.org/10.1214/20-BA1221). Bayesian Analysis, 16(2), 667-718.
- Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). [*Pareto smoothed importance sampling*](https://jmlr.org/papers/v25/19-556.html). Journal of Machine Learning Research, 25(72), 1-58.
- Yao, Y., Pirš, G., Vehtari, A., & Gelman, A. (2022). [*Bayesian hierarchical stacking: Some models are (somewhere) useful*](https://doi.org/10.1214/21-BA1287). Bayesian Analysis, 17(4), 1043-1071.
- Yao, Y., Vehtari, A., Simpson, D., & Gelman, A. (2018). [*Using stacking to average Bayesian predictive distributions*](https://doi.org/10.1214/17-BA1091). Bayesian Analysis, 13(3), 917-1007.
