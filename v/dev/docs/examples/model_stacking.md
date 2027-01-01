# Model Stacking with `numpyro_forecast`

Suppose that we have to forecast the weekly ridership of the BART train network of the San Francisco Bay Area for the next quarter. The [univariate forecasting example](forecasting_univariate.md) fits one model to this series. In practice, we can often write several reasonable models. Here we write four: one follows a level that moves, one extends a trend, one repeats the pattern of the year before, and one is an exponential smoothing model. We do not know in advance which one forecasts best.

The usual answer is to compare the models on past data and to keep the best one. This is not trivial. The best model can change over time, because a model that extends a trend is good only while the trend lasts. In addition, when the models make different errors, a combination of them can forecast better than each one alone.

**Stacking** combines the models instead of choosing one. Let $`K`$ be the number of models, and let $`p_k(y)`$ be the density that model $`k`$ forecasts for a future value $`y`$. We give each model a weight $`w_k`$, where the weights are not negative and sum to one. The stacked forecast is the mixture

``` math
p(y) = \sum_{k=1}^{K} w_k \, p_k(y) .
```

To draw from this mixture, we choose model $`k`$ with probability $`w_k`$ and then draw from its forecast. We learn the weights from **backtests**, in which each model forecasts past weeks that it has not seen. The best weights are the ones whose mixture forecasts these weeks best. When new weeks arrive, we learn the weights again.

The key references are:

- [Yao, Vehtari, Simpson and Gelman (2018)](https://doi.org/10.1214/17-BA1091) introduce stacking for Bayesian predictive distributions.
- [Gneiting and Raftery (2007)](https://doi.org/10.1198/016214506000001437) describe the two metrics that we use to compare forecast distributions.
- [Yao, Pirš, Vehtari and Gelman (2022)](https://doi.org/10.1214/21-BA1287) treat the weights as the parameters of a Bayesian model. The NumPyro tutorial [Bayesian Hierarchical Stacking: Well Switching Case Study](https://num.pyro.ai/en/stable/tutorials/bayesian_hierarchical_stacking.html) implements their first case study. We compare its approach with ours in the *Weight Uncertainty* section.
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
9.  **CRPS Stacking.** At each forecast origin, we learn the weights that give the mixture the best CRPS in the earlier quarters.
10. **Log Score Stacking.** We do the same with the log score.
11. **Weight Uncertainty.** We sample the weights from a posterior to see how uncertain they are.
12. **Stacked Forecast.** We forecast the next quarter with the stacked model.
13. **Faster Backtests.** We reuse fits between windows to make a backtest cheaper.

We keep three things simple on purpose:

- **One series.** We forecast one univariate series. The [hierarchical forecasting example](hierarchical_forecasting_1.md) works with many series.
- **One weight per candidate.** At a forecast origin, each candidate has one weight for all the steps of the forecast. Yao et al. (2022) describe weights that change with the inputs.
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
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import MaxNLocator, PercentFormatter
from numpyro.infer import MCMC, NUTS, Predictive

from numpyro_forecast import (
    BacktestResult,
    Horizon,
    backtest,
    eval_coverage,
    eval_crps,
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

We use the series of the univariate example: the total number of rides per week in the BART network, on the log scale. It is the series of Pyro's tutorial [Forecasting I: Univariate, Heavy Tailed](https://pyro.ai/examples/forecasting_i.html), which [Orduz](https://juanitorduz.github.io/numpyro_forecasting-univariate/) ports to NumPyro. Recall that the package expects time at axis `-2` and the observation dimension at axis `-1`, so our series has the shape `(weeks, 1)`.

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
3.  We forecast the $`H`$ weeks that start at the origin. Here $`H = 13`$, which is one quarter.
4.  We compare the forecast with the values that we observed in these $`H`$ weeks.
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
- **Series one year before.** The drop of the holiday weeks is sharp, and a sum of smooth waves can follow it only roughly. The value of the same week one year before already has this drop. A forecast of $`H = 13`$ weeks is shorter than one year, so this value is observed for every week of the forecast.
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

We compare four candidates. They differ in how they treat the level and the yearly pattern of the series.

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

The fourth candidate also learns the yearly pattern from the data, but it can average over several years instead of copying the last one. It has a level $`\ell_t`$ and a seasonal term $`s_t`$ that repeats every $`52`$ weeks. This is exponential smoothing in the state space form of [Hyndman et al. (2008)](https://doi.org/10.1007/978-3-540-71918-2).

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

Now that we have described the four candidates, let's give each of them a name and a color, which we keep in every figure.

``` python
class Candidate(StrEnum):
    """The names of the candidate models."""

    LOCAL_LEVEL = "local level"
    SEASONAL_TREND = "seasonal trend"
    SEASONAL_DIFFERENCE = "seasonal difference"
    EXPONENTIAL_SMOOTHING = "exponential smoothing"

    @property
    def color(self) -> str:
        """The color of the candidate: ``C0``, ``C1``, ... in the order of the class."""
        return f"C{list(Candidate).index(self)}"
```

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
    ax=axes[0], support=(0.0, 0.05), color=Candidate.LOCAL_LEVEL.color, **pdf_kwargs
)
axes[0].set(title=r"$\sigma_\delta \sim \text{LogNormal}(-5, 1)$")
pz.Beta(2.0, 2.0).plot_pdf(ax=axes[1], color=Candidate.EXPONENTIAL_SMOOTHING.color, **pdf_kwargs)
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

Let's look at the structure of this model. In a model graph, each node is a sample site, and an arrow goes from a site to a site that depends on it. A shaded node is observed, and a box is a plate, which repeats the sites inside it. We render the model on the whole series.

``` python
numpyro.render_model(local_level, model_args=(covariates, data), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-8-output-1.svg)

The site `step` is inside the `time` plate, so the local level has one latent value per week. A level that can move every week needs them.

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

Next, let's render its graph.

``` python
numpyro.render_model(seasonal_trend, model_args=(covariates, data), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-10-output-1.svg)

The seasonal trend has no plate: the site `slope` takes the place of `step_scale` and `step`. The number of its latent values does not grow with the length of the series.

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

Next, let's render its graph.

``` python
numpyro.render_model(seasonal_difference, model_args=(covariates, data), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-12-output-1.svg)

The graph of this candidate is the smallest of the four. The seasonal difference has no `gamma`, because its yearly pattern is the observed value of the year before, which is an input and not a site.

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

Finally, let's render the graph of exponential smoothing.

``` python
numpyro.render_model(
    exponential_smoothing, model_args=(covariates, data), render_distributions=True
)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-14-output-1.svg)

The level and the seasonal term of each week are not in the graph. In a fit they are functions of the data and of the six latent sites, so the recursion adds no latent value per week.

We now have the four model functions and their sites. Next, we look at what the priors of these sites imply for the series.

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


def plot_predictive_checks(
    draws: list[Array], *, kind: str, titles: dict[Candidate, str] | None = None
) -> None:
    """Plot the HDI of the ``kind`` predictive ``draws`` of each candidate over the series.

    ``draws`` has one array per candidate with shape ``(draws, 417)``: the weeks from week 52.
    A panel has the name of its candidate as title, or its entry of ``titles``.
    """
    titles = {name: name.title() for name in candidates} if titles is None else titles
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
        color=[name.color for name in candidates],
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
        (observed_line,) = ax.plot(time[YEAR:], data[YEAR:, 0], color="black")
        ax.set(title=titles[name], xlabel="week", ylabel="log(# rides)")
        ax.label_outer()

    # one legend entry per band: it shows the band of every panel, each in its color
    bands = pc.viz["ci_band"]["t"]
    band_50 = tuple(bands.sel(prob=0.5, series=name).item() for name in candidates)
    band_94 = tuple(bands.sel(prob=0.94, series=name).item() for name in candidates)

    fig = pc.viz["figure"].item()
    fig.legend(
        handles=[band_50, band_94, observed_line],
        labels=[rf"{kind} $50\%$ HDI", rf"{kind} $94\%$ HDI", "observed"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        handlelength=4,
        loc="outside lower center",
        ncols=3,
    )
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

Before we fit each candidate many times in a backtest, we fit it once on the whole series. We sample with NUTS ([Hoffman and Gelman, 2014](https://jmlr.org/papers/v15/hoffman14a.html)).

``` python
def run_nuts(rng_key: Array, model: ForecastModel, data: Array, covariates: Array) -> MCMC:
    """Run NUTS with four chains of 1_000 warmup steps and 1_000 draws each."""
    mcmc = MCMC(NUTS(model), num_warmup=1_000, num_samples=1_000, num_chains=4, progress_bar=False)
    mcmc.run(rng_key, covariates, data, extra_fields=("energy",))
    return mcmc


full_fits: dict[Candidate, MCMC] = {}

for name, model in candidates.items():
    rng_key, rng_subkey = random.split(rng_key)
    full_fits[name] = run_nuts(rng_subkey, model, data, covariates)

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

Let's also look at the trace plots, starting with the local level: the posterior density and the draws of each chain, for each site.

``` python
def plot_trace(name: Candidate) -> None:
    """Plot the densities and the traces of the scalar sites of the fit of ``name``."""
    pc = az.plot_trace_dist(
        fit_trees[name],
        var_names=scalar_sites[name],
        color=[name.color] * len(scalar_sites[name]),  # every row in the color of the candidate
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

We also compute the CRPS of these draws with [`eval_crps`](../../reference/evaluate.eval_crps.md) and show it in the title of each panel. It is an **in-sample** CRPS, because the candidates have seen the weeks that we score. Do not compare it with the CRPS of the backtest below, which covers other weeks.

We expect bands that are far narrower than the prior bands and that follow the series.

``` python
posterior_draws, posterior_titles = [], {}
# a side stream of keys, so that this check does not change the keys of the sections below
predictive_keys = random.split(random.fold_in(rng_key, 1_000), len(candidates))

for (name, model), predictive_key in zip(candidates.items(), predictive_keys, strict=True):
    # (4_000, 469, 1): one draw of the observed weeks per posterior draw
    in_sample = predict_in_sample(predictive_key, model, full_fits[name].get_samples(), covariates)
    in_sample_crps = eval_crps(in_sample[:, YEAR:], data[YEAR:])  # the mean over the 417 weeks
    posterior_titles[name] = f"{name.title()} (CRPS = {in_sample_crps:.3f})"
    posterior_draws.append(in_sample[:, YEAR:, 0])  # (4_000, 417)

plot_predictive_checks(posterior_draws, kind="posterior", titles=posterior_titles);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-23-output-1.png)

As expected, the posterior bands are far narrower than the prior bands, and they follow the series with its yearly drops:

- **Local level.** It has the narrowest bands and the lowest in-sample CRPS, $`0.025`$, because its level follows the series week by week.
- **Seasonal trend.** Its bands are wider, and its in-sample CRPS is $`0.037`$. A straight line leaves more of the series to the noise.
- **Seasonal difference and exponential smoothing.** Their bands have a spike near week $`182`$, one year after the outlier of week $`130`$. Both candidates carry the unusual week over to the next year. Their in-sample CRPS is $`0.042`$ and $`0.037`$.

Some sharp drops, such as week $`130`$, are below the bands of every candidate. The local level and the seasonal trend also miss the drops near weeks $`416`$ and $`468`$.

This check uses weeks that the candidates have seen. Now we can test them on weeks that they have not seen, many times, on shorter parts of the series.

## Backtest

Now we run the backtest of the *Metrics: CRPS and Log Score* section for each candidate. The function [`backtest`](../../reference/evaluate.backtest.md) moves the forecast origin over the series, fits the model on the weeks before each origin and forecasts the weeks after it. Let's go through our setup:

- **Windows.** The first origin is week $`104`$, so the first fit has two years of data. Every fit uses all the weeks before its origin. The origin then moves by $`H`$ weeks at a time, so the test windows do not overlap and every observed value counts once.
- **Fit.** The function `make_nuts_fit` returns the `fit_fn` of the backtest. It runs NUTS on the weeks before the origin, with the settings of the *Model Fitting* section. It returns the posterior draws as JAX arrays and not as an ArviZ tree, because [backtest](../../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) computes the forecast from these arrays.
- **Diagnostics.** We cannot look at the trace plot of every fit. The `fit_fn` therefore stores two numbers for each fit: the largest $`\hat{R}`$ over its sites and its number of divergent transitions.
- **Forecast draws.** With `keep_predictions=True`, the backtest keeps the forecast draws of every window. The CRPS needs them.
- **Log densities.** With `log_density=True`, the backtest adds the log density of each observed value under the forecast. The log score needs them.
- **No look ahead.** A candidate reads only values that we know at the forecast origin. The Fourier features and the trend are functions of the calendar. The value of the same week one year before is observed, because a forecast is shorter than one year. The two candidates that read the series itself read only the rows before the origin.

All four candidates get the same key and the same windows.

``` python
HORIZON = 13  # weeks in one forecast: a quarter
NUM_DRAWS = 4_000  # posterior draws of one fit: four chains of 1_000


def make_nuts_fit(diagnostics: list[xr.Dataset]) -> FitFn:
    """Return a ``fit_fn`` that appends the sampler diagnostics of each fit to ``diagnostics``."""

    def nuts_fit(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        """Fit ``model`` on one training window and return the posterior draws."""
        mcmc = run_nuts(rng_key, model, train_data, train_covariates)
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
        min_train_window=2 * YEAR,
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
<xarray.Dataset> Size: 23MB
Dimensions:          (window: 28, step: 13, obs_dim: 1, sample: 4000, model: 4)
Coordinates:
  * window           (window) int64 224B 0 1 2 3 4 5 6 ... 21 22 23 24 25 26 27
    t1               (window) int64 224B 104 117 130 143 156 ... 416 429 442 455
    t2               (window) int64 224B 117 130 143 156 169 ... 429 442 455 468
  * step             (step) int64 104B 0 1 2 3 4 5 6 7 8 9 10 11 12
  * obs_dim          (obs_dim) int64 8B 0
  * model            (model) <U21 336B 'local level' ... 'exponential smoothing'
Dimensions without coordinates: sample
Data variables:
    truth            (window, step, obs_dim) float32 1kB 14.39 14.57 ... 14.67
    draws            (sample, window, step, obs_dim, model) float32 23MB 14.4...
    log_density      (window, step, obs_dim, model) float32 6kB 2.074 ... 1.716
    log_density_ess  (window, step, obs_dim, model) float32 6kB 2.345e+03 ......
```

xarray.Dataset

Dimensions:

- window: 28
- step: 13
- obs_dim: 1
- sample: 4000
- model: 4

Coordinates: (6)

window

(window)

int64

0 1 2 3 4 5 6 ... 22 23 24 25 26 27

&nbsp;

    array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,
           18, 19, 20, 21, 22, 23, 24, 25, 26, 27])

t1

(window)

int64

104 117 130 143 ... 416 429 442 455

&nbsp;

    array([104, 117, 130, 143, 156, 169, 182, 195, 208, 221, 234, 247, 260,
           273, 286, 299, 312, 325, 338, 351, 364, 377, 390, 403, 416, 429,
           442, 455])

t2

(window)

int64

117 130 143 156 ... 429 442 455 468

&nbsp;

    array([117, 130, 143, 156, 169, 182, 195, 208, 221, 234, 247, 260, 273,
           286, 299, 312, 325, 338, 351, 364, 377, 390, 403, 416, 429, 442,
           455, 468])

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

14.39 14.57 14.59 ... 14.71 14.67

&nbsp;

    array([[[14.390835 ],
            [14.5686245],
            [14.593975 ],
            [14.539822 ],
            [14.655001 ],
            [14.654854 ],
            [14.654233 ],
            [14.565454 ],
            [14.678893 ],
            [14.664326 ],
            [14.664984 ],
            [14.680727 ],
            [14.635716 ]],

           [[14.646905 ],
            [14.682478 ],
            [14.679604 ],
            [14.694638 ],
            [14.6901655],
            [14.677178 ],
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

14.4 14.45 14.48 ... 14.61 14.6

&nbsp;

    array([[[[[14.403902 , 14.447823 , 14.481671 , 14.481282 ]],

             [[14.590079 , 14.623426 , 14.595964 , 14.571523 ]],

             [[14.49942  , 14.574868 , 14.564756 , 14.570669 ]],

             ...,

             [[14.582706 , 14.690162 , 14.684556 , 14.748325 ]],

             [[14.5773535, 14.646859 , 14.669584 , 14.702287 ]],

             [[14.565224 , 14.622827 , 14.611783 , 14.661276 ]]],


            [[[14.695015 , 14.647602 , 14.61986  , 14.610615 ]],

             [[14.719101 , 14.662598 , 14.627518 , 14.643701 ]],

             [[14.69087  , 14.685005 , 14.731624 , 14.725613 ]],
    ...

             [[14.737236 , 14.627888 , 14.704981 , 14.666629 ]],

             [[14.731727 , 14.742884 , 14.699136 , 14.6717205]]],


            [[[14.709533 , 14.720612 , 14.683203 , 14.667575 ]],

             [[14.711359 , 14.637393 , 14.642661 , 14.640717 ]],

             [[14.723429 , 14.642881 , 14.570988 , 14.577718 ]],

             ...,

             [[14.650297 , 14.786925 , 14.687673 , 14.670457 ]],

             [[14.680143 , 14.64552  , 14.6798315, 14.663905 ]],

             [[14.698792 , 14.726392 , 14.613971 , 14.599636 ]]]]],
          shape=(4000, 28, 13, 1, 4), dtype=float32)

log_density

(window, step, obs_dim, model)

float32

2.074 1.1 -1.216 ... 1.95 1.716

&nbsp;

    array([[[[  2.0738726 ,   1.1004295 ,  -1.2156286 ,  -1.1076593 ]],

            [[  1.9843102 ,   0.46367168,   1.8186979 ,   1.6553526 ]],

            [[  0.28264713,   1.2232885 ,   1.33459   ,   1.6920977 ]],

            ...,

            [[  1.420476  ,   2.5124683 ,   2.2107363 ,   1.5071611 ]],

            [[  1.0117493 ,   2.1953163 ,   2.2202797 ,   1.3307476 ]],

            [[  1.5288801 ,   2.5723963 ,   2.4472914 ,   1.6658106 ]]],


           [[[  2.1622314 ,   2.2351904 ,   2.3328447 ,   2.0385923 ]],

            [[  2.1789913 ,   2.2704735 ,   1.3090639 ,   1.6035948 ]],

            [[  2.2655706 ,   2.4478235 ,   2.18357   ,   1.9994936 ]],
    ...

            [[  1.5702391 ,   1.8862734 ,   1.6887045 ,   2.4077806 ]],

            [[  2.5013266 ,   0.8703623 ,   1.7939835 ,   2.345868  ]]],


           [[[  2.587779  ,   1.1411781 ,   2.2514973 ,   2.5340185 ]],

            [[  2.6957312 ,   1.2634773 ,   2.1032724 ,   2.2873125 ]],

            [[  1.3733034 ,   0.29763794,   1.602109  ,   2.3754883 ]],

            ...,

            [[  0.43997002,  -1.0187578 ,   0.7401686 ,   0.73969364]],

            [[  1.8494186 ,   1.893692  ,   1.8862028 ,   2.4436808 ]],

            [[  2.0250473 ,   0.09596157,   1.9502745 ,   1.715805  ]]]],
          shape=(28, 13, 1, 4), dtype=float32)

log_density_ess

(window, step, obs_dim, model)

float32

2.345e+03 1.338e+03 ... 3.484e+03

&nbsp;

    array([[[[2345.4194 , 1338.1831 , 1837.6941 , 3511.583  ]],

            [[2184.075  , 1384.4377 , 3548.96   , 3712.4775 ]],

            [[ 670.2951 , 1848.1603 , 3420.3132 , 3661.274  ]],

            ...,

            [[1369.2772 , 3216.9746 , 3769.6965 , 3143.7065 ]],

            [[ 970.9851 , 2670.3914 , 3767.8457 , 2909.75   ]],

            [[1470.6348 , 3307.3162 , 3833.8877 , 3312.7615 ]]],


           [[[2743.5537 , 3066.6685 , 3932.0513 , 3935.9832 ]],

            [[2755.4897 , 3057.318  , 3451.7446 , 3683.8574 ]],

            [[2920.6204 , 3401.8943 , 3805.5144 , 3880.109  ]],
    ...

            [[1861.6539 , 3912.197  , 2855.188  , 3846.4749 ]],

            [[3231.4973 , 3256.6155 , 2988.313  , 3800.4802 ]]],


           [[[3356.7505 , 3367.331  , 3981.354  , 3982.683  ]],

            [[3503.685  , 3443.9321 , 3476.449  , 3969.4531 ]],

            [[2214.8374 , 3009.3965 , 2817.8633 , 3950.3406 ]],

            ...,

            [[1354.8717 , 3126.4849 , 1831.8026 , 3134.253  ]],

            [[2105.0808 , 3929.386  , 3105.985  , 3866.1392 ]],

            [[2320.417  , 3145.356  , 3184.5332 , 3483.9697 ]]]],
          shape=(28, 13, 1, 4), dtype=float32)

The function [`stacking_cells`](../../reference/stacking.stacking_cells.md) collects the four backtests into one `xarray.Dataset`. We call one observed value of one test window a **cell**. The backtest has $`28`$ windows of $`H = 13`$ weeks, which gives $`364`$ cells ($`28 \times 13`$).

For each cell the Dataset holds the observed value `truth`, and for each cell and candidate it holds the $`4{,}000`$ forecast `draws` and the `log_density`. The coordinate `t1` is the forecast origin of a window.

Before we look at the forecasts, we check the sampler. Recall from the *Model Diagnostics* section that we want no divergent transition and an $`\hat{R}`$ of at most $`1.01`$. Let's plot the two numbers of each fit.

``` python
# (model, window): the largest R-hat and the number of divergent transitions of each fit
backtest_diagnostics = xr.concat(
    [xr.concat(fits, dim="window") for fits in fit_diagnostics.values()], dim=cells["model"]
)

fig, (ax_rhat, ax_divergences) = plt.subplots(
    nrows=2, ncols=1, figsize=(12, 7), sharex=True, layout="constrained"
)

for name in candidates:
    diagnostics = backtest_diagnostics.sel(model=name)
    ax_rhat.plot(cells["t1"], diagnostics["rhat"], "o-", color=name.color, label=name)
    ax_divergences.plot(cells["t1"], diagnostics["divergences"], "o-", color=name.color)

ax_rhat.axhline(1.01, color="black", ls="--", label="threshold")
ax_rhat.set(ylabel=r"largest $\hat{R}$")
ax_divergences.yaxis.set_major_locator(MaxNLocator(integer=True))
ax_divergences.set(xlabel="forecast origin (week)", ylabel="divergent transitions")
fig.legend(loc="outside lower center", ncols=5)
fig.suptitle("Sampler Diagnostics of the Backtest", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-25-output-1.png)

Most fits pass the two checks. Here are the exceptions:

- **Divergent transitions.** Two fits of the local level have one divergent transition each, out of $`4{,}000`$ draws. All the other fits have none.
- **Early origins.** Before origin $`247`$, some fits of the local level and of the seasonal trend have a largest $`\hat{R}`$ between $`1.01`$ and $`1.06`$. These fits have few years of data for the $`52`$ Fourier coefficients.
- **Origins $`416`$ and $`455`$.** The local level has a largest $`\hat{R}`$ near $`1.3`$. A value this large means that the chains of these two fits do not agree.

We keep all the fits. Keep in mind that the forecasts of the local level at the origins $`416`$ and $`455`$ are less reliable than the others.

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
# the color of each candidate by its name, for the plots that read the names from a coordinate
colors = {name: name.color for name in Candidate}

fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
plot_by_window(ax, window_crps, colors)
fig.legend(loc="outside lower center", ncols=4)
ax.set(ylabel="CRPS")
ax.set_title("Backtest CRPS of the Candidates", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-26-output-1.png)

The order of the candidates changes over time:

- **Outlier.** The windows at the origins $`130`$ and $`143`$ have a CRPS near $`0.1`$ or above for every candidate. The first of them has the outlier of week $`130`$.
- **One year after the outlier.** At the origins $`182`$ and $`195`$, the seasonal difference and exponential smoothing are far worse than the other two candidates. Recall that both carry an unusual week over to the next year.
- **Seasonal trend.** It is close to the best candidate in the first windows. After about week $`280`$ it is the worst candidate in most windows. This is what we expected: the growth of the series stops, and the straight line keeps rising.
- **Local level and exponential smoothing.** The local level has the lowest CRPS, or is close to it, in most windows up to about week $`330`$. After that, exponential smoothing is the best candidate in most windows.

In the last window, three candidates have a CRPS near $`0.08`$, and only the local level stays near $`0.04`$. Recall that this fit of the local level is one of the two with a large $`\hat{R}`$.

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

Which windows should the weights come from? Weights always look good on the windows that they come from. In addition, a forecaster at a forecast origin knows only the windows that ended before it. We therefore give each window the weights that we learn from all the windows before it. In this way, no weight sees the values that it is scored on.

The first windows have few windows before them. We use the first $`8`$ windows, which cover two years, only to learn weights. We call the other $`20`$ windows the **scored windows**. Their origins go from week $`208`$ to week $`455`$.

Let's learn the weights of each scored window and plot them over the forecast origins.

``` python
NUM_WARM = 8  # the first windows, which only the weights use: two years
scored = slice(NUM_WARM, None)
scored_windows = cells["window"].isel(window=scored)  # (20,): the index of each scored window
cell_dims = ["window", "step", "obs_dim"]


def learn_crps_weights(num_windows: int) -> xr.DataArray:
    """Return the CRPS stacking weights, shape ``(model,)``, of the first windows."""
    # a: (model,), b: (model, model_other)
    past_terms = terms.isel(window=slice(0, num_windows)).mean(cell_dims)
    solution = crps_stacking_weights(past_terms["a"], past_terms["b"])
    assert solution["gap"] <= 1e-6  # the solver stops when this gap is below its tolerance
    return solution["weights"]


def plot_weights_by_origin(ax: plt.Axes, weights: xr.DataArray) -> None:
    """Draw ``weights``, shape ``(window, model)``, as one line per candidate."""
    origins = cells["t1"].sel(window=weights["window"])  # (window,)

    for name in candidates:
        ax.plot(origins, weights.sel(model=name), "o-", color=name.color, label=name)

    ax.set(xlabel="forecast origin (week)")


# (window, model): the weights of each scored window, from all the windows before it
crps_weights = xr.concat(
    [learn_crps_weights(window) for window in scored_windows.values.tolist()], dim=scored_windows
)

fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
plot_weights_by_origin(ax, crps_weights)
fig.legend(loc="outside lower center", ncols=4)
ax.set(ylabel="weight")
ax.set_title("CRPS Stacking Weights by Forecast Origin", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-27-output-1.png)

The weights change with the forecast origin:

- **Local level.** It has the largest weight at every origin, between $`0.54`$ and $`0.82`$.
- **Seasonal trend.** It starts with about a quarter of the weight. Its weight falls after origin $`273`$ and is close to zero from origin $`351`$ on.
- **Seasonal difference.** It gets no weight at any origin.
- **Exponential smoothing.** Its weight stays near $`0.15`$ up to origin $`338`$ and then rises to $`0.33`$.

The weights follow the change that we saw in the CRPS of the candidates, with a delay. A weight uses all the earlier windows, so it moves slowly.

Note that the weights do not rank the candidates one by one. A candidate gets weight only when it lowers the CRPS of the mixture, either with a low error of its own or with forecasts that differ from those of the other candidates.

Next, let's compare the stacked forecast with each candidate in the scored windows. We compare six forecasts: the four candidates, the mixture with **equal weights** and the mixture with the weights of CRPS stacking. We expect the stacked forecast to be close to the best candidate of each period.

The CRPS of a forecast is an expectation over its draws, so a window gives one number for each forecast. We plot this number for each scored window, and its mean over the windows.

``` python
class Mixture(StrEnum):
    """The names of the mixtures of the candidates."""

    EQUAL_WEIGHTS = "equal weights"
    CRPS_STACKING = "CRPS stacking"
    LOG_SCORE_STACKING = "log-score stacking"


forecast_colors = colors | dict(zip(Mixture, ["black", "C4", "C8"], strict=True))
stacked = (Mixture.CRPS_STACKING, Mixture.LOG_SCORE_STACKING)

equal_weights = xr.full_like(crps_weights, 1 / len(candidates))  # (window, model)
# (forecast, window, model): the weights of the six forecasts in each scored window
forecast_weights = xr.concat(
    [
        single_weights.expand_dims(window=scored_windows.values, axis=1),
        equal_weights.expand_dims(forecast=[Mixture.EQUAL_WEIGHTS]),
        crps_weights.expand_dims(forecast=[Mixture.CRPS_STACKING]),
    ],
    dim="forecast",
)


def plot_scores(scores: xr.DataArray, *, title: str, score_label: str, fmt: str) -> None:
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


scored_terms = terms.isel(window=scored)
# (window, forecast): the mean CRPS of each forecast in each scored window
scored_crps = mixture_crps(scored_terms["a"], scored_terms["b"], forecast_weights).mean(
    ["step", "obs_dim"]
)
plot_scores(
    scored_crps, title="Backtest CRPS in the Scored Windows", score_label="CRPS", fmt="{:.4f}"
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-28-output-1.png)

The stacked forecast has the lowest mean CRPS of the six forecasts:

- **Against the candidates.** The stacked forecast has $`0.0251`$. The best candidate is the local level with $`0.0262`$, so the stacked forecast is about $`4\%`$ lower. Exponential smoothing has $`0.0284`$.
- **Against equal weights.** The stacked forecast is about $`15\%`$ lower than equal weights ($`0.0297`$).

As expected, the stacked forecast stays close to the best candidate of each period. It is close to the local level in the first half of the scored windows and between the local level and exponential smoothing in the second half. Where one of the two is poor, the CRPS of the stacked forecast is between theirs.

The gain over the best candidate is small. How does it compare with the differences between single windows? Let's plot, for each scored window, the CRPS of the stacked forecast minus the CRPS of the local level. A bar below zero is a window where the stacked forecast is better.

``` python
stacking_crps = scored_crps.sel(forecast=Mixture.CRPS_STACKING)  # (window,)
# (window,): the CRPS of the stacked forecast minus the CRPS of the local level
difference = stacking_crps - scored_crps.sel(forecast=Candidate.LOCAL_LEVEL)
num_lower = (difference < 0).sum().item()
mean_label = (
    f"mean {difference.mean().item():.4f} "
    f"(standard deviation over the windows {difference.std(ddof=1).item():.4f})"
)

fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
ax.bar(
    scored_crps["t1"],
    difference,
    width=0.6 * HORIZON,
    color=forecast_colors[Mixture.CRPS_STACKING],
    label=f"stacking lower in {num_lower} of {difference.sizes['window']} windows",
)
ax.axhline(0.0, color="black")
ax.axhline(difference.mean().item(), color="black", ls="--", label=mean_label)
fig.legend(loc="outside lower center", ncols=2)
ax.set(xlabel="forecast origin (week)", ylabel="CRPS difference")
ax.set_title("CRPS of Stacking Minus CRPS of the Local Level", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-29-output-1.png)

Single windows differ by up to nine times the mean gain:

- **Mean.** The mean difference is $`-0.0011`$.
- **Spread.** The differences have a standard deviation of $`0.0040`$ over the windows. In single windows the stacked forecast is up to about $`0.01`$ better and up to about $`0.006`$ worse.
- **Count.** The stacked forecast is better in $`13`$ of the $`20`$ windows.

With $`20`$ windows, we cannot tell the stacked forecast and the local level apart. On average, the stacked forecast was not worse than the best candidate, although no weight knew which candidate this would be.

Two choices could drive this result. The first one is that we keep the two fits of the local level with a large $`\hat{R}`$, at the origins $`416`$ and $`455`$. The second one is that we learn the weights again at each origin. Let's compute the mean CRPS again without these two windows, and with the weights of the first scored origin for all the scored windows.

``` python
# (window, forecast): the three forecasts that we compare
compared = scored_crps.sel(
    forecast=[Mixture.CRPS_STACKING, Candidate.LOCAL_LEVEL, Candidate.EXPONENTIAL_SMOOTHING]
)
others = ~compared["t1"].isin([416, 455])  # (window,): False at the two origins
# (window,): the CRPS with the weights of the first scored origin for all the scored windows
first_weights = crps_weights.isel(window=0, drop=True)  # (model,)
first_crps = mixture_crps(scored_terms["a"], scored_terms["b"], first_weights).mean(
    ["step", "obs_dim"]
)
# (forecast, window): these weights change the stacked forecast only
first_kept = xr.where(compared["forecast"] == Mixture.CRPS_STACKING, first_crps, compared)
cases = xr.DataArray(
    ["all scored windows", "without origins 416 and 455", "first weights kept"], dims="case"
)

# (case, forecast): the mean CRPS over the windows of each case
case_means = [
    compared.mean("window"),
    compared.isel(window=others).mean("window"),
    first_kept.mean("window"),
]
xr.concat(case_means, dim=cases).to_pandas().round(4)
```

| forecast                    | CRPS stacking | local level | exponential smoothing |
|-----------------------------|---------------|-------------|-----------------------|
| case                        |               |             |                       |
| all scored windows          | 0.0251        | 0.0262      | 0.0284                |
| without origins 416 and 455 | 0.0236        | 0.0250      | 0.0251                |
| first weights kept          | 0.0276        | 0.0262      | 0.0284                |

The table shows the mean CRPS of the three forecasts in each case:

- **Without the two windows.** The stacked forecast is still ahead, with $`0.0236`$ against $`0.0250`$ for the local level and $`0.0251`$ for exponential smoothing. The two fits do not decide the result.
- **First weights kept.** With the weights of the first scored origin, the stacked forecast has $`0.0276`$ and is behind the local level. These weights keep about a quarter of the weight on the seasonal trend, which fails later. The update of the weights matters.

Next, we learn the weights with the second metric.

## Log Score Stacking

The second way to learn the weights uses the log densities. Let $`p_{ck}`$ be the density that candidate $`k`$ forecasts at the observed value of cell $`c`$. The log score of the mixture in this cell is

``` math
\log \sum_{k=1}^{K} w_k \, p_{ck} .
```

The function [`stacking_weights`](../../reference/stacking.stacking_weights.md) returns the weights with the highest mean of this log score over the cells. This is the stacking of [Yao et al. (2018)](https://doi.org/10.1214/17-BA1091), with the cells of a backtest in the place of their leave-one-out predictions. The solver starts from the update of [Cover (1984)](https://doi.org/10.1109/TIT.1984.1056869) for the weights of a mixture, and it takes larger steps with the SQUAREM method of [Varadhan and Roland (2008)](https://doi.org/10.1111/j.1467-9469.2007.00585.x).

The two metrics use a forecast in different ways. The CRPS depends on distances. The log score depends only on the density at the observed value, so one very low density can dominate the mean.

Before we use the log densities, we check them, because they are estimates. The forecast density of a candidate is an average over its posterior, and it has no closed form. For each posterior draw, the backtest simulates one path of the model over the $`H`$ weeks. It then averages the density of the observed value over the $`4{,}000`$ paths (see [`forecast_log_density`](../../reference/predictive.forecast_log_density.md)).

The **effective sample size** of this average is the number of paths that carry it. A value near $`4{,}000`$ means that all the paths count. A value of a few paths means that the estimate is noisy and too low.

Let's plot the median effective sample size over the windows at each forecast step.

``` python
# (step, model): the median over the windows of the effective sample size of a cell
median_ess = cells["log_density_ess"].median(["window", "obs_dim"])
assert (cells["log_density_ess"] < 100).mean() < 0.01  # less than 1% of the estimates are weak
# the first-order estimate of the bias of each log density, in nats: (window, step, obs_dim, model)
bias = -(1 / cells["log_density_ess"] - 1 / NUM_DRAWS) / 2
assert abs(bias.mean(cell_dims)).max() < 1e-3  # the mean over the cells, for every candidate

fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")

for name in candidates:
    ax.plot(median_ess["step"] + 1, median_ess.sel(model=name), "o-", color=name.color, label=name)

fig.legend(loc="outside lower center", ncols=4)
ax.set(xlabel="forecast step (weeks ahead)", ylabel="median ESS", ylim=(0, NUM_DRAWS))
ax.set_title("Effective Sample Size of the Density Estimates", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-31-output-1.png)

The estimates rest on many paths, which is good! The median is about $`2{,}000`$ or more of $`4{,}000`$ at every step for every candidate, and less than $`1\%`$ of all the estimates have a value below $`100`$.

The local level has the lowest values at the late steps, where its simulated level has spread the most. Exponential smoothing stays near $`4{,}000`$. This is consistent with its small share $`\alpha`$: its level moves little over $`H`$ weeks, so its paths stay close to each other.

We can also estimate how far such an estimate is off. Let $`S`$ be the number of paths and $`\text{ESS}`$ the effective sample size of a cell. With independent paths, the average has a squared relative standard error of $`1 / \text{ESS} - 1 / S`$. Its logarithm is then too low by about half of this value,

``` math
\frac{1}{2} \left( \frac{1}{\text{ESS}} - \frac{1}{S} \right)
```

on average ([Vehtari and Bockting, 2026](https://arxiv.org/abs/2611.41286)). The second `assert` checks that the mean of this bias over the cells is below $`0.001`$ for every candidate. Note that the formula is too small for a cell that few paths carry, which is why we also count these cells.

The estimates are good enough to learn from. As in the *CRPS Stacking* section, each scored window gets the weights from all the windows before it. Let's plot the weights of the two metrics side by side.

``` python
def learn_log_weights(num_windows: int) -> xr.DataArray:
    """Return the log-score stacking weights, shape ``(model,)``, of the first windows."""
    solution = stacking_weights(cells["log_density"].isel(window=slice(0, num_windows)))
    assert solution["gap"] <= 2e-6  # the solver stops when this gap is below its tolerance
    return solution["weights"]


# (window, model): the weights of each scored window, from all the windows before it
log_weights = xr.concat(
    [learn_log_weights(window) for window in scored_windows.values.tolist()], dim=scored_windows
)
assert abs(log_weights - crps_weights).max() < 0.15

fig, axes = plt.subplots(ncols=2, figsize=(12, 5), sharey=True, layout="constrained")

for ax, name, weights in zip(axes, stacked, [crps_weights, log_weights], strict=True):
    plot_weights_by_origin(ax, weights)
    ax.set(title=name)

axes[0].set(ylabel="weight")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
fig.suptitle("Stacking Weights by Metric", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-32-output-1.png)

The two metrics agree on the pattern. With the log score, the local level again has the largest weight at every origin, the seasonal trend loses its weight, and exponential smoothing gains weight at the late origins. The seasonal difference gets a weight of up to about $`0.05`$ at a few origins. The weights of the two metrics differ by less than $`0.15`$ at every origin, which the `assert` checks.

Next, we score the forecasts in the scored windows with [`log_score`](../../reference/stacking.log_score.md). We now compare seven forecasts, because we have two stacked forecasts. Since the weights are similar, we expect the two stacked forecasts to have almost the same log score.

``` python
forecast_weights = xr.concat(
    [forecast_weights, log_weights.expand_dims(forecast=[Mixture.LOG_SCORE_STACKING])],
    dim="forecast",
)
# (window, forecast): the mean log score of each forecast in each scored window
scored_log_score = log_score(cells["log_density"].isel(window=scored), forecast_weights).mean(
    ["step", "obs_dim"]
)

plot_scores(
    scored_log_score,
    title="Backtest Log Score in the Scored Windows",
    score_label="log score",
    fmt="{:.3f}",
);
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-33-output-1.png)

The log score orders the forecasts as the CRPS does, where now higher is better:

- **Stacked forecasts.** The two stacked forecasts are the best, with $`1.793`$ for the weights of log-score stacking and $`1.786`$ for the weights of CRPS stacking. As expected, they are close to each other.
- **Local level and exponential smoothing.** The local level has $`1.725`$ and exponential smoothing has $`1.683`$.
- **Equal weights.** They have $`1.593`$, below the two best candidates.
- **Seasonal difference and seasonal trend.** They have $`1.238`$ and $`0.823`$. The low value of the seasonal trend is consistent with forecasts that are too high after the growth stops, so that the observed values are in their tail.

Recall that the mean bias of a log density is below $`0.001`$. The log scores of the candidates differ by $`0.04`$ and more, so the bias does not change their order.

What does a difference in the log score mean? The forecast of log-score stacking is $`0.07`$ above the local level ($`1.793`$ against $`1.725`$). A difference of $`0.07`$ in the mean log score is a factor of $`e^{0.07} \approx 1.07`$ in the density.

This stacked forecast therefore gives an observed value about $`7\%`$ more density than the local level does, in the geometric mean over the scored weeks.

The solvers return one weight vector for each origin, and nothing about how certain it is. Next, we estimate this uncertainty.

## Weight Uncertainty

We saw that the weights move from origin to origin. How well does a backtest determine them? We answer this for the weights that we would use today, which come from all the $`28`$ windows. Let's first compute these weights with the two solvers.

``` python
num_windows = cells.sizes["window"]
# (forecast, model): the weights of each metric from all the windows
final_weights = xr.concat(
    [
        learn_crps_weights(num_windows).expand_dims(forecast=[Mixture.CRPS_STACKING]),
        learn_log_weights(num_windows).expand_dims(forecast=[Mixture.LOG_SCORE_STACKING]),
    ],
    dim="forecast",
)

fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
sns.barplot(
    data=final_weights.to_dataframe(),
    x="model",
    y="weights",
    hue="forecast",
    palette=forecast_colors,
    saturation=1,
    errorbar=None,
    legend=False,
    ax=ax,
)

for bars, label in zip(ax.containers, final_weights["forecast"].values, strict=True):
    bars.set_label(label)
    ax.bar_label(bars, fmt="{:.2f}")

fig.legend(loc="outside lower center", ncols=2)
ax.set(xlabel=None, ylabel="weight")
ax.set_title("Stacking Weights from All Windows", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-34-output-1.png)

With all the windows, both metrics give the local level about $`0.7`$ and exponential smoothing about $`0.3`$. The other two candidates get no weight.

[Yao et al. (2022)](https://doi.org/10.1214/21-BA1287) treat stacking as a problem of Bayesian inference: the log score of the mixture is the log likelihood of the weights, and the weights get a prior. In their model, the weights change with the inputs and have a hierarchical prior.

We keep one weight vector for all the cells and give it a flat prior, so every weight vector is equally likely before we see the backtest. The posterior then shows which weights the backtest supports.

Before we write the model, let's think about how much information the backtest has. The $`H`$ weeks of a window come from one fit and one forecast origin. A forecast that starts too high is too high for many weeks, so the $`H`$ weeks are not $`H`$ independent observations.

We therefore count one observation per window: a window adds its mean log score over the $`H`$ weeks to the log likelihood.

This is a choice, and it is a conservative one. With the sum in the place of the mean, every week would count as one observation, and the posterior would be narrower. The posterior can still be too narrow: the windows are not independent either, because the same candidate is the better one for several windows in a row (see the *Backtest CRPS in the Scored Windows* figure).

Let $`n`$ be the number of windows, and let $`C_i`$ be the set of the $`H`$ cells of window $`i`$. The model is

``` math
\begin{align*}
w &\sim \text{Dirichlet}(1, \dots, 1), \\
\log p(\text{backtest} \mid w) &= \sum_{i=1}^{n} \frac{1}{H} \sum_{c \in C_i} \log \sum_{k=1}^{K} w_k \, p_{ck} .
\end{align*}
```

In the model function, `numpyro.factor` adds the term of each window to the log density. At first sight, a `numpyro.sample` site with observed values looks more natural. Such a site needs the forecast of each candidate as a distribution. The backtest keeps draws of each forecast and its density at the observed value, $`p_{ck}`$, but no distribution. We therefore add the log likelihood directly.

The NumPyro tutorial [Bayesian Hierarchical Stacking: Well Switching Case Study](https://num.pyro.ai/en/stable/tutorials/bayesian_hierarchical_stacking.html) implements the model of Yao et al. (2022) for a data set without a time order. Here is how it compares with our model:

- **Scores.** The tutorial scores each model with leave-one-out cross-validation, which suits observations without a time order. We score each candidate with a backtest, so that a forecast never uses later weeks.
- **Weights.** In the tutorial, the weights of an observation are a softmax of a linear function of its features, and the coefficients of the discrete features have a hierarchical prior. Here, one weight vector serves all the cells. It changes over time only because we learn it again at each forecast origin.
- **Likelihood.** Both add the log score of the mixture to the log density with `numpyro.factor`. The tutorial adds one term per observation, and we add one term per window.
- **Metric.** The tutorial uses the log score. We also learn weights from the CRPS, which needs no density.

The function [log_score](../../reference/stacking.log_score.md#numpyro_forecast.stacking.log_score) also takes plain arrays and then returns a JAX array, which is what a model needs. Let's write the model and look at its graph.

``` python
def stacking_model(log_density: Array) -> None:
    """Flat prior on the weights, with the mean log score of each window as the likelihood."""
    num_windows, num_models = log_density.shape[0], log_density.shape[-1]
    weights = numpyro.sample("weights", dist.Dirichlet(jnp.ones(num_models)))
    # (window,): the mean log score of the mixture over the weeks of each window
    window_score = log_score(log_density, weights).mean(axis=(-2, -1))

    with numpyro.plate("window", num_windows):
        numpyro.factor("log_score", window_score)


log_density = jnp.asarray(cells["log_density"])  # (window, step, obs_dim, model)
numpyro.render_model(stacking_model, model_args=(log_density,), render_distributions=True)
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-35-output-1.svg)

The model has one latent site, `weights`, with one entry per candidate. The site [log_score](../../reference/stacking.log_score.md#numpyro_forecast.stacking.log_score) is inside the `window` plate: it holds the $`28`$ terms of the log likelihood, one per window.

What does the prior imply for the forecast? The forecast density of a week, $`\sum_k w_k \, p_k(y)`$, is linear in the weights. Its mean over the prior is therefore the mixture with the prior mean of the weights, which is $`1 / K`$ for every candidate. In other words, the prior predictive distribution of a week is the forecast with equal weights, which we already scored in the two sections before.

A prior predictive check of the observed values tells us nothing more about this prior. What we can compare are the prior and the posterior of the weights themselves. We draw the weights from the prior with `Predictive` and from the posterior with NUTS, and we check the sampler as in the *Model Diagnostics* section.

``` python
rng_key, prior_key = random.split(rng_key)
prior_predictive = Predictive(stacking_model, num_samples=NUM_DRAWS, return_sites=["weights"])
prior_weights = prior_predictive(prior_key, log_density)  # weights: (4_000, 4)

rng_key, rng_subkey = random.split(rng_key)
weights_mcmc = MCMC(
    NUTS(stacking_model), num_warmup=1_000, num_samples=1_000, num_chains=4, progress_bar=False
)
weights_mcmc.run(rng_subkey, log_density, extra_fields=("energy",))
weights_tree = az.from_numpyro(
    weights_mcmc,
    prior=prior_weights,
    coords={"model": cells["model"].values},
    dims={"weights": ["model"]},
)
assert not az.diagnose(
    weights_tree, ess_threshold=ESS_PER_CHAIN * weights_mcmc.num_chains, show_diagnostics=False
)

az.summary(weights_tree, var_names=["weights"], kind="stats", round_to=2)
```

|                                  | mean | sd   | hdi94_lb | hdi94_ub |
|----------------------------------|------|------|----------|----------|
| weights\[local level\]           | 0.51 | 0.19 | 0.15     | 0.85     |
| weights\[seasonal trend\]        | 0.09 | 0.08 | 0.00     | 0.24     |
| weights\[seasonal difference\]   | 0.11 | 0.10 | 0.00     | 0.29     |
| weights\[exponential smoothing\] | 0.29 | 0.18 | 0.00     | 0.61     |

The sampler passes the four checks. The posterior means differ from the solutions of the solvers: the local level has a mean weight of $`0.51`$, and the two candidates without weight in the solutions have about $`0.1`$ each.

Let's plot the prior and the posterior of each weight together with the two solutions.

``` python
pc = az.plot_prior_posterior(
    weights_tree,
    var_names=["weights"],
    kind="hist",
    cols=["model"],
    col_wrap=2,
    aes={"color": ["model"], "linestyle": ["group"]},
    aes_by_visuals={"dist": ["color", "linestyle"]},
    color=[name.color for name in candidates],
    linestyle=["--", "-"],
    visuals={"legend": False},
    figure_kwargs={"figsize": (12, 7), "sharex": True, "layout": "constrained"},
)

for name in candidates:
    ax = pc.get_target("weights", {"model": name})
    ax.set_title(name.title())

    for solution in final_weights["forecast"].values:
        weight = final_weights.sel(forecast=solution, model=name).item()
        ax.axvline(weight, color=forecast_colors[solution], lw=3, label=solution)

# one legend entry for the prior and one for the posterior, each in the colors of the four panels
densities = pc.viz["dist"]["weights"]
prior_lines = tuple(densities.sel(group="prior", model=name).item() for name in candidates)
posterior_lines = tuple(densities.sel(group="posterior", model=name).item() for name in candidates)
solution_lines, solution_labels = ax.get_legend_handles_labels()

fig = pc.viz["figure"].item()
fig.legend(
    handles=[prior_lines, posterior_lines, *solution_lines],
    labels=["prior", "posterior", *solution_labels],
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    handlelength=4,
    loc="outside lower center",
    ncols=4,
)
fig.suptitle("Prior and Posterior of the Stacking Weights", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-37-output-1.png)

The backtest moves the weights away from the prior, but the posterior stays wide. The $`94\%`$ HDI of the weight of the local level goes from $`0.15`$ to $`0.85`$, and the intervals of the other three candidates start at zero.

At first sight, the position of the two solutions looks strange: for the seasonal trend and the seasonal difference they are at zero, at the edge of the posterior, where the two lines overlap. The reason is that [stacking_weights](../../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) returns the mode of the posterior, and the table above shows its mean. The prior is flat, so the weights with the highest log score are the mode of the posterior. This mode is at the edge of the set of valid weights, where two weights are zero.

The posterior mean averages over all the weights that the $`28`$ windows cannot tell apart, and most of them give every candidate some weight.

We can check the claim about the mode. No posterior draw of the weights should have a higher mean log score than the solution of [stacking_weights](../../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights).

``` python
posterior_weights = weights_tree["posterior"].to_dataset()["weights"]  # (chain, draw, model)
# (chain, draw): the mean log score over all the cells of each posterior draw of the weights
draw_objective = log_score(cells["log_density"], posterior_weights).mean(cell_dims)
log_solution = final_weights.sel(forecast=Mixture.LOG_SCORE_STACKING, drop=True)  # (model,)
solver_objective = log_score(cells["log_density"], log_solution).mean()
assert draw_objective.max() <= solver_objective + 2e-6  # the tolerance of the solver
```

The check passes: the solver found the maximum.

Here are two important remarks on how to read these weights:

- **Weight of zero.** A weight of zero says that the mixture did not need the candidate in these windows. It does not say that the candidate is wrong. The $`94\%`$ HDI of the seasonal trend goes up to $`0.24`$, and the one of the seasonal difference up to $`0.29`$.
- **Updates.** The $`28`$ windows determine the weights only loosely. This agrees with the weights of the two sections before, which moved between the origins. It is one more reason to learn the weights again when new windows arrive.

For a forecast we need one weight vector. We use the solution of CRPS stacking. The two solutions are almost the same ($`0.70`$ against $`0.69`$ for the local level), so this choice changes little.

## Stacked Forecast

The function [`stack_forecasts`](../../reference/stacking.stack_forecasts.md) draws sample paths from the mixture. It gives each sample path of a window to one candidate, and the shares of the candidates follow the weights. A sample path of the stacked forecast is therefore a whole path of one candidate over the $`H`$ weeks, and not a path that changes its candidate from week to week.

First, we look at the forecasts that we have already scored: the scored windows, each with the weights of CRPS stacking at its origin. The backtest kept the draws, so we need no new fit. The test windows follow each other without a gap, so we show them along one time axis.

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
scored_draws = cells["draws"].isel(window=scored)  # (sample, window, step, obs_dim, model)
# (sample, window, step, obs_dim): each sample path of a window comes from one candidate
stacked_draws = stack_forecasts(stacking_key, scored_draws, crps_weights)
scored_weeks = (cells["t1"] + cells["step"]).isel(window=scored)  # (window, step)

fig, ax = plot_stacked_bands(
    stacked_draws.stack(time=["window", "step"]).transpose("sample", "time", "obs_dim"),
    scored_weeks.stack(time=["window", "step"]),
)
# the observed series from two quarters before the first scored week to the last one
shown = slice(scored_weeks.min().item() - 2 * HORIZON, scored_weeks.max().item() + 1)
ax.plot(time[shown], data[shown, 0], color="black", label="observed")

for origin in cells["t1"].isel(window=scored).values:
    origin_line = ax.axvline(origin, color="black", ls=":")

origin_line.set_label("forecast origin")
fig.legend(loc="outside lower center", ncols=4)
ax.set_title("Stacked Forecasts of the Scored Windows", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-39-output-1.png)

The stacked forecast follows the series through the scored weeks, and it has the yearly drops. The observed values outside the $`94\%`$ band are mostly sharp drops of one week.

Let's measure this with the **coverage**: the share of the observed values inside an interval of the forecast. The function [`eval_coverage`](../../reference/evaluate.eval_coverage.md) uses the central interval. For example, the central $`94\%`$ interval goes from the $`3\%`$ quantile to the $`97\%`$ quantile of the draws. For a well calibrated forecast, the coverage is close to the nominal value of the interval.

Mixing adds the disagreement between the candidates to the spread of each candidate. If every candidate is calibrated, the mixture is therefore too wide: its intervals cover more than their nominal share ([Gneiting and Ranjan, 2013](https://doi.org/10.1214/13-EJS823)). The candidates need not be calibrated, so we have to check.

``` python
rng_key, equal_key = random.split(rng_key)
equal_draws = stack_forecasts(equal_key, scored_draws, equal_weights)
# (sample, window, step, obs_dim, forecast): the draws of the six forecasts
forecast_draws = xr.concat(
    [
        scored_draws.rename(model="forecast"),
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
    scored_coverage = coverage(forecast_draws, cells["truth"].isel(window=scored), prob)
    sns.barplot(
        data=scored_coverage.to_dataframe(name="coverage"),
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
fig.suptitle("Backtest Coverage in the Scored Windows", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-40-output-1.png)

The wide interval of the stacked forecast is well calibrated: it covers $`95\%`$ of the observed values, against a nominal $`94\%`$. Its $`50\%`$ interval covers $`61\%`$, so the center of the stacked forecast is too wide. Exponential smoothing alone covers $`68\%`$, so the figure cannot tell how much of this comes from mixing.

The candidates differ more. The intervals of the local level are close to nominal, with $`54\%`$ and $`93\%`$. Exponential smoothing has the widest center, with $`68\%`$. The $`50\%`$ interval of the seasonal trend covers only $`20\%`$, which is consistent with forecasts that are too high after the growth stops.

### Next Quarter

Finally, we make the forecast that we would use: the $`H`$ weeks after the end of the data. We use the weights of CRPS stacking from all $`28`$ windows, which we saw in the *Weight Uncertainty* section: $`0.70`$ for the local level and $`0.30`$ for exponential smoothing.

For the forecast, each candidate uses its fit on the whole series from the *Model Fitting* section, and covariates that go $`H`$ weeks past the data. Then [stack_forecasts](../../reference/stacking.stack_forecasts.md#numpyro_forecast.stacking.stack_forecasts) mixes the four sets of draws. The dashed lines show the median forecast of each candidate, and the solid line shows the mean of the stacked forecast.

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
crps_solution = final_weights.sel(forecast=Mixture.CRPS_STACKING, drop=True)  # (model,)
rng_key, rng_subkey = random.split(rng_key)
future_stacked = stack_forecasts(rng_subkey, future_draws, crps_solution)  # (4_000, 13, 1)
future_weeks = duration + future_stacked["step"]  # (13,)

fig, ax = plot_stacked_bands(future_stacked, future_weeks)
candidate_medians = future_draws.median("sample").isel(obs_dim=0)  # (step, model)

for name in candidates:
    ax.plot(future_weeks, candidate_medians.sel(model=name), color=name.color, ls="--", label=name)

ax.plot(
    future_weeks,
    future_stacked.mean("sample").isel(obs_dim=0),  # (step,)
    color=forecast_colors[Mixture.CRPS_STACKING],
    lw=3,
    label="stacked mean",
)
ax.plot(time[-YEAR:], data[-YEAR:, 0], color="black", label="observed")
fig.legend(loc="outside lower center", ncols=4)
ax.set_title("Stacked Forecast of the Next Quarter", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-41-output-1.png)

The last observed week has a sharp drop, as at the end of other years. All four candidates forecast a low first week and a return to the usual level in the second week.

After that, the medians show how the candidates differ. The seasonal trend extends the old growth and forecasts the highest values. The local level forecasts the lowest values in most weeks.

The stacked forecast is a mixture of the local level and exponential smoothing, so its bands lie around the medians of these two. Its mean, the solid line, runs between these two medians. It is closer to the median of the local level, which has the larger weight.

In the last section we come back to the cost of a backtest.

## Faster Backtests

Every window of a backtest costs one MCMC fit, and this cost limits the number of forecast origins that we can score. For some models, the package can skip most of these fits. Here is the idea: the posterior with a few more weeks of data is close to the posterior before.

[Bürkner et al. (2020)](https://doi.org/10.1080/00949655.2020.1783262) use this with **Pareto smoothed importance sampling** (PSIS, [Vehtari et al., 2024](https://jmlr.org/papers/v25/19-556.html)). Each draw of the last fit gets a weight: the ratio of the joint density of the model on the new training weeks to its joint density on the weeks of the fit. The weighted draws then stand in for a new fit.

The function [`make_psis_fit`](../../reference/evaluate.make_psis_fit.md) wraps a `fit_fn` with this logic. At each origin it keeps the last fit only when two guards pass, and it calls the wrapped `fit_fn` again when one of them fails:

- **Pareto $`\hat{k}`$.** This diagnostic measures how heavy the tail of the weights is. It must be at most $`0.7`$.
- **Effective sample size.** The effective sample size of the weights must be at least half of the number of draws, which is $`2{,}000`$ here.

The method needs a posterior with the same sites at every origin, and it works best with few sites. Of our candidates, we choose the seasonal difference, which has four scalar sites. The local level has one latent value per week, so it would be fitted again at every origin.

The reuse saves most when the origins are close together. We therefore run a backtest with a forecast origin at every week from the origin of the $`19`$th window on. We run it twice, to compare the cost: first with the reuse of fits, and then with a fit at every origin.

``` python
NUM_LAST = 10  # the last windows of the backtest, which the weekly origins cover


def run_weekly_backtest(fit_fn: FitFn) -> list[BacktestResult]:
    """Backtest the seasonal difference with an origin at every week of the last windows."""
    return backtest(
        backtest_key,
        lambda: seasonal_difference,
        data,
        covariates,
        fit_fn=fit_fn,
        # the first origin is the origin of the 19th window of the backtest
        min_train_window=cells["t1"].isel(window=-NUM_LAST).item(),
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
    "reuse of fits": Candidate.SEASONAL_DIFFERENCE.color,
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

The lower panel shows when a new fit comes. After a fit, the effective sample size of the weights starts near $`4{,}000`$ and falls as weeks are added. When it is below the guard of $`2{,}000`$, the model is fitted again. The Pareto $`\hat{k}`$ stays far below its guard at every origin, so here the effective sample size alone decides.

The distance between two fits changes a lot: the first three fits last for less than $`10`$ weeks each, and one fit lasts for almost $`40`$ weeks.

Why are the first fits so short? One explanation is the length of the history: a fit on fewer weeks has a wider posterior, and a new week changes a wider posterior more. We can test it. If the history were the reason, a backtest that starts earlier would have even shorter fits at its first origins.

Let's run the reuse of fits again from week $`208`$, the origin of the first scored window. This check needs no forecasts, so we call the `fit_fn` that [make_psis_fit](../../reference/evaluate.make_psis_fit.md#numpyro_forecast.evaluate.make_psis_fit) returns directly at each origin, as [backtest](../../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) does. Then we plot the number of weeks from each fit to the next one.

``` python
early_history: list[PsisRecord] = []
early_diagnostics: list[xr.Dataset] = []
early_fit = make_psis_fit(
    make_nuts_fit(early_diagnostics),
    k_threshold=K_GUARD,
    min_ess_fraction=ESS_FRACTION,
    history=early_history,
)
first_origin = cells["t1"].isel(window=NUM_WARM).item()  # 208
early_origins = range(first_origin, psis["origin"][-1] + 1)  # up to the last weekly origin

for origin in early_origins:
    # the posterior of the weeks before the origin: the last fit with new weights, or a new fit
    origin_key = random.fold_in(backtest_key, origin)
    early_fit(origin_key, seasonal_difference, data[:origin], covariates[:origin])

early_fits = [
    origin for origin, record in zip(early_origins, early_history, strict=True) if record.refit
]
fit_lives = [after - before for before, after in pairwise(early_fits)]  # the last fit is open
# the new fits pass the two checks of the Backtest section
early_fit_diagnostics = xr.concat(early_diagnostics, dim="fit")
assert early_fit_diagnostics["divergences"].sum() == 0
assert early_fit_diagnostics["rhat"].max() <= 1.01

fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
bars = ax.bar(early_fits[:-1], fit_lives, width=4, color=reuse_color)
ax.bar_label(bars, padding=2)
ax.margins(y=0.15)  # room for the labels of the tallest bars
ax.set_xticks(early_fits[:-1])  # one tick per fit, so that its origin can be read
ax.tick_params(axis="x", labelrotation=90)
ax.set(xlabel="forecast origin of the fit (week)", ylabel="weeks until the next fit")
ax.set_title("Weeks That a Fit Lasts", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-44-output-1.png)

The history is not the reason:

- **Early fits.** The first four fits have the shortest history, and they last for $`18`$ to $`26`$ weeks.
- **Short fits.** The next seven fits last for $`12`$ weeks or less. They start between the origins $`296`$ and $`351`$.
- **Late fits.** The fits after them last longer again: $`16`$, $`24`$ and $`37`$ weeks.

The short fits start where the seasonal difference forecasts poorly: in the *Backtest CRPS of the Candidates* figure, its CRPS rises from origin $`286`$ and has a peak at origin $`312`$. The match is loose, because the shortest fits come after the peak, at the origins $`336`$ to $`351`$. A likely reason is that weeks that surprise the model change its posterior more, so that the weights of an old fit degrade faster. We do not test this here.

Next, let's compare the cost of the two weekly backtests: the number of fits and the time of the fits and the forecasts.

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

![](model_stacking_files/figure-html/_src-model_stacking-cell-45-output-1.png)

The reuse of fits needs $`7`$ fits for the $`119`$ origins, which is $`17`$ times fewer than a fit at every origin. The time falls less, from $`167`$ to $`60`$ seconds, a factor of almost $`3`$. A fit of `make_nuts_fit` includes the ArviZ diagnostics. A backtest without them saves less time for each fit that it skips, so its factor is smaller.

An origin that keeps the last fit still pays for its forecast and for the importance weights. The method gains more for a model whose fit costs much more than a forecast.

Fewer fits help only if the forecasts stay the same. One weekly origin in $`H`$ is the origin of one of the last $`10`$ windows of the backtest, and [stacking_cells](../../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) selects these windows with `thin`. Let's compare the CRPS of the two runs in these $`10`$ windows.

``` python
# every 13th origin of the two runs: the last ten windows of the backtest, which do not overlap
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
ax.set_title("Backtest CRPS of the Two Weekly Backtests", fontsize=18, fontweight="bold");
```

![](model_stacking_files/figure-html/_src-model_stacking-cell-46-output-1.png)

The two runs agree. The two lines are on top of each other, and the `assert` checks that the CRPS of a window differs by less than $`0.001`$ between the runs. A window that kept an old fit forecasts as well as a window with a new fit.

Note that the weekly origins add no cells for the stacking weights. Their test windows overlap, so [stacking_cells](../../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) took only one in $`H`$ of them.

## Conclusion

We combined four models of weekly ridership with weights that we learned from a backtest. We scored every window with weights that had not seen it.

### Key Findings

- **Stacking as a hedge.** No model was the best in every period, and the best model changed in the middle of the series. Stacking needs no choice of one model. With weights that we learned again at each origin, its mean CRPS was $`0.0251`$, against $`0.0262`$ for the best single model. This gain is small next to the differences between windows, so the $`20`$ scored windows do not separate the two.
- **Weight updates.** The weights of the early origins gave a large share to a model that failed later. Weights that we learn again at each origin moved away from this model. One set of weights is not enough when the series changes.
- **Protection against a failing model.** Stacking took the weight from a model that had stopped working, and equal weights kept a quarter of their weight on it. Equal weights are a strong baseline only when no model is far off.
- **Agreement of the two metrics.** The CRPS and the log score gave similar weights and the same order of the forecasts. The CRPS needs only forecast draws, so it works for every model.
- **Uncertain weights.** With one observation per window, a backtest determines the weights only loosely. The posterior of the weights was wide, and a weight of zero does not say that a model is wrong.
- **Wide mixtures.** A mixture adds the disagreement between its models to their spread, so its intervals can be too wide. The coverage of a stacked forecast needs its own check.
- **Cheaper backtests.** For a small model, the reuse of fits removed most of the fits of a weekly backtest with almost no change in the scores. The gain in time is smaller than the gain in fits.

### Model Limitations

- **Small gain.** The stacked forecast was better than the best candidate by a few percent, and in about two thirds of the windows. We scored $`20`$ windows, and a few windows can change the order of the best forecasts.
- **Slow weights.** A weight uses all the earlier windows in the same way. It therefore follows a change of the best candidate with a delay of several quarters.
- **One weight per candidate.** At a forecast origin we used one weight vector for all the forecast steps.
- **Sampler.** The scores carry the noise of MCMC. In two fits of the local level, the chains did not agree (see the *Backtest* section), so the scores of these two windows are less certain.
- **Estimated log densities.** The log densities are estimates from simulated paths. They were reliable here. For a model whose paths spread far more than its noise, they are too low, and the weights then lean against this model.

### Recommendations

1.  **Scores on unseen windows.** Score a stacked forecast only on windows that its weights have not seen, next to equal weights and next to every single model.
2.  **Weight updates.** Learn the weights again at each forecast origin, from the windows that ended before it.
3.  **Different models.** Stack models that differ in their structure. A model adds to a mixture only when its forecasts differ from those of the others.
4.  **CRPS first.** Start with CRPS stacking, which needs only forecast draws. Add log-score stacking when the models can give log densities, and check the effective sample size of the estimates.
5.  **Weight uncertainty.** Look at the uncertainty of the weights before you interpret them.
6.  **Sampler checks.** Check the sampler of every fit of a backtest, and not only of the fit on the whole series.

## Next Steps

1.  **Weights that favor recent windows.** The CRPS solver takes any weighted mean of the two terms over the windows, and [stacking_weights](../../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) takes one weight per cell through `cell_weights`. More weight on the recent windows lets the weights follow a change of the best model faster.
2.  **Weights by forecast step.** The weights can have a `step` dimension, so that the mixture can prefer one model for the next week and another one for the end of the quarter.
3.  **Hierarchical stacking.** With many series, the weights can differ by series and share a prior, as in [Yao et al. (2022)](https://doi.org/10.1214/21-BA1287). The NumPyro tutorial that we compared in the *Weight Uncertainty* section is a template for this model of the weights. The [hierarchical forecasting example](hierarchical_forecasting_1.md) has such a panel of series.
4.  **More candidates.** A candidate with other inputs, such as holidays, would differ more from the four candidates here. For more model ideas, see the [unobserved components example](dynestyx_unobserved_components.md).

## References

- Betancourt, M. (2016). [*Diagnosing suboptimal cotangent disintegrations in Hamiltonian Monte Carlo*](https://arxiv.org/abs/1604.00695). arXiv:1604.00695.
- Bürkner, P.-C., Gabry, J., & Vehtari, A. (2020). [*Approximate leave-future-out cross-validation for Bayesian time series models*](https://doi.org/10.1080/00949655.2020.1783262). Journal of Statistical Computation and Simulation, 90(14), 2499-2523.
- Cover, T. M. (1984). [*An algorithm for maximizing expected log investment return*](https://doi.org/10.1109/TIT.1984.1056869). IEEE Transactions on Information Theory, 30(2), 369-373.
- Gneiting, T., & Raftery, A. E. (2007). [*Strictly proper scoring rules, prediction, and estimation*](https://doi.org/10.1198/016214506000001437). Journal of the American Statistical Association, 102(477), 359-378.
- Gneiting, T., & Ranjan, R. (2013). [*Combining predictive distributions*](https://doi.org/10.1214/13-EJS823). Electronic Journal of Statistics, 7, 1747-1782.
- Hoffman, M. D., & Gelman, A. (2014). [*The No-U-Turn Sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo*](https://jmlr.org/papers/v15/hoffman14a.html). Journal of Machine Learning Research, 15(47), 1593-1623.
- Hyndman, R. J., Koehler, A. B., Ord, J. K., & Snyder, R. D. (2008). [*Forecasting with Exponential Smoothing: The State Space Approach*](https://doi.org/10.1007/978-3-540-71918-2). Springer.
- NumPyro. [*Bayesian Hierarchical Stacking: Well Switching Case Study*](https://num.pyro.ai/en/stable/tutorials/bayesian_hierarchical_stacking.html).
- Orduz, J. [*Univariate time series forecasting with NumPyro*](https://juanitorduz.github.io/numpyro_forecasting-univariate/).
- Pyro. [*Forecasting I: Univariate, Heavy Tailed*](https://pyro.ai/examples/forecasting_i.html).
- Varadhan, R., & Roland, C. (2008). [*Simple and globally convergent methods for accelerating the convergence of any EM algorithm*](https://doi.org/10.1111/j.1467-9469.2007.00585.x). Scandinavian Journal of Statistics, 35(2), 335-353.
- Vehtari, A., & Bockting, F. (2026). [*When can we trust Bayesian cross-validation computation? Diagnostics and new methods*](https://arxiv.org/abs/2611.41286). arXiv:2611.41286.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). [*Rank-normalization, folding, and localization: An improved $`\hat{R}`$ for assessing convergence of MCMC*](https://doi.org/10.1214/20-BA1221). Bayesian Analysis, 16(2), 667-718.
- Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). [*Pareto smoothed importance sampling*](https://jmlr.org/papers/v25/19-556.html). Journal of Machine Learning Research, 25(72), 1-58.
- Yao, Y., Pirš, G., Vehtari, A., & Gelman, A. (2022). [*Bayesian hierarchical stacking: Some models are (somewhere) useful*](https://doi.org/10.1214/21-BA1287). Bayesian Analysis, 17(4), 1043-1071.
- Yao, Y., Vehtari, A., Simpson, D., & Gelman, A. (2018). [*Using stacking to average Bayesian predictive distributions*](https://doi.org/10.1214/17-BA1091). Bayesian Analysis, 13(3), 917-1007.
