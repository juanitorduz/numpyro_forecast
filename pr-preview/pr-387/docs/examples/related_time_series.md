# Forecasting related time series with `numpyro_forecast`

A collection of time series is **related** when the series follow similar processes, when they move together, or both. Monthly employment growth in the 50 US states and the District of Columbia is an example: each state has its own level and its own dynamics, and the dynamics look alike across states. [Müller and Watson (2026)](https://doi.org/10.1002/jae.70050) build a forecasting model for such a collection from familiar parts. They start from one AR(12) per series and increase the complexity by adding one component at each new iteration. This gives a ladder of models, and they score each rung in a pseudo-out-of-sample forecast experiment.

This notebook reimplements the first five rungs with NumPyro and `numpyro_forecast` as a Bayesian workflow. Building a model in small steps, with a check after each step, is the way of working that the [Bayesian Workflow book](https://avehtari.github.io/Bayesian-Workflow/) of Gelman, Vehtari, McElreath and coauthors (2026) recommends. Each model gets a prior predictive check, a fit, its diagnostics and a posterior predictive check. A check that fails motivates the next model:

- **Model 0** is the OLS AR(12) per state, the benchmark that every other model is compared with.
- **Model I** adds a shrinkage prior on the AR coefficients.
- **Model II** pools the coefficients and the innovation scales across states with hierarchical priors.
- **Model III** replaces the Normal innovations with Student-t innovations.
- **Model IV** adds additive outliers.
- **Model V** adds a slowly moving stochastic volatility with a common component.

The paper's Models VI (time-varying parameters) and VII (common factors) and its two other datasets are not covered. The five models, with their priors, are the paper's. The computation differs: the sampler is NUTS, and the Bayesian models are scored at 19 of the paper's 235 forecast origins. The *Discussion* lists these differences and the places where the results do not agree with the paper. [`load_state_employment`](../../reference/datasets.load_state_employment.md) loads the data. With an installed package, the loader downloads the file once on first use.

## Prepare notebook

``` python
import gc
import warnings

# preliz warns at import time when PyMC is not installed; this example does not use PyMC.
warnings.filterwarnings("ignore", message="PyMC not installed", category=UserWarning)

from collections.abc import Callable, Mapping
from functools import partial
from time import perf_counter
from typing import NamedTuple

import arviz as az
import jax
import jax.numpy as jnp
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import preliz as pz
import xarray as xr
from arviz_plots import PlotCollection
from jax import lax, random
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import digamma, logsumexp, polygamma
from matplotlib.collections import PolyCollection
from matplotlib.ticker import PercentFormatter
from numpyro.distributions import constraints
from numpyro.distributions.transforms import AffineTransform, ExpTransform
from numpyro.infer import MCMC, NUTS, Predictive, init_to_median
from scipy import stats

from numpyro_forecast import (
    BacktestResult,
    Horizon,
    backtest,
    eval_coverage,
    eval_crps,
    eval_rmse,
    forecast,
    innovations,
    predictions_to_datatree,
    ssoe,
    to_datatree,
)
from numpyro_forecast.datasets import load_state_employment
from numpyro_forecast.metrics import eval_interval_score, eval_pinball
from numpyro_forecast.models import SSOEResult
from numpyro_forecast.typing import Array, ForecastFn, ForecastModel
from numpyro_forecast.var import companion_matrix, impulse_response

az.style.use("arviz-darkgrid")
plt.rcParams["figure.figsize"] = [12, 6]
plt.rcParams["figure.dpi"] = 100
plt.rcParams["figure.facecolor"] = "white"
# The default interval of the ArviZ summaries and plots: the 94% highest density interval.
CI_PROB = 0.94
az.rcParams["stats.ci_kind"] = "hdi"
az.rcParams["stats.ci_prob"] = CI_PROB
# arviz-plots warns whenever `aes` maps `alpha`, even to `["prob"]` as the plots below do.
warnings.filterwarnings(
    "ignore", message="When multiple credible intervals are plotted", category=UserWarning
)
# The trace plots warn about a low ESS; their titles report the smallest ESS of every fit.
warnings.filterwarnings(
    "ignore", message="At least one parameter has an ESS below", category=UserWarning
)

numpyro.set_host_device_count(n=4)
# Double precision: the paper's prior does not bound the degrees of freedom, and the log
# density of a Student-t with hundreds of them needs it.
numpyro.enable_x64()
rng_key = random.PRNGKey(seed=42)

%load_ext autoreload
%autoreload 2
%load_ext jaxtyping
%jaxtyping.typechecker beartype.beartype
%config InlineBackend.figure_format = "retina"
```

## Data

The series are the monthly, seasonally adjusted levels of total nonfarm employment in each state from the BLS Current Employment Statistics, downloaded from [FRED](https://fred.stlouisfed.org/) (series `CANA` for California). As in the paper we use **annualized monthly log growth rates** in percentage points,

``` math
y_{j,t} = 1200 \, (\log E_{j,t} - \log E_{j,t-1}),
```

where $`E_{j,t}`$ is the employment level of state $`j`$ in month $`t`$. The loader returns the growth rates from 1990m2. As in the paper the sample stops in 2019m12, before the pandemic. The data are the revised series as published on 2026-11-09, not the vintages a forecaster had at each date, which is also what the paper uses.

Time is at axis $`-2`$ and the states are at axis $`-1`$, the package layout.

``` python
employment = load_state_employment()
states = list(employment.states)
sample = employment.dates <= np.datetime64("2019-12-01")
growth = employment.growth[sample].astype(float)  # (months, states): 1990m2 to 2019m12
dates = employment.dates[sample]

LAGS = 12
num_months, num_states = growth.shape

assert growth.shape == (359, 51)
assert dates[0] == np.datetime64("1990-02-01")
```

The paper's Figure 1 plots all 51 series together and five selected states. We add Louisiana, the state with the largest shock of the sample. The title of the top panel carries the mean correlation between pairs of states, for the monthly growth rates and for the 12-month growth rates (the mean of twelve consecutive monthly rates).

``` python
def mean_pairwise_correlation(series: np.ndarray) -> float:
    """Mean correlation over every pair of columns of ``series`` ``(time, states)``."""
    correlation = np.corrcoef(series.T)  # (states, states)
    return float(correlation[np.triu_indices(series.shape[1], k=1)].mean())


# 12-month growth: the mean of 12 consecutive monthly rates, (months - 11, states).
annual_growth = np.mean(
    np.lib.stride_tricks.sliding_window_view(np.asarray(growth), 12, axis=0), axis=-1
)

SELECTED = ("NJ", "IL", "CA", "IA", "WV", "LA")
STATE_COLORS = dict(zip(SELECTED, ("C0", "C1", "C2", "C3", "C4", "C5"), strict=True))

fig, axes = plt.subplots(
    nrows=2, figsize=(12, 10), sharex=True, layout="constrained", height_ratios=(1, 2)
)
axes[0].plot(dates, growth, alpha=0.5)
axes[0].set(
    title="all 51 states: mean pairwise correlation "
    + f"{mean_pairwise_correlation(np.asarray(growth)):.2f} (monthly growth), "
    + f"{mean_pairwise_correlation(annual_growth):.2f} (12-month growth)",
    ylabel="percentage points",
)

for offset, state in enumerate(SELECTED):
    series = growth[:, states.index(state)]
    axes[1].plot(dates, series - 40.0 * offset, color=STATE_COLORS[state], label=state)

axes[1].set(title="six states, offset by 40 points each", yticks=[])
axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
locator = mdates.AutoDateLocator()
axes[1].xaxis.set_major_locator(locator)
axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
fig.suptitle(
    "Annualized monthly employment growth, 1990m2 to 2019m12", fontsize=16, fontweight="bold"
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-4-output-1.png)

The figure shows three features that the models below must handle:

- **Comovement.** Most states dip in the recessions of 1990 to 1991 and 2001, and all of them in 2008 to 2009. The mean pairwise correlation is $`0.33`$ for the monthly rates and $`0.64`$ for the 12-month rates. The paper reports $`0.33`$ for year-over-year growth, which is the value of the monthly rates here. No rung of this notebook uses the comovement of the growth rates. The paper's Model VII does.
- **One very large shock.** Louisiana lost $`9\%`$ of its jobs in the two months after Hurricane Katrina: $`-81.8`$ points in 2005m9 and $`-34.4`$ in 2005m10, then $`+12.4`$ in 2005m11.
- **Recurrent spikes.** West Virginia has spikes of $`20`$ to $`30`$ points every few years, each followed by a spike of the opposite sign.

New Jersey, Illinois, California and Iowa are smooth by comparison. The paper attributes the West Virginia spikes to mining employment. The next figure shows that they follow the calendar.

``` python
west_virginia = np.asarray(growth[:, states.index("WV")])
wv_dates = pd.DatetimeIndex(dates)
even_year = wv_dates.year % 2 == 0
large = np.abs(west_virginia) > 10.0
election = large & even_year & wv_dates.month.isin([5, 6])

fig, ax = plt.subplots(figsize=(12, 5))

for is_even, color, label in ((True, "C4", "even years"), (False, "C7", "odd years")):
    mask = even_year == is_even
    ax.scatter(
        wv_dates.month[mask] + (0.15 if is_even else -0.15),
        west_virginia[mask],
        color=color,
        alpha=0.7,
        label=label,
    )

ax.axhline(0.0, color="black", lw=0.5)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title=f"West Virginia: {election.sum()} of the {large.sum()} months beyond 10 points "
    + "are May or June of an even year",
    xlabel="calendar month",
    xticks=range(1, 13),
    ylabel="percentage points",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-5-output-1.png)

In most even years West Virginia gains $`15`$ to $`28`$ points in May and loses $`13`$ to $`32`$ in June. Of the $`35`$ months beyond $`\pm 10`$ points, $`27`$ are a May or a June of an even year. West Virginia holds its primary elections in May of even years, and the state's labor market release for May 2026 [attributes the rise to short-term election workers](http://lmi.workforcewv.org/DataRelease/Narrative_Archive/2026_05_May.pdf). The sector series on FRED agree: over these $`35`$ months the change in government employment ([WVGOVT](https://fred.stlouisfed.org/series/WVGOVT)) is $`95\%`$ of the change in total employment, and the change in mining and logging ([WVNRMN](https://fred.stlouisfed.org/series/WVNRMN)) is $`2\%`$.

These spikes are a calendar effect that the seasonal adjustment leaves in the series, because it repeats every second year. No model below has a term for it. We come back to this in the checks.

The paper lists similar persistence and variability across states as the second feature of these data. To measure it we fit the AR(12) of the paper's equation (1) to each state by least squares,

``` math
y_{j,t} = a_j + \sum_{l=1}^{12} \phi_{j,l} \, y_{j,t-l} + r_{j,t},
```

with residual $`r_{j,t}`$, and summarize each state by two numbers. The sum of the AR coefficients $`\sum_l \phi_{j,l}`$ measures **persistence**: with a sum near one a shock to growth fades slowly. The standard deviation of the residuals measures the size of a typical monthly surprise. `lag_matrix` builds the lagged values, so the regression starts in the thirteenth month, 1991m2. `ols_ar` solves the least squares problem of every state at once. The figure shows the distribution of the two numbers over the 51 states, with their quantiles and those of the paper's Table 1 in the panel titles.

``` python
def lag_matrix(y: Array) -> Array:
    """Lagged values ``(months - 12, lags, states)`` of the panel ``y``, lag 1 first."""
    num_rows = y.shape[0] - LAGS
    rows = jnp.arange(num_rows)[:, None] + (LAGS - 1 - jnp.arange(LAGS))[None, :]
    return jnp.asarray(y)[rows]  # row t holds y_{t+11}, ..., y_t: the lags of month t + 12


def ols_design(y: Array) -> Array:
    """Regressors of the AR(12), ``(months - 12, 13, states)``: a constant and the 12 lags."""
    lags = lag_matrix(y)
    return jnp.concatenate([jnp.ones((lags.shape[0], 1, y.shape[1])), lags], axis=1)


def ols_ar(y: Array) -> tuple[Array, Array, Array, Array]:
    """Fit an AR(12) per state by OLS on the panel ``y`` ``(months, states)``.

    Returns the intercepts ``(states,)``, the coefficients ``(12, states)``, the residual
    standard deviations ``(states,)`` and the residuals ``(months - 12, states)``.
    """
    design = ols_design(y)
    target = jnp.asarray(y)[LAGS:]
    solve = jax.vmap(lambda x, column: jnp.linalg.lstsq(x, column)[0], in_axes=(2, 1), out_axes=1)
    coefficients = solve(design, target)  # (13, states)
    residuals = target - jnp.einsum("tks,ks->ts", design, coefficients)
    return coefficients[0], coefficients[1:], residuals.std(axis=0, ddof=13), residuals


_, ols_phi, ols_sigma, ols_residuals = ols_ar(growth)
PAPER_TABLE_1 = {  # quantiles 0.10, 0.25, 0.50, 0.75, 0.90 across the states
    "sum of the AR coefficients": (0.49, 0.60, 0.69, 0.73, 0.81),
    "residual standard deviation (percentage points)": (2.18, 2.42, 2.89, 3.42, 4.44),
}
quantile_levels = (0.10, 0.25, 0.50, 0.75, 0.90)
# One value per state for each of the two summaries: (states,) each.
ols_summary = xr.Dataset(
    {
        "sum of the AR coefficients": ("state", np.asarray(ols_phi.sum(axis=0))),
        "residual standard deviation (percentage points)": ("state", np.asarray(ols_sigma)),
    }
)
# `plot_dist` draws a point estimate and a credible interval by default. A histogram of
# values that are not posterior draws leaves them out.
DIST_ONLY = {"credible_interval": False, "point_estimate": False, "point_estimate_text": False}

pc = az.plot_dist(
    ols_summary,
    sample_dims=["state"],
    kind="hist",
    visuals={**DIST_ONLY, "face": True},
    stats={"dist": {"bins": 20}},
    figure_kwargs={"figsize": (14, 5)},
)

for name, paper in PAPER_TABLE_1.items():
    quantiles = ols_summary[name].quantile(quantile_levels).to_numpy()
    pc.get_target(name, {}).set(
        title=name
        + "\nquantiles here "
        + ", ".join(f"{q:.2f}" for q in quantiles)
        + "\npaper, Table 1: "
        + ", ".join(f"{q:.2f}" for q in paper)
    )

num_low = int((ols_summary["sum of the AR coefficients"] < 0.45).sum())
pc.viz["figure"].item().suptitle(
    f"OLS AR(12) per state, 1991m2 to 2019m12: {num_low} states with a sum below 0.45",
    fontsize=16,
    fontweight="bold",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-6-output-1.png)

Both sets of quantiles are within $`0.02`$ of the paper's Table 1, so the data and the transformation are the paper's. Most states have a sum of coefficients between $`0.5`$ and $`0.85`$, and four states are below $`0.45`$. The residual standard deviations run from $`2`$ to $`6`$ points, with West Virginia at the top. The states are similar but not identical, which is the case for partial pooling.

The last feature is volatility that changes over time. We take the OLS residuals of the six states and compute their standard deviation over a rolling window of 24 months.

``` python
ROLLING = 24
selected_index = [states.index(state) for state in SELECTED]
# Root mean square of the residuals over every window of 24 months: (months - 23, 6).
rolling_sd = np.sqrt(
    np.lib.stride_tricks.sliding_window_view(
        np.asarray(ols_residuals[:, selected_index]) ** 2, ROLLING, axis=0
    ).mean(axis=-1)
)

fig, ax = plt.subplots(figsize=(12, 6))

for column, state in enumerate(SELECTED):
    ratio = rolling_sd[:, column].max() / rolling_sd[:, column].min()
    ax.plot(
        dates[LAGS + ROLLING - 1 :],
        rolling_sd[:, column],
        color=STATE_COLORS[state],
        label=f"{state}: largest over smallest {ratio:.1f}",
    )

locator = mdates.AutoDateLocator()
ax.xaxis.set_major_locator(locator)
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title="Rolling 24-month standard deviation of the OLS AR(12) residuals",
    ylabel="percentage points",
    yscale="log",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-7-output-1.png)

The innovation scale is not constant. For the four smooth states the largest window has $`2.1`$ to $`4.3`$ times the standard deviation of the smallest, and all four share a bump in 2009 to 2010 and end the sample well below it. West Virginia stays between $`3`$ and $`9`$ points, kept high by the election spikes. Louisiana's ratio of $`8.9`$ is Katrina alone: its line jumps for the two years that 2005m9 stays inside the window. The shared bump is the comovement in volatility that Model V is built for. The Katrina block is one event, which is what Model IV is for.

## The forecasting task

The quantity to forecast is the **$`h`$-month growth rate** from the forecast origin $`T^*`$, the last observed month,

``` math
y^h_{j, T^* + h} = \frac{1200}{h} \, (\log E_{j, T^* + h} - \log E_{j, T^*}) = \frac{1}{h} \sum_{k=1}^{h} y_{j, T^* + k},
```

at $`h = 1, 3, 6`$. It is the mean of the next $`h`$ monthly rates, so a simulated monthly path of six months gives all three. The paper scores a forecast with three losses:

- **Squared error** of the mean forecast, reported as the root mean squared error (RMSE).
- **Quantile loss** of the forecast quantile $`\hat y_\tau`$ at $`\tau \in \{0.05, 0.10, 0.25, 0.75, 0.90, 0.95\}`$: $`\tau (y - \hat y_\tau)`$ when $`y \ge \hat y_\tau`$ and $`(1 - \tau)(\hat y_\tau - y)`$ otherwise. This is [`eval_pinball`](../../reference/metrics.eval_pinball.md).
- **Interval loss** of the 90-10 interval $`[\hat y_{0.10}, \hat y_{0.90}]`$: its width plus a penalty for each miss. This is [`eval_interval_score`](../../reference/metrics.eval_interval_score.md) with `alpha=0.8`, which in the package is the nominal coverage of the interval.

We add the **continuous ranked probability score** (CRPS) of the draws, [`eval_crps`](../../reference/evaluate.eval_crps.md). Every loss is averaged over states and origins and reported relative to Model 0, so $`0.95`$ is a loss $`5\%`$ below the benchmark.

The paper's experiment is recursive. A model is estimated on the data from 1990m2 to $`T^*`$ and forecasts $`T^* + 1`$ to $`T^* + 6`$, and the origin moves one month at a time from 1999m12 to 2019m6, which gives 235 origins. Model 0 is cheap enough to run at all of them. The Bayesian models run at every thirteenth origin, 19 in all, to keep the run time of this notebook below four hours. The stride of 13 shares no factor with 12, so the origins cycle through the calendar months. The first and the last origin are the paper's.

## Model I: Bayesian shrinkage

Model I is the AR(12) per state with priors on its parameters. In every display below the second argument of a $`\text{Normal}`$ is a variance, as in the paper. The titles of the prior plots give the standard deviation. For state $`j`$ and month $`t`$, with $`t = 1`$ for 1990m2,

``` math
\begin{align*}
y_{j,t} &= \mu_j + \omega \, u_{j,t}, \\
u_{j,t} &= \sum_{l=1}^{12} \phi_{j,l} \, u_{j,t-l} + \sigma_j \, \varepsilon_{j,t}, \qquad \varepsilon_{j,t} \sim \text{Normal}(0, 1),
\end{align*}
```

where

- $`\mu_j`$ is the **level** of state $`j`$, its mean growth rate,
- $`\omega`$ is the **common scale** of the 51 series,
- $`u_{j,t}`$ is the deviation from the level in units of $`\omega`$, an AR(12) with coefficients $`\phi_{j,l}`$,
- $`\sigma_j`$ is the **relative innovation scale**: a monthly surprise of state $`j`$ has a standard deviation of $`\omega \sigma_j`$ percentage points.

The priors are

``` math
\begin{align*}
\mu_j &\sim \text{Normal}(0, \infty), \\
\ln \omega^2 &\sim \text{Normal}(0, \infty), \\
\phi_{j,l} &\sim \text{Normal}\!\left(0, (0.2 / l)^2\right), \\
\ln \sigma_j^2 &\sim \text{Normal}(0, 0.3^2), \\
(u_{j,-11}, \dots, u_{j,0}) \mid \sigma_j, \phi_j &\sim \text{Normal}\!\left(0, \; \sigma_j^2 \, \Sigma_{\text{AR}}(c_j \phi_j)\right).
\end{align*}
```

- The priors on $`\mu_j`$ and $`\ln \omega^2`$ are **flat**, which the paper writes as a Normal with infinite variance. With them a shift or a change of units of the data shifts and rescales the forecasts and changes nothing else.
- The prior on $`\phi_{j,l}`$ is a **Minnesota prior** in the sense of [Doan, Litterman and Sims (1984)](https://doi.org/10.1080/07474938408800053). It has mean zero and a standard deviation that falls with the lag, from $`0.2`$ at lag one to $`0.017`$ at lag twelve, so it shrinks the distant lags hardest.
- The prior on $`\ln \sigma_j^2`$ keeps the variance of a state within a factor of $`e^{0.3} \approx 1.35`$ of $`\omega^2`$ with $`68\%`$ probability. It is the only link between the states in this model.
- The last line is the prior of the **initial values**: the recursion of the first twelve months needs the twelve values of $`u_{j,t}`$ before the sample. $`\Sigma_{\text{AR}}(\phi)`$ is the covariance matrix of twelve consecutive values of a stationary AR(12) with coefficients $`\phi`$ and unit innovation variance, so the initial values are a draw from the stationary distribution of the process itself. The constant $`c_j \le 1`$ keeps this variance finite: it is one when the largest root of the AR polynomial of $`\phi_j`$ is at most $`0.98`$, and otherwise it shrinks the coefficient vector until the largest root is $`0.98`$.

The check that motivates a prior at all is how well the data determine the 13 parameters of a state. The left panel of the next figure compares the prior standard deviation $`0.2 / l`$ with the median standard error of the OLS coefficients across states, at the first forecast origin (1999m12, 119 months) and on the full sample (359 months). The right panel is the prior of the relative scale $`\sigma_j`$.

``` python
def ols_standard_errors(y: Array) -> Array:
    """Compute the standard errors of the OLS AR(12) coefficients per state, ``(12, states)``."""
    sigma = ols_ar(y)[2]  # (states,)
    inverse = jax.vmap(lambda x: jnp.linalg.inv(x.T @ x), in_axes=2, out_axes=0)(
        ols_design(y)
    )  # (states, 13, 13)
    return sigma * jnp.sqrt(jnp.diagonal(inverse, axis1=1, axis2=2)[:, 1:]).T  # (12, states)


FIRST_ORIGIN = 119  # months up to and including 1999m12
assert dates[FIRST_ORIGIN - 1] == np.datetime64("1999-12-01")

lag_axis = np.arange(1, LAGS + 1)
minnesota_scale = 0.2 / jnp.arange(1, LAGS + 1)  # (12,): the prior sd of phi_{j,l}
se_first = np.median(np.asarray(ols_standard_errors(growth[:FIRST_ORIGIN])), axis=1)
se_full = np.median(np.asarray(ols_standard_errors(growth)), axis=1)

fig, axes = plt.subplots(
    nrows=1, ncols=2, figsize=(14, 5), layout="constrained", width_ratios=(3, 2)
)
axes[0].plot(
    lag_axis, np.asarray(minnesota_scale), marker="o", color="C3", label="Minnesota prior"
)
axes[0].plot(
    lag_axis,
    se_first,
    marker="o",
    color="C0",
    label=f"OLS standard error, 119 months (median {np.median(se_first):.3f})",
)
axes[0].plot(
    lag_axis,
    se_full,
    marker="o",
    color="C1",
    label=f"OLS standard error, 359 months (median {np.median(se_full):.3f})",
)
axes[0].set(
    title=r"standard deviation of $\phi_{j, l}$: prior and data",
    xlabel="lag",
    xticks=lag_axis,
)
pz.LogNormal(0, 0.15).plot_pdf(ax=axes[1], color="C4", legend=None)
axes[1].set(title=r"prior of $\sigma_j$: LogNormal(0, 0.15)", xlim=(0.5, 1.6))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=3)
fig.suptitle("Model I: priors", fontsize=16, fontweight="bold");
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-8-output-1.png)

An OLS coefficient has a standard error of about $`0.10`$ at every lag with 119 months and $`0.055`$ with 359 months. The prior standard deviation is $`0.2`$ at lag one, so the data dominate there. It crosses the 119-month line at lag two and is almost six times tighter than the data at lag twelve. The prior therefore leaves the first coefficient alone and holds the distant lags near zero, where OLS estimates them with noise of $`\pm 0.1`$.

The right panel puts the scale of a state between about $`0.75`$ and $`1.35`$ times the common scale. The OLS residual standard deviations span a factor of three, so this prior is tighter than the data. Model II estimates that spread.

### Prior predictive check

The priors on the level and the scale are flat, so a prior draw of the growth rates themselves is not informative. The priors do constrain how a series moves around its level, and we check that with two quantities:

- The **largest root**, the largest absolute eigenvalue of the companion matrix of the AR polynomial. It is a second measure of persistence: below one the process is stationary, and near one a shock fades slowly.
- The **impulse response**, the path of $`u_{j,t}`$ after a unit shock.

`plot_dynamics_prior` draws both for a set of prior draws of $`\phi`$ and compares them with the OLS estimates of the 51 states: a histogram of the largest root, and the HDI bands of the impulse response with the 51 OLS responses on top. `plot_bands` draws the $`50\%`$ and $`94\%`$ HDI bands of a set of draws with `az.plot_lm`. Every band plot below uses it. [`companion_matrix`](../../reference/var.companion_matrix.md) and [`impulse_response`](../../reference/var.impulse_response.md) take the `(lags, obs, obs)` layout of the package's VAR tools, and a univariate AR is the case `obs = 1`.

``` python
def spectral_radius(phi: Array) -> np.ndarray:
    """Largest absolute eigenvalue of the companion matrix of each AR(12) in ``phi``.

    ``phi`` has shape ``(..., 12, states)`` and the result ``(..., states)``.
    """
    matrices = companion_matrix(
        jnp.swapaxes(phi, -1, -2)[..., None, None]
    )  # (..., states, 12, 12): one univariate AR(12) per state
    return np.abs(np.linalg.eigvals(np.asarray(matrices))).max(axis=-1)


def ar_impulse_response(phi: Array) -> np.ndarray:
    """Response ``(..., 24, states)`` of each AR(12) in ``phi`` to a unit shock at step zero."""
    responses = impulse_response(
        jnp.swapaxes(phi, -1, -2)[..., None, None], 23
    )  # (..., states, 24, 1, 1): one univariate AR(12) per state
    return np.asarray(jnp.swapaxes(responses[..., 0, 0], -1, -2))


HDI_PROBS = (CI_PROB, 0.5)
HDI_ALPHAS = (0.3, 0.6)


def hdi_label(prob: float) -> str:
    r"""Legend label of an HDI band, for example ``$94\%$ HDI``."""
    return rf"${prob:.0%}$ HDI".replace("%", r"\%")


def plot_bands(
    draws: np.ndarray,
    x: np.ndarray,
    series: list[str],
    *,
    color: str = "C0",
    label: str = "",
    figsize: tuple[int, int] = (12, 6),
    date_axis: bool = True,
) -> tuple[PlotCollection, list[PolyCollection]]:
    r"""Plot the $50\%$ and $94\%$ HDI bands of ``draws`` against ``x``, one panel per series.

    ``draws`` has shape ``(samples, time, series)``. ``x`` holds matplotlib date numbers,
    unless ``date_axis`` is false. Returns the plot collection and the band handles, labeled
    ``f"{label}{hdi_label(prob)}"``.
    """
    pc = az.plot_lm(
        predictions_to_datatree(draws, x, series),
        y="obs",
        x="t",
        plot_dim="time",
        ci_prob=HDI_PROBS,
        smooth=False,
        col_wrap=1,
        visuals={
            "ci_band": {"color": color},
            "observed_scatter": False,
            "pe_line": False,
            "xlabel": False,
            "ylabel": False,
        },
        aes={"alpha": ["prob"]},
        alpha=HDI_ALPHAS,
        figure_kwargs={"figsize": figsize},
    )
    handles = []

    for prob in HDI_PROBS:
        band = pc.viz["ci_band"]["t"].sel(series=series[0], prob=prob).item()
        band.set_label(f"{label}{hdi_label(prob)}")
        handles.append(band)

    if date_axis:
        for ax in pc.viz["figure"].item().axes:
            locator = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    return pc, handles


def plot_dynamics_prior(prior_phi: Array, label: str) -> None:
    """Plot the persistence and impulse responses of the prior draws ``(draws, 12, 1)``."""
    prior_radius = spectral_radius(prior_phi)[:, 0]  # (draws,)
    ols_radius = spectral_radius(ols_phi)  # (states,)
    # The two samples have different sizes: the `sample` coordinate lets ArviZ align them.
    pc = az.plot_dist(
        {
            name: xr.Dataset({"root": ("sample", root)}, coords={"sample": np.arange(root.size)})
            for name, root in (("prior draws", prior_radius), ("OLS, 51 states", ols_radius))
        },
        sample_dims=["sample"],
        kind="hist",
        visuals={**DIST_ONLY, "face": {"alpha": 0.4}},
        aes_by_visuals={"dist": ["color"], "face": ["color"]},
        figure_kwargs={"figsize": (10, 4)},
    )
    pc.add_legend("model", title="")
    ax = pc.get_target("root", {})
    ax.axvline(1.0, color="black", lw=1)
    ax.set(
        title=f"{label}: prior predictive check of the persistence\n"
        + rf"${100 * (prior_radius < 1).mean():.0f}\%$ of the draws stationary, "
        + f"median {np.median(prior_radius):.2f} (prior) and {np.median(ols_radius):.2f} (OLS)",
        xlabel="largest absolute eigenvalue of the companion matrix",
    )

    prior_response = ar_impulse_response(prior_phi)  # (draws, 24, 1)
    ols_response = ar_impulse_response(ols_phi)  # (24, states)
    months = np.arange(prior_response.shape[1])
    pc, band_handles = plot_bands(
        prior_response, months, ["response"], label="prior ", figsize=(10, 4), date_axis=False
    )
    ax = pc.viz["figure"].item().axes[0]
    ols_lines = ax.plot(months, ols_response, color="C1", alpha=0.5)
    ols_lines[0].set_label("OLS, one line per state")
    ax.axhline(0.0, color="black", lw=0.5)
    ax.legend(handles=[*band_handles, ols_lines[0]], loc="upper left", bbox_to_anchor=(1.01, 1.0))
    # Adding 0.0 to the rounded median turns a negative zero into zero.
    prior_median = round(float(np.median(prior_response[:, 12])), 2) + 0.0
    ax.set(
        title=f"{label}: prior predictive check of the impulse response to a unit shock\n"
        + f"after 12 months, median {prior_median:.2f} (prior) and "
        + f"{np.median(ols_response[12]):.2f} (OLS)",
        xlabel="months after the shock",
    )


NUM_PRIOR_DRAWS = 500
rng_key, key_prior = random.split(rng_key)
prior_phi_1 = minnesota_scale[None, :, None] * random.normal(
    key_prior, (NUM_PRIOR_DRAWS, LAGS, 1)
)  # (500, 12, 1)
plot_dynamics_prior(prior_phi_1, "Model I")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-9-output-1.png)

![](related_time_series_files/figure-html/_src-related_time_series-cell-9-output-2.png)

Every prior draw is stationary, and the prior is less persistent than the data. The largest eigenvalue has a prior median of $`0.78`$ against $`0.91`$ for the OLS fits.

The second figure shows the same difference over time. A unit shock is gone after a year under the prior, and the median OLS response is still $`0.05`$ at that point. From the second month on most OLS responses are positive, and from the fifth month on most of them are above the $`94\%`$ band of the prior. The prior puts little mass on the dynamics of the data.

### The initial values

The prior of the initial values needs two functions of the twelve coefficients of a state:

- `stationary_factor` returns the constant $`c_j`$. The largest root of the AR polynomial of $`\phi_j`$ is below $`0.98`$ when the polynomial with coefficients $`\phi_{j,l} / 0.98^l`$ is stationary. `stability_margin` tests this with the step-down recursion of Levinson and Durbin: an AR(12) is stationary when its twelve partial autocorrelations are inside $`(-1, 1)`$, and the margin is the smallest distance of their squares from one. When the test fails, a bisection finds the $`c_j`$ at which the margin of $`c_j \phi_j`$ is zero.
- `stationary_precision` returns the inverse of $`\Sigma_{\text{AR}}(\phi)`$ in the closed form of [Galbraith and Galbraith (1974)](https://doi.org/10.2307/3212583): $`\Sigma_{\text{AR}}(\phi)^{-1} = L L^\top - M M^\top`$, where $`L`$ and $`M`$ are lower triangular matrices with constant diagonals and the first columns $`(-1, \phi_1, \dots, \phi_{11})`$ and $`(\phi_{12}, \phi_{11}, \dots, \phi_1)`$.

The cell ends with two checks. The closed form is the inverse of the covariance matrix that the companion matrix implies, and the factor moves the root of an explosive AR(1) from $`1.2`$ to $`0.98`$.

``` python
MAX_ROOT = 0.98
root_powers = MAX_ROOT ** jnp.arange(1, LAGS + 1)  # (12,): 0.98^l


def stability_margin(phi: Array) -> Array:
    """Smallest ``1 - k^2`` over the partial autocorrelations ``k`` of the AR(12) ``phi``.

    ``phi`` is ``(12,)``. The margin is positive when the process is stationary.
    """
    margin = jnp.asarray(jnp.inf)
    coefficients = phi

    for order in range(LAGS, 0, -1):
        k = coefficients[order - 1]  # the partial autocorrelation at this order
        gap = 1.0 - k**2
        margin = jnp.minimum(margin, gap)
        # Step-down recursion: the coefficients of the AR(order - 1) with the same roots.
        coefficients = (coefficients[:-1] + k * coefficients[:-1][::-1]) / jnp.where(
            gap > 0.0, gap, 1.0
        )

    return margin


def stationary_factor(phi: Array) -> Array:
    """Return the constant ``c`` of the prior of the initial values for one AR(12) ``phi``.

    It is one when the largest root is at most 0.98, and otherwise the value found by
    bisection at which the largest root of ``c * phi`` is 0.98.
    """
    scaled = phi / root_powers  # the roots of this polynomial are the roots of phi over 0.98

    def bisect(bounds: tuple[Array, Array], _: None) -> tuple[tuple[Array, Array], None]:
        """Halve the interval that contains the boundary of the stationary region."""
        low, high = bounds
        middle = 0.5 * (low + high)
        stationary = stability_margin(middle * scaled) > 0.0
        return (jnp.where(stationary, middle, low), jnp.where(stationary, high, middle)), None

    (low, _), _ = lax.scan(bisect, (jnp.zeros(()), jnp.ones(())), None, length=20)
    inside = stability_margin(scaled) > 0.0
    c = lax.stop_gradient(jnp.where(inside, 1.0, low))
    # A bisection has no derivative. On the boundary the margin of c * phi is zero, which
    # defines c as a function of phi, and one Newton step carries that derivative.
    margin = stability_margin(c * scaled)
    slope = jax.grad(lambda factor: stability_margin(factor * lax.stop_gradient(scaled)))(c)
    newton_step = (margin - lax.stop_gradient(margin)) / jnp.where(inside, 1.0, slope)
    return jnp.where(inside, 1.0, c - newton_step)


def stationary_precision(phi: Array) -> Array:
    """Inverse covariance ``(12, 12)`` of 12 consecutive values of a stationary AR(12).

    ``phi`` is ``(12,)`` and the innovation variance is one.
    """
    offset = jnp.arange(LAGS)[:, None] - jnp.arange(LAGS)[None, :]  # (12, 12): row - column
    lower = offset >= 0
    a = jnp.concatenate([-jnp.ones(1), phi])  # (13,): a_0 = -1, a_l = phi_l
    left = jnp.where(lower, a[jnp.clip(offset, 0)], 0.0)  # first column -1, phi_1, ..., phi_11
    right = jnp.where(lower, a[LAGS - jnp.clip(offset, 0)], 0.0)  # first column phi_12, ..., phi_1
    return left @ left.T - right @ right.T


# Check of the closed form: Sigma = F Sigma F' + Q for the companion matrix F, solved as
# vec(Sigma) = (I - F kron F)^{-1} vec(Q).
companion = companion_matrix(minnesota_scale[:, None, None])  # (12, 12)
shock = jnp.zeros((LAGS, LAGS)).at[0, 0].set(1.0)
covariance = jnp.linalg.solve(
    jnp.eye(LAGS**2) - jnp.kron(companion, companion), shock.ravel()
).reshape(LAGS, LAGS)
assert jnp.allclose(stationary_precision(minnesota_scale) @ covariance, jnp.eye(LAGS), atol=1e-8)
# Check of the factor: a stationary vector keeps c = 1, an AR(1) with root 1.2 gets 0.98 / 1.2.
explosive = jnp.zeros(LAGS).at[0].set(1.2)
assert stationary_factor(minnesota_scale) == 1.0
assert jnp.isclose(stationary_factor(explosive), MAX_ROOT / 1.2, atol=1e-5)
```

### The model function

Every rung of the ladder is a model function `(covariates, data=None)` that is assembled from small parts. Model I needs four of them:

- `level_and_scale_center` samples the two flat sites: $`\mu_j`$ and the center of the log variances, which is $`\ln \omega^2`$ in Model I.
- `initial_values` samples the twelve values before the sample. It draws a standard Normal vector $`z_j`$ and returns $`\omega \sigma_j L_j^{-\top} z_j`$, where $`L_j L_j^\top`$ is the Cholesky factorization of $`\Sigma_{\text{AR}}(c_j \phi_j)^{-1}`$. This vector has the covariance $`\omega^2 \sigma_j^2 \Sigma_{\text{AR}}(c_j \phi_j)`$ of the prior.
- `ar_path` runs the AR recursion with [`ssoe`](../../reference/models.ssoe.md). Its [mean](../../reference/numpyro_forecast.typing.Array.mean.md) reads the lag window and its `update` shifts the window by one row. The initial values are the first lag window. When the covariates extend past the data, [ssoe](../../reference/models.ssoe.md#numpyro_forecast.models.ssoe) draws the future errors at the site `eps_future` and iterates the recursion over the horizon.
- `observe` writes the likelihood from the **one-step predictive**, the distribution of each month given the twelve months before it. It also records the location and the scale of that distribution, which the checks read, and the simulated forecast path as the site [forecast](../../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast).

The model functions work in percentage points. The data depend on $`\omega`$, $`\sigma_j`$ and $`u_{j,t}`$ only through the products $`\omega \sigma_j`$ and $`\omega u_{j,t}`$, so the sample sites are these products: `log_scale2` is $`\ln(\omega^2 \sigma_j^2)`$, with the prior $`\text{Normal}(\ln \omega^2, 0.3^2)`$ that follows from the prior of $`\ln \sigma_j^2`$. The joint distribution is the one of the last section.

The observed history enters through `covariates`. [`Horizon.from_data`](../../reference/models.Horizon.md) reads the horizon from the length difference between `covariates` and `data`, so a training call passes the growth panel as both and a forecast call passes a panel with six more rows.

``` python
def level_and_scale_center() -> tuple[Array, Array]:
    """Sample the levels ``mu`` ``(states,)`` and the center of the log variances, both flat."""
    mu = numpyro.sample("mu", dist.ImproperUniform(constraints.real, (), (num_states,)))
    center = numpyro.sample("log_scale_loc", dist.ImproperUniform(constraints.real, (), ()))
    return mu, center


def initial_values(phi: Array, scale: Array) -> Array:
    """Sample the twelve values before the sample in percentage points, ``(12, states)``.

    ``phi`` is ``(12, states)`` and ``scale`` ``(states,)`` holds ``omega * sigma_j``.
    """
    c = jax.vmap(stationary_factor, in_axes=1)(phi)  # (states,)
    precision = jax.vmap(stationary_precision, in_axes=1)(c * phi)  # (states, 12, 12)
    z = numpyro.sample(
        "initial_z", dist.Normal(0.0, 1.0).expand([num_states, LAGS]).to_event(2)
    )  # (states, 12)
    # With precision = L L', the vector L'^{-1} z has the covariance precision^{-1}.
    cholesky = jnp.linalg.cholesky(precision)  # (states, 12, 12)
    u = jax.vmap(lambda factor, z_j: solve_triangular(factor.T, z_j, lower=False))(cholesky, z)
    return scale * u.T  # (12, states), the oldest month first


def ar_path(
    h: Horizon, series: Array, seed: Array, mu: Array, phi: Array, noise: dist.Distribution
) -> SSOEResult:
    """Run the AR(12) of every state over ``series`` and simulate it over the horizon.

    ``series`` is ``(t_obs, states)``, ``seed`` ``(12, states)`` holds the twelve months before
    it, ``mu`` is ``(states,)`` and ``phi`` ``(12, states)``. ``noise`` is the distribution
    of the future errors, with location zero.
    """
    # y_t - mu = sum_l phi_l (y_{t-l} - mu) + error, written with the intercept
    # mu (1 - sum_l phi_l) on the lag window of the series itself.
    intercept = mu * (1.0 - phi.sum(axis=0))  # (states,)

    def mean(window: Array, _: object) -> Array:
        """Conditional mean from the lag window ``(12, states)``, most recent row last."""
        return intercept + jnp.einsum("ls,ls->s", phi, window[::-1])

    def update(window: Array, y_t: Array, eps_t: Array, _: object) -> Array:
        """Shift the lag window by one row."""
        return jnp.concatenate([window[1:], y_t[None]], axis=0)

    return ssoe(h, "eps", series, seed, mean, update, noise)


def observe(
    h: Horizon, one_step: dist.Distribution, path: Array, one_step_future: dist.Distribution
) -> None:
    """Write the likelihood and record the one-step predictive and the forecast path.

    ``one_step`` is the predictive of every observed month ``(t_obs, states)`` given the
    months before it, ``path`` the simulated future ``(future, states)`` and
    ``one_step_future`` the predictive of the horizon months.
    """
    numpyro.deterministic("obs_loc", one_step.loc)  # (t_obs, states)
    numpyro.deterministic("obs_scale", jnp.broadcast_to(one_step.scale, one_step.loc.shape))
    with numpyro.plate("time", h.t_obs, dim=-2), numpyro.plate("state", num_states, dim=-1):
        numpyro.sample("obs", one_step, obs=h.data)
    if h.future > 0:
        numpyro.deterministic("forecast", path)
        numpyro.deterministic("forecast_loc", one_step_future.loc)
        numpyro.deterministic(
            "forecast_scale", jnp.broadcast_to(one_step_future.scale, path.shape)
        )


def model_1(covariates: Array, data: Array | None = None) -> None:
    """Model I: an AR(12) per state with the Minnesota prior on its coefficients."""
    h = Horizon.from_data(covariates, data)
    mu, log_omega2 = level_and_scale_center()
    numpyro.deterministic("log_omega2", log_omega2)
    with numpyro.plate("lag", LAGS, dim=-2), numpyro.plate("state", num_states, dim=-1):
        phi = numpyro.sample("phi", dist.Normal(0.0, minnesota_scale[:, None]))  # (12, states)
    with numpyro.plate("state", num_states, dim=-1):
        log_scale2 = numpyro.sample("log_scale2", dist.Normal(log_omega2, 0.3))  # (states,)
    scale = jnp.exp(0.5 * log_scale2)  # omega * sigma_j
    seed = mu + initial_values(phi, scale)  # (12, states)
    r = ar_path(h, covariates[: h.t_obs], seed, mu, phi, dist.Normal(0.0, scale))
    observe(h, dist.Normal(r.mu, scale), r.y_future, dist.Normal(r.mu_future, scale))


numpyro.render_model(model_1, model_args=(growth, growth), render_distributions=True)
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-11-output-1.svg)

In the graph, `phi` sits in the `lag` and `state` plates, `log_scale2` in the `state` plate and `obs` in the `time` and `state` plates. `log_scale_loc`, which is $`\ln \omega^2`$ here, is the only link between the states. A training call has no horizon, so no `_future` site appears.

### Model 0: the OLS AR(12) benchmark

Model 0 is `model_1` with a plug-in posterior: the OLS estimates of the *Data* section, repeated once per draw. Its forecast distribution is the simulated path with Gaussian errors of the residual standard deviation, so the forecast mechanics are the same for every rung. `ols_posterior` fills the sample sites of `model_1` with the OLS values. The level follows from the OLS intercept $`a_j`$ as $`\mu_j = a_j / (1 - \sum_l \phi_{j,l})`$. The initial values are set to zero: a forecast reads the last twelve months of the window and not the twelve values before the sample.

`ols_forecast_fn` is the `forecast_fn` of [`backtest`](../../reference/evaluate.backtest.md): it fits by least squares on the training window and forecasts with [`forecast`](../../reference/predictive.forecast.md). `run_backtest` runs the paper's experiment for a given stride, with expanding windows that start in 1990m2.

``` python
HORIZON = 6
HORIZONS = (1, 3, 6)
horizon_steps = [h - 1 for h in HORIZONS]  # rows of h = 1, 3, 6 in a six-month path
OLS_DRAWS = 4_000


def ols_posterior(y: Array, num_draws: int) -> dict[str, Array]:
    """Repeat the OLS AR(12) estimates of ``y`` ``num_draws`` times, keyed by model site."""
    intercept, phi, sigma, _ = ols_ar(y)
    log_scale2 = jnp.log(sigma**2)  # (states,): the residual variance in percentage points
    num_states = y.shape[1]
    return {
        "mu": jnp.broadcast_to(intercept / (1.0 - phi.sum(axis=0)), (num_draws, num_states)),
        "phi": jnp.broadcast_to(phi, (num_draws, LAGS, num_states)),
        "log_scale2": jnp.broadcast_to(log_scale2, (num_draws, num_states)),
        "log_scale_loc": jnp.broadcast_to(log_scale2.mean(), (num_draws,)),
        "initial_z": jnp.zeros((num_draws, num_states, LAGS)),
    }


def ols_forecast_fn(
    rng_key: Array,
    model: ForecastModel,
    train_data: Array,
    train_covariates: Array,
    full_covariates: Array,
    num_samples: int,
    *,
    batch_size: int | None = None,
) -> Array:
    """Fit Model 0 by least squares on the window and forecast with the plug-in posterior."""
    posterior = ols_posterior(train_data, num_samples)
    return forecast(rng_key, model, posterior, train_data, full_covariates, batch_size=batch_size)


def run_backtest(
    rng_key: Array, model: ForecastModel, forecast_fn: ForecastFn, *, stride: int, num_samples: int
) -> list[BacktestResult]:
    """Run the recursive experiment: expanding windows from 1999m12, six months ahead."""
    return backtest(
        rng_key,
        lambda: model,
        growth,
        growth,
        forecast_fn=forecast_fn,
        min_train_window=FIRST_ORIGIN,
        test_window=HORIZON,
        stride=stride,
        num_samples=num_samples,
        metrics={},
        keep_predictions=True,
    )


def horizon_growth(path: Array) -> Array:
    """Cumulative mean over the horizon axis ``-2``: the 1- to 6-month growth rates of a path."""
    steps = jnp.arange(1, path.shape[-2] + 1, dtype=path.dtype)[:, None]  # (horizon, 1)
    return jnp.cumsum(path, axis=-2) / steps


def stack_windows(results: list[BacktestResult]) -> tuple[Array, Array]:
    """Draws ``(samples, windows, 6, states)`` and truths ``(windows, 6, states)`` of a backtest.

    Both are turned into the 1- to 6-month growth rates.
    """
    draws = jnp.stack([jnp.asarray(result.prediction) for result in results], axis=1)
    truth = jnp.stack([growth[result.t1 : result.t2] for result in results])
    return horizon_growth(draws), horizon_growth(truth)


rng_key, key_backtest = random.split(rng_key)
start = perf_counter()
ols_results = run_backtest(key_backtest, model_1, ols_forecast_fn, stride=1, num_samples=OLS_DRAWS)
ols_seconds = perf_counter() - start

assert len(ols_results) == 235
assert dates[ols_results[-1].t1 - 1] == np.datetime64("2019-06-01")
```

The figure compares the RMSE of Model 0 at $`h = 1, 3, 6`$ with the paper's Table 2, at all 235 origins and at the 19 origins that the Bayesian rungs use. `rmse_by_horizon` pools the squared errors of the mean forecast over windows and states. After the figure we keep only the draws of the 19 origins, because the draws of all 235 windows take more than two gigabytes.

``` python
def rmse_by_horizon(results: list[BacktestResult]) -> np.ndarray:
    """RMSE of the mean forecast at ``h = 1, 3, 6``, pooled over windows and states."""
    draws, truth = stack_windows(results)
    return np.asarray(eval_rmse(draws, truth, by=1))[horizon_steps]


LADDER_STRIDE = 13
PAPER_RMSE = (3.3, 2.1, 1.8)  # Table 2, panel (a)
ols_rmse = {
    "this notebook, 235 origins": rmse_by_horizon(ols_results),
    "this notebook, 19 origins": rmse_by_horizon(ols_results[::LADDER_STRIDE]),
    "paper, Table 2 (235 origins)": np.asarray(PAPER_RMSE),
}
# Coverage of the 90-10 interval of Model 0 at the 235 origins, for the *Calibration* section.
ols_coverage_235 = np.asarray(eval_coverage(*stack_windows(ols_results), alpha=0.8, by=1))[
    horizon_steps
]
# Keep the Model 0 draws of the 19 origins and free the 235 windows of 4,000 draws (2.3 GB).
ols_ladder = ols_results[::LADDER_STRIDE]
del ols_results

assert len(ols_ladder) == 19

fig, ax = plt.subplots(figsize=(14, 5))
positions = np.arange(len(HORIZONS))

for offset, (label, values) in enumerate(ols_rmse.items()):
    fmt = "{:.1f}" if "paper" in label else "{:.2f}"  # the paper reports one decimal
    ax.bar(
        positions + 0.27 * (offset - 1),
        values,
        width=0.27,
        color=f"C{offset}",
        label=f"{label}: " + ", ".join(fmt.format(value) for value in values),
    )

ax.set(
    title="Model 0: root mean squared forecast error, pooled over states and origins\n"
    + f"235 fits and forecasts in {ols_seconds:.0f} s",
    xticks=positions,
    xticklabels=[f"h = {h}" for h in HORIZONS],
    ylabel="percentage points",
)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0));
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-13-output-1.png)

At the 235 origins the RMSE of Model 0 is $`3.31`$, $`2.09`$ and $`1.81`$ points at $`h = 1, 3, 6`$, against the paper's $`3.3`$, $`2.1`$ and $`1.8`$. The benchmark of the paper is reproduced on this vintage of the data. The errors fall with the horizon because the target is an average of $`h`$ monthly rates.

The 19 origins give $`3.06`$, $`1.87`$ and $`1.93`$. They are easier than the full set at short horizons and harder at $`h = 6`$, so a loss at 19 origins is a noisy estimate of the loss at 235. All relative losses below divide by Model 0 at the same 19 origins, and they come with bootstrap intervals for this reason.

### Inference

The paper draws from the posterior with Gibbs and Metropolis steps. We target the same posterior with the No-U-Turn sampler (NUTS): four chains of $`1{,}000`$ warmup iterations and $`500`$ draws for every full-sample fit. Four settings differ from NumPyro's defaults:

- `target_accept_prob=0.9` instead of $`0.8`$, which shortens the leapfrog steps in the hierarchies.
- The chains start at the median of twenty prior draws (`init_to_median`) instead of a uniform draw in $`(-2, 2)`$. Some hyperparameters are log variances with a prior mean as low as $`-9`$, and the uniform start is then far too large.
- A flat prior has no median, so $`\mu_j`$ and the center of the log variances start at values computed from the data: the mean growth of each state and the mean log variance across states.
- `max_tree_depth=(7, 10)` limits a trajectory to $`2^7 - 1 = 127`$ leapfrog steps during the warmup and keeps the default of $`1{,}023`$ for the draws. Before the step size and the mass matrix are adapted, a trajectory can reach the limit, so a lower limit in the warmup bounds its cost.

`data_start` computes the two starting values and `start_at` turns a dictionary of starting values into an initialization strategy. `fit_nuts` returns the sampler and the wall time.

``` python
NUM_CHAINS = 4
NUM_WARMUP = 1_000
NUM_SAMPLES = 500  # per chain
WARMUP_TREE_DEPTH = 7
PRIOR_MEDIAN = init_to_median(num_samples=20)


def data_start(y: Array) -> dict[str, Array]:
    """Compute the start of the two flat sites from the panel ``y`` ``(months, states)``."""
    return {"mu": y.mean(axis=0), "log_scale_loc": jnp.log(y.var(axis=0)).mean()}


def start_at(values: Mapping[str, Array]) -> Callable[[dict], object]:
    """Build an init strategy: ``values`` for the sites it names, the prior median elsewhere."""

    def strategy(site: dict) -> object:
        if site["name"] in values:
            return values[site["name"]]
        return PRIOR_MEDIAN(site)

    return strategy


def fit_nuts(
    rng_key: Array,
    model: ForecastModel,
    data: Array,
    start: Mapping[str, Array],
    num_samples: int = NUM_SAMPLES,
) -> tuple[MCMC, float]:
    """Fit ``model`` with NUTS on ``data`` (the panel is its own covariates) and time it."""
    kernel = NUTS(
        model,
        target_accept_prob=0.9,
        init_strategy=start_at(start),
        max_tree_depth=(WARMUP_TREE_DEPTH, 10),  # (warmup, sampling)
    )
    mcmc = MCMC(
        kernel,
        num_warmup=NUM_WARMUP,
        num_samples=num_samples,
        num_chains=NUM_CHAINS,
        progress_bar=False,
    )
    start_time = perf_counter()
    mcmc.run(rng_key, data, data, extra_fields=("diverging", "energy"))
    jax.block_until_ready(mcmc.get_samples())
    return mcmc, perf_counter() - start_time
```

The diagnostics go in the title of every trace plot. `fit_title` reads them for the **hyperparameters**, the sites that all states share, which are the hardest to sample:

- the number of divergent transitions,
- the largest rank-normalized $`\hat R`$,
- the smallest bulk and tail effective sample sizes (ESS),
- the smallest energy Bayesian fraction of missing information (E-BFMI) over the chains, where a value below $`0.3`$ signals that the sampler explores the energy levels slowly.

`export` turns a fit into an ArviZ `DataTree` with [`to_datatree`](../../reference/convert.to_datatree.md): the posterior with labeled dimensions and the in-sample posterior predictive.

`release_draws` empties the draws that a sampler holds, after their last use. JAX keeps the compiled sampler of every fit in a cache, and the sampler keeps two copies of its draws. Without this step the 95 fits of the backtest hold all their draws in memory at the same time.

``` python
def hyperparameters(mcmc: MCMC) -> xr.Dataset:
    """Draws ``(chain, draw, ...)`` of the sites of ``mcmc`` without a state axis."""
    samples = mcmc.get_samples(group_by_chain=True)
    return xr.Dataset(
        {
            name: (("chain", "draw", *(f"{name}_dim_{i}" for i in range(value.ndim - 2))), value)
            for name, value in samples.items()
            if num_states not in value.shape[2:]
        }
    )


def num_divergences(mcmc: MCMC) -> int:
    """Total number of divergent transitions across chains."""
    return int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())


def fit_title(label: str, mcmc: MCMC, seconds: float) -> str:
    """Title with the wall time and the diagnostics of the hyperparameters."""
    draws = hyperparameters(mcmc)
    energy = np.asarray(mcmc.get_extra_fields(group_by_chain=True)["energy"])  # (chain, draw)
    count = num_divergences(mcmc)
    return (
        f"{label}: {seconds:.0f} s, {count} divergence{'' if count == 1 else 's'}, "
        + f"E-BFMI {az.bfmi(energy).min():.2f}, "
        + rf"$\hat{{R}}$ {float(az.rhat(draws).to_dataarray().max()):.3f}, "
        + f"bulk ESS {float(az.ess(draws, method='bulk').to_dataarray().min()):,.0f}, "
        + f"tail ESS {float(az.ess(draws, method='tail').to_dataarray().min()):,.0f}"
    )


def site_dims(samples: Mapping[str, Array]) -> dict[str, list[str]]:
    """Dimension names of every posterior site, read from its shape."""
    names = {num_months: "time", LAGS: "lag", num_states: "state"}
    dims = {
        site: [names[size] for size in value.shape[1:]]
        for site, value in samples.items()
        if all(size in names for size in value.shape[1:])
    }
    # The second axis of the initial values has the twelve months before the sample, not lags.
    return {**dims, "initial_z": ["state", "initial_month"]}


def export(rng_key: Array, model: ForecastModel, mcmc: MCMC) -> xr.DataTree:
    """Posterior and in-sample posterior predictive draws as a labeled ArviZ tree."""
    samples = mcmc.get_samples()
    return to_datatree(
        rng_key,
        model,
        samples,
        growth,
        growth,
        num_chains=NUM_CHAINS,
        coords={"state": states, "lag": list(lag_axis)},
        time_coord=dates,
        posterior_dims=site_dims(samples),
        obs_dims=["time", "state"],
    )


def release_draws(mcmc: MCMC) -> None:
    """Empty the two dictionaries of draws of ``mcmc`` (flat and by chain) to free memory."""
    for group_by_chain in (False, True):
        mcmc.get_samples(group_by_chain=group_by_chain).clear()
    gc.collect()


rng_key, key_fit, key_tree = random.split(rng_key, 3)
mcmc_1, seconds_1 = fit_nuts(key_fit, model_1, growth, data_start(growth))
tree_1 = export(key_tree, model_1, mcmc_1)

pc = az.plot_trace_dist(
    tree_1,
    var_names=["log_omega2", "mu"],
    coords={"state": list(SELECTED)},
    compact=True,
    figure_kwargs={"figsize": (12, 6)},
)
pc.viz["figure"].item().suptitle(
    fit_title("Model I", mcmc_1, seconds_1), fontsize=14, fontweight="bold"
)
release_draws(mcmc_1)  # the tree has its own references to the draws
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-15-output-1.png)

The four chains agree: no divergent transition, $`\hat R`$ of $`1.006`$, a smallest bulk ESS of $`4{,}650`$ and an E-BFMI of $`0.94`$. The common log variance is near $`2.22`$, which is $`\omega \approx 3.0`$ points, close to the median OLS residual standard deviation of $`2.91`$. The mean growth rates of the six states are between about $`0.4`$ and $`1.2`$ points.

### Posterior predictive check

The in-sample posterior predictive of an AR model is the one-step predictive: for every month, the distribution of $`y_{j,t}`$ given the twelve observed months before it and a posterior draw of the parameters. `export` drew it with [`predict_in_sample`](../../reference/predictive.predict_in_sample.md). `plot_in_sample` draws its $`50\%`$ and $`94\%`$ HDI bands for Louisiana and West Virginia.

``` python
date_num = mdates.date2num(dates)  # matplotlib date numbers for the band plots


def stack_draws(variable: xr.DataArray) -> np.ndarray:
    """Posterior draws of a ``(chain, draw, time, ...)`` variable as ``(sample, time, ...)``."""
    return variable.stack(sample=("chain", "draw")).transpose("sample", "time", ...).to_numpy()


def plot_in_sample(tree: xr.DataTree, label: str) -> None:
    """One-step posterior predictive bands of ``tree`` for Louisiana and West Virginia."""
    state_names = ["LA", "WV"]
    draws = stack_draws(tree["posterior_predictive"]["obs"].sel(state=state_names))
    pc, handles = plot_bands(draws, date_num, state_names, figsize=(12, 8))
    fig = pc.viz["figure"].item()

    for ax, state in zip(fig.axes, state_names, strict=True):
        (line,) = ax.plot(
            date_num, growth[:, states.index(state)], color="black", label="observed"
        )
        ax.set(title=state, ylabel="percentage points")

    fig.legend(handles=[*handles, line], loc="outside lower center", ncols=3)
    fig.suptitle(f"{label}: one-step posterior predictive", fontsize=16, fontweight="bold")


plot_in_sample(tree_1, "Model I")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-16-output-1.png)

In Louisiana the $`94\%`$ band is about $`\pm 10`$ points wide. Most months are inside it, and 2005m9 is about $`70`$ points below it. The band drops in 2005m10, because the AR coefficients carry the shock into the one-step mean. In West Virginia the band is about $`\pm 12`$ points and the election spikes break out of it in both directions. A Normal one-step predictive with one scale per state fits the ordinary months and has no room for the spikes.

The check that motivates Model II is what the 51 posteriors of Model I have in common. The Minnesota prior centers every coefficient at zero. If the states agree on a nonzero value at some lag, a prior centered there is a better target for shrinkage. The figure shows the posterior means of $`\phi_{j,l}`$ of the 51 states at each lag.

``` python
phi_means_1 = tree_1["posterior"]["phi"].mean(("chain", "draw")).to_numpy()  # (12, states)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(lag_axis, np.asarray(minnesota_scale), color="C0", label="prior, one standard deviation")
ax.plot(lag_axis, -np.asarray(minnesota_scale), color="C0")
ax.plot(lag_axis, phi_means_1, color="C1", alpha=0.3)
ax.plot(
    lag_axis, phi_means_1.mean(axis=1), color="C3", marker="o", label="mean over the 51 states"
)
ax.plot([], [], color="C1", alpha=0.6, label="posterior mean of one state")

for lag, value in zip(lag_axis[:6], phi_means_1.mean(axis=1)[:6], strict=True):
    ax.annotate(
        f"{value:.2f}", (lag, value), xytext=(0, 8), textcoords="offset points", ha="center"
    )

ax.axhline(0.0, color="black", lw=0.5)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title=r"Model I: posterior means of $\phi_{j, l}$ by lag, 51 states",
    xlabel="lag",
    xticks=lag_axis,
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-17-output-1.png)

The states agree on a shape that the prior does not have. At lag one the posterior means spread around $`0.03`$. At lags two and three they cluster near $`0.13`$, above the prior's center of zero, and at lags four to six near $`0.04`$ to $`0.06`$. A prior centered at zero shrinks all of these coefficients in the wrong direction. Model II estimates the center.

## Model II: hierarchical priors

Model II keeps the likelihood of Model I and replaces the fixed priors on $`\phi_{j,l}`$ and $`\ln \sigma_j^2`$ with **hierarchical priors**: the center and the spread of the prior are parameters, estimated from the 51 states together. The paper writes a hierarchical Normal prior as $`\text{HN}(m_m, v_m, m_{\ln v}, v_{\ln v})`$, which means

``` math
\theta_j \mid m, v \sim \text{Normal}(m, v), \qquad m \sim \text{Normal}(m_m, v_m), \qquad \ln v \sim \text{Normal}(m_{\ln v}, v_{\ln v}).
```

The priors of Model II are

``` math
\begin{align*}
\{\phi_{j,l}\}_j &\sim \text{HN}\!\left(0, \; 0.5^2 (0.2/l)^2, \; \ln (0.2/l)^2, \; 0.5^2\right), \\
\{\ln \sigma_j^2\}_j &\sim \text{HN}\!\left(0, \; 0.5^2, \; \ln 0.3^2, \; 0.5^2\right).
\end{align*}
```

- The center $`m_l`$ of the coefficients at lag $`l`$ has a prior standard deviation of half the Minnesota scale, $`0.1`$ at lag one, so it can move away from zero.
- The spread $`\sqrt{v_l}`$ of the states around the center has a prior median equal to the Minnesota scale, with a factor of $`e^{\pm 0.25}`$ per prior standard deviation.
- The relative log variances $`\ln \sigma_j^2`$ have a center $`m_\sigma`$ with a prior standard deviation of $`0.5`$ and a spread with a prior median of $`0.3`$, the fixed value of Model I.

The flat prior of $`\ln \omega^2`$ and the initial values are those of Model I.

The next figure shows the two hyperpriors at four lags.

``` python
PRIOR_LAGS = (1, 2, 6, 12)
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5), layout="constrained")
lag_handles = []

for lag, color in zip(PRIOR_LAGS, ("C0", "C1", "C2", "C3"), strict=True):
    pz.Normal(0, 0.1 / lag).plot_pdf(ax=axes[0], color=color, legend=None)
    pz.LogNormal(np.log(0.2 / lag), 0.25).plot_pdf(ax=axes[1], color=color, legend=None)
    lag_handles.append(axes[0].plot([], [], color=color, label=rf"$l = {lag}$")[0])

axes[0].set(title=r"center $m_l$: Normal(0, 0.1 / $l$)", xlim=(-0.3, 0.3))
axes[1].set(title=r"spread $\sqrt{v_l}$: LogNormal(ln(0.2 / $l$), 0.25)", xlim=(0.0, 0.4))
fig.legend(handles=lag_handles, loc="outside lower center", ncols=4)
fig.suptitle("Model II: hyperpriors of the AR coefficients", fontsize=16, fontweight="bold");
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-18-output-1.png)

At lag one the center can be anywhere within $`\pm 0.2`$ and the spread across states is between about $`0.12`$ and $`0.33`$. Both tighten in proportion to $`1/l`$, so at lag twelve the center is within $`\pm 0.02`$. The prior predictive check uses the same function as for Model I: we draw $`m_l`$ and $`v_l`$, then the coefficients of one state.

``` python
rng_key, key_prior = random.split(rng_key)
key_m, key_v, key_z = random.split(key_prior, 3)
prior_m = 0.5 * minnesota_scale * random.normal(key_m, (NUM_PRIOR_DRAWS, LAGS))  # (500, 12)
prior_sd = minnesota_scale * jnp.exp(
    0.25 * random.normal(key_v, (NUM_PRIOR_DRAWS, LAGS))
)  # (500, 12): exp(ln v / 2) with ln v ~ Normal(ln (0.2 / l)^2, 0.5^2)
prior_phi_2 = (prior_m + prior_sd * random.normal(key_z, (NUM_PRIOR_DRAWS, LAGS)))[
    :, :, None
]  # (500, 12, 1)
plot_dynamics_prior(prior_phi_2, "Model II")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-19-output-1.png)

![](related_time_series_files/figure-html/_src-related_time_series-cell-19-output-2.png)

Before the data, the hierarchical prior implies similar dynamics to the Minnesota prior. The band of the impulse response is a little wider in the first months, because the spread of the coefficients is now a draw too. Every draw is stationary, and the median of the largest eigenvalue is $`0.79`$ against $`0.78`$ for Model I. The two models differ in what the data can do: Model II can move the centers $`m_l`$ away from zero, and Model I cannot.

Two functions add the hierarchies to the model function:

- `pooled_coefficients` writes the coefficient hierarchy in **non-centered form**: it samples a standardized value `phi_z` from $`\text{Normal}(0, 1)`$ and computes $`\phi_{j,l} = m_l + \sqrt{v_l} \, z_{j,l}`$. This keeps the geometry of the posterior regular where the data are weak for the coefficient of one state.
- `pooled_scales` samples the log variances in percentage points, $`\ln(\omega^2 \sigma_j^2)`$, around their center $`\ln \omega^2 + m_\sigma`$, which is the flat site `log_scale_loc`. This hierarchy stays **centered**, because 359 months determine the scale of every state to within a few percent. The function also samples $`m_\sigma`$ (site `sigma_loc`) and records $`\ln \omega^2`$ as the difference of the two.

The data hold information on the sum $`\ln \omega^2 + m_\sigma`$ and none on its two terms, so the posterior of $`m_\sigma`$ is its prior. The next figure shows the trace plot of the hyperparameters of Model II.

``` python
def pooled_coefficients() -> Array:
    """Sample ``phi`` ``(12, states)`` from a Normal with a center and a spread per lag."""
    phi_loc = numpyro.sample("phi_loc", dist.Normal(0.0, 0.5 * minnesota_scale).to_event(1))
    log_v_phi = numpyro.sample(
        "log_v_phi", dist.Normal(jnp.log(minnesota_scale**2), 0.5).to_event(1)
    )
    with numpyro.plate("lag", LAGS, dim=-2), numpyro.plate("state", num_states, dim=-1):
        phi_z = numpyro.sample("phi_z", dist.Normal(0.0, 1.0))
    return numpyro.deterministic(
        "phi", phi_loc[:, None] + jnp.exp(0.5 * log_v_phi)[:, None] * phi_z
    )


def pooled_scales(log_scale_loc: Array) -> tuple[Array, Array]:
    """Sample the scales ``omega * sigma_j`` ``(states,)`` and return them with ``omega``.

    ``log_scale_loc`` is the flat center ``ln(omega^2) + m_sigma`` of the log variances.
    """
    sigma_loc = numpyro.sample("sigma_loc", dist.Normal(0.0, 0.5))  # m_sigma
    log_omega2 = numpyro.deterministic("log_omega2", log_scale_loc - sigma_loc)
    log_v_sigma = numpyro.sample("log_v_sigma", dist.Normal(jnp.log(0.3**2), 0.5))
    with numpyro.plate("state", num_states, dim=-1):
        log_scale2 = numpyro.sample(
            "log_scale2", dist.Normal(log_scale_loc, jnp.exp(0.5 * log_v_sigma))
        )
    return jnp.exp(0.5 * log_scale2), jnp.exp(0.5 * log_omega2)


def model_2(covariates: Array, data: Array | None = None) -> None:
    """Model II: Model I with hierarchical priors on the coefficients and the scales."""
    h = Horizon.from_data(covariates, data)
    mu, log_scale_loc = level_and_scale_center()
    phi = pooled_coefficients()
    scale, _ = pooled_scales(log_scale_loc)
    seed = mu + initial_values(phi, scale)
    r = ar_path(h, covariates[: h.t_obs], seed, mu, phi, dist.Normal(0.0, scale))
    observe(h, dist.Normal(r.mu, scale), r.y_future, dist.Normal(r.mu_future, scale))


rng_key, key_fit, key_tree = random.split(rng_key, 3)
mcmc_2, seconds_2 = fit_nuts(key_fit, model_2, growth, data_start(growth))
tree_2 = export(key_tree, model_2, mcmc_2)

pc = az.plot_trace_dist(
    tree_2,
    var_names=["log_scale_loc", "log_v_sigma", "phi_loc", "log_v_phi"],
    compact=True,
    figure_kwargs={"figsize": (12, 9)},
)
pc.viz["figure"].item().suptitle(
    fit_title("Model II", mcmc_2, seconds_2), fontsize=14, fontweight="bold"
)
release_draws(mcmc_2)
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-20-output-1.png)

The chains agree: no divergent transition, $`\hat R`$ of $`1.007`$ and an E-BFMI of $`0.85`$. The smallest bulk ESS is $`348`$ in $`2{,}000`$ draws, against $`4{,}650`$ for Model I. The center of the log variances is near $`2.2`$, where Model I put $`\ln \omega^2`$.

The chains overlap on each of the twelve `phi_loc` densities. `log_v_sigma` is near $`-1.4`$, a spread of $`e^{-1.4/2} \approx 0.50`$ in $`\ln \sigma_j^2`$ across states, against the $`0.3`$ that Model I fixed.

The paper's Figure 3 compares the prior of Model I with the **estimated prior** of Model II, the $`\text{Normal}(m_l, v_l)`$ at the posterior means of $`m_l`$ and $`\ln v_l`$. We draw both for every lag.

``` python
posterior_2 = tree_2["posterior"].dataset
phi_loc_mean = posterior_2["phi_loc"].mean(("chain", "draw")).to_numpy()  # (12,)
phi_sd_mean = np.exp(0.5 * posterior_2["log_v_phi"].mean(("chain", "draw")).to_numpy())  # (12,)
grid = np.linspace(-0.6, 0.6, 400)

fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(16, 9), sharex=True, layout="constrained")

for ax, lag in zip(axes.flat, lag_axis, strict=True):
    ax.plot(
        grid,
        pz.Normal(0.0, float(minnesota_scale[lag - 1])).pdf(grid),
        color="C0",
        label="Model I prior",
    )
    ax.plot(
        grid,
        pz.Normal(float(phi_loc_mean[lag - 1]), float(phi_sd_mean[lag - 1])).pdf(grid),
        color="C1",
        label="Model II estimated prior",
    )
    ax.axvline(0.0, color="black", lw=0.5)
    ax.set(
        title=rf"lag {lag}: $m_l = {phi_loc_mean[lag - 1]:.3f}$, sd ${phi_sd_mean[lag - 1]:.3f}$",
        yticks=[],
    )

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2)
fig.suptitle(
    r"Prior of Model I and estimated prior of Model II on $\phi_{j, l}$",
    fontsize=16,
    fontweight="bold",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-21-output-1.png)

The estimated prior has the shape of the paper's Figure 3. At lag one the center stays near zero ($`m_1 = -0.01`$) and the spread narrows from $`0.20`$ to $`0.13`$. At lags two to six the center moves to $`0.12`$, $`0.17`$, $`0.09`$, $`0.08`$ and $`0.10`$, to the right of the Minnesota prior. At lags seven, nine and eleven the center is $`0.04`$, $`0.03`$ and $`0.02`$, and at lags eight and ten the two priors nearly coincide. At lag twelve the estimated spread of $`0.033`$ is twice the $`0.017`$ of the Minnesota prior.

Partial pooling moves the coefficients of each state from its own OLS estimate toward the common center. The scatter compares the posterior means of Models I and II with the OLS estimates at lags one and two. The panel titles give the slope of a least squares line through each set of points: a slope of one is no pooling and a slope of zero is complete pooling.

``` python
phi_means_2 = posterior_2["phi"].mean(("chain", "draw")).to_numpy()  # (12, states)

fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 5), sharey=True, layout="constrained")

for ax, lag in zip(axes, (1, 2), strict=True):
    ols_values = np.asarray(ols_phi[lag - 1])
    slopes = {}

    for means, color, marker, label in (
        (phi_means_2[lag - 1], "C1", "o", "Model II"),
        (phi_means_1[lag - 1], "C0", "x", "Model I"),
    ):
        slopes[label] = np.polyfit(ols_values, means, 1)[0]
        ax.scatter(ols_values, means, color=color, marker=marker, label=label)

    limits = (ols_values.min() - 0.05, ols_values.max() + 0.05)
    ax.plot(limits, limits, color="black", lw=0.5, label="no pooling")
    ax.axhline(phi_loc_mean[lag - 1], color="C3", lw=1, label=r"center $m_l$ of Model II")
    ax.set(
        title=f"lag {lag}: center {phi_loc_mean[lag - 1]:.2f}\n"
        + f"slope {slopes['Model I']:.2f} (Model I) and {slopes['Model II']:.2f} (Model II)",
        xlabel="OLS estimate",
    )

axes[0].set(ylabel="posterior mean")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=4)
fig.suptitle(
    r"Partial pooling of $\phi_{j, l}$ across the 51 states", fontsize=16, fontweight="bold"
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-22-output-1.png)

Each point is a state. At lag one Model II shrinks more than Model I (slope $`0.75`$ against $`0.90`$), because its estimated spread of $`0.13`$ is tighter than the $`0.2`$ of the Minnesota prior. At lag two the center of Model II is $`0.12`$ and its slope is $`0.56`$ against $`0.79`$. The states far from the center move the most under Model II, and they move toward $`0.12`$. Model I changes the far states less, and it pulls most of them toward zero.

### The check that motivates Model III: the tails

The one-step predictive of Models I and II is Normal. The **standardized one-step error** of month $`t`$ in state $`j`$ under a posterior draw is

``` math
e_{j,t} = \frac{y_{j,t} - \text{loc}_{j,t}}{\text{scale}_{j,t}},
```

with the location and the scale of the one-step predictive that `observe` recorded. Under a Normal model a share of $`6 \times 10^{-5}`$ of the errors is beyond four. The posterior predictive check compares the share in the observed panel with the share in panels replicated from the model, for every posterior draw. `check_statistic` computes a statistic of the standardized errors on both, and `plot_tail_check` draws the two histograms for the tail share. Both are used again for the later rungs.

``` python
def standardized_errors(tree: xr.DataTree, y: np.ndarray) -> np.ndarray:
    """Standardized one-step errors ``(sample, time, state)`` of ``y`` under ``tree``."""
    posterior = tree["posterior"].dataset
    return (y - stack_draws(posterior["obs_loc"])) / stack_draws(posterior["obs_scale"])


def tail_share(errors: np.ndarray, threshold: float = 4.0) -> np.ndarray:
    """Share of standardized errors beyond ``threshold`` in absolute value, per sample."""
    return (np.abs(errors) > threshold).mean(axis=(1, 2))


def check_statistic(
    tree: xr.DataTree, statistic: Callable[[np.ndarray], np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """``statistic`` of the observed panel and of the replicated panels, per posterior draw."""
    observed = statistic(standardized_errors(tree, np.asarray(growth)))
    replicated = statistic(
        standardized_errors(tree, stack_draws(tree["posterior_predictive"]["obs"]))
    )
    return observed, replicated


def plot_tail_check(tree: xr.DataTree, label: str) -> None:
    """Histograms of the tail share on the observed and the replicated panels of ``tree``."""
    observed, replicated = check_statistic(tree, tail_share)
    # The share is a count over the 18,309 values of the panel. Both histograms use the same
    # bins, about 40 of them, and every bin holds a whole number of counts.
    low = min(observed.min(), replicated.min())
    high = max(observed.max(), replicated.max())
    width = np.ceil((high - low) * growth.size / 40) / growth.size
    edges = np.arange(low - 0.5 / growth.size, high + width, width)
    pc = az.plot_dist(
        {
            "replicated panels": xr.Dataset({"share": ("sample", replicated)}),
            "observed panel": xr.Dataset({"share": ("sample", observed)}),
        },
        sample_dims=["sample"],
        kind="hist",
        visuals={**DIST_ONLY, "face": {"alpha": 0.4}},
        aes_by_visuals={"dist": ["color"], "face": ["color"]},
        stats={"dist": {"bins": np.tile(edges, (2, 1))}},  # one row of edges per sample
        figure_kwargs={"figsize": (10, 4)},
    )
    pc.add_legend("model", title="")
    ax = pc.get_target("share", {})
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=2))
    ax.set(
        title=f"{label}: share of standardized one-step errors beyond 4\n"
        + rf"observed ${100 * np.median(observed):.2f}\%$, "
        + rf"replicated ${100 * np.median(replicated):.2f}\%$"
    )


plot_tail_check(tree_2, "Model II")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-23-output-1.png)

The check fails. In the observed panel $`0.32\%`$ of the standardized errors are beyond four, and in the replicated panels $`0.01\%`$, as the Normal predicts. The two histograms do not touch. The next figure shows where the large errors are.

``` python
errors_2 = standardized_errors(tree_2, np.asarray(growth)).mean(axis=0)  # (time, state)
large_errors = np.abs(errors_2) > 4.0
per_state = pd.Series(large_errors.sum(axis=0), index=states).sort_values(ascending=False)
per_state = per_state[per_state > 0]

fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(per_state.index, per_state.to_numpy(), color="C0")
ax.set(
    title=f"Model II: {large_errors.sum()} months with a mean standardized error beyond 4, "
    + f"in {len(per_state)} states",
    ylabel="months",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-24-output-1.png)

The $`56`$ large errors are spread over $`31`$ states. West Virginia has $`4`$ and Louisiana $`1`$. Heavy tails are a property of the whole panel, not of two states. The next rung gives the innovations heavier tails.

## Model III: Student-t innovations

Model III replaces the Normal innovations with Student-t innovations with state-specific degrees of freedom $`\nu_j`$,

``` math
\varepsilon_{j,t} \sim \text{StudentT}(\nu_j), \qquad \{\ln(\nu_j - 2)\}_j \sim \text{HN}\!\left(\ln 10, \; 0.5^2, \; \ln 0.5^2, \; 0.5^2\right).
```

The transformation $`\ln(\nu_j - 2)`$ keeps $`\nu_j`$ above $`2`$, where the variance of a Student-t exists. A Student-t with $`\nu = 5`$ has $`1.0\%`$ of its mass beyond four scale units, against $`0.006\%`$ for the Normal. An innovation of this kind **propagates**: a large $`\varepsilon_{j,t}`$ enters $`u_{j,t}`$ and, through the AR coefficients, the next twelve months. The prior is on a transformed scale, so we draw it to see what it implies for $`\nu_j`$.

``` python
NUM_NU_DRAWS = 20_000
rng_key, key_prior = random.split(rng_key)
key_m, key_v, key_z = random.split(key_prior, 3)
prior_nu_loc = jnp.log(10.0) + 0.5 * random.normal(key_m, (NUM_NU_DRAWS,))
prior_nu_sd = jnp.exp(0.5 * (jnp.log(0.25) + 0.5 * random.normal(key_v, (NUM_NU_DRAWS,))))
prior_nu = np.asarray(
    2.0 + jnp.exp(prior_nu_loc + prior_nu_sd * random.normal(key_z, (NUM_NU_DRAWS,)))
)
nu_low, nu_high = az.hdi(prior_nu)

# The histogram clips the draws at 60. The median and the HDI are below 60, so the median
# and the interval that `plot_dist` draws are those of the draws without the clip.
pc = az.plot_dist(
    xr.Dataset({"nu": ("sample", np.clip(prior_nu, 2.0, 60.0))}),
    sample_dims=["sample"],
    kind="hist",
    point_estimate="median",
    figure_kwargs={"figsize": (10, 4)},
)
pc.get_target("nu", {}).set(
    title=r"Model III: implied prior on the degrees of freedom $\nu_j$"
    + f"\n{hdi_label(CI_PROB)} from {nu_low:.1f} to {nu_high:.1f}",
    xlabel=r"$\nu_j$ (clipped at 60)",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-25-output-1.png)

The implied prior has a median of $`12`$ and a $`94\%`$ HDI from $`3.0`$ to $`33`$. Above $`30`$ a Student-t is close to a Normal, so the prior allows both near-Normal innovations and heavy tails, with most of its mass below $`30`$.

`degrees_of_freedom` samples the hierarchy in non-centered form. Its two arguments are the name of the site and the prior median, because Model IV has a second set of degrees of freedom with the same form of prior. The next figure shows the trace plot of the hyperparameters of Model III.

``` python
def degrees_of_freedom(name: str, median: float) -> Array:
    """Sample degrees of freedom ``(states,)`` with a pooled prior on their ``ln(. - 2)``.

    The prior is ``HN(ln(median - 2), 0.5^2, ln(0.5^2), 0.5^2)`` and ``name`` is the site.
    """
    loc = numpyro.sample(f"{name}_loc", dist.Normal(jnp.log(median - 2.0), 0.5))
    log_v = numpyro.sample(f"log_v_{name}", dist.Normal(jnp.log(0.5**2), 0.5))
    with numpyro.plate("state", num_states, dim=-1):
        z = numpyro.sample(f"log_{name}_minus_2_z", dist.Normal(0.0, 1.0))
    return numpyro.deterministic(name, 2.0 + jnp.exp(loc + jnp.exp(0.5 * log_v) * z))


def model_3(covariates: Array, data: Array | None = None) -> None:
    """Model III: Model II with Student-t innovations."""
    h = Horizon.from_data(covariates, data)
    mu, log_scale_loc = level_and_scale_center()
    phi = pooled_coefficients()
    scale, _ = pooled_scales(log_scale_loc)
    nu = degrees_of_freedom("nu", 12.0)
    seed = mu + initial_values(phi, scale)
    r = ar_path(h, covariates[: h.t_obs], seed, mu, phi, dist.StudentT(nu, 0.0, scale))
    observe(h, dist.StudentT(nu, r.mu, scale), r.y_future, dist.StudentT(nu, r.mu_future, scale))


rng_key, key_fit, key_tree = random.split(rng_key, 3)
mcmc_3, seconds_3 = fit_nuts(key_fit, model_3, growth, data_start(growth))
tree_3 = export(key_tree, model_3, mcmc_3)

pc = az.plot_trace_dist(
    tree_3,
    var_names=["nu_loc", "log_v_nu", "log_scale_loc"],
    compact=True,
    figure_kwargs={"figsize": (12, 7)},
)
pc.viz["figure"].item().suptitle(
    fit_title("Model III", mcmc_3, seconds_3), fontsize=14, fontweight="bold"
)
release_draws(mcmc_3)
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-26-output-1.png)

The chains agree: no divergent transition, $`\hat R`$ of $`1.004`$, a smallest bulk ESS of $`906`$ and an E-BFMI of $`0.89`$. The fit takes $`49`$ seconds. `nu_loc` is near $`0.86`$, a common $`\nu`$ of $`2 + e^{0.86} = 4.4`$, against the prior median of $`12`$. The center of the log variances falls from $`2.2`$ under Model II to $`1.58`$. The two values are not comparable, because the scale of a Student-t is not its standard deviation. The next figure shows the posterior of $`\nu_j`$ for every state. `interval_legend` names the intervals of an ArviZ interval plot in a legend below the figure, here and in the later figures.

``` python
def interval_legend(pc: PlotCollection, labels: Mapping[str, str]) -> None:
    """Add a legend below the figure of an interval plot of ArviZ.

    ``labels`` maps the name of a visual of ``pc`` to its legend entry. In `az.plot_forest`
    the twig is the outer interval and the trunk the inner one. In `az.plot_ppc_interval`
    the two names are the other way around.
    """
    handles = []

    for visual, label in labels.items():
        artist = pc.viz[visual].dataset.to_dataarray().to_numpy().flat[0]
        artist.set_label(label)
        handles.append(artist)

    pc.viz["figure"].item().legend(handles=handles, loc="outside lower center", ncols=len(handles))


pc = az.plot_forest(tree_3, var_names=["nu"], combined=True, figure_kwargs={"figsize": (8, 14)})
interval_legend(
    pc,
    {"twig": hdi_label(CI_PROB), "trunk": hdi_label(0.5), "point_estimate": "posterior mean"},
)
nu_means = tree_3["posterior"]["nu"].mean(("chain", "draw")).to_numpy()  # (states,)
pc.viz["figure"].item().suptitle(
    rf"Model III: posterior of $\nu_j$ by state, means from {nu_means.min():.1f} "
    + f"({states[nu_means.argmin()]}) to {nu_means.max():.1f} ({states[nu_means.argmax()]})",
    fontsize=14,
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-27-output-1.png)

The posterior means of $`\nu_j`$ run from $`2.5`$ (West Virginia) to $`8.1`$ (Vermont), all below the prior median of $`12`$. West Virginia and Louisiana are at the bottom with the narrowest intervals, because their spikes determine the tail. The paper's Figure 4 shows an estimated prior for $`\nu_j`$ with most of its mass between $`3`$ and $`7`$, which agrees with the range of most states here. The next figure repeats the tail check for Model III.

``` python
plot_tail_check(tree_3, "Model III")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-28-output-1.png)

With Student-t innovations the check passes: $`1.55\%`$ observed against $`1.51\%`$ replicated, and the histograms overlap. The share is larger than under Model II because the errors are now standardized by the Student-t scale, which is smaller than the standard deviation.

### The check that motivates Model IV: the forecast after Katrina

A Student-t innovation propagates. After a month like Louisiana's 2005m9, the model carries the shock into the next twelve one-step means through the AR coefficients. If the shock was a one-month event, these forecasts are wrong. We test this out of sample. We fit Model III on the data up to 2006m3 and forecast the next six months for Louisiana. At that origin the two Katrina months are six and five months back, inside the lag window.

- `forecast_from` fits a model on the first months of the panel and forecasts the next six.
- `forecast_error` is the mean absolute error of the mean forecast of one state over the six months.
- `plot_forecast_fans` draws the forecast bands of one state for several sets of draws, one panel each, with the realized growth.

``` python
KATRINA_MONTH = int(np.flatnonzero(dates == np.datetime64("2005-09-01"))[0])  # row of 2005m9
ORIGIN_2006M3 = KATRINA_MONTH + 7  # the training window has the rebound after the hurricane
louisiana = states.index("LA")


def forecast_from(
    rng_key: Array,
    model: ForecastModel,
    start_fn: Callable[[Array], dict[str, Array]],
    origin: int,
) -> tuple[Array, dict[str, Array]]:
    """Fit ``model`` on the first ``origin`` months and forecast the next six.

    Returns the forecast draws ``(samples, 6, states)`` and the posterior draws.
    """
    key_fit, key_forecast = random.split(rng_key)
    train = growth[:origin]
    mcmc, _ = fit_nuts(key_fit, model, train, start_fn(train))
    posterior = dict(mcmc.get_samples())  # a copy of the dictionary: it outlives the release
    fan = forecast(key_forecast, model, posterior, train, growth[: origin + HORIZON])
    release_draws(mcmc)
    return fan, posterior


def forecast_error(fan: Array, origin: int, state: int) -> float:
    """Mean absolute error of the mean forecast of ``state`` over the six months."""
    realized = growth[origin : origin + HORIZON, state]
    return float(jnp.abs(fan[:, :, state].mean(axis=0) - realized).mean())


def plot_forecast_fans(fans: Mapping[str, Array], state: int, origin: int, title: str) -> None:
    """Forecast bands of ``state`` from ``origin`` for every entry of ``fans``, with the data.

    Each entry is ``(samples, 6, states)``. The panel titles give the mean absolute error of the
    mean forecast over the six months.
    """
    window = slice(origin - 12, origin + HORIZON)
    draws = np.stack([np.asarray(fan)[:, :, state] for fan in fans.values()], axis=-1)
    pc, handles = plot_bands(
        draws,
        date_num[origin : origin + HORIZON],
        list(fans),
        color="C1",
        label="forecast ",
        figsize=(12, 4 * len(fans)),
    )
    fig = pc.viz["figure"].item()

    for ax, (label, fan) in zip(fig.axes, fans.items(), strict=True):
        (line,) = ax.plot(date_num[window], growth[window, state], color="black", label="observed")
        ax.set(
            title=f"{label}\nmean absolute error {forecast_error(fan, origin, state):.1f} points",
            ylabel="percentage points",
        )

    fig.legend(handles=[*handles, line], loc="outside lower center", ncols=3)
    fig.suptitle(title, fontsize=16, fontweight="bold")


rng_key, key_katrina = random.split(rng_key)
katrina_fans = {"Model III": forecast_from(key_katrina, model_3, data_start, ORIGIN_2006M3)[0]}
plot_forecast_fans(
    katrina_fans, louisiana, ORIGIN_2006M3, "Louisiana: six-month forecast from 2006m3"
)
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-29-output-1.png)

The check fails. The forecast of Model III is below the realized path in five of the six months. Its $`50\%`$ band is centered near $`-2`$ points for 2006m5 and 2006m6, where Louisiana grew by $`5.5`$ and $`3.9`$. The mean absolute error of the mean forecast is $`5.0`$ points.

Six months after the hurricane, the model still carries 2005m9 in the lag window as a shock to the growth process. The data show a permanent drop in the level of employment, after which growth is back at once. Model IV adds a component for an event of this kind.

## Model IV: additive outliers

Model IV adds a second kind of outlier, one that does not propagate. The observation becomes

``` math
y_{j,t} = \mu_j + \omega \, (u_{j,t} + o_{j,t}), \qquad o_{j,t} = \kappa_j \, \eta_{j,t}, \qquad \eta_{j,t} \sim \text{StudentT}(\nu^o_j),
```

where $`o_{j,t}`$ is the **additive outlier** of month $`t`$, $`\kappa_j`$ is the **outlier scale** of state $`j`$ and $`\nu^o_j`$ is the degrees of freedom of its outlier distribution. The AR recursion still runs on $`u_{j,t}`$, so an outlier moves one month and never enters the lag window. The priors of the two new parameters are

``` math
\begin{align*}
\{\ln \kappa_j^2\}_j &\sim \text{HN}\!\left(\ln 0.1^2, \; 0.5^2, \; \ln 0.3^2, \; 0.5^2\right), \\
\{\ln(\nu^o_j - 2)\}_j &\sim \text{HN}\!\left(\ln 2, \; 0.5^2, \; \ln 0.5^2, \; 0.5^2\right).
\end{align*}
```

- The prior median of $`\kappa_j`$ is $`0.1`$, so an outlier has a tenth of the common scale. In most months the component is a small noise, and the tails of $`\eta_{j,t}`$ produce the rare large value.
- The prior median of $`\nu^o_j`$ is $`4`$, against $`12`$ for the innovations: the outliers have the heavier tails.

The paper writes a Student-t value as a **scale mixture** of Normal values,

``` math
\eta_{j,t} = \sqrt{S_{j,t}} \; z_{j,t}, \qquad z_{j,t} \sim \text{Normal}(0, 1), \qquad S_{j,t} \sim \text{InverseGamma}\!\left(\nu^o_j / 2, \; \nu^o_j / 2\right),
```

where $`S_{j,t}`$ is the **mixing variance** of month $`t`$: it is near one in an ordinary month and large in the month of an outlier. The distribution of $`\eta_{j,t}`$ is the same Student-t. We sample the outliers in this form, because the two parts have light tails and the sampler moves through them more easily than through a value with the tails of a Student-t.

Before the fit we draw the outlier size $`\omega \kappa_j |\eta_{j,t}|`$ in percentage points from its prior. The common scale $`\omega`$ has a flat prior, so we take the center $`\ln \omega^2 + m_\sigma`$ at its posterior mean under Model II and draw $`m_\sigma`$ from its prior.

``` python
NUM_OUTLIER_DRAWS = 200_000
rng_key, key_prior = random.split(rng_key)
key_s, key_m, key_v, key_z, key_nu, key_eta = random.split(key_prior, 6)
key_nu_m, key_nu_v, key_nu_z = random.split(key_nu, 3)
shape = (NUM_OUTLIER_DRAWS,)
# ln(omega^2): the posterior mean of the center under Model II minus a prior draw of m_sigma.
prior_log_omega2 = float(posterior_2["log_scale_loc"].mean()) - 0.5 * random.normal(key_s, shape)
prior_kappa_loc = jnp.log(0.1**2) + 0.5 * random.normal(key_m, shape)
prior_kappa_sd = jnp.exp(0.5 * (jnp.log(0.3**2) + 0.5 * random.normal(key_v, shape)))
# omega * kappa_j: the outlier scale of one state in percentage points.
prior_kappa = jnp.exp(
    0.5 * (prior_log_omega2 + prior_kappa_loc + prior_kappa_sd * random.normal(key_z, shape))
)
prior_nu_o_sd = jnp.exp(0.5 * (jnp.log(0.5**2) + 0.5 * random.normal(key_nu_v, shape)))
prior_nu_o = 2.0 + jnp.exp(
    jnp.log(2.0)
    + 0.5 * random.normal(key_nu_m, shape)
    + prior_nu_o_sd * random.normal(key_nu_z, shape)
)
prior_outlier = np.abs(np.asarray(prior_kappa * random.t(key_eta, prior_nu_o, shape)))
# The exact tail of the Student-t given its scale and degrees of freedom, averaged over the draws.
exceed = {
    size: float(2.0 * stats.t.sf(size / np.asarray(prior_kappa), np.asarray(prior_nu_o)).mean())
    for size in (1.0, 5.0, 10.0)
}

pc = az.plot_dist(
    xr.Dataset({"size": ("sample", np.log10(prior_outlier + 1e-6))}),
    sample_dims=["sample"],
    kind="hist",
    visuals={**DIST_ONLY, "dist": {"color": "C1"}, "face": {"color": "C1"}},
    figure_kwargs={"figsize": (10, 4)},
)
pc.get_target("size", {}).set(
    title=r"Model IV: prior of the outlier size $\omega |o_{j,t}|$, median of $\omega \kappa_j$ "
    + f"{float(jnp.median(prior_kappa)):.2f} points\n"
    + rf"beyond 1 point: ${100 * exceed[1.0]:.1f}\%$, beyond 5: ${100 * exceed[5.0]:.3f}\%$, "
    + rf"beyond 10: ${100 * exceed[10.0]:.4f}\%$ of the months "
    + f"({exceed[10.0] * num_months * num_states:.1f} of {num_months * num_states:,})",
    xlabel=r"$\log_{10} (\omega |o_{j,t}|)$ (percentage points)",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-30-output-1.png)

The prior makes the outlier a small noise in almost every month: $`4.8\%`$ of the months have an outlier beyond one point, $`0.047\%`$ beyond five points and $`0.0062\%`$ beyond ten, which is about one month of the panel. An outlier of $`-82`$ points is far in the tail of this prior.

### Two explanations of a large shock

A month like Louisiana's 2005m9 has two explanations under Model IV: a large innovation that propagates, or a large additive outlier that does not. Each is a mode of the posterior. A split of the shock between the two components is unlikely under both priors, so the two modes are far apart.

The prior median of $`\eta_{j,t}`$ is zero, so the default start puts every chain in the innovation mode. `outlier_start` builds a second start. For the months whose growth is more than $`20`$ points from the median of the state, it sets $`\eta_{j,t}`$ to that deviation divided by $`0.1 \, \omega`$, the prior median of the outlier scale at the starting value of $`\omega`$: $`z_{j,t}`$ starts at $`\pm 2`$ and $`S_{j,t}`$ at the value that gives this $`\eta_{j,t}`$. In every other month $`z_{j,t}`$ starts at zero.

`additive_outliers` samples the component. The site of the mixing variance is $`\ln S_{j,t}`$ minus its mean and divided by its standard deviation, both of which are functions of $`\nu^o_j`$ that `log_mixing_moments` computes. In this form the 359 values of a state do not have to move when $`\nu^o_j`$ changes its center or its spread, which is the reason for the non-centered form of the other hierarchies.

We fit Model IV on the window up to 2006m3 from both starts and repeat the forecast of the last section. The panel titles give the share of the draws that keep 2005m9 as an outlier of more than $`40`$ points. We also run the three fits at the 2005m10 origin, where the training window ends with the two Katrina months and the rebound is not in the data yet. Their errors are in the figure title.

``` python
def log_mixing_moments(nu: Array) -> tuple[Array, Array]:
    """Mean and standard deviation of ``ln S`` for ``S ~ InverseGamma(nu / 2, nu / 2)``."""
    return jnp.log(0.5 * nu) - digamma(0.5 * nu), jnp.sqrt(polygamma(1, 0.5 * nu))


def additive_outliers(h: Horizon, omega: Array) -> Array:
    """Sample the additive outliers in percentage points, ``(duration, states)``.

    The result is ``omega * kappa_j * eta_{j,t}`` over the sample and the horizon, with the
    Student-t value ``eta = sqrt(S) * z``.
    """
    kappa_loc = numpyro.sample("kappa_loc", dist.Normal(jnp.log(0.1**2), 0.5))
    log_v_kappa = numpyro.sample("log_v_kappa", dist.Normal(jnp.log(0.3**2), 0.5))
    nu_o = degrees_of_freedom("nu_o", 4.0)  # (states,)
    # The site of the mixing variance is the standardized ln S: (ln S - loc) / scale.
    loc, scale = log_mixing_moments(nu_o)  # (states,)
    standardized_log_s = dist.TransformedDistribution(
        dist.InverseGamma(0.5 * nu_o, 0.5 * nu_o),
        [ExpTransform().inv, AffineTransform(-loc / scale, 1.0 / scale)],
    )
    with numpyro.plate("state", num_states, dim=-1):
        log_kappa2_z = numpyro.sample("log_kappa2_z", dist.Normal(0.0, 1.0))
        # One value per month, with a separate site over the horizon: (duration, states).
        z = innovations(h, "outlier_z", dist.Normal(0.0, 1.0))
        log_s_z = innovations(h, "outlier_log_s_z", standardized_log_s)
    eta = z * jnp.exp(0.5 * (loc + scale * log_s_z))  # (duration, states)
    kappa = numpyro.deterministic(
        "kappa", jnp.exp(0.5 * (kappa_loc + jnp.exp(0.5 * log_v_kappa) * log_kappa2_z))
    )  # (states,)
    outlier = omega * kappa * eta
    numpyro.deterministic("outlier", outlier[: h.t_obs])
    if h.future > 0:
        numpyro.deterministic("outlier_horizon", outlier[h.t_obs :])
    return outlier


def model_4(covariates: Array, data: Array | None = None) -> None:
    """Model IV: Model III with additive outliers."""
    h = Horizon.from_data(covariates, data)
    mu, log_scale_loc = level_and_scale_center()
    phi = pooled_coefficients()
    scale, omega = pooled_scales(log_scale_loc)
    nu = degrees_of_freedom("nu", 12.0)
    outlier = additive_outliers(h, omega)
    past, future = outlier[: h.t_obs], outlier[h.t_obs :]
    seed = mu + initial_values(phi, scale)
    # The recursion runs on the series without its outliers.
    r = ar_path(h, covariates[: h.t_obs] - past, seed, mu, phi, dist.StudentT(nu, 0.0, scale))
    observe(
        h,
        dist.StudentT(nu, r.mu + past, scale),
        r.y_future + future,
        dist.StudentT(nu, r.mu_future + future, scale),
    )


def outlier_start(y: Array, threshold: float = 20.0) -> dict[str, Array]:
    """Extend `data_start` with a start of the outliers at the large deviations of ``y``."""
    start = data_start(y)
    deviation = y - jnp.median(y, axis=0)  # (months, states)
    large = jnp.abs(deviation) > threshold
    # eta of a large month: the deviation over the prior median of omega * kappa_j.
    eta = jnp.abs(deviation) / (0.1 * jnp.exp(0.5 * start["log_scale_loc"]))
    # eta = sqrt(S) * z: a large month starts at |z| = 2, with the S that gives its eta.
    z = jnp.where(large, 2.0 * jnp.sign(deviation), 0.0)
    loc, scale = log_mixing_moments(jnp.asarray(4.0))  # at the prior median of nu_o
    log_s = jnp.where(large, 2.0 * jnp.log(jnp.where(large, eta, 2.0) / 2.0), loc)
    return {**start, "outlier_z": z, "outlier_log_s_z": (log_s - loc) / scale}


# Model IV at the 2006m3 origin, from both starts.
for label, start_fn in (
    ("Model IV, start at the prior median", data_start),
    ("Model IV, outlier start", outlier_start),
):
    rng_key, key_katrina = random.split(rng_key)
    fan, posterior = forecast_from(key_katrina, model_4, start_fn, ORIGIN_2006M3)
    share = float((posterior["outlier"][:, KATRINA_MONTH, louisiana] < -40.0).mean())
    katrina_fans[rf"{label}: 2005m9 an outlier in ${100 * share:.0f}\%$ of the draws"] = fan

# The same three fits at the 2005m10 origin, for the figure title.
ORIGIN_2005M10 = KATRINA_MONTH + 2  # the training window ends with the two Katrina months
early_errors = []

for model, start_fn in ((model_3, data_start), (model_4, data_start), (model_4, outlier_start)):
    rng_key, key_katrina = random.split(rng_key)
    fan, _ = forecast_from(key_katrina, model, start_fn, ORIGIN_2005M10)
    early_errors.append(forecast_error(fan, ORIGIN_2005M10, louisiana))

plot_forecast_fans(
    katrina_fans,
    louisiana,
    ORIGIN_2006M3,
    "Louisiana: six-month forecast from 2006m3\n(from 2005m10 the three errors are "
    + ", ".join(f"{error:.1f}" for error in early_errors)
    + " points)",
)
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-31-output-1.png)

The two starts give two different fits at the 2006m3 origin:

- From the prior median, no draw has an outlier in 2005m9. The chains explain the hurricane as an innovation, and the forecast is close to the forecast of Model III, with a mean absolute error of $`4.7`$ points against $`5.0`$.
- From the outlier start, every draw keeps the outlier. The forecast is at the level of the months since the rebound, and the error falls to $`3.2`$ points.

At the 2005m10 origin the three errors are $`21.1`$, $`21.2`$ and $`9.7`$ points. From the prior median Model IV carries the shock forward, as Model III does. From the outlier start it reads the two Katrina months as one-time events and forecasts ordinary growth, and the error falls by half. The error that remains is the rebound: Louisiana grew by about $`6`$ to $`12`$ points in each of the five months after 2005m10, and neither model forecasts that.

We use the outlier start for every fit of Models IV and V. In the backtest it is computed on the training window. The next figure shows the trace plot of the full-sample fit of Model IV from this start.

``` python
rng_key, key_fit, key_tree = random.split(rng_key, 3)
mcmc_4, seconds_4 = fit_nuts(key_fit, model_4, growth, outlier_start(growth))
tree_4 = export(key_tree, model_4, mcmc_4)

pc = az.plot_trace_dist(
    tree_4,
    var_names=["kappa_loc", "log_v_kappa", "nu_o_loc", "nu_loc", "log_scale_loc"],
    compact=True,
    figure_kwargs={"figsize": (12, 11)},
)
pc.viz["figure"].item().suptitle(
    fit_title("Model IV", mcmc_4, seconds_4), fontsize=14, fontweight="bold"
)
release_draws(mcmc_4)
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-32-output-1.png)

Model IV takes $`319`$ seconds, more than six times Model III: it has $`36{,}618`$ more latent values, two for every month of the panel. It has no divergent transition. `nu_loc` agrees across the chains and stays near $`0.88`$, close to the $`0.86`$ of Model III.

The hyperparameters of the outlier component mix slowly, and so does the center of the log variances. The largest $`\hat R`$ is $`1.13`$, the smallest bulk ESS is $`21`$ in $`2{,}000`$ draws, and the E-BFMI of $`0.16`$ is below $`0.3`$. In `kappa_loc` and `nu_o_loc` one chain sits apart from the other three, and in `log_scale_loc` the four chains are spread between about $`1.38`$ and $`1.50`$. The shifts are smaller than the width of one chain, so the four chains give the same reading:

- `nu_o_loc` is near $`-1.2`$, a common $`\nu^o`$ of $`2 + e^{-1.2} = 2.3`$ against a prior median of $`4`$. The outlier distribution is close to the limit of two degrees of freedom, below which a Student-t has no variance.
- `kappa_loc` is near $`-3.8`$, an outlier scale of $`e^{-3.8/2} \approx 0.15`$ times the common scale, against a prior median of $`0.1`$.
- The center of the log variances falls from $`1.58`$ under Model III to about $`1.45`$: the outlier component takes part of the variation.

In an ordinary month the outlier is a small noise next to the innovation. The data then hold little information on its scale and its tails, and the chains move slowly along these directions. For the same reason the outlier parameters have little effect on a forecast. *Diagnostics and cost of the backtest fits* checks the location of the forecast, without the outlier.

The next figure shows the posterior of the outlier component for Louisiana around Hurricane Katrina and for West Virginia over the last decade of the sample.

``` python
posterior_4 = tree_4["posterior"].dataset
outlier_mean = posterior_4["outlier"].mean(("chain", "draw")).to_numpy()  # (months, states)
num_started = int((outlier_start(growth)["outlier_z"] != 0.0).sum())
num_kept = int((np.abs(outlier_mean) > 5.0).sum())
windows = {
    "LA": slice(KATRINA_MONTH - 18, KATRINA_MONTH + 18),
    "WV": slice(num_months - 120, num_months),
}

for state, window in windows.items():
    outlier_draws = stack_draws(posterior_4["outlier"].sel(state=state))[:, window, None]
    pc, band_handles = plot_bands(
        outlier_draws, date_num[window], [state], color="C3", label="outlier "
    )
    ax = pc.viz["figure"].item().axes[0]
    (observed_line,) = ax.plot(
        date_num[window],
        growth[window, states.index(state)],
        color="black",
        label="observed growth",
    )
    ax.axhline(0.0, color="black", lw=0.5)
    ax.legend(handles=[*band_handles, observed_line], loc="upper left", bbox_to_anchor=(1.01, 1.0))
    # Posterior mean of every chain, to see if the chains agree on the largest outliers.
    by_chain = posterior_4["outlier"].sel(state=state).mean("draw").to_numpy()[:, window]
    largest = np.sort(np.argsort(np.abs(by_chain.mean(axis=0)))[-2:])
    months = "; ".join(
        f"{np.datetime_as_string(dates[window][i], unit='M')}: "
        + ", ".join(f"{value:.1f}" for value in by_chain[:, i])
        for i in largest
    )
    ax.set(
        title=rf"Model IV: additive outlier $o_{{j, t}}$ of {state}"
        + f"\nmeans of the four chains, {months}"
        + f"\n{num_started} months of the panel start as outliers, "
        + f"{num_kept} keep a posterior mean beyond 5 points",
        ylabel="percentage points",
    )
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-33-output-1.png)

![](related_time_series_files/figure-html/_src-related_time_series-cell-33-output-2.png)

In Louisiana the component takes the two Katrina months. The four chains put about $`-86`$ points in 2005m9 and $`-38`$ in 2005m10, against observed rates of $`-81.8`$ and $`-34.4`$. In the other months of the window the $`94\%`$ band stays within about $`5`$ points of zero.

$`32`$ months of the panel start as outliers, and $`25`$ months have a posterior mean of the outlier beyond $`5`$ points. The Louisiana forecasts of *Two explanations of a large shock* showed that a chain stays with the explanation where it starts. The months with a large outlier therefore reflect the start as well as the data: for a large shock the fit does not tell us which of the two explanations the posterior prefers.

In West Virginia the component takes little of the election spikes. Over the last decade its two largest months are 2012m6 and 2014m6, where the state lost $`25`$ and $`32`$ points, and the chain means of the outlier are between $`-3.2`$ and $`-0.2`$ points. The Student-t innovations of the state explain the spikes: its $`\nu_j`$ under Model III is $`2.5`$, the lowest of the panel. An additive outlier is also the wrong component for these spikes. They are a change in the *level* of employment that lasts one month, which appears in the growth rate as a spike and its reversal. An additive outlier in the growth rate models one month.

### The check that motivates Model V: coverage over time

Models I to IV have one innovation scale per state for the whole sample, and the rolling standard deviations of the *Data* section moved by a factor of two or more. The check is the **coverage of the one-step 90-10 interval over time**: for every month, the share of the 51 states whose growth is inside the $`0.10`$ to $`0.90`$ quantiles of the one-step predictive, averaged over 24 months. A model with the right scale at every date covers $`80\%`$ everywhere. The bands come from replicated panels scored against the same quantiles.

``` python
INTERVAL_LEVEL = 0.8  # the 90-10 interval


def rolling_coverage(tree: xr.DataTree, y: np.ndarray) -> np.ndarray:
    """Compute the rolling share of ``y`` ``(..., time, state)`` inside the one-step interval."""
    draws = stack_draws(tree["posterior_predictive"]["obs"])  # (sample, time, state)
    # The equal-tailed 80% interval: the 0.10 and 0.90 quantiles, (time, state) each.
    lower, upper = np.moveaxis(az.eti(draws, prob=INTERVAL_LEVEL, axis=0), -1, 0)
    inside = ((y >= lower) & (y <= upper)).mean(axis=-1)  # (..., time)
    return np.lib.stride_tricks.sliding_window_view(inside, ROLLING, axis=-1).mean(axis=-1)


def coverage_check(tree: xr.DataTree) -> tuple[np.ndarray, np.ndarray]:
    """Compute the rolling coverage of the observed panel ``(windows,)`` and of replicates."""
    replicates = stack_draws(tree["posterior_predictive"]["obs"])  # (sample, time, state)
    return rolling_coverage(tree, np.asarray(growth)), rolling_coverage(tree, replicates)


def plot_coverage(tree: xr.DataTree, label: str) -> None:
    """Observed rolling coverage against the HDI bands of the replicated panels."""
    observed, replicated = coverage_check(tree)
    pc, band_handles = plot_bands(
        replicated[:, :, None], date_num[ROLLING - 1 :], ["coverage"], label="replicated panels "
    )
    ax = pc.viz["figure"].item().axes[0]
    (observed_line,) = ax.plot(
        date_num[ROLLING - 1 :], observed, color="C1", label="observed panel"
    )
    ax.axhline(INTERVAL_LEVEL, color="black", lw=0.5)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.legend(handles=[*band_handles, observed_line], loc="upper left", bbox_to_anchor=(1.01, 1.0))
    lowest = np.datetime_as_string(dates[ROLLING - 1 + observed.argmin()], unit="M")
    highest = np.datetime_as_string(dates[ROLLING - 1 + observed.argmax()], unit="M")
    ax.set(
        title=f"{label}: one-step 90-10 coverage over 24-month windows\n"
        + rf"mean ${observed.mean():.0%}$, ".replace("%", r"\%")
        + rf"lowest ${observed.min():.0%}$ in the window to {lowest}, ".replace("%", r"\%")
        + rf"highest ${observed.max():.0%}$ in the window to {highest}".replace("%", r"\%"),
        ylabel="share of states inside the interval",
    )


plot_coverage(tree_4, "Model IV")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-34-output-1.png)

On average the interval of Model IV is too wide in sample: the mean of the rolling coverage is $`86\%`$. The check favors this rung, because the outlier of a month is estimated with that month and takes part of its error. The width is also wrong at most dates. The observed coverage falls to $`71\%`$ in the 24 months to 2010m9, a window that contains 2009, and rises to $`95\%`$ in the 24 months to 2018m12. The replicated band stays within about $`78\%`$ to $`82\%`$. One scale per state is too small for 2009 and too large for the 2010s. The next rung lets the scale move.

## Model V: stochastic volatility

Model V lets the innovation scale of every state move over time, with a log variance that follows a random walk. The paper does not sample the random walk month by month. It uses a **low-frequency representation**. The covariance matrix of a demeaned random walk of $`T`$ steps with unit innovation variance has the eigenvectors and eigenvalues

``` math
\psi_l(t) = \sqrt{2 / T} \, \cos\!\left(\pi l (t - \tfrac{1}{2}) / T\right), \qquad \lambda_l = \frac{1}{4 \sin^2(\pi l / 2T)},
```

which are cosines with $`l`$ half periods over the sample and eigenvalues that fall like $`1 / l^2`$. Here $`l`$ counts the cosine terms and not the lags. The first $`q`$ of them approximate the random walk. With $`\varphi_l = \lambda_l^{1/2} \psi_l`$ the model is

``` math
\ln \sigma^2_{j,t} = \ln \sigma_j^2 + \sum_{l=1}^{q} \varphi_{l}(t) \, \xi_{j,l}, \qquad q = \lfloor T / 36 \rfloor, \qquad t = 1, \dots, T,
```

with priors

``` math
\xi_{j,l} \mid m_{\xi_l}, v_\xi \sim \text{Normal}(m_{\xi_l}, v_\xi), \qquad m_{\xi_l} \sim \text{Normal}(0, 0.01^2), \qquad \ln v_\xi \sim \text{Normal}(\ln 0.01^2, 0.5^2).
```

- $`T`$ is the number of months of the training window: 359 for the full sample, and the origin $`T^*`$ in the forecasting experiment. $`q = \lfloor T / 36 \rfloor`$ keeps the components with periods above six years, so the volatility moves at the frequency of business cycles. With $`T = 359`$ months, $`q = 9`$.
- $`m_{\xi_l}`$ is shared by all states. The sum $`\sum_l \varphi_l(t) \, m_{\xi_l}`$ is the **common volatility path** of the paper's Figure 5.
- $`v_\xi`$ is the variance of the departures of a state from the common path. Its prior median corresponds to a step of $`0.01`$ per month in the underlying random walk.

Over the forecast horizon the paper continues the log standard deviation from its last in-sample value as a random walk with step variance $`v_\xi`$:

``` math
\ln \sigma_{j,t} \sim \text{RW}\!\left(\ln \sigma_{j,T^*}, \; v_\xi\right), \qquad t > T^*.
```

The walk is on the log standard deviation, so a step with standard deviation $`\sqrt{v_\xi}`$ moves the log variance by twice that amount. `low_frequency_basis` computes the columns $`\varphi_l`$, and the next figure shows the prior of the ratio $`\sigma_{j,t} / \sigma_j`$ of one state at every date.

``` python
def low_frequency_basis(num_periods: int, num_terms: int) -> Array:
    r"""Leading eigenvectors of a demeaned random walk, scaled by the root eigenvalues.

    Column $l$ is $\varphi_l = \lambda_l^{1/2} \psi_l$ over ``num_periods`` months, the
    basis of the paper's equation (21): shape ``(periods, terms)``.
    """
    t = np.arange(1, num_periods + 1)[:, None] - 0.5  # (periods, 1)
    terms = np.arange(1, num_terms + 1)[None, :]  # (1, terms)
    root_eigenvalues = 1.0 / (2.0 * np.sin(np.pi * terms / (2.0 * num_periods)))
    cosines = np.sqrt(2.0 / num_periods) * np.cos(np.pi * terms * t / num_periods)
    return jnp.asarray(cosines * root_eigenvalues)


NUM_RATIO_DRAWS = 5_000
num_terms_full = num_months // 36  # q for the 359 months of the full sample
assert num_terms_full == 9
basis_full = np.asarray(low_frequency_basis(num_months, num_terms_full))  # (months, 9)
rng_key, key_prior = random.split(rng_key)
key_m, key_v, key_z = random.split(key_prior, 3)
prior_m_xi = 0.01 * random.normal(key_m, (NUM_RATIO_DRAWS, num_terms_full))  # the common part
prior_v_xi = jnp.exp(jnp.log(0.01**2) + 0.5 * random.normal(key_v, (NUM_RATIO_DRAWS, 1)))
prior_xi = prior_m_xi + jnp.sqrt(prior_v_xi) * random.normal(
    key_z, (NUM_RATIO_DRAWS, num_terms_full)
)  # (draws, 9): xi_{j, l} of one state
prior_ratio = np.exp(0.5 * np.asarray(prior_xi @ basis_full.T))  # (draws, months)
ratio_low, ratio_high = az.hdi(prior_ratio[:, -1])

pc, band_handles = plot_bands(prior_ratio[:, :, None], date_num, ["ratio"], label="prior ")
ax = pc.viz["figure"].item().axes[0]
ax.axhline(1.0, color="black", lw=0.5)
ax.legend(handles=band_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title=r"Model V: prior of the volatility ratio $\sigma_{j,t} / \sigma_j$, "
    + f"{hdi_label(CI_PROB)} from {ratio_low:.2f} to {ratio_high:.2f} in 2019m12",
    ylabel="ratio",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-35-output-1.png)

The prior lets the scale of a state drift by about $`15\%`$ at the ends of the sample and by about $`7\%`$ in the middle, where the demeaned basis functions are small. The rolling standard deviations of the *Data* section moved by a factor of two, so this prior is tight for these data. `stochastic_volatility` returns the scale of every month and of the horizon, and `model_5` adds it to Model IV. The next figure shows the trace plot of the hyperparameters of Model V.

``` python
def stochastic_volatility(h: Horizon, scale: Array) -> tuple[Array, Array]:
    """Scale of every month ``(t_obs, states)`` and of every horizon month ``(future, states)``.

    ``scale`` ``(states,)`` holds ``omega * sigma_j``, the level around which the scale of
    each state moves.
    """
    num_terms = h.t_obs // 36
    basis = low_frequency_basis(h.t_obs, num_terms)  # (t_obs, q)
    xi_loc = numpyro.sample("xi_loc", dist.Normal(0.0, 0.01).expand([num_terms]).to_event(1))
    log_v_xi = numpyro.sample("log_v_xi", dist.Normal(jnp.log(0.01**2), 0.5))
    with numpyro.plate("term", num_terms, dim=-2), numpyro.plate("state", num_states, dim=-1):
        xi_z = numpyro.sample("xi_z", dist.Normal(0.0, 1.0))
    xi = xi_loc[:, None] + jnp.exp(0.5 * log_v_xi) * xi_z  # (q, states)
    scale_t = scale * jnp.exp(0.5 * (basis @ xi))  # (t_obs, states): omega * sigma_{j,t}
    if h.future == 0:
        return scale_t, scale_t[-1]
    # Over the horizon ln(sigma_{j,t}) is a random walk from its last value, step variance v_xi.
    with (
        numpyro.plate("time_future", h.future, dim=-2),
        numpyro.plate("state", num_states, dim=-1),
    ):
        step = numpyro.sample("log_sigma_z_future", dist.Normal(0.0, 1.0))  # (future, states)
    return scale_t, scale_t[-1] * jnp.exp(jnp.exp(0.5 * log_v_xi) * jnp.cumsum(step, axis=0))


def model_5(covariates: Array, data: Array | None = None) -> None:
    """Model V: Model IV with a low-frequency stochastic volatility."""
    h = Horizon.from_data(covariates, data)
    mu, log_scale_loc = level_and_scale_center()
    phi = pooled_coefficients()
    scale, omega = pooled_scales(log_scale_loc)
    scale_t, scale_future = stochastic_volatility(h, scale)
    nu = degrees_of_freedom("nu", 12.0)
    outlier = additive_outliers(h, omega)
    past, future = outlier[: h.t_obs], outlier[h.t_obs :]
    # The prior of the initial values uses sigma_j, the level of the scale.
    seed = mu + initial_values(phi, scale)
    r = ar_path(
        h, covariates[: h.t_obs] - past, seed, mu, phi, dist.StudentT(nu, 0.0, scale_future)
    )
    observe(
        h,
        dist.StudentT(nu, r.mu + past, scale_t),
        r.y_future + future,
        dist.StudentT(nu, r.mu_future + future, scale_future),
    )


rng_key, key_fit, key_tree = random.split(rng_key, 3)
mcmc_5, seconds_5 = fit_nuts(key_fit, model_5, growth, outlier_start(growth))
tree_5 = export(key_tree, model_5, mcmc_5)

pc = az.plot_trace_dist(
    tree_5,
    var_names=["log_v_xi", "xi_loc", "kappa_loc", "nu_o_loc", "nu_loc"],
    compact=True,
    figure_kwargs={"figsize": (12, 11)},
)
pc.viz["figure"].item().suptitle(
    fit_title("Model V", mcmc_5, seconds_5), fontsize=14, fontweight="bold"
)
release_draws(mcmc_5)
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-36-output-1.png)

Model V takes $`334`$ seconds and has no divergent transition. The largest $`\hat R`$ is $`1.075`$, the smallest bulk ESS is $`49`$ and the E-BFMI of $`0.23`$ is below $`0.3`$. The two outlier hyperparameters `kappa_loc` and `nu_o_loc` mix slowly, as in Model IV, and for the same reason: the data hold little information on them. The other three hyperparameters agree across the chains.

The data move the volatility hyperparameters far from their priors:

- `log_v_xi` is near $`-6.7`$, against a prior center of $`\ln 0.01^2 = -9.2`$. The departures of a state from the common path are about three and a half times as large as the prior median.
- The nine centers `xi_loc` are between $`-0.04`$ and $`0.06`$, up to six prior standard deviations from zero.
- `nu_loc` rises from $`0.88`$ to $`1.3`$, a common $`\nu`$ of $`5.7`$ against $`4.4`$. Part of what Models III and IV read as heavy tails is a scale that changes over time.

The common volatility path is $`\sum_l \varphi_l(t) \, m_{\xi_l}`$, the part of the log variance that all states share. We plot it as the ratio $`\exp(\tfrac{1}{2} \sum_l \varphi_l(t) \, m_{\xi_l})`$ with its posterior bands.

``` python
xi_loc_draws = (
    tree_5["posterior"]["xi_loc"]
    .stack(sample=("chain", "draw"))
    .transpose("sample", ...)
    .to_numpy()
)  # (sample, 9)
common_ratio = np.exp(0.5 * xi_loc_draws @ basis_full.T)  # (sample, months)
common_mean = common_ratio.mean(axis=0)  # (months,)
lowest_month = np.datetime_as_string(dates[common_mean.argmin()], unit="M")
highest_month = np.datetime_as_string(dates[common_mean.argmax()], unit="M")

pc, band_handles = plot_bands(common_ratio[:, :, None], date_num, ["common"], color="C2")
ax = pc.viz["figure"].item().axes[0]
ax.axhline(1.0, color="black", lw=0.5)
ax.legend(handles=band_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title="Model V: the common volatility path, posterior mean from "
    + f"{common_mean.min():.2f} ({lowest_month}) to {common_mean.max():.2f} ({highest_month})",
    ylabel="ratio to the scale of the state",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-37-output-1.png)

The common path starts at $`1.22`$ in 1990 and falls to about $`0.95`$ in 2005. It rises to about $`1.12`$ in 2009 and falls to $`0.78`$ at the end of the sample. The paper's Figure 5 also peaks in 2009 to 2010. It differs in two periods: its lowest values are in the late 1990s, where the path here is above one, and it rises again after 2015. The rolling standard deviations of the *Data* section end the sample well below their values of 2009 to 2010 in the four smooth states, which agrees with the end of the path here.

The next figure repeats the coverage check for Model V.

``` python
plot_coverage(tree_5, "Model V")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-38-output-1.png)

The time-varying scale removes part of the failure. The highest coverage falls from $`95\%`$ to $`88\%`$ and the mean from $`86\%`$ to $`83\%`$. In the 2010s the observed line is closer to the replicated band, because the common path lowers the scale there. The collapse of 2009 remains: the lowest coverage is $`68\%`$, against $`71\%`$ for Model IV, still in the window to 2010m9. Nine cosines with periods above six years cannot follow a change that takes a few months.

### The checks across the ladder

The next figure shows three statistics for every rung. The lines are the $`50\%`$ and $`94\%`$ HDI of the statistic on the replicated panels, and the crosses are its value on the observed panel:

- **Tails**: the share of standardized errors beyond four.
- **Coverage**: the lowest 24-month coverage of the one-step 90-10 interval.
- **Reversal**: the mean of $`e_{j,t+1} \, \text{sign}(e_{j,t})`$ over the twenty largest absolute standardized errors of the panel. It is near zero when the month after a large shock is as the model expects, and negative when the series moves back.

The check for Models IV and V has an advantage that the others do not have: the outlier and the volatility of a month are estimated with that month. The backtest of the next section removes this advantage.

``` python
def reversal(errors: np.ndarray, num_shocks: int = 20) -> np.ndarray:
    """Mean of the signed next-month error after the ``num_shocks`` largest shocks, per sample."""
    num_samples = errors.shape[0]
    current = errors[:, :-1, :].reshape(num_samples, -1)  # (sample, (time - 1) * state)
    following = errors[:, 1:, :].reshape(num_samples, -1)
    largest = np.argpartition(-np.abs(current), num_shocks, axis=1)[:, :num_shocks]
    signed = np.take_along_axis(following, largest, axis=1) * np.sign(
        np.take_along_axis(current, largest, axis=1)
    )
    return signed.mean(axis=1)


def lowest_coverage(tree: xr.DataTree) -> tuple[np.ndarray, np.ndarray]:
    """Lowest rolling coverage of the observed panel and of the replicated panels."""
    observed, replicated = coverage_check(tree)
    return observed.min(keepdims=True), replicated.min(axis=-1)


TREES = {"I": tree_1, "II": tree_2, "III": tree_3, "IV": tree_4, "V": tree_5}
CHECKS = {  # the check and the format of the observed value
    "share of errors beyond 4": (partial(check_statistic, statistic=tail_share), "{:.2%}"),
    "lowest 24-month coverage of the 90-10 interval": (lowest_coverage, "{:.0%}"),
    "signed error after the 20 largest shocks": (
        partial(check_statistic, statistic=reversal),
        "{:.2f}",
    ),
}
# Every check returns the observed and the replicated statistic of a rung, per posterior draw.
check_values = {
    name: [check(tree) for tree in TREES.values()] for name, (check, _) in CHECKS.items()
}
ladder_checks = xr.DataTree.from_dict(
    {
        # (sample, rung): the statistic of every replicated panel
        "posterior_predictive": xr.Dataset(
            {
                name: (("sample", "rung"), np.stack([rep for _, rep in values], axis=1))
                for name, values in check_values.items()
            },
            coords={"rung": list(TREES)},
        ),
        # (rung,): the statistic of the observed panel, the median over the posterior draws
        "observed_data": xr.Dataset(
            {
                name: ("rung", [float(np.median(observed)) for observed, _ in values])
                for name, values in check_values.items()
            },
            coords={"rung": list(TREES)},
        ),
    }
)

pc = az.plot_ppc_interval(
    ladder_checks,
    sample_dims=["sample"],
    point_estimate="median",
    col_wrap=1,
    visuals={
        "xlabel": False,
        "ylabel": False,
        "title": True,
        "observed_markers": {"marker": "x"},
    },
    figure_kwargs={"figsize": (12, 10), "sharex": True},
)

for name, (_, fmt) in CHECKS.items():
    ax = pc.get_target(name, {})
    ax.margins(x=0.1)

    for position, value in enumerate(ladder_checks["observed_data"][name].to_numpy()):
        ax.annotate(
            fmt.format(value), (position, value), xytext=(8, -4), textcoords="offset points"
        )

tail_ax, coverage_ax, reversal_ax = (pc.get_target(name, {}) for name in CHECKS)
tail_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=2))
coverage_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
coverage_ax.axhline(INTERVAL_LEVEL, color="black", lw=0.5)
reversal_ax.axhline(0.0, color="black", lw=0.5)
reversal_ax.set(xticks=range(len(TREES)), xticklabels=[f"Model {rung}" for rung in TREES])
interval_legend(
    pc,
    {
        "trunk": f"replicated {hdi_label(CI_PROB)}",
        "twig": f"replicated {hdi_label(0.5)}",
        "prediction_markers": "replicated median",
        "observed_markers": "observed",
    },
)
pc.viz["figure"].item().suptitle(
    "Posterior predictive checks across the ladder", fontsize=16, fontweight="bold"
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-39-output-1.png)

- **Tails.** Models I and II fail, with $`0.33\%`$ and $`0.32\%`$ observed against $`0.01\%`$ replicated. Models III to V pass: $`1.55\%`$, $`1.52\%`$ and $`0.93\%`$ observed, each inside its replicated interval.
- **Coverage.** No rung passes. The lowest 24-month coverage is $`67\%`$, $`66\%`$, $`60\%`$, $`71\%`$ and $`68\%`$ for Models I to V, against $`77\%`$ replicated. Model III falls lowest. Models IV and V have the highest values, with the help of the outlier that is estimated with the month.
- **Reversal.** Every rung fails. The observed statistic is between $`-0.8`$ and $`-2.3`$, and the replicated one is within $`\pm 0.7`$ of zero. After one of the twenty largest errors, the next error has the opposite sign: the series moves back. This is the signature of a one-month change in the level of employment, like the election spikes of West Virginia, which the next month undoes. Neither kind of outlier produces it. After a large innovation the model expects the next month near $`\phi_{j,1}`$ times the shock, and after an additive outlier it expects an ordinary month. A level outlier would be the component for it, and no rung has one.

## Pseudo-out-of-sample forecasts

The five Bayesian rungs now run the experiment of *The forecasting task* at the 19 origins. `make_forecast_fn` builds the `forecast_fn` of [`backtest`](../../reference/evaluate.backtest.md) for one rung. On every training window it

- fits the rung with four chains of $`1{,}000`$ warmup iterations and $`250`$ draws, from the start computed on that window,
- draws the six-month forecast with `Predictive`, together with the location and the scale of the one-step predictive of each draw,
- stores a `Fold` record with the diagnostics of the fit.

[backtest](../../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) passes the same key to every window, so `forecast_fn` folds the window length into the key. The fits of different windows then use different random numbers.

``` python
BACKTEST_SAMPLES = 1_000  # forecast draws per window: 4 chains of 250


class Fold(NamedTuple):
    """Diagnostics and one-step predictive of one backtest fit."""

    origin: np.datetime64  # the last observed month
    seconds: float
    divergences: int
    r_hat: float  # largest over the hyperparameters
    r_hat_site: str
    forecast_r_hat: float  # largest over the states, of the center of the one-step forecast
    outlier_r_hat: float  # largest over the months and states, nan without outliers
    outlier_r_hat_site: str  # state and month of that value
    loc: np.ndarray  # (samples, states): location of the one-step predictive
    scale: np.ndarray  # (samples, states)
    nu: np.ndarray | None  # (samples, states), None for a Normal predictive


def make_forecast_fn(
    start_fn: Callable[[Array], dict[str, Array]],
) -> tuple[ForecastFn, list[Fold]]:
    """Build the ``forecast_fn`` of one rung and the list that collects its fold records."""
    folds: list[Fold] = []

    def forecast_fn(
        rng_key: Array,
        model: ForecastModel,
        train_data: Array,
        train_covariates: Array,
        full_covariates: Array,
        num_samples: int,
        *,
        batch_size: int | None = None,
    ) -> Array:
        num_rows = train_data.shape[0]
        key_fit, key_forecast = random.split(random.fold_in(rng_key, num_rows))
        mcmc, seconds = fit_nuts(
            key_fit, model, train_data, start_fn(train_data), num_samples // NUM_CHAINS
        )
        posterior = mcmc.get_samples()
        return_sites = ["forecast", "forecast_loc", "forecast_scale"]
        if "kappa" in posterior:
            return_sites.append("outlier_horizon")
        draws = Predictive(model, posterior, return_sites=return_sites, parallel=True)(
            key_forecast, full_covariates, train_data
        )
        loc = np.asarray(draws["forecast_loc"][:, 0])  # (samples, states): the first month
        # The location of Models IV and V contains next month's outlier, a fresh draw that is
        # noise across the chains. The R-hat of the forecast is computed without it.
        center = loc
        if "kappa" in posterior:
            center = loc - np.asarray(draws["outlier_horizon"][:, 0])
        r_hat = az.rhat(hyperparameters(mcmc)).max()
        site = max(r_hat.data_vars, key=lambda name: float(r_hat[name]))
        outlier_r_hat, outlier_site = np.nan, ""
        if "outlier" in posterior:
            # The split R-hat without rank normalization: it compares the chain means, and a
            # value with two modes has a large one. (months, states)
            values = az.rhat(
                np.asarray(mcmc.get_samples(group_by_chain=True)["outlier"]), method="split"
            )
            month, state = np.unravel_index(np.argmax(values), values.shape)
            outlier_r_hat = float(values[month, state])
            outlier_site = f"{states[state]} {np.datetime_as_string(dates[month], unit='M')}"
        folds.append(
            Fold(
                origin=dates[num_rows - 1],
                seconds=seconds,
                divergences=num_divergences(mcmc),
                r_hat=float(r_hat[site]),
                r_hat_site=site,
                forecast_r_hat=float(az.rhat(center.reshape(NUM_CHAINS, -1, num_states)).max()),
                outlier_r_hat=outlier_r_hat,
                outlier_r_hat_site=outlier_site,
                loc=loc,
                scale=np.asarray(draws["forecast_scale"][:, 0]),
                nu=np.asarray(posterior["nu"]) if "nu" in posterior else None,
            )
        )
        release_draws(mcmc)
        return draws["forecast"]

    return forecast_fn, folds


LADDER: dict[str, tuple[ForecastModel, Callable[[Array], dict[str, Array]]]] = {
    "I": (model_1, data_start),
    "II": (model_2, data_start),
    "III": (model_3, data_start),
    "IV": (model_4, outlier_start),
    "V": (model_5, outlier_start),
}
backtest_results: dict[str, list[BacktestResult]] = {"0": ols_ladder}
backtest_folds: dict[str, list[Fold]] = {}

for label, (model, start_fn) in LADDER.items():
    rng_key, key_backtest = random.split(rng_key)
    forecast_fn, backtest_folds[label] = make_forecast_fn(start_fn)
    backtest_results[label] = run_backtest(
        key_backtest, model, forecast_fn, stride=LADDER_STRIDE, num_samples=BACKTEST_SAMPLES
    )

origins = np.array([dates[result.t1 - 1] for result in backtest_results["0"]])

assert all(
    [result.t1 for result in results] == [result.t1 for result in backtest_results["0"]]
    for results in backtest_results.values()
)
```

The first result is the paper's Tables 2 and 3: every loss at every horizon, pooled over the 19 origins and the 51 states, relative to Model 0. A relative loss is a ratio of two averages over a small number of origins, so each ratio gets a **bootstrap interval over origins**: we resample the 19 origins with replacement $`1{,}000`$ times, recompute the ratio, and take the central $`94\%`$ and $`50\%`$ of the draws. The bootstrap treats the origins as independent. No two windows share a forecast month, but a large event can enter two neighboring origins, as Louisiana shows below. The bootstrap keeps the 51 states of an origin together, because their errors are correlated.

- `origin_losses` scores each origin on its own with the `by` argument of the package metrics.
- `relative_losses` computes the ratios over a set of origins: the 19 origins of the experiment, or the origins of every bootstrap resample.
- `dodge` puts the five rungs of a loss next to each other on the x axis, because `az.plot_ppc_interval` draws each value at its index.

In the figure the dots are the ratios on the 19 origins, the pale and the dark lines are their $`94\%`$ and $`50\%`$ bootstrap intervals, and the crosses are the paper's values. In the text below, "interval" is the $`94\%`$ interval.

``` python
QUANTILES = (0.05, 0.10, 0.25, 0.75, 0.90, 0.95)
LOSSES: dict[str, Callable[..., Array]] = {
    "RMSE": eval_rmse,
    **{f"quantile {q:.2f}": partial(eval_pinball, quantile=q) for q in QUANTILES},
    "90-10 interval": partial(eval_interval_score, alpha=INTERVAL_LEVEL),
    "CRPS": eval_crps,
}
NUM_BOOTSTRAP = 1_000
RUNG_COLORS = {"0": "C5", "I": "C0", "II": "C1", "III": "C2", "IV": "C3", "V": "C4"}


def origin_losses(results: list[BacktestResult]) -> dict[str, np.ndarray]:
    """Every loss per origin and horizon ``(origins, 3)``, pooled over the states.

    The squared error is kept as a mean squared error, so that it is averaged over the
    origins before the square root.
    """
    draws, truth = stack_windows(results)  # (samples, origins, 6, states), (origins, 6, states)
    values = {
        name: np.asarray(loss(draws, truth, by=(0, 1)))[:, horizon_steps]
        for name, loss in LOSSES.items()
    }
    values["RMSE"] = values["RMSE"] ** 2
    return values


def pooled(name: str, per_origin: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Pooled loss ``(..., 3)`` over the origins that ``index`` ``(..., origins)`` selects."""
    mean = per_origin[index].mean(axis=-2)
    return np.sqrt(mean) if name == "RMSE" else mean


def relative_losses(
    model: dict[str, np.ndarray], benchmark: dict[str, np.ndarray], index: np.ndarray
) -> np.ndarray:
    """Loss of ``model`` relative to ``benchmark`` over the origins that ``index`` selects.

    ``index`` ``(..., origins)`` gives ``(..., losses, 3)``: a row of origins gives one value
    per loss and horizon, and the bootstrap matrix gives one such table per resample.
    """
    return np.stack(
        [
            pooled(name, model[name], index) / pooled(name, benchmark[name], index)
            for name in LOSSES
        ],
        axis=-2,
    )


def dodge(values: xr.DataArray, group: str) -> xr.DataArray:
    """Give every rung of every entry of ``group`` its own position on the x axis.

    `az.plot_ppc_interval` draws the value with index ``k`` at ``x = k``. The dimension
    ``group`` becomes ``position``: rung ``r`` of entry ``g`` sits at position
    ``g * (rungs + 1) + r``. The positions of the other rungs are NaN, which is not drawn,
    and one position between two entries stays empty.
    """
    values = values.transpose(..., group, "rung")
    num_groups, num_rungs = values.shape[-2:]
    spread = np.full((*values.shape[:-2], num_rungs, num_groups * (num_rungs + 1)), np.nan)

    for rung in range(num_rungs):
        spread[..., rung, rung :: num_rungs + 1] = values[..., rung].to_numpy()

    kept = (*values.dims[:-2], "rung")
    return xr.DataArray(
        spread, dims=(*kept, "position"), coords={dim: values[dim] for dim in kept}
    )


def group_ticks(num_groups: int, num_rungs: int) -> np.ndarray:
    """Tick positions at the center of every group of `dodge`."""
    return np.arange(num_groups) * (num_rungs + 1) + (num_rungs - 1) / 2


rng_key, key_bootstrap = random.split(rng_key)
resample = np.asarray(
    random.randint(key_bootstrap, (NUM_BOOTSTRAP, len(origins)), 0, len(origins))
)  # (1000, 19): origins drawn with replacement
per_origin_losses = {label: origin_losses(results) for label, results in backtest_results.items()}
loss_coords = {
    "loss": list(LOSSES),
    "horizon": [f"h = {h}" for h in HORIZONS],
    "rung": [f"Model {label}" for label in LADDER],
}
# The relative losses on the 19 origins, (losses, 3, rungs), and their bootstrap draws,
# (1000, losses, 3, rungs).
relative, relative_draws = (
    xr.DataArray(
        np.stack(
            [
                relative_losses(per_origin_losses[label], per_origin_losses["0"], index)
                for label in LADDER
            ],
            axis=-1,
        ),
        dims=(*batch, "loss", "horizon", "rung"),
        coords=loss_coords,
    )
    for batch, index in (((), np.arange(len(origins))), (("sample",), resample))
)

PAPER_RELATIVE = {  # Tables 2 and 3: RMSE, the six quantile losses, the 90-10 interval loss
    1: {
        "I": (0.98, 1.00, 1.00, 0.99, 0.99, 1.00, 0.99, 1.00),
        "II": (0.96, 0.98, 0.98, 0.97, 0.97, 0.98, 0.98, 0.98),
        "III": (0.96, 0.97, 0.96, 0.95, 0.93, 0.94, 0.96, 0.95),
        "IV": (0.96, 0.97, 0.96, 0.95, 0.93, 0.94, 0.96, 0.95),
        "V": (0.96, 0.96, 0.96, 0.95, 0.92, 0.91, 0.92, 0.93),
    },
    3: {
        "I": (1.00, 1.04, 1.04, 1.03, 1.00, 1.00, 0.99, 1.02),
        "II": (0.95, 0.94, 0.95, 0.96, 0.97, 0.97, 0.97, 0.96),
        "III": (0.95, 0.92, 0.94, 0.95, 0.95, 0.96, 0.97, 0.95),
        "IV": (0.95, 0.92, 0.94, 0.95, 0.95, 0.96, 0.97, 0.95),
        "V": (0.95, 0.92, 0.93, 0.94, 0.93, 0.91, 0.91, 0.92),
    },
    6: {
        "I": (1.02, 1.08, 1.08, 1.06, 0.97, 0.96, 0.94, 1.03),
        "II": (0.96, 0.90, 0.94, 0.96, 0.97, 0.96, 0.94, 0.95),
        "III": (0.96, 0.88, 0.92, 0.95, 0.97, 0.97, 0.96, 0.94),
        "IV": (0.96, 0.88, 0.92, 0.95, 0.97, 0.97, 0.96, 0.94),
        "V": (0.95, 0.90, 0.92, 0.94, 0.93, 0.90, 0.88, 0.91),
    },
}

# The paper's values, (3, rungs, losses), with NaN for the CRPS, which the paper does not report.
paper = xr.DataArray(
    [[PAPER_RELATIVE[h][label] for label in LADDER] for h in HORIZONS],
    dims=("horizon", "rung", "loss"),
    coords={**loss_coords, "loss": list(LOSSES)[:-1]},
).reindex(loss=list(LOSSES))

# `plot_ppc_interval` reads the draws from one group and the reference values from
# `observed_data`: here the bootstrap draws and the paper's values.
pc = az.plot_ppc_interval(
    xr.DataTree.from_dict(
        {
            "bootstrap": dodge(relative_draws, "loss").to_dataset(name="relative loss"),
            "observed_data": dodge(paper, "loss").to_dataset(name="relative loss"),
        }
    ),
    group="bootstrap",
    sample_dims=["sample"],
    ci_kind="eti",
    cols=["horizon"],
    col_wrap=1,
    # The crosses of the reference values stay black: `overlay` separates the rungs without
    # a change of color.
    aes={"color": ["rung"], "overlay": ["rung"]},
    color=[RUNG_COLORS[label] for label in LADDER],
    aes_by_visuals={"trunk": ["color"], "twig": ["color"], "observed_markers": ["overlay"]},
    visuals={
        "xlabel": False,
        "ylabel": False,
        "prediction_markers": False,
        # The crosses are drawn above the dots, which `pc.map` adds below.
        "observed_markers": {"marker": "x", "size": 60, "zorder": 5},
    },
    figure_kwargs={"figsize": (14, 13), "sharex": True},
)
# The point is the value on the 19 origins, not a summary of the bootstrap draws.
pc.map(
    az.visuals.point_y,
    "estimate",
    data=dodge(relative, "loss").to_dataset(name="relative loss"),
    marker="o",
)
pc.add_legend("rung", title="")
fig = pc.viz["figure"].item()

for ax, horizon in zip(fig.axes, loss_coords["horizon"], strict=True):
    ax.axhline(1.0, color="black", lw=1)
    ax.set(title=horizon, ylabel="loss relative to Model 0")

fig.axes[-1].set(
    xticks=group_ticks(len(LOSSES), len(LADDER)),
    xticklabels=[name.replace(" ", "\n") for name in LOSSES],
)
interval_legend(
    pc,
    {
        "trunk": r"$94\%$ bootstrap interval",
        "twig": r"$50\%$ bootstrap interval",
        "estimate": "value on the 19 origins",
        "observed_markers": "paper, Tables 2 and 3",
    },
)
fig.suptitle("Pooled losses relative to Model 0 at 19 origins", fontsize=16, fontweight="bold");
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-41-output-1.png)

- **One month ahead.** Every rung beats Model 0 on every loss, except Model I in the upper quantiles. The relative RMSE is $`0.94`$ to $`0.96`$ with intervals below one, and the paper's $`0.96`$ to $`0.98`$ are inside the intervals.
- **Model I against the hierarchies.** At $`h = 3`$ and $`h = 6`$ Model I has a relative RMSE of $`1.02`$ and $`1.05`$, with intervals that contain one. Models II to V are at $`0.96`$ to $`0.97`$ and at $`0.97`$ to $`0.98`$. The paper has the same order: $`1.00`$ and $`1.02`$ for Model I, $`0.95`$ to $`0.96`$ for the others. For the RMSE, the step from Model I to Model II is the largest of the ladder at these horizons.
- **Tails.** Models III and IV lower the losses of Model II by up to $`0.06`$ at $`h = 1`$, most in the upper quantiles. At $`h = 6`$ they lower them by at most $`0.02`$, and in the $`0.90`$ and $`0.95`$ quantiles the loss of Model III is up to $`0.02`$ higher than that of Model II. Model IV is within about $`0.01`$ of Model III in every cell.
- **Volatility.** Model V gains in the upper quantiles. Its losses at the $`0.90`$ and $`0.95`$ quantiles are $`0.88`$ at $`h = 1`$ and $`0.91`$ to $`0.92`$ at $`h = 3`$ and $`h = 6`$, with intervals below one. The paper reports $`0.88`$ to $`0.92`$ in these cells. At the $`0.05`$ and $`0.10`$ quantiles Model V is no better than Models III and IV, and at $`h = 1`$ it is worse: $`0.99`$ against $`0.95`$ to $`0.96`$.
- **Where the paper gains more.** At $`h = 3`$ and $`h = 6`$ the paper's losses of Models II to V are below ours in every cell but one, by up to $`0.05`$. Its RMSE is $`0.95`$ to $`0.96`$ against our $`0.96`$ to $`0.98`$. Its losses at the $`0.05`$ and $`0.10`$ quantiles at $`h = 6`$ are $`0.88`$ to $`0.94`$ against our $`0.92`$ to $`0.98`$. These values of the paper are inside our $`94\%`$ intervals, some of them at the lower end.
- **Model I.** Three of the paper's values for Model I are outside our intervals. At the $`0.95`$ quantile the paper reports $`0.99`$ at $`h = 3`$ and $`0.94`$ at $`h = 6`$, and our losses are $`1.06`$ and $`1.03`$. At the $`0.10`$ quantile at $`h = 1`$ the paper reports $`1.00`$, and ours is $`0.96`$.

The table has the point values, with one row per loss and horizon and one column per rung.

``` python
relative.stack(cell=("loss", "horizon")).transpose("cell", "rung").to_pandas().round(3)
```

|                | rung    | Model I | Model II | Model III | Model IV | Model V |
|----------------|---------|---------|----------|-----------|----------|---------|
| loss           | horizon |         |          |           |          |         |
| RMSE           | h = 1   | 0.961   | 0.949    | 0.940     | 0.940    | 0.941   |
|                | h = 3   | 1.024   | 0.972    | 0.972     | 0.970    | 0.963   |
|                | h = 6   | 1.052   | 0.980    | 0.977     | 0.978    | 0.974   |
| quantile 0.05  | h = 1   | 0.961   | 0.973    | 0.958     | 0.956    | 0.986   |
|                | h = 3   | 1.032   | 0.959    | 0.953     | 0.956    | 0.971   |
|                | h = 6   | 1.067   | 0.946    | 0.922     | 0.926    | 0.954   |
| quantile 0.10  | h = 1   | 0.958   | 0.973    | 0.952     | 0.957    | 0.993   |
|                | h = 3   | 1.031   | 0.976    | 0.959     | 0.958    | 0.963   |
|                | h = 6   | 1.073   | 0.979    | 0.962     | 0.962    | 0.961   |
| quantile 0.25  | h = 1   | 0.957   | 0.961    | 0.945     | 0.948    | 0.964   |
|                | h = 3   | 1.015   | 0.971    | 0.961     | 0.957    | 0.956   |
|                | h = 6   | 1.066   | 0.999    | 0.983     | 0.986    | 0.979   |
| quantile 0.75  | h = 1   | 1.005   | 0.978    | 0.929     | 0.930    | 0.911   |
|                | h = 3   | 1.017   | 0.984    | 0.969     | 0.962    | 0.931   |
|                | h = 6   | 1.017   | 0.987    | 0.982     | 0.982    | 0.936   |
| quantile 0.90  | h = 1   | 1.019   | 0.983    | 0.925     | 0.920    | 0.879   |
|                | h = 3   | 1.044   | 0.996    | 0.978     | 0.977    | 0.916   |
|                | h = 6   | 1.027   | 0.992    | 0.996     | 0.991    | 0.915   |
| quantile 0.95  | h = 1   | 1.012   | 0.978    | 0.944     | 0.936    | 0.884   |
|                | h = 3   | 1.064   | 1.008    | 1.007     | 0.997    | 0.921   |
|                | h = 6   | 1.034   | 0.988    | 1.006     | 0.995    | 0.910   |
| 90-10 interval | h = 1   | 0.988   | 0.978    | 0.938     | 0.938    | 0.936   |
|                | h = 3   | 1.037   | 0.985    | 0.967     | 0.966    | 0.942   |
|                | h = 6   | 1.056   | 0.984    | 0.975     | 0.973    | 0.944   |
| CRPS           | h = 1   | 0.976   | 0.965    | 0.941     | 0.941    | 0.940   |
|                | h = 3   | 1.017   | 0.977    | 0.969     | 0.965    | 0.953   |
|                | h = 6   | 1.040   | 0.985    | 0.975     | 0.978    | 0.960   |

The CRPS, which the paper does not report, summarizes the quantile losses of a rung in one number. It is $`0.94`$ to $`0.98`$ at $`h = 1`$ and $`0.96`$ to $`1.04`$ at $`h = 6`$, and Model V has the lowest value at every horizon.

A pooled loss can hide what happens in a single state. The next figure is the paper's Figure 2 at $`h = 3`$ as a forest plot: the distribution over the 51 states of the RMSE of a state relative to Model 0 for that state.

``` python
def relative_rmse(label: str, keep: np.ndarray, by: int | tuple[int, ...]) -> np.ndarray:
    """RMSE of rung ``label`` relative to Model 0 over the states ``keep``, kept along ``by``."""
    draws, truth = stack_windows(backtest_results[label])
    benchmark, _ = stack_windows(backtest_results["0"])
    return np.asarray(
        eval_rmse(draws[..., keep], truth[..., keep], by=by)
        / eval_rmse(benchmark[..., keep], truth[..., keep], by=by)
    )


every_state = np.arange(num_states)
# Keeping the horizon and state axes gives (6, states); row 2 is h = 3. Stacked: (states, rungs).
state_rmse = xr.DataArray(
    np.stack([relative_rmse(label, every_state, (1, 2))[2] for label in LADDER], axis=-1),
    dims=("state", "rung"),
    coords={"state": states, "rung": loss_coords["rung"]},
)

pc = az.plot_forest(
    state_rmse.to_dataset(name="relative RMSE"),
    sample_dims=["state"],
    point_estimate="median",
    labels=["rung"],
    figure_kwargs={"figsize": (10, 4)},
)
pc.viz["plot"].sel(column="forest").item().axvline(1.0, color="black", lw=1)
interval_legend(
    pc,
    {
        "twig": f"{hdi_label(CI_PROB)} of the 51 states",
        "trunk": f"{hdi_label(0.5)} of the 51 states",
        "point_estimate": "median state",
    },
)
pc.viz["figure"].item().suptitle(
    "RMSE per state at h = 3 relative to Model 0\nmedian state: "
    + ", ".join(
        f"{label} {value:.3f}"
        for label, value in zip(LADDER, state_rmse.median("state").to_numpy(), strict=True)
    ),
    fontsize=14,
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-43-output-1.png)

The median state gains little. The median of the per-state ratios at $`h = 3`$ is $`1.02`$ for Model I and between $`0.975`$ and $`0.984`$ for Models II to V. Every $`94\%`$ interval straddles one: a rung helps some states and hurts others. The paper's Figure 2 shows the same ratios as boxplots, and its boxes of Models II to V are below one. A ratio from 19 origins is noisier than one from 235, which widens the distribution over the states. It does not explain the higher median.

The pooled RMSE weights each state by the size of its squared errors. The next figure shows how much one state matters: the pooled relative RMSE with and without Louisiana.

``` python
other_states = np.delete(every_state, louisiana)
fig, ax = plt.subplots(figsize=(10, 5))

for offset, label in enumerate(LADDER):
    with_la = relative_rmse(label, every_state, 1)[horizon_steps]
    without_la = relative_rmse(label, other_states, 1)[horizon_steps]
    x = np.arange(len(HORIZONS)) + (offset - 2) * 0.15
    ax.plot(
        x, with_la, marker="o", linestyle="none", color=RUNG_COLORS[label], label=f"Model {label}"
    )
    ax.plot(x, without_la, marker="x", markersize=10, linestyle="none", color=RUNG_COLORS[label])

    for position, value in zip(x, without_la, strict=True):
        ax.annotate(
            f"{value:.3f}",
            (position, value),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            rotation=90,
            # The box keeps the reference line from crossing the label.
            bbox={"facecolor": ax.get_facecolor(), "edgecolor": "none", "pad": 1},
        )

ax.plot(
    [], [], marker="x", markersize=10, linestyle="none", color="black", label="without Louisiana"
)
ax.axhline(1.0, color="black", lw=1)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.margins(y=0.2)
ax.set(
    title="Pooled relative RMSE with and without Louisiana",
    xticks=range(len(HORIZONS)),
    xticklabels=[f"h = {h}" for h in HORIZONS],
    ylabel="RMSE relative to Model 0",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-44-output-1.png)

Louisiana accounts for more than half of the gain at six months. With Louisiana, Models II to V are at $`0.97`$ to $`0.98`$ at $`h = 6`$. Without it they are at $`0.989`$ to $`0.995`$, and Model I moves from $`1.05`$ to $`1.08`$. At $`h = 1`$ and $`h = 3`$ the state moves the ratios by less than $`0.01`$.

The weight of Louisiana comes from the hurricane. The six-month target of the 2005m5 origin contains it, and the lag window of the next origin, 2006m6, contains the two Katrina months. One state moves the pooled ratio by about $`0.015`$, and the gain of the best rung at $`h = 6`$ is $`0.026`$.

### Calibration

The interval loss rewards narrow intervals and penalizes misses, so a model can score well with intervals that are a little too narrow. The **coverage** separates the two: the share of the $`19 \times 51`$ realized growth rates inside the 90-10 interval of each rung, which is $`80\%`$ for a calibrated forecast. [`eval_coverage`](../../reference/evaluate.eval_coverage.md) computes it per origin, and the intervals are again the bootstrap over origins. The cross on the line of Model 0 is its coverage on all 235 origins.

``` python
def percentages(values: np.ndarray) -> str:
    r"""Format ``values`` as percentages with one decimal, for example ``$86.2\%$, $82.2\%$``."""
    return ", ".join(rf"${100 * value:.1f}\%$" for value in values)


# Coverage per origin and horizon of Model 0 and the five rungs, pooled over the states:
# (origins, 3, 6).
coverage = np.stack(
    [
        np.asarray(eval_coverage(*stack_windows(results), alpha=INTERVAL_LEVEL, by=(0, 1)))[
            :, horizon_steps
        ]
        for results in backtest_results.values()
    ],
    axis=-1,
)
coverage_coords = {
    "horizon": loss_coords["horizon"],
    # The legend entry of a rung carries its coverage at the three horizons.
    "rung": [
        f"Model {label}: {percentages(values)}"
        for label, values in zip(backtest_results, coverage.mean(axis=0).T, strict=True)
    ],
}
coverage_dims = ("horizon", "rung")
# Model 0 at the paper's 235 origins is the reference value, drawn next to Model 0.
reference = np.full(coverage.shape[1:], np.nan)
reference[:, 0] = ols_coverage_235

pc = az.plot_ppc_interval(
    xr.DataTree.from_dict(
        {
            # (1000, 3, 6): the mean over the origins of every bootstrap resample
            "bootstrap": dodge(
                xr.DataArray(
                    coverage[resample].mean(axis=1),
                    dims=("sample", *coverage_dims),
                    coords=coverage_coords,
                ),
                "horizon",
            ).to_dataset(name="coverage"),
            "observed_data": dodge(
                xr.DataArray(reference, dims=coverage_dims, coords=coverage_coords), "horizon"
            ).to_dataset(name="coverage"),
        }
    ),
    group="bootstrap",
    sample_dims=["sample"],
    ci_kind="eti",
    aes={"color": ["rung"], "overlay": ["rung"]},
    color=list(RUNG_COLORS.values()),
    aes_by_visuals={"trunk": ["color"], "twig": ["color"], "observed_markers": ["overlay"]},
    visuals={
        "xlabel": False,
        "ylabel": False,
        "prediction_markers": False,
        "observed_markers": {"marker": "x", "size": 60, "zorder": 5},
    },
    figure_kwargs={"figsize": (17, 5)},
)
pc.map(
    az.visuals.point_y,
    "estimate",
    data=dodge(
        xr.DataArray(coverage.mean(axis=0), dims=coverage_dims, coords=coverage_coords), "horizon"
    ).to_dataset(name="coverage"),
    marker="o",
)
pc.add_legend("rung", title="coverage at h = 1, 3, 6")
ax = pc.get_target("coverage", {})
ax.axhline(INTERVAL_LEVEL, color="black", lw=1)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
ax.set(
    title="Coverage of the 90-10 interval over 19 origins and 51 states",
    xticks=group_ticks(len(HORIZONS), len(backtest_results)),
    xticklabels=loss_coords["horizon"],
)
interval_legend(
    pc,
    {
        "trunk": r"$94\%$ bootstrap interval",
        "twig": r"$50\%$ bootstrap interval",
        "estimate": "value on the 19 origins",
        "observed_markers": f"Model 0 on the 235 origins: {percentages(ols_coverage_235)}",
    },
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-45-output-1.png)

- **Every rung covers more than $`80\%`$ at these origins.** Models I and II cover $`85.1\%`$ to $`89.5\%`$, Models III and IV $`84.5\%`$ to $`86.4\%`$, and Model V $`81.0\%`$ to $`83.6\%`$. Among the Bayesian rungs, Model V is the closest to $`80\%`$ at every horizon. At $`h = 6`$ Model 0 is closer, with $`81.9\%`$ against $`83.6\%`$.
- **The $`94\%`$ intervals are wide.** They are about $`\pm 3`$ points at $`h = 1`$ and $`\pm 10`$ points at $`h = 6`$. At $`h = 1`$ the $`94\%`$ intervals of Models I and II start about $`6`$ points above $`80\%`$, those of Models III and IV start about $`3`$ points above it, and that of Model V contains it. At $`h = 3`$ and $`h = 6`$ every $`94\%`$ interval contains $`80\%`$.
- **The origins matter.** Model 0 covers $`86.2\%`$ at $`h = 1`$ at the 19 origins and $`83.9\%`$ at the 235 origins. The $`2.3`$ points between the two come from the choice of origins alone, and the value on the 235 origins is at the lower end of the $`94\%`$ bootstrap interval.

### Leave-future-out log score and stacking

The backtest is a **leave-future-out cross-validation**: every fit sees the data up to the origin and is scored on what came after. The log score of the one-step forecast is computed from densities. Given a posterior draw, the one-step predictive is a Student-t (a Normal for Models I and II) with the location and the scale that the `Fold` record kept, and the predictive density is the average of these densities over the draws. A higher log score is better.

The same densities give **stacking weights** in the sense of [Yao et al. (2018)](https://doi.org/10.1214/17-BA1091): the weights $`w_m \ge 0`$ with $`\sum_m w_m = 1`$ that maximize the log score of the mixture $`\sum_m w_m p_m`$ of the five predictive densities $`p_m`$. A mixture scored on the cases its weights were fit to cannot do worse than the best single rung. To score it as a forecast, the weights for an origin are fit on the earlier origins only.

Leave-future-out matches the forecasting task, because every fit uses only the months up to the origin. PSIS-LOO leaves out one month given the months before and after it, which is not a forecasting criterion, and Models IV and V have a latent value per month.

``` python
def log_predictive_density(folds: list[Fold]) -> np.ndarray:
    """Log one-step predictive density of the realized growth, ``(origins, states)``."""
    scores = []

    for fold, result in zip(folds, backtest_results["0"], strict=True):
        y = growth[result.t1]  # (states,): the first month after the origin
        predictive = (
            dist.Normal(fold.loc, fold.scale)
            if fold.nu is None
            else dist.StudentT(fold.nu, fold.loc, fold.scale)
        )
        log_density = predictive.log_prob(y)  # (samples, states)
        scores.append(np.asarray(logsumexp(log_density, axis=0) - np.log(log_density.shape[0])))

    return np.stack(scores)


def stacking_log_weights(cases: np.ndarray, num_steps: int = 5_000) -> np.ndarray:
    """Log stacking weights that maximize the mean log score of the mixture over ``cases``.

    ``cases`` has shape ``(cases, rungs)``: the log predictive density of every rung. The
    weights are the fixed point of the EM update of a mixture with known components.
    """
    density = np.exp(cases - cases.max(axis=1, keepdims=True))  # (cases, rungs)
    weights = np.full(cases.shape[1], 1.0 / cases.shape[1])

    for _ in range(num_steps):
        responsibility = density * weights  # (cases, rungs)
        weights = (responsibility / responsibility.sum(axis=1, keepdims=True)).mean(axis=0)

    return np.log(weights + 1e-12)


log_scores = np.stack(
    [log_predictive_density(backtest_folds[label]) for label in LADDER], axis=-1
)  # (origins, states, rungs)
num_rungs = len(LADDER)

# Leave-future-out: the weights of origin o are fit on the origins before o, then score origin o.
held_out_score = np.stack(
    [
        np.asarray(
            logsumexp(
                log_scores[o] + stacking_log_weights(log_scores[:o].reshape(-1, num_rungs)), axis=1
            )
        )
        for o in range(1, len(origins))
    ]
)  # (origins - 1, states)
stacking_gain = held_out_score.mean(axis=1)[:, None] - log_scores[1:].mean(axis=1)  # (18, rungs)
rng_key, key_stacking = random.split(rng_key)
resample_later = np.asarray(
    random.randint(key_stacking, (NUM_BOOTSTRAP, len(origins) - 1), 0, len(origins) - 1)
)

SCORE = "mean one-step log score"
GAIN = "mixture minus rung, weights from earlier origins"
rung_coords = {"rung": list(LADDER)}
# The two scores on the origins of the experiment, (rungs,) each.
score_values = xr.Dataset(
    {
        SCORE: ("rung", log_scores.mean(axis=(0, 1))),
        GAIN: ("rung", stacking_gain.mean(axis=0)),
    },
    coords=rung_coords,
)
# Their bootstrap draws over the origins, (1000, rungs) each.
score_draws = xr.Dataset(
    {
        SCORE: (("sample", "rung"), log_scores.mean(axis=1)[resample].mean(axis=1)),
        GAIN: (("sample", "rung"), stacking_gain[resample_later].mean(axis=1)),
    },
    coords=rung_coords,
)

pc = az.plot_ppc_interval(
    xr.DataTree.from_dict({"bootstrap": score_draws}),
    group="bootstrap",
    sample_dims=["sample"],
    ci_kind="eti",
    visuals={"xlabel": False, "ylabel": False, "title": True, "prediction_markers": False},
    figure_kwargs={"figsize": (14, 5)},
)
pc.map(az.visuals.point_y, "estimate", data=score_values, marker="o", color="C0")

for name in (SCORE, GAIN):
    ax = pc.get_target(name, {})
    ax.set(xticks=range(num_rungs), xticklabels=[f"Model {label}" for label in LADDER])
    ax.margins(x=0.15)

    for position, value in enumerate(score_values[name].to_numpy()):
        ax.annotate(f"{value:+.3f}", (position, value), xytext=(8, -4), textcoords="offset points")

pc.get_target(GAIN, {}).axhline(0.0, color="black", lw=1)
interval_legend(
    pc,
    {
        "trunk": r"$94\%$ bootstrap interval",
        "twig": r"$50\%$ bootstrap interval",
        "estimate": "value on the origins of the experiment",
    },
)
pc.viz["figure"].item().suptitle(
    "Leave-future-out log score at h = 1: the mixture scores "
    + f"{held_out_score.mean():.3f} over the last 18 origins",
    fontsize=16,
    fontweight="bold",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-46-output-1.png)

- **Log score.** The one-step log scores are $`-2.436`$ (I), $`-2.425`$ (II), $`-2.373`$ (III), $`-2.375`$ (IV) and $`-2.368`$ (V). The Student-t rungs are ahead of the Normal rungs by $`0.05`$ to $`0.07`$ nats per case. The $`94\%`$ intervals of the left panel overlap because they hold the differences between origins, which all rungs share. The paired comparison of the right panel removes them.
- **The mixture as a forecast.** With weights from earlier origins only, the mixture scores $`-2.366`$ over the last 18 origins. The left panel averages over all 19 origins, so its values cannot be compared with this number. The mixture beats Models I and II by $`0.063`$ and $`0.051`$ nats, with $`94\%`$ intervals above zero. It is $`0.003`$ to $`0.010`$ nats below Models III, IV and V, with $`94\%`$ intervals that contain zero. Stacking does not beat the best single rung here.

The weights of the right panel change from origin to origin. The next figure shows the weights when they are fit on all 19 origins, which tells us which rungs the mixture uses.

``` python
stacking_weights = np.exp(stacking_log_weights(log_scores.reshape(-1, num_rungs)))  # (rungs,)

# The tick label of a rung carries its weight.
weight_labels = [
    f"Model {label}\n{weight:.2f}" for label, weight in zip(LADDER, stacking_weights, strict=True)
]

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(weight_labels, stacking_weights, color=[RUNG_COLORS[label] for label in LADDER])
ax.set(title="Stacking weights, fit on all 19 origins", ylabel="weight", ylim=(0, 1));
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-47-output-1.png)

The weights are $`0.66`$ on Model V and $`0.34`$ on Model III. Models I, II and IV get zero: next to Models III and V they add nothing to the mixture.

### Diagnostics and cost of the backtest fits

The last check is on the fits themselves. The figure shows four quantities for every fold:

- the largest $`\hat R`$ over the hyperparameters, with the site of the largest value of each rung in the legend,
- the largest $`\hat R`$ over the states of the **center of the one-step forecast**, which is its location without the draw of next month's outlier. It tells us whether the four chains agree on the location of the forecast. It does not check the spread that next month's outlier adds,
- the number of divergent transitions,
- the wall time of the fit.

A fold where the forecast $`\hat R`$ is above $`1.1`$ has a label: the outlier with the largest $`\hat R`$ of that fit for Models IV and V, with that $`\hat R`$ in parentheses, and the number of divergent transitions for the other rungs.

``` python
fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(14, 14), sharex=True, layout="constrained")

for label, folds in backtest_folds.items():
    fold_origins = [fold.origin for fold in folds]
    worst = max(folds, key=lambda fold: fold.r_hat)
    divergences = [fold.divergences for fold in folds]
    # One line per panel: the values of the 19 folds and the legend entry of the rung.
    panels = (
        ([fold.r_hat for fold in folds], f"max {worst.r_hat:.2f} ({worst.r_hat_site})"),
        (
            [fold.forecast_r_hat for fold in folds],
            f"max {max(fold.forecast_r_hat for fold in folds):.2f}",
        ),
        (
            divergences,
            f"{sum(count > 0 for count in divergences)} of {len(folds)} folds, "
            + f"at most {max(divergences)}",
        ),
        (
            [fold.seconds for fold in folds],
            f"{sum(fold.seconds for fold in folds) / 60:.1f} minutes",
        ),
    )

    for ax, (values, summary) in zip(axes, panels, strict=True):
        ax.plot(
            fold_origins,
            values,
            marker="o",
            color=RUNG_COLORS[label],
            label=f"Model {label}: {summary}",
        )

    for fold in folds:
        if fold.forecast_r_hat > 1.1:
            axes[1].annotate(
                f"{fold.outlier_r_hat_site} ({fold.outlier_r_hat:.1f})"
                if fold.outlier_r_hat_site
                else f"{fold.divergences} divergences",
                (fold.origin, fold.forecast_r_hat),
                xytext=(4, 4),
                textcoords="offset points",
                # The box keeps the lines of the other rungs from crossing the label.
                bbox={"facecolor": axes[1].get_facecolor(), "edgecolor": "none", "pad": 1},
            )

axes[0].set(title=r"largest $\hat{R}$ of the hyperparameters", ylabel=r"$\hat{R}$")
axes[1].set(title=r"largest $\hat{R}$ of the center of the one-step forecast", ylabel=r"$\hat{R}$")
axes[2].set(title="divergent transitions of 1,000 draws", ylabel="transitions", yscale="symlog")
axes[3].set(
    title=r"wall time per fit (4 chains $\times$ (1,000 + 250))",
    ylabel="seconds",
    xlabel="forecast origin",
)

for ax in axes:
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))

axes[1].margins(y=0.15)  # room above the highest point for its label
# Room on the right for the labels of the last folds (the four panels share the x axis).
axes[3].set_xlim(right=origins[-1] + np.timedelta64(900, "D"))
locator = mdates.AutoDateLocator()
axes[3].xaxis.set_major_locator(locator)
axes[3].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
fig.suptitle("Diagnostics and cost of the backtest fits", fontsize=16, fontweight="bold");
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-48-output-1.png)

- **Models I to III.** No fit has a divergent transition, and no fit has an $`\hat R`$ above $`1.03`$, for the hyperparameters or for the center of the forecast.
- **Models IV and V.** No fit has a divergent transition. The hyperparameters mix slowly, as in the full-sample fits: their largest $`\hat R`$ is above $`1.1`$ in more than half of the fits of both rungs, and it reaches $`1.68`$ for Model IV (`log_scale_loc`) and $`1.56`$ for Model V (`log_v_kappa`). The center of the forecast agrees much better across the chains. Its largest $`\hat R`$ is $`1.05`$ for Model V and $`1.11`$ for Model IV. The one fit above $`1.1`$ is Model IV at the 2014m1 origin, where the chains disagree on an outlier for West Virginia in 1996m6. In the other fits a slow hyperparameter does not move the center of the forecast.
- **Cost.** The $`95`$ fits take $`161`$ minutes: $`9.0`$, $`11.9`$ and $`14.6`$ minutes for Models I to III, and $`58.2`$ and $`67.6`$ minutes for Models IV and V. A fit of Model IV or V takes one to six minutes, and the time grows with the length of the window. The full-sample fits take $`38`$, $`44`$ and $`49`$ seconds for Models I to III and $`319`$ and $`334`$ seconds for Models IV and V.

The scores of the last sections include the fit with a forecast $`\hat R`$ above $`1.1`$.

## Discussion

The five models and their priors are the paper's. With the Bayesian models scored at 19 of the paper's 235 origins, the ladder reproduces the paper's main results:

- Model 0 has the paper's RMSE at the 235 origins, so the benchmark is the same.
- The estimated prior of the AR coefficients has the shape of the paper's Figure 3, and the degrees of freedom of most states are in the range of its Figure 4.
- The order of the rungs is the paper's. Model I does not beat Model 0 beyond one month. Beyond one month Model II gives the largest gain in RMSE. The Student-t rungs improve the one-month forecasts, and Model V improves the upper quantiles.
- Most of the paper's 120 relative losses are inside our $`94\%`$ bootstrap intervals.

The results do not agree with the paper in six places:

- **Smaller gains beyond one month.** At $`h = 3`$ and $`h = 6`$ the paper's losses of Models II to V are below ours in every cell of the table but one. Our relative RMSE is $`0.96`$ to $`0.98`$, and the paper's is $`0.95`$ to $`0.96`$. Our losses at the $`0.05`$ and $`0.10`$ quantiles at $`h = 6`$ are $`0.92`$ to $`0.98`$, and the paper's are $`0.88`$ to $`0.94`$. The paper's values are inside our $`94\%`$ intervals, some at the lower end, so 19 origins cannot tell a real difference from the choice of origins.
- **Model I in the tails.** At the $`0.95`$ quantile the paper reports $`0.99`$ at $`h = 3`$ and $`0.94`$ at $`h = 6`$ for Model I. Our losses are $`1.06`$ and $`1.03`$, and our $`94\%`$ intervals do not reach the paper's values. In the paper Model I beats Model 0 in the upper quantiles at $`h = 6`$ ($`0.94`$ to $`0.97`$), and here it does not ($`1.02`$ to $`1.03`$). At $`h = 1`$ the difference has the other sign: at the $`0.10`$ quantile the paper reports $`1.00`$, ours is $`0.96`$, and the interval ends below one.
- **Model V at one month.** In the paper Model V is never worse than Models III and IV at $`h = 1`$. Here it is worse at the $`0.05`$ and $`0.10`$ quantiles, $`0.99`$ against $`0.95`$ to $`0.96`$. In the upper quantiles it gains more than in the paper, $`0.88`$ against the paper's $`0.91`$ and $`0.92`$. The paper's values are inside our $`94\%`$ intervals.
- **The median state.** In the paper's Figure 2 the boxes of Models II to V at $`h = 3`$ are below one, with medians near $`0.96`$. Here the median state is between $`0.975`$ and $`0.984`$, and the $`50\%`$ intervals over the states contain one.
- **The common volatility path.** The path of Model V has its highest value at the start, $`1.22`$ in 1990. It falls to about $`0.95`$ in 2005, rises to about $`1.12`$ in 2009 and ends at its lowest value, $`0.78`$ in 2019. The paper's Figure 5 shows this path on a log scale. It also peaks in 2009 to 2010, but there the peak is the highest value of the sample. Its lowest values are from 1995 to 2001, where the path here is above one, and it rises again after 2015, where the path here keeps falling. The rolling standard deviations of the *Data* section agree with the path here at the end of the sample: in the four smooth states they are high from 2009 to 2011 and well below that after 2015.
- **The correlation of the growth rates.** The paper reports a mean pairwise correlation of $`0.33`$ for year-over-year growth. Here $`0.33`$ is the value of the monthly rates, and the 12-month rates have $`0.64`$.

We did not find the causes. The data are a later vintage than the paper's, and the computation differs from the paper's in four ways:

- **The sampler.** The paper uses Gibbs and Metropolis steps and writes each Student-t distribution as a scale mixture of Normals. We use NUTS on the joint posterior. The innovations enter through the Student-t density and the outliers through the scale mixture. Both samplers target the same posterior.
- **The start of the chains.** The paper starts its sampler with every outlier at zero. The chains of Models IV and V here start with the large shocks as additive outliers. *Two explanations of a large shock* shows that the start decides which of two modes the chains reach.
- **The number of draws.** A fit on the full sample keeps $`2{,}000`$ draws, as in the paper, and a backtest fit keeps $`1{,}000`$.
- **The origins.** The Bayesian models are scored at 19 of the paper's 235 origins.

What the results say about modeling data of this kind:

- **Pool the coefficients first.** For the RMSE, the step from Model I to Model II is the largest of the ladder beyond one month. The relative RMSE falls from $`1.02`$ to $`0.97`$ at $`h = 3`$ and from $`1.05`$ to $`0.98`$ at $`h = 6`$. A prior centered at zero shrinks the coefficients at lags two to six in the wrong direction, and a center estimated from the 51 states does not.
- **Heavy tails improve the one-month forecasts and the log score.** Student-t innovations pass the tail check that the Normal rungs fail. They lower the one-step losses by up to $`0.06`$ and raise the one-step log score by $`0.05`$ nats per case.
- **An additive outlier helps after a large event and little elsewhere.** At the 2005m10 origin, right after the two Katrina months, the component halves the forecast error for Louisiana ($`9.7`$ against $`21.1`$ points), when the chains start with these two months as outliers. In the pooled losses Model IV is within about $`0.01`$ of Model III, at four times the cost in the backtest, and it gets no stacking weight.
- **Time-varying volatility improves the upper quantiles.** Model V has the lowest losses at the $`0.75`$, $`0.90`$ and $`0.95`$ quantiles at every horizon, the lowest CRPS and the largest stacking weight. Among the Bayesian rungs its coverage is the closest to $`80\%`$.
- **Stacking adds nothing to the best rung.** The mixture beats the two Normal rungs and is level with the three Student-t rungs.
- **A pooled loss can rest on one series.** Louisiana moves the relative RMSE at $`h = 6`$ by about $`0.015`$, more than half of the gain of the best rung.

Open weaknesses:

- **19 origins.** The $`94\%`$ bootstrap intervals of the relative RMSE of Models II to V are about $`\pm 0.02`$ at $`h = 1`$ and $`\pm 0.04`$ at $`h = 6`$, and those of Model I are wider.
- **Two checks fail for every rung.** The lowest 24-month coverage of the data is $`60\%`$ to $`71\%`$, against $`77\%`$ in the replications. No rung has a component for a change in the level that lasts one month, like the election spikes of West Virginia.
- **Sampling of Models IV and V.** The hyperparameters mix slowly. Their largest $`\hat R`$ is $`1.13`$ and $`1.08`$ in the full-sample fits and up to $`1.68`$ in the backtest, and the E-BFMI is $`0.16`$ and $`0.23`$. For a large shock the chains stay with the explanation where they start, so the split between innovation and outlier depends on the start. The center of the one-step forecast is more stable: its $`\hat R`$ is above $`1.1`$ in one of the 38 backtest fits of the two rungs.
- **Cost.** The 95 backtest fits take $`161`$ minutes on a laptop CPU, and Models IV and V take $`78\%`$ of that time.
- **No comovement of the growth rates.** The states move together, with a mean correlation of $`0.64`$ for the 12-month rates, and no rung uses it. The paper's Models VI and VII add time-varying parameters and common factors.

Fairness notes on the evaluation:

- No fit uses data after its origin. The windows expand to the origin, and the starting values, the outlier start and the volatility basis are computed on the training window.
- The data are the revised series of the 2026-11-09 vintage, not the vintages that were available at each origin. The paper also uses revised data.
- The origins are 13 months apart and the horizon is six months, so no two windows share a forecast month. The 51 states of an origin are correlated, and the bootstrap keeps them together.
- The in-sample checks of Models IV and V use latent values that are estimated with the month that they explain. The backtest does not have this advantage.

## References

- Müller, U. K., Watson, M. W. (2026). [*Forecasting related time series*](https://doi.org/10.1002/jae.70050). Journal of Applied Econometrics, 41(4), 481 to 498. Author version: [manuscript of December 2025](https://www.princeton.edu/~mwatson/papers/FRS_Manuscript_Final.pdf), with its [online appendix](https://www.princeton.edu/~mwatson/papers/FRS_Appendix_Final.pdf).
- Doan, T., Litterman, R., Sims, C. (1984). [*Forecasting and conditional projection using realistic prior distributions*](https://doi.org/10.1080/07474938408800053). Econometric Reviews, 3(1).
- Galbraith, R. F., Galbraith, J. I. (1974). [*On the inverses of some patterned matrices arising in the theory of stationary time series*](https://doi.org/10.2307/3212583). Journal of Applied Probability, 11(1).
- Gelman, A., Vehtari, A., McElreath, R., Simpson, D., Margossian, C. C., Yao, Y., Kennedy, L., Gabry, J., Bürkner, P.-C., Modrák, M., Leos Barajas, V. (2026). [*Bayesian Workflow*](https://avehtari.github.io/Bayesian-Workflow/). Chapman & Hall.
- Yao, Y., Vehtari, A., Simpson, D., Gelman, A. (2018). [*Using stacking to average Bayesian predictive distributions*](https://doi.org/10.1214/17-BA1091). Bayesian Analysis, 13(3).
- Data: U.S. Bureau of Labor Statistics, Current Employment Statistics (state and area), total nonfarm employees, seasonally adjusted, series `<state>NA` (for example [CANA](https://fred.stlouisfed.org/series/CANA)), retrieved from FRED, Federal Reserve Bank of St. Louis, on 2026-11-09.
- Related examples: [vector autoregression](var.md) (the Minnesota prior and the VAR building blocks), [hierarchical forecasting I](hierarchical_forecasting_1.md) (pooling across series), [trend inflation](trend_inflation.md) (stochastic volatility and a NUTS backtest ladder).
