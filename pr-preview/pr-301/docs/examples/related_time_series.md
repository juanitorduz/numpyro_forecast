# Forecasting related time series with `numpyro_forecast`

A collection of time series is **related** when the series follow similar processes, when they move together, or both. Monthly employment growth in the 50 US states and the District of Columbia is an example: each state has its own level and its own dynamics, and the dynamics look alike across states. [Müller and Watson (2026)](https://doi.org/10.1002/jae.70050) build a forecasting model for such a collection from familiar parts. They start from one AR(12) per series and add one part at a time, which gives a ladder of models, and they score each rung in a pseudo-out-of-sample forecast experiment.

This notebook reimplements the first five rungs with NumPyro and `numpyro_forecast` as a Bayesian workflow. Each model gets a prior predictive check, a fit, its diagnostics and a posterior predictive check, and a check that fails motivates the next model:

- **Model 0** is the OLS AR(12) per state, the benchmark of every relative loss.
- **Model I** adds a shrinkage prior on the AR coefficients.
- **Model II** pools the coefficients and the innovation scales across states with hierarchical priors.
- **Model III** replaces the Normal innovations with Student-t innovations.
- **Model IV** adds additive outliers.
- **Model V** adds a slowly moving stochastic volatility with a common component.

The paper's Models VI (time-varying parameters) and VII (common factors) and its two other datasets are not covered. The data ship with the package as [`load_state_employment`](../../reference/datasets.load_state_employment.md). The *Discussion* lists every departure from the paper's specification.

## Prepare notebook

``` python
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
from jax import random
from jax.scipy.special import logsumexp
from matplotlib.collections import PolyCollection
from matplotlib.ticker import PercentFormatter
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
# One interval setting for every ArviZ summary and plot: the 94% highest density interval.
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

Two conventions matter below:

- Time is at axis $`-2`$ and the states are at axis $`-1`$, the package layout.
- An AR(12) needs twelve lags before its first prediction. The growth rates of 1990m2 to 1991m1 are these twelve **seed rows**, fixed, and the likelihood starts in 1991m2. The paper puts a prior on the twelve values before the sample instead.

``` python
employment = load_state_employment()
states = list(employment.states)
sample = employment.dates <= np.datetime64("2019-12-01")
growth_all = employment.growth[sample]  # (months, states): 1990m2 to 2019m12
dates_all = employment.dates[sample]

LAGS = 12
y_init = growth_all[:LAGS]  # (12, states): the seed rows, 1990m2 to 1991m1
growth = growth_all[LAGS:]  # (months, states): the likelihood rows, 1991m2 to 2019m12
dates = dates_all[LAGS:]
num_months, num_states = growth.shape
date_num = mdates.date2num(dates)  # matplotlib date numbers for the band plots

assert growth_all.shape == (359, 51)
assert dates[0] == np.datetime64("1991-02-01")
```

The paper's Figure 1 plots all 51 series together and five selected states. We add Louisiana, the state with the largest shock of the sample. The title of the top panel carries the mean correlation between pairs of states, for the monthly growth rates and for the 12-month growth rates (the mean of twelve consecutive monthly rates).

``` python
def mean_pairwise_correlation(series: np.ndarray) -> float:
    """Mean correlation over every pair of columns of ``series`` ``(time, states)``."""
    correlation = np.corrcoef(series.T)  # (states, states)
    return float(correlation[np.triu_indices(series.shape[1], k=1)].mean())


# 12-month growth: the mean of 12 consecutive monthly rates, (months - 11, states).
annual_growth = np.mean(
    np.lib.stride_tricks.sliding_window_view(np.asarray(growth_all), 12, axis=0), axis=-1
)

SELECTED = ("NJ", "IL", "CA", "IA", "WV", "LA")
STATE_COLORS = dict(zip(SELECTED, ("C0", "C1", "C2", "C3", "C4", "C5"), strict=True))

fig, axes = plt.subplots(
    nrows=2, figsize=(12, 10), sharex=True, layout="constrained", height_ratios=(1, 2)
)
axes[0].plot(dates_all, growth_all, lw=0.5, alpha=0.5)
axes[0].set(
    title="all 51 states: mean pairwise correlation "
    + f"{mean_pairwise_correlation(np.asarray(growth_all)):.2f} (monthly growth), "
    + f"{mean_pairwise_correlation(annual_growth):.2f} (12-month growth)",
    ylabel="percentage points",
)

for offset, state in enumerate(SELECTED):
    series = growth_all[:, states.index(state)]
    axes[1].plot(dates_all, series - 40.0 * offset, lw=0.8, color=STATE_COLORS[state], label=state)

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

- **Comovement.** Most states dip in the recessions of 1990 to 1991 and 2001, and all of them in 2008 to 2009. The mean pairwise correlation is $`0.33`$ for the monthly rates and $`0.64`$ for the 12-month rates. The paper reports $`0.33`$ for year-over-year growth, which is the monthly value here, and we cannot explain the difference. No rung of this notebook uses the comovement of the growth rates. The paper's Model VII does.
- **One very large shock.** Louisiana lost $`9\%`$ of its jobs in the two months after Hurricane Katrina: $`-81.8`$ points in 2005m9 and $`-34.4`$ in 2005m10, then $`+12.4`$ in 2005m11.
- **Recurrent spikes.** West Virginia has spikes of about $`13`$ to $`32`$ points in most even years, each followed by a spike of the opposite sign.

New Jersey, Illinois, California and Iowa are smooth by comparison. The paper attributes the West Virginia spikes to mining employment. The next figure shows that they follow the calendar.

``` python
west_virginia = np.asarray(growth_all[:, states.index("WV")])
wv_dates = pd.DatetimeIndex(dates_all)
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
y_{j,t} = c_j + \sum_{l=1}^{12} \phi_{j,l} \, y_{j,t-l} + \varepsilon_{j,t},
```

and summarize each state by two numbers. The sum of the AR coefficients $`\sum_l \phi_{j,l}`$ measures **persistence**: with a sum near one a shock to growth fades slowly. The standard deviation of the residuals measures the size of a typical monthly surprise. `lag_matrix` builds the lagged values from the seed rows and the likelihood rows. `ols_ar` solves the least squares problem of every state at once.

``` python
def lag_matrix(y_init: Array, y: Array) -> Array:
    """Lagged values ``(months, lags, states)`` of ``y``, lag 1 first, seeded by ``y_init``."""
    panel = jnp.concatenate([y_init, y], axis=0)  # (12 + months, states)
    rows = jnp.arange(y.shape[0])[:, None] + (LAGS - 1 - jnp.arange(LAGS))[None, :]  # (months, 12)
    return panel[rows]  # (months, 12, states): row t holds y_{t-1}, ..., y_{t-12}


def ols_design(y_init: Array, y: Array) -> Array:
    """Regressors of the AR(12), ``(months, 13, states)``: a constant and the 12 lags."""
    return jnp.concatenate([jnp.ones((y.shape[0], 1, y.shape[1])), lag_matrix(y_init, y)], axis=1)


def ols_ar(y_init: Array, y: Array) -> tuple[Array, Array, Array, Array]:
    """Fit an AR(12) per state by OLS.

    Returns the intercepts ``(states,)``, the coefficients ``(12, states)``, the residual
    standard deviations ``(states,)`` and the residuals ``(months, states)``.
    """
    design = ols_design(y_init, y)
    solve = jax.vmap(lambda x, target: jnp.linalg.lstsq(x, target)[0], in_axes=(2, 1), out_axes=1)
    coefficients = solve(design, y)  # (13, states)
    residuals = y - jnp.einsum("tks,ks->ts", design, coefficients)  # (months, states)
    return coefficients[0], coefficients[1:], residuals.std(axis=0, ddof=13), residuals


ols_intercept, ols_phi, ols_sigma, ols_residuals = ols_ar(y_init, growth)
PAPER_TABLE_1 = {  # quantiles 0.10, 0.25, 0.50, 0.75, 0.90 across the states
    "sum of the AR coefficients": (0.49, 0.60, 0.69, 0.73, 0.81),
    "residual standard deviation (percentage points)": (2.18, 2.42, 2.89, 3.42, 4.44),
}
quantile_levels = (0.10, 0.25, 0.50, 0.75, 0.90)

fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5), layout="constrained")

for ax, values, (name, paper) in zip(
    axes,
    (np.asarray(ols_phi.sum(axis=0)), np.asarray(ols_sigma)),
    PAPER_TABLE_1.items(),
    strict=True,
):
    quantiles = np.quantile(values, quantile_levels)
    ax.hist(values, bins=20, color="C0")
    ax.set(
        title=name
        + "\nquantiles here "
        + ", ".join(f"{q:.2f}" for q in quantiles)
        + "\npaper, Table 1: "
        + ", ".join(f"{q:.2f}" for q in paper),
        ylabel="states",
    )

fig.suptitle("OLS AR(12) per state, 1991m2 to 2019m12", fontsize=16, fontweight="bold");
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
        dates[ROLLING - 1 :],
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
- **Interval loss** of the 90-10 interval $`[\hat y_{0.10}, \hat y_{0.90}]`$: its width plus a penalty for each miss. This is [`eval_interval_score`](../../reference/metrics.eval_interval_score.md) with `alpha=0.8`: the package argument is the coverage $`1 - \alpha`$.

We add the **continuous ranked probability score** (CRPS) of the draws, [`eval_crps`](../../reference/evaluate.eval_crps.md). Every loss is averaged over states and origins and reported relative to Model 0, so $`0.95`$ is a loss $`5\%`$ below the benchmark.

The interval loss has one departure from the paper. The penalty is $`2/\alpha`$ times the distance by which the realized value misses the interval, with $`\alpha = 0.2`$. With this constant the $`0.10`$ and $`0.90`$ quantiles minimize the expected loss, which is the property the paper states. The paper's display prints $`1/\alpha`$. A miss therefore weighs twice as much here, and the relative interval losses are not directly comparable with the paper's.

The paper's experiment is recursive. A model is estimated on the data up to $`T^*`$ and forecasts $`T^* + 1`$ to $`T^* + 6`$, and the origin moves one month at a time from 1999m12 to 2019m6, which gives 235 origins. Model 0 is cheap enough to run at all of them. The Bayesian models run at every thirteenth origin, 19 in all. The stride of 13 shares no factor with 12, so the origins cycle through the calendar months, and the first and the last origin are the paper's.

## Model I: Bayesian shrinkage

Model I is the AR(12) per state with priors on its parameters. In every display below the second argument of a $`\text{Normal}`$ is a variance, as in the paper. For state $`j`$ and month $`t`$,

``` math
\begin{align*}
y_{j,t} &= \mu_j + u_{j,t}, \\
u_{j,t} &= \sum_{l=1}^{12} \phi_{j,l} \, u_{j,t-l} + \sigma_j \, \varepsilon_{j,t}, \qquad \varepsilon_{j,t} \sim \text{Normal}(0, 1),
\end{align*}
```

where

- $`\mu_j`$ is the **mean growth rate** of state $`j`$,
- $`u_{j,t}`$ is the deviation from that mean, an AR(12) with coefficients $`\phi_{j,l}`$,
- $`\sigma_j`$ is the **innovation scale**, the standard deviation of a monthly surprise.

The priors are

``` math
\begin{align*}
\mu_j &\sim \text{Normal}(0, 10^2), \\
\ln \omega^2 &\sim \text{Normal}(0, 10^2), \\
\phi_{j,l} &\sim \text{Normal}\!\left(0, (0.2 / l)^2\right), \\
\ln \sigma_j^2 &\sim \text{Normal}(\ln \omega^2, 0.3^2).
\end{align*}
```

- The prior on $`\phi_{j,l}`$ is a **Minnesota prior** in the sense of [Doan, Litterman and Sims (1984)](https://doi.org/10.1080/07474938408800053). It has mean zero and a standard deviation that falls with the lag, from $`0.2`$ at lag one to $`0.017`$ at lag twelve, so it shrinks the distant lags hardest.
- $`\omega`$ is the **common scale**. The prior on $`\ln \sigma_j^2`$ keeps the variance of a state within a factor of $`e^{0.3} \approx 1.35`$ of $`\omega^2`$ with $`68\%`$ probability. It is the only link between the states in this model.
- The priors on $`\mu_j`$ and $`\ln \omega^2`$ are flat in the paper. A standard deviation of $`10`$ is flat over every plausible value (the state means are between $`0.2`$ and $`2.9`$ points and $`\ln \omega^2`$ is near $`2`$) and lets us draw from the prior.

The paper writes $`y_{j,t} = \mu_j + \omega \, u_{j,t}`$ with relative scales $`\sigma_j`$. The likelihood depends on the two only through the product $`\omega \sigma_j`$, so we sample the absolute scale $`\sigma_j`$ and keep $`\omega`$ as the center of its prior.

The check that motivates a prior at all is how well the data determine the 13 parameters of a state. The left panel of the next figure compares the prior standard deviation $`0.2 / l`$ with the median standard error of the OLS coefficients across states, at the first forecast origin (107 months) and on the full sample. The right panel is the implied prior on the ratio $`\sigma_j / \omega`$.

``` python
def ols_standard_errors(y_init: Array, y: Array) -> Array:
    """Compute the standard errors of the OLS AR(12) coefficients per state, ``(12, states)``."""
    sigma = ols_ar(y_init, y)[2]  # (states,)
    inverse = jax.vmap(lambda x: jnp.linalg.inv(x.T @ x), in_axes=2, out_axes=0)(
        ols_design(y_init, y)
    )  # (states, 13, 13)
    return sigma * jnp.sqrt(jnp.diagonal(inverse, axis1=1, axis2=2)[:, 1:]).T  # (12, states)


FIRST_ORIGIN = 107  # likelihood rows up to and including 1999m12
assert dates[FIRST_ORIGIN - 1] == np.datetime64("1999-12-01")

lag_axis = np.arange(1, LAGS + 1)
minnesota_scale = 0.2 / jnp.arange(1, LAGS + 1)  # (12,): the prior sd of phi_{j,l}
se_first = np.median(np.asarray(ols_standard_errors(y_init, growth[:FIRST_ORIGIN])), axis=1)
se_full = np.median(np.asarray(ols_standard_errors(y_init, growth)), axis=1)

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
    label=f"OLS standard error, 107 months (median {np.median(se_first):.3f})",
)
axes[0].plot(
    lag_axis,
    se_full,
    marker="o",
    color="C1",
    label=f"OLS standard error, 347 months (median {np.median(se_full):.3f})",
)
axes[0].set(
    title=r"standard deviation of $\phi_{j, l}$: prior and data",
    xlabel="lag",
    xticks=lag_axis,
)
pz.LogNormal(0, 0.15).plot_pdf(ax=axes[1], color="C4", legend=None)
axes[1].set(title=r"implied prior on $\sigma_j / \omega$: LogNormal(0, 0.15)", xlim=(0.5, 1.6))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=3)
fig.suptitle("Model I: priors", fontsize=16, fontweight="bold");
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-8-output-1.png)

An OLS coefficient has a standard error of about $`0.10`$ at every lag with 107 months and $`0.055`$ with 347 months. The prior standard deviation is $`0.2`$ at lag one, so the data dominate there. It crosses the 107-month line at lag two and is almost six times tighter than the data at lag twelve. The prior therefore leaves the first coefficient alone and holds the distant lags near zero, where OLS estimates them with noise of $`\pm 0.1`$.

The right panel puts the scale of a state between about $`0.75`$ and $`1.35`$ times the common scale. The OLS residual standard deviations span a factor of three, so this prior is tighter than the data. Model II estimates that spread.

### Prior predictive check

The priors on the level and the scale are flat, so a prior draw of the growth rates themselves is not informative. The priors do constrain how a series moves around its level, and we check that with two quantities:

- The **largest root**, the largest absolute eigenvalue of the companion matrix of the AR polynomial. It is a second measure of persistence: below one the process is stationary, and near one a shock fades slowly.
- The **impulse response**, the path of $`u_{j,t}`$ after a unit shock.

`plot_dynamics_prior` draws both for a set of prior draws of $`\phi`$ and compares them with the OLS estimates of the 51 states. [`companion_matrix`](../../reference/var.companion_matrix.md) and [`impulse_response`](../../reference/var.impulse_response.md) take the `(lags, obs, obs)` layout of the package's VAR tools, and a univariate AR is the case `obs = 1`.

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


def plot_dynamics_prior(prior_phi: Array, label: str) -> None:
    """Plot the persistence and impulse responses of the prior draws ``(draws, 12, 1)``."""
    prior_radius = spectral_radius(prior_phi)[:, 0]  # (draws,)
    prior_response = ar_impulse_response(prior_phi)[:, :, 0]  # (draws, 24)
    ols_response = ar_impulse_response(ols_phi)  # (24, states)
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5), layout="constrained")
    axes[0].hist(prior_radius, bins=30, color="C0", alpha=0.6, density=True, label="prior draws")
    axes[0].hist(
        spectral_radius(ols_phi),
        bins=15,
        color="C1",
        alpha=0.6,
        density=True,
        label="OLS, 51 states",
    )
    axes[0].axvline(1.0, color="black", lw=1)
    axes[0].set(
        title=rf"persistence: ${100 * (prior_radius < 1).mean():.0f}\%$ of the draws stationary"
        + f"\nmedian {np.median(prior_radius):.2f} (prior) and "
        + f"{np.median(spectral_radius(ols_phi)):.2f} (OLS)",
        xlabel="largest absolute eigenvalue of the companion matrix",
    )
    axes[1].plot(prior_response[:60].T, color="C0", alpha=0.3, lw=0.8)
    axes[1].plot(ols_response, color="C1", alpha=0.5, lw=0.8)
    axes[1].axhline(0.0, color="black", lw=0.5)
    axes[1].set(
        title="impulse response to a unit shock\nafter 12 months, median "
        + f"{np.median(prior_response[:, 12]):.2f} (prior) and "
        + f"{np.median(ols_response[12]):.2f} (OLS)",
        xlabel="months after the shock",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    fig.suptitle(
        f"{label}: prior predictive check of the AR dynamics", fontsize=16, fontweight="bold"
    )


NUM_PRIOR_DRAWS = 500
rng_key, key_prior = random.split(rng_key)
prior_phi_1 = minnesota_scale[None, :, None] * random.normal(
    key_prior, (NUM_PRIOR_DRAWS, LAGS, 1)
)  # (500, 12, 1)
plot_dynamics_prior(prior_phi_1, "Model I")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-9-output-1.png)

Every prior draw is stationary, and the prior is less persistent than the data. The largest eigenvalue has a prior median of $`0.78`$ against $`0.91`$ for the OLS fits. A unit shock is gone after a year under the prior, and the median OLS response is still $`0.05`$ at that point. Most OLS responses are positive from the second month on, because the OLS coefficients are positive at lags two to six, where the prior is centered at zero. The prior covers the dynamics of the data and puts little mass on them.

### The model function

Every rung of the ladder is a model function `(covariates, data=None)` that is assembled from small parts. Model I needs three of them:

- `level_and_common_scale` samples $`\mu_j`$ and $`\ln \omega^2`$.
- `ar_path` runs the AR recursion with [`ssoe`](../../reference/models.ssoe.md). Its [mean](../../reference/numpyro_forecast.typing.Array.mean.md) reads the lag window and its `update` shifts the window by one row. When the covariates extend past the data, [ssoe](../../reference/models.ssoe.md#numpyro_forecast.models.ssoe) draws the future errors at the site `eps_future` and iterates the recursion over the horizon. The seed rows are the first lag window.
- `observe` writes the likelihood from the **one-step predictive**, the distribution of each month given the twelve months before it. It also records the location and the scale of that distribution, which the checks read, and the simulated forecast path as the site [forecast](../../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast).

The observed history enters through `covariates`. [`Horizon.from_data`](../../reference/models.Horizon.md) reads the horizon from the length difference between `covariates` and `data`, so a training call passes the growth panel as both and a forecast call passes a panel with six more rows.

``` python
def level_and_common_scale() -> tuple[Array, Array]:
    """Sample the mean growth rates ``mu`` ``(states,)`` and the common log variance."""
    mu = numpyro.sample("mu", dist.Normal(0.0, 10.0).expand([num_states]).to_event(1))
    log_omega2 = numpyro.sample("log_omega2", dist.Normal(0.0, 10.0))
    return mu, log_omega2


def ar_path(
    h: Horizon, series: Array, mu: Array, phi: Array, noise: dist.Distribution
) -> SSOEResult:
    """Run the AR(12) of every state over ``series`` and simulate it over the horizon.

    ``series`` is ``(t_obs, states)``, ``mu`` ``(states,)`` and ``phi`` ``(12, states)``.
    ``noise`` is the distribution of the future errors, with location zero.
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

    return ssoe(h, "eps", series, y_init, mean, update, noise)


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
    mu, log_omega2 = level_and_common_scale()
    with numpyro.plate("lag", LAGS, dim=-2), numpyro.plate("state", num_states, dim=-1):
        phi = numpyro.sample("phi", dist.Normal(0.0, minnesota_scale[:, None]))  # (12, states)
    with numpyro.plate("state", num_states, dim=-1):
        log_sigma2 = numpyro.sample("log_sigma2", dist.Normal(log_omega2, 0.3))  # (states,)
    scale = jnp.exp(0.5 * log_sigma2)
    r = ar_path(h, covariates[: h.t_obs], mu, phi, dist.Normal(0.0, scale))
    observe(h, dist.Normal(r.mu, scale), r.y_future, dist.Normal(r.mu_future, scale))


numpyro.render_model(model_1, model_args=(growth, growth), render_distributions=True)
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-10-output-1.svg)

In the graph, `phi` sits in the `lag` and `state` plates, `log_sigma2` in the `state` plate and `obs` in the `time` and `state` plates. `log_omega2` is the only link between the states. A training call has no horizon, so no `_future` site appears.

### Model 0: the OLS AR(12) benchmark

Model 0 is `model_1` with a plug-in posterior: the OLS estimates of the *Data* section, repeated once per draw. Its forecast distribution is the simulated path with Gaussian errors of the residual standard deviation, so the forecast mechanics are the same for every rung. `ols_posterior` fills the sample sites of `model_1` with the OLS values. The mean growth rate follows from the OLS intercept as $`\mu_j = c_j / (1 - \sum_l \phi_{j,l})`$.

`ols_forecast_fn` is the `forecast_fn` of [`backtest`](../../reference/evaluate.backtest.md): it fits by least squares on the training window and forecasts with [`forecast`](../../reference/predictive.forecast.md). `run_backtest` runs the paper's experiment for a given stride, with expanding windows from the start of the sample, so the seed rows are the same in every window.

``` python
HORIZON = 6
HORIZONS = (1, 3, 6)
horizon_steps = [h - 1 for h in HORIZONS]  # rows of h = 1, 3, 6 in a six-month path
OLS_DRAWS = 4_000


def ols_posterior(y_init: Array, y: Array, num_draws: int) -> dict[str, Array]:
    """Repeat the OLS AR(12) estimates of ``y`` ``num_draws`` times, keyed by model site."""
    intercept, phi, sigma, _ = ols_ar(y_init, y)
    log_sigma2 = jnp.log(sigma**2)
    num_states = y.shape[1]
    return {
        "mu": jnp.broadcast_to(intercept / (1.0 - phi.sum(axis=0)), (num_draws, num_states)),
        "phi": jnp.broadcast_to(phi, (num_draws, LAGS, num_states)),
        "log_sigma2": jnp.broadcast_to(log_sigma2, (num_draws, num_states)),
        "log_omega2": jnp.broadcast_to(log_sigma2.mean(), (num_draws,)),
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
    posterior = ols_posterior(y_init, train_data, num_samples)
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

The figure compares the RMSE of Model 0 at $`h = 1, 3, 6`$ with the paper's Table 2, at all 235 origins and at the 19 origins that the Bayesian rungs use. `rmse_by_horizon` pools the squared errors of the mean forecast over windows and states. After the figure we keep only the draws of the 19 origins, because the draws of all 235 windows take more than a gigabyte.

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
# Keep the Model 0 draws of the 19 origins and free the 235 windows of 4,000 draws (1.15 GB).
ols_ladder = ols_results[::LADDER_STRIDE]
del ols_results

assert len(ols_ladder) == 19

fig, ax = plt.subplots(figsize=(9, 5))
positions = np.arange(len(HORIZONS))

for offset, (label, values) in enumerate(ols_rmse.items()):
    bars = ax.bar(
        positions + 0.27 * (offset - 1), values, width=0.27, color=f"C{offset}", label=label
    )
    ax.bar_label(bars, fmt="%.1f" if "paper" in label else "%.2f")

ax.set(
    title="Model 0: root mean squared forecast error, pooled over states and origins\n"
    + f"235 fits and forecasts in {ols_seconds:.0f} s",
    xticks=positions,
    xticklabels=[f"h = {h}" for h in HORIZONS],
    ylabel="percentage points",
)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0));
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-12-output-1.png)

At the 235 origins the RMSE of Model 0 is $`3.31`$, $`2.08`$ and $`1.81`$ points at $`h = 1, 3, 6`$, against the paper's $`3.3`$, $`2.1`$ and $`1.8`$. The benchmark of the paper is reproduced on this vintage of the data. The errors fall with the horizon because the target is an average of $`h`$ monthly rates.

The 19 origins give $`3.06`$, $`1.87`$ and $`1.93`$. They are easier than the full set at short horizons and harder at $`h = 6`$, so a loss at 19 origins is a noisy estimate of the loss at 235. All relative losses below divide by Model 0 at the same 19 origins, and they come with bootstrap bands for this reason.

### Inference

We sample every rung with four NUTS chains of $`1{,}000`$ warmup iterations and $`500`$ draws. Three settings depart from NumPyro's defaults:

- `target_accept_prob=0.9` instead of $`0.8`$, which shortens the leapfrog steps in the hierarchies.
- The chains start at the median of twenty prior draws (`init_to_median`) instead of a uniform draw in $`(-2, 2)`$. Some hyperparameters have a prior mean near $`-9`$, and the uniform start is then far too large.
- $`\mu_j`$ and $`\ln \omega^2`$ start at values computed from the data: the mean growth of each state and the mean log variance across states. Their prior has a standard deviation of $`10`$, so the median of twenty prior draws can start $`\ln \omega^2`$ near $`-6`$. Such a chain starts with innovation scales of $`0.05`$ points and does not recover: in a test, one of four chains was still at its start after $`500`$ warmup iterations.

We also ran these models with the MCLMC sampler of [BlackRo](https://juanitorduz.github.io/blackro/). On the full sample it gave more effective draws than NUTS in less time for Models III and IV, and it did not converge for Model V in four of four seeds at the same budget. Every rung therefore uses NUTS. The [pull request of this notebook](https://github.com/juanitorduz/numpyro_forecast/pull/301) has the numbers of this comparison and of the other trial fits that the text mentions.

`data_start` computes the two starting values and `start_at` turns a dictionary of starting values into an initialization strategy. `fit_nuts` returns the sampler and the wall time.

``` python
NUM_CHAINS = 4
NUM_WARMUP = 1_000
NUM_SAMPLES = 500  # per chain
PRIOR_MEDIAN = init_to_median(num_samples=20)


def data_start(y: Array) -> dict[str, Array]:
    """Compute the start of ``mu`` and ``log_omega2`` from the panel ``y`` ``(months, states)``."""
    return {"mu": y.mean(axis=0), "log_omega2": jnp.log(y.var(axis=0)).mean()}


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
    mcmc = MCMC(
        NUTS(model, target_accept_prob=0.9, init_strategy=start_at(start)),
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
    return {
        site: [names[size] for size in value.shape[1:]]
        for site, value in samples.items()
        if all(size in names for size in value.shape[1:])
    }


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
    fit_title("Model I", mcmc_1, seconds_1), fontsize=14, fontweight="bold", y=1.03
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-14-output-1.png)

The four chains agree: no divergent transition, $`\hat R`$ of $`1.003`$, a smallest bulk ESS of $`4{,}552`$ and an E-BFMI of $`0.92`$. The common log variance is near $`2.19`$, which is $`\omega \approx 3.0`$ points, close to the median OLS residual standard deviation of $`2.91`$. The mean growth rates of the six states are between about $`0.5`$ and $`1.4`$ points.

### Posterior predictive check

The in-sample posterior predictive of an AR model is the one-step predictive: for every month, the distribution of $`y_{j,t}`$ given the twelve observed months before it and a posterior draw of the parameters. `export` drew it with [`predict_in_sample`](../../reference/predictive.predict_in_sample.md). `plot_bands` draws the $`50\%`$ and $`94\%`$ HDI bands of a set of draws, and `plot_in_sample` uses it for Louisiana and West Virginia.

``` python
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
) -> tuple[PlotCollection, list[PolyCollection]]:
    r"""Plot the $50\%$ and $94\%$ HDI bands of ``draws`` against ``x``, one panel per series.

    ``draws`` has shape ``(samples, time, series)``. Returns the plot collection and the
    band handles, labeled ``f"{label}{hdi_label(prob)}"``.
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

    for ax in pc.viz["figure"].item().axes:
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    return pc, handles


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
            date_num, growth[:, states.index(state)], color="black", lw=0.8, label="observed"
        )
        ax.set(title=state, ylabel="percentage points")

    fig.legend(handles=[*handles, line], loc="outside lower center", ncols=3)
    fig.suptitle(f"{label}: one-step posterior predictive", fontsize=16, fontweight="bold")


plot_in_sample(tree_1, "Model I")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-15-output-1.png)

In Louisiana the $`94\%`$ band is about $`\pm 10`$ points wide. Most months are inside it, and 2005m9 is about $`70`$ points below it. The band drops in 2005m10, because the AR coefficients carry the shock into the one-step mean. In West Virginia the band is about $`\pm 12`$ points and the election spikes break out of it in both directions. A Normal one-step predictive with one scale per state fits the ordinary months and has no room for the spikes.

The check that motivates Model II is what the 51 posteriors of Model I have in common. The Minnesota prior centers every coefficient at zero. If the states agree on a nonzero value at some lag, a prior centered there is a better target for shrinkage. The figure shows the posterior means of $`\phi_{j,l}`$ of the 51 states at each lag.

``` python
phi_means_1 = tree_1["posterior"]["phi"].mean(("chain", "draw")).to_numpy()  # (12, states)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(
    lag_axis,
    np.asarray(minnesota_scale),
    color="C0",
    lw=1.5,
    label="prior, one standard deviation",
)
ax.plot(lag_axis, -np.asarray(minnesota_scale), color="C0", lw=1.5)
ax.plot(lag_axis, phi_means_1, color="C1", alpha=0.3, lw=0.8)
ax.plot(
    lag_axis,
    phi_means_1.mean(axis=1),
    color="C3",
    lw=2,
    marker="o",
    label="mean over the 51 states",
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

![](related_time_series_files/figure-html/_src-related_time_series-cell-16-output-1.png)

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
\ln \sigma_j^2 \mid \omega, v_\sigma &\sim \text{Normal}(\ln \omega^2, v_\sigma), \qquad \ln v_\sigma \sim \text{Normal}(\ln 0.3^2, 0.5^2).
\end{align*}
```

- The center $`m_l`$ of the coefficients at lag $`l`$ has a prior standard deviation of half the Minnesota scale, $`0.1`$ at lag one, so it can move away from zero.
- The spread $`\sqrt{v_l}`$ of the states around the center has a prior median equal to the Minnesota scale, with a factor of $`e^{\pm 0.25}`$ per prior standard deviation.
- The spread of the scales around the common scale has a prior median of $`0.3`$, the fixed value of Model I.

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

![](related_time_series_files/figure-html/_src-related_time_series-cell-17-output-1.png)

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

![](related_time_series_files/figure-html/_src-related_time_series-cell-18-output-1.png)

Before the data, the hierarchical prior implies the same dynamics as the Minnesota prior. Every draw is stationary, and the median of the largest eigenvalue is $`0.79`$ against $`0.78`$ for Model I. The two models differ in what the data can do: Model II can move the centers $`m_l`$ away from zero, and Model I cannot.

The coefficient hierarchy is written in **non-centered form**: the model samples a standardized value `phi_z` from $`\text{Normal}(0, 1)`$ and computes $`\phi_{j,l} = m_l + \sqrt{v_l} \, z_{j,l}`$. This keeps the geometry of the posterior regular where the data are weak for the coefficient of one state. The scale hierarchy stays **centered**, because 347 months determine the scale of every state to within a few percent.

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


def pooled_scales(log_omega2: Array) -> Array:
    """Sample the innovation scales ``(states,)`` around the common scale with a learned spread."""
    log_v_sigma = numpyro.sample("log_v_sigma", dist.Normal(jnp.log(0.3**2), 0.5))
    with numpyro.plate("state", num_states, dim=-1):
        log_sigma2 = numpyro.sample(
            "log_sigma2", dist.Normal(log_omega2, jnp.exp(0.5 * log_v_sigma))
        )
    return jnp.exp(0.5 * log_sigma2)


def model_2(covariates: Array, data: Array | None = None) -> None:
    """Model II: Model I with hierarchical priors on the coefficients and the scales."""
    h = Horizon.from_data(covariates, data)
    mu, log_omega2 = level_and_common_scale()
    phi = pooled_coefficients()
    scale = pooled_scales(log_omega2)
    r = ar_path(h, covariates[: h.t_obs], mu, phi, dist.Normal(0.0, scale))
    observe(h, dist.Normal(r.mu, scale), r.y_future, dist.Normal(r.mu_future, scale))


rng_key, key_fit, key_tree = random.split(rng_key, 3)
mcmc_2, seconds_2 = fit_nuts(key_fit, model_2, growth, data_start(growth))
tree_2 = export(key_tree, model_2, mcmc_2)

pc = az.plot_trace_dist(
    tree_2,
    var_names=["log_omega2", "log_v_sigma", "phi_loc", "log_v_phi"],
    compact=True,
    figure_kwargs={"figsize": (12, 9)},
)
pc.viz["figure"].item().suptitle(
    fit_title("Model II", mcmc_2, seconds_2), fontsize=14, fontweight="bold", y=1.02
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-19-output-1.png)

The chains agree: $`\hat R`$ of $`1.008`$, a smallest bulk ESS of $`504`$ and an E-BFMI of $`0.65`$. There are $`4`$ divergent transitions in $`2{,}000`$ draws. Small numbers of them appear in most fits of Model II, and Model I has almost none, so they come from the two hierarchies that Model II adds. *Diagnostics and cost of the backtest fits* counts them for every fit of the experiment.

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

![](related_time_series_files/figure-html/_src-related_time_series-cell-20-output-1.png)

The estimated prior has the shape of the paper's Figure 3. At lag one the center stays near zero ($`m_1 = -0.01`$) and the spread narrows from $`0.20`$ to $`0.13`$. At lags two to six the center moves to $`0.12`$, $`0.16`$, $`0.09`$, $`0.08`$ and $`0.10`$, to the right of the Minnesota prior. At lags seven, nine and eleven the center is $`0.05`$, $`0.03`$ and $`0.02`$, and at lags eight and ten the two priors nearly coincide. At lag twelve the estimated spread of $`0.033`$ is twice the $`0.017`$ of the Minnesota prior.

Partial pooling moves the coefficients of each state from its own OLS estimate toward the common center. The scatter compares the posterior means of Models I and II with the OLS estimates at lags one and two. The panel titles give the slope of a least squares line through each set of points: a slope of one is no pooling and a slope of zero is complete pooling.

``` python
phi_means_2 = posterior_2["phi"].mean(("chain", "draw")).to_numpy()  # (12, states)

fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 5), layout="constrained")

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
        ylabel="posterior mean",
    )

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=4)
fig.suptitle(
    r"Partial pooling of $\phi_{j, l}$ across the 51 states", fontsize=16, fontweight="bold"
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-21-output-1.png)

Each point is a state. At lag one Model II shrinks more than Model I (slope $`0.79`$ against $`0.93`$), because its estimated spread of $`0.13`$ is tighter than the $`0.2`$ of the Minnesota prior. At lag two the center of Model II is $`0.12`$ and its slope is $`0.61`$ against $`0.83`$. The states far from the center move the most under Model II, and they move toward $`0.12`$. Model I changes the far states less, and it pulls most of them toward zero. Most of its estimates between $`0`$ and $`0.2`$ are above the OLS value.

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
    _, ax = plt.subplots(figsize=(10, 4))
    ax.hist(replicated, bins=30, color="C0", alpha=0.6, density=True, label="replicated panels")
    ax.hist(observed, bins=30, color="C1", alpha=0.6, density=True, label="observed panel")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=2))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set(
        title=f"{label}: share of standardized one-step errors beyond 4\n"
        + rf"observed ${100 * np.median(observed):.2f}\%$, "
        + rf"replicated ${100 * np.median(replicated):.2f}\%$",
        yticks=[],
    )


plot_tail_check(tree_2, "Model II")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-22-output-1.png)

The check fails. In the observed panel $`0.32\%`$ of the standardized errors are beyond four, and in the replicated panels $`0.01\%`$, as the Normal predicts. The two histograms do not touch. The next figure shows where the large errors are.

``` python
errors_2 = standardized_errors(tree_2, np.asarray(growth)).mean(axis=0)  # (time, state)
large_errors = np.abs(errors_2) > 4.0
per_state = pd.Series(large_errors.sum(axis=0), index=states).sort_values(ascending=False)
per_state = per_state[per_state > 0]

fig, ax = plt.subplots(figsize=(12, 4))
bars = ax.bar(per_state.index, per_state.to_numpy(), color="C0")
ax.bar_label(bars)
ax.set(
    title=f"Model II: {large_errors.sum()} months with a mean standardized error beyond 4, "
    + f"in {len(per_state)} states",
    ylabel="months",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-23-output-1.png)

The $`54`$ large errors are spread over $`31`$ states. West Virginia has $`4`$ and Louisiana $`1`$. Heavy tails are a property of the whole panel, not of two states. The next rung gives the innovations heavier tails.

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
prior_nu = 2.0 + jnp.exp(prior_nu_loc + prior_nu_sd * random.normal(key_z, (NUM_NU_DRAWS,)))
nu_quantiles = np.quantile(np.asarray(prior_nu), (0.025, 0.5, 0.975))

fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(np.clip(np.asarray(prior_nu), 2.0, 60.0), bins=60, color="C0")
ax.axvline(nu_quantiles[1], color="C3", lw=2, label=f"median {nu_quantiles[1]:.1f}")
ax.axvspan(
    nu_quantiles[0],
    nu_quantiles[2],
    color="C1",
    alpha=0.2,
    label=rf"$95\%$ between {nu_quantiles[0]:.1f} and {nu_quantiles[2]:.1f}",
)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title=r"Model III: implied prior on the degrees of freedom $\nu_j$",
    xlabel=r"$\nu_j$ (clipped at 60)",
    ylabel="draws",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-24-output-1.png)

The implied prior has a median of $`12`$ and puts $`95\%`$ of its mass between $`4.3`$ and $`44`$. Above $`30`$ a Student-t is close to a Normal, so the prior allows both near-Normal innovations and heavy tails, with its center on the Normal side.

The model function needs one numerical guard for $`\nu_j`$. JAX computes in float32 by default, and the log density of a Student-t loses precision for large $`\nu`$. We measure the loss before we write the model: the next cell evaluates the Student-t log density of the standardized panel in float32 with NumPyro and in float64 with SciPy, on a grid of $`\ln(\nu - 2)`$.

``` python
MAX_LOG_NU = 6.0  # cap on ln(nu - 2): nu <= 405
standardized = (growth - growth.mean(axis=0)) / growth.std(axis=0)  # (months, states)
log_nu_grid = np.arange(4.0, 11.5, 0.5)
float32_error = np.array(
    [
        float(dist.StudentT(2.0 + np.exp(log_nu), 0.0, 1.0).log_prob(standardized).sum())
        - stats.t.logpdf(np.asarray(standardized, dtype=np.float64), 2.0 + np.exp(log_nu)).sum()
        for log_nu in log_nu_grid
    ]
)  # nats, float32 minus float64
error_at = dict(zip(log_nu_grid.tolist(), float32_error.tolist(), strict=True))

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(log_nu_grid, float32_error, color="C2", marker="o")
ax.axhline(0.0, color="black", lw=0.5)
ax.axvline(MAX_LOG_NU, color="black", ls="--", label=r"cap on $\ln(\nu_j - 2)$")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title="float32 error of the Student-t log density of the panel: at most "
    + f"{np.abs(float32_error[log_nu_grid <= MAX_LOG_NU]).max():.2f} nats up to the cap,\n"
    + f"{error_at[8.0]:.0f} nats at 8 and {error_at[11.0]:.0f} nats at 11",
    xlabel=r"$\ln(\nu - 2)$",
    ylabel="float32 minus float64 (nats)",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-25-output-1.png)

Up to $`\ln(\nu - 2) = 6`$ the two values agree to $`0.13`$ nats over the $`17{,}697`$ observations. Above $`7`$ the error grows and changes sign: $`+19`$ nats at $`8`$, about $`-50`$ from $`9.5`$ to $`10.5`$ and $`+225`$ at $`11`$. A sampler follows the density that it is given, so a chain can stop at one of these false peaks. In trial fits with a cap of $`8`$, chains stopped at the cap.

`degrees_of_freedom` samples $`\nu_j`$ in non-centered form and caps $`\ln(\nu_j - 2)`$ at `MAX_LOG_NU = 6`, which is $`\nu_j \le 405`$. The prior has $`97.5\%`$ of its mass below $`44`$, so the cap does not bind for a state with heavy tails.

``` python
def degrees_of_freedom() -> Array:
    """Sample the degrees of freedom ``nu`` ``(states,)`` with a pooled prior on ``ln(nu - 2)``."""
    nu_loc = numpyro.sample("nu_loc", dist.Normal(jnp.log(10.0), 0.5))
    log_v_nu = numpyro.sample("log_v_nu", dist.Normal(jnp.log(0.5**2), 0.5))
    with numpyro.plate("state", num_states, dim=-1):
        log_nu_z = numpyro.sample("log_nu_minus_2_z", dist.Normal(0.0, 1.0))
    log_nu_minus_2 = jnp.minimum(nu_loc + jnp.exp(0.5 * log_v_nu) * log_nu_z, MAX_LOG_NU)
    return numpyro.deterministic("nu", 2.0 + jnp.exp(log_nu_minus_2))


def model_3(covariates: Array, data: Array | None = None) -> None:
    """Model III: Model II with Student-t innovations."""
    h = Horizon.from_data(covariates, data)
    mu, log_omega2 = level_and_common_scale()
    phi = pooled_coefficients()
    scale = pooled_scales(log_omega2)
    nu = degrees_of_freedom()
    r = ar_path(h, covariates[: h.t_obs], mu, phi, dist.StudentT(nu, 0.0, scale))
    observe(h, dist.StudentT(nu, r.mu, scale), r.y_future, dist.StudentT(nu, r.mu_future, scale))


rng_key, key_fit, key_tree = random.split(rng_key, 3)
mcmc_3, seconds_3 = fit_nuts(key_fit, model_3, growth, data_start(growth))
tree_3 = export(key_tree, model_3, mcmc_3)

pc = az.plot_trace_dist(
    tree_3,
    var_names=["nu_loc", "log_v_nu", "log_omega2"],
    compact=True,
    figure_kwargs={"figsize": (12, 7)},
)
pc.viz["figure"].item().suptitle(
    fit_title("Model III", mcmc_3, seconds_3), fontsize=14, fontweight="bold", y=1.02
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-26-output-1.png)

The chains agree: no divergent transition, $`\hat R`$ of $`1.006`$, a smallest bulk ESS of $`737`$ and an E-BFMI of $`0.77`$. The fit takes $`24`$ seconds. `nu_loc` is near $`0.89`$, a common $`\nu`$ of $`2 + e^{0.89} = 4.4`$, against the prior median of $`12`$. The common log variance falls from $`2.17`$ under Model II to $`1.56`$. The two values are not comparable, because the scale of a Student-t is not its standard deviation. The next figure shows the posterior of $`\nu_j`$ for every state.

``` python
pc = az.plot_forest(tree_3, var_names=["nu"], combined=True, figure_kwargs={"figsize": (8, 14)})
nu_means = tree_3["posterior"]["nu"].mean(("chain", "draw")).to_numpy()  # (states,)
pc.viz["figure"].item().suptitle(
    rf"Model III: posterior of $\nu_j$ by state, means from {nu_means.min():.1f} "
    + f"({states[nu_means.argmin()]}) to {nu_means.max():.1f} ({states[nu_means.argmax()]})",
    fontsize=14,
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-27-output-1.png)

The posterior means of $`\nu_j`$ run from $`2.5`$ (West Virginia) to $`8.0`$ (Vermont), all below the prior median of $`12`$. West Virginia and Louisiana are at the bottom with the narrowest intervals, because their spikes determine the tail. The paper's Figure 4 shows an estimated prior for $`\nu_j`$ with most of its mass between $`3`$ and $`7`$, which agrees with the range of most states here. The next figure repeats the tail check for Model III.

``` python
plot_tail_check(tree_3, "Model III")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-28-output-1.png)

With Student-t innovations the check passes: $`1.49\%`$ observed against $`1.45\%`$ replicated, and the histograms overlap. The share is larger than under Model II because the errors are now standardized by the Student-t scale, which is smaller than the standard deviation.

### The check that motivates Model IV: the forecast after Katrina

A Student-t innovation propagates. After a month like Louisiana's 2005m9, the model carries the shock into the next twelve one-step means through the AR coefficients. If the shock was a one-month event, these forecasts are wrong. We test this out of sample. We fit Model III on the data up to 2006m3 and forecast the next six months for Louisiana. At that origin the two Katrina months are six and five months back, inside the lag window.

- `forecast_from` fits a model on the first months of the panel and forecasts the next six.
- `forecast_error` is the mean absolute error of the mean forecast of one state over the six months.
- `plot_forecast_fans` draws the forecast bands of one state for several sets of draws, one panel each, with the realized growth.

``` python
KATRINA_MONTH = int(np.flatnonzero(dates == np.datetime64("2005-09-01"))[0])  # row of 2005m9
ORIGIN_2005M10 = KATRINA_MONTH + 2  # the training window ends with the two Katrina months
ORIGIN_2006M3 = KATRINA_MONTH + 7  # five more months: the rebound is in the window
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
    posterior = mcmc.get_samples()
    fan = forecast(key_forecast, model, posterior, train, growth[: origin + HORIZON])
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
        (line,) = ax.plot(
            date_num[window], growth[window, state], color="black", lw=1, label="observed"
        )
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

The check fails. The forecast of Model III is below the realized path in five of the six months. Its $`50\%`$ band is centered near $`-3`$ points for 2006m5 and 2006m6, where Louisiana grew by $`5.5`$ and $`3.9`$. The mean absolute error of the mean forecast is $`5.3`$ points.

Six months after the hurricane, the model still carries 2005m9 in the lag window as a shock to the growth process. The data show a one-time drop in the level of employment, after which growth is back at once. Model IV adds a component for an event of this kind.

## Model IV: additive outliers

Model IV adds a second kind of outlier, one that does not propagate. The observation becomes

``` math
y_{j,t} = \mu_j + u_{j,t} + o_{j,t}, \qquad o_{j,t} = \kappa_j \, \eta_{j,t}, \qquad \eta_{j,t} \sim \text{StudentT}(\nu^o),
```

where $`o_{j,t}`$ is the **additive outlier** of month $`t`$, $`\kappa_j`$ is the **outlier scale** of state $`j`$ and $`\nu^o`$ is the degrees of freedom of the outlier distribution. The AR recursion runs on $`y_{j,t} - o_{j,t}`$, so an outlier moves one month and never enters the lag window. The prior of the scale is

``` math
\{\ln \kappa_j^2\}_j \sim \text{HN}\!\left(\ln \omega^2 + \ln 0.1^2, \; 0.5^2 + 0.5^2, \; \ln 0.3^2, \; 0.5^2\right).
```

The prior median of $`\kappa_j`$ is a tenth of the common scale, about $`0.3`$ points. In most months the component is a small noise, and the tails of $`\eta_{j,t}`$ produce the rare large value. The paper centers both $`\ln \kappa_j^2`$ and $`\ln \sigma_j^2`$ on $`\ln \omega^2`$ with a variance of $`0.5^2`$ each. We absorbed the center of $`\ln \sigma_j^2`$ into $`\ln \omega^2`$, so the two variances add up here.

We fix $`\nu^o = 4`$, the paper's prior median, where the paper estimates one $`\nu^o_j`$ per state. This removes a hierarchy whose hyperparameters are tied to the tails of all $`17{,}697`$ latent values $`\eta_{j,t}`$ at once.

Before the fit we draw the outlier size from its prior, with $`\ln \omega^2`$ at the posterior mean of Model II.

``` python
NUM_OUTLIER_DRAWS = 200_000
rng_key, key_prior = random.split(rng_key)
key_m, key_v, key_z, key_eta = random.split(key_prior, 4)
log_omega2_mean = float(posterior_2["log_omega2"].mean())
prior_kappa_loc = (
    log_omega2_mean + jnp.log(0.1**2) + jnp.sqrt(0.5) * random.normal(key_m, (NUM_OUTLIER_DRAWS,))
)
prior_kappa_sd = jnp.exp(
    0.5 * (jnp.log(0.3**2) + 0.5 * random.normal(key_v, (NUM_OUTLIER_DRAWS,)))
)
prior_kappa = jnp.exp(
    0.5 * (prior_kappa_loc + prior_kappa_sd * random.normal(key_z, (NUM_OUTLIER_DRAWS,)))
)
prior_outlier = np.abs(np.asarray(prior_kappa * random.t(key_eta, 4.0, (NUM_OUTLIER_DRAWS,))))
# The exact tail of the Student-t given kappa, averaged over the prior draws of kappa.
exceed = {
    size: float(2.0 * stats.t.sf(size / np.asarray(prior_kappa), 4.0).mean())
    for size in (1.0, 5.0, 10.0)
}

fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(np.log10(prior_outlier + 1e-6), bins=60, color="C1")
ax.set(
    title=r"Model IV: prior of the outlier size $|o_{j,t}|$, median of $\kappa_j$ "
    + f"{float(jnp.median(prior_kappa)):.2f} points\n"
    + rf"beyond 1 point: ${100 * exceed[1.0]:.1f}\%$, beyond 5: ${100 * exceed[5.0]:.3f}\%$, "
    + rf"beyond 10: ${100 * exceed[10.0]:.4f}\%$ of the months "
    + f"({exceed[10.0] * num_months * num_states:.1f} of {num_months * num_states:,})",
    xlabel=r"$\log_{10} |o_{j,t}|$ (percentage points)",
    ylabel="draws",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-30-output-1.png)

The prior makes the outlier a small noise in almost every month: $`4.5\%`$ of the months have an outlier beyond one point, $`0.022\%`$ beyond five points and $`0.0015\%`$ beyond ten, which is $`0.3`$ months of the panel. An outlier of $`-82`$ points is far in the tail of this prior.

### Two explanations of a large shock

A month like Louisiana's 2005m9 has two explanations under Model IV: a large innovation that propagates, or a large additive outlier that does not. Each is a mode of the posterior. A split of the shock between the two components is unlikely under both priors, so the two modes are far apart.

The prior median of $`\eta_{j,t}`$ is zero, so the default start puts every chain in the innovation mode. `outlier_start` builds a second start. For the months whose growth is more than $`20`$ points from the median of the state, it sets $`\eta_{j,t}`$ to that deviation divided by $`0.3`$, the prior median of $`\kappa_j`$, and to zero elsewhere.

We fit Model IV on the window up to 2006m3 from both starts and repeat the forecast of the last section. The panel titles give the share of the draws that keep 2005m9 as an outlier of more than $`40`$ points. We also run the three fits at the 2005m10 origin, where the training window ends with the two Katrina months and the rebound is not in the data yet. Their errors are in the figure title.

``` python
def additive_outliers(h: Horizon, log_omega2: Array) -> Array:
    """Sample the additive outliers ``(duration, states)`` over the sample and the horizon."""
    kappa_loc = numpyro.sample(
        "kappa_loc", dist.Normal(log_omega2 + jnp.log(0.1**2), jnp.sqrt(0.5**2 + 0.5**2))
    )
    log_v_kappa = numpyro.sample("log_v_kappa", dist.Normal(jnp.log(0.3**2), 0.5))
    with numpyro.plate("state", num_states, dim=-1):
        log_kappa2_z = numpyro.sample("log_kappa2_z", dist.Normal(0.0, 1.0))
        # One value per month, with a separate site over the horizon.
        eta = innovations(h, "outlier_eta", dist.StudentT(4.0, 0.0, 1.0))  # (duration, states)
    kappa = numpyro.deterministic(
        "kappa", jnp.exp(0.5 * (kappa_loc + jnp.exp(0.5 * log_v_kappa) * log_kappa2_z))
    )  # (states,)
    numpyro.deterministic("outlier", kappa * eta[: h.t_obs])
    return kappa * eta


def model_4(covariates: Array, data: Array | None = None) -> None:
    """Model IV: Model III with additive outliers."""
    h = Horizon.from_data(covariates, data)
    mu, log_omega2 = level_and_common_scale()
    phi = pooled_coefficients()
    scale = pooled_scales(log_omega2)
    nu = degrees_of_freedom()
    outlier = additive_outliers(h, log_omega2)
    past, future = outlier[: h.t_obs], outlier[h.t_obs :]
    # The recursion runs on the series without its outliers.
    r = ar_path(h, covariates[: h.t_obs] - past, mu, phi, dist.StudentT(nu, 0.0, scale))
    observe(
        h,
        dist.StudentT(nu, r.mu + past, scale),
        r.y_future + future,
        dist.StudentT(nu, r.mu_future + future, scale),
    )


def outlier_start(y: Array, threshold: float = 20.0, scale: float = 0.3) -> dict[str, Array]:
    """Extend `data_start` with a start of ``outlier_eta`` at the large deviations of ``y``."""
    deviation = y - jnp.median(y, axis=0)  # (months, states)
    eta = jnp.where(jnp.abs(deviation) > threshold, deviation / scale, 0.0)
    return {**data_start(y), "outlier_eta": eta}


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

- From the prior median, no draw has an outlier in 2005m9. The chains explain the hurricane as an innovation, and the forecast is the forecast of Model III, with a mean absolute error of $`5.4`$ points against $`5.3`$.
- From the outlier start, every draw keeps the outlier. The forecast is at the level of the months since the rebound, and the error falls to $`3.1`$ points.

At the 2005m10 origin the three errors are $`21.6`$, $`21.7`$ and $`20.9`$ points. The outlier start does not help there, and all three forecasts carry the shock forward. Model IV improves the forecast after a shock only when the months after the shock are in the data.

We use the outlier start for every fit of Models IV and V. In the backtest it is computed on the training window.

``` python
rng_key, key_fit, key_tree = random.split(rng_key, 3)
mcmc_4, seconds_4 = fit_nuts(key_fit, model_4, growth, outlier_start(growth))
tree_4 = export(key_tree, model_4, mcmc_4)

pc = az.plot_trace_dist(
    tree_4,
    var_names=["kappa_loc", "log_v_kappa", "nu_loc", "log_omega2"],
    compact=True,
    figure_kwargs={"figsize": (12, 9)},
)
pc.viz["figure"].item().suptitle(
    fit_title("Model IV", mcmc_4, seconds_4), fontsize=14, fontweight="bold", y=1.02
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-32-output-1.png)

Model IV takes $`106`$ seconds, more than four times Model III, because it has $`17{,}697`$ more latent values. It has no divergent transition. `log_v_kappa`, `nu_loc` and `log_omega2` agree across the chains, and `nu_loc` and `log_omega2` are where Model III put them.

The exception is `kappa_loc`, the common level of the outlier scales: $`\hat R`$ of $`1.14`$ and a bulk ESS of $`20`$ in $`2{,}000`$ draws. Its posterior covers $`-4.5`$ to $`-2`$, close to its prior, which is centered at $`\ln \omega^2 + \ln 0.1^2 \approx -3.1`$ with a standard deviation of $`0.71`$. In an ordinary month the outlier is a noise of about $`e^{-3/2} \approx 0.2`$ points next to an innovation of about $`2`$ points. The data hold little information on its scale, and the chains move slowly along this direction. The outlier noise is small next to the innovation, so the parameter has little effect on a forecast. *Diagnostics and cost of the backtest fits* checks the location of the forecast, without the outlier.

The next figure shows the posterior of the outlier component for Louisiana around Hurricane Katrina and for West Virginia over the last decade of the sample.

``` python
posterior_4 = tree_4["posterior"].dataset
outlier_mean = posterior_4["outlier"].mean(("chain", "draw")).to_numpy()  # (months, states)
num_started = int((outlier_start(growth)["outlier_eta"] != 0.0).sum())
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
        lw=1,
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

In Louisiana the component takes the Katrina months and nothing else. Three chains put $`-85`$ points in 2005m9 and $`-37`$ in 2005m10, against observed rates of $`-81.8`$ and $`-34.4`$. The second chain puts $`-113`$ points in 2005m9 and nothing in 2005m10. The four chains agree that 2005m9 is an additive outlier and disagree on how the two months share it, so the posterior of these two values is a mix of two modes. The wide $`94\%`$ band of 2005m9 comes from the second chain.

Of the $`30`$ months that start as outliers, $`2`$ keep a posterior mean beyond $`5`$ points: the two Katrina months. The other $`28`$ return to zero during warmup, so the start does not force an outlier on a month.

In West Virginia the component stays within about $`\pm 1`$ point at every election spike. A spike of $`25`$ points is about $`100`$ outlier scales, and the Student-t innovations of the state explain it at a lower cost. An additive outlier is also the wrong component for these spikes. They are a one-month change in the *level* of employment, which appears in the growth rate as a spike and its reversal. An additive outlier in the growth rate models one month.

### The check that motivates Model V: coverage over time

Models I to IV have one innovation scale per state for the whole sample, and the rolling standard deviations of the *Data* section moved by a factor of two or more. The check is the **coverage of the one-step 90-10 interval over time**: for every month, the share of the 51 states whose growth is inside the $`0.10`$ to $`0.90`$ quantiles of the one-step predictive, averaged over 24 months. A model with the right scale at every date covers $`80\%`$ everywhere. The bands come from replicated panels scored against the same quantiles.

``` python
INTERVAL_LEVEL = 0.8  # the 90-10 interval
NUM_REPLICATES = 200


def rolling_coverage(tree: xr.DataTree, y: np.ndarray) -> np.ndarray:
    """Compute the rolling share of ``y`` ``(..., time, state)`` inside the one-step interval."""
    draws = stack_draws(tree["posterior_predictive"]["obs"])  # (sample, time, state)
    lower, upper = np.quantile(draws, (0.1, 0.9), axis=0)  # (time, state) each
    inside = ((y >= lower) & (y <= upper)).mean(axis=-1)  # (..., time)
    return np.lib.stride_tricks.sliding_window_view(inside, ROLLING, axis=-1).mean(axis=-1)


def coverage_check(tree: xr.DataTree) -> tuple[np.ndarray, np.ndarray]:
    """Compute the rolling coverage of the observed panel ``(windows,)`` and of replicates."""
    replicates = stack_draws(tree["posterior_predictive"]["obs"])
    step = max(1, replicates.shape[0] // NUM_REPLICATES)
    return rolling_coverage(tree, np.asarray(growth)), rolling_coverage(tree, replicates[::step])


def plot_coverage(tree: xr.DataTree, label: str) -> None:
    """Observed rolling coverage against the HDI bands of the replicated panels."""
    observed, replicated = coverage_check(tree)
    pc, band_handles = plot_bands(
        replicated[:, :, None], date_num[ROLLING - 1 :], ["coverage"], label="replicated panels "
    )
    ax = pc.viz["figure"].item().axes[0]
    (observed_line,) = ax.plot(
        date_num[ROLLING - 1 :], observed, color="C1", lw=1.5, label="observed panel"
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

On average the interval of Model IV has the right width: the mean of the rolling coverage is $`81\%`$. At most dates the width is wrong. The observed coverage falls to $`61\%`$ in the 24 months to 2010m9, a window that contains 2009, and rises to $`92\%`$ in the 24 months to 2018m12. The replicated band stays within about $`78\%`$ to $`82\%`$. One scale per state is too small for 2009 and too large for the 2010s. The next rung lets the scale move.

## Model V: stochastic volatility

Model V lets the innovation scale of every state move over time, with a log variance that follows a random walk. The paper does not sample the random walk month by month. It uses a **low-frequency representation**. The covariance matrix of a demeaned random walk of $`T`$ steps with unit innovation variance has the eigenvectors and eigenvalues

``` math
\psi_l(t) = \sqrt{2 / T} \, \cos\!\left(\pi l (t - \tfrac{1}{2}) / T\right), \qquad \lambda_l = \frac{1}{4 \sin^2(\pi l / 2T)},
```

which are cosines with $`l`$ half periods over the sample and eigenvalues that fall like $`1 / l^2`$. The first $`q`$ of them approximate the random walk. With $`\varphi_l = \lambda_l^{1/2} \psi_l`$ the model is

``` math
\ln \sigma^2_{j,t} = \ln \sigma_j^2 + \sum_{l=1}^{q} \varphi_{l}(t) \, \xi_{j,l}, \qquad q = \lfloor T / 36 \rfloor,
```

with priors

``` math
\xi_{j,l} \mid m_{\xi_l}, v_\xi \sim \text{Normal}(m_{\xi_l}, v_\xi), \qquad m_{\xi_l} \sim \text{Normal}(0, 0.01^2), \qquad \ln v_\xi \sim \text{Normal}(\ln 0.01^2, 0.5^2).
```

- $`q = \lfloor T / 36 \rfloor`$ keeps the components with periods above six years, so the volatility moves at the frequency of business cycles. With $`T = 359`$ months, $`q = 9`$.
- $`m_{\xi_l}`$ is shared by all states. The sum $`\sum_l \varphi_l(t) \, m_{\xi_l}`$ is the **common volatility path** of the paper's Figure 5.
- $`v_\xi`$ is the variance of the departures of a state from the common path. Its prior median corresponds to a step of $`0.01`$ per month in the underlying random walk.

Over the forecast horizon the log variance continues as a random walk with step variance $`v_\xi`$ from its last in-sample value. `low_frequency_basis` computes the columns $`\varphi_l`$, and the next figure shows the prior of the ratio $`\sigma_{j,t} / \sigma_j`$ of one state at every date.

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
    return jnp.asarray(cosines * root_eigenvalues, dtype=jnp.float32)


NUM_RATIO_DRAWS = 5_000
num_terms_full = (num_months + LAGS) // 36  # the paper counts T from 1990m2
basis_full = np.asarray(low_frequency_basis(num_months, num_terms_full))  # (months, 9)
rng_key, key_prior = random.split(rng_key)
key_m, key_v, key_z = random.split(key_prior, 3)
prior_m_xi = 0.01 * random.normal(key_m, (NUM_RATIO_DRAWS, num_terms_full))  # the common part
prior_v_xi = jnp.exp(jnp.log(0.01**2) + 0.5 * random.normal(key_v, (NUM_RATIO_DRAWS, 1)))
prior_xi = prior_m_xi + jnp.sqrt(prior_v_xi) * random.normal(
    key_z, (NUM_RATIO_DRAWS, num_terms_full)
)  # (draws, 9): xi_{j, l} of one state
prior_ratio = np.exp(0.5 * np.asarray(prior_xi @ basis_full.T))  # (draws, months)
ratio_low, ratio_high = np.quantile(prior_ratio[:, -1], (0.03, 0.97))

pc, band_handles = plot_bands(prior_ratio[:, :, None], date_num, ["ratio"], label="prior ")
ax = pc.viz["figure"].item().axes[0]
ax.axhline(1.0, color="black", lw=0.5)
ax.legend(handles=band_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    title=r"Model V: prior of the volatility ratio $\sigma_{j,t} / \sigma_j$, "
    + rf"$94\%$ of the draws between {ratio_low:.2f} and {ratio_high:.2f} in 2019m12",
    ylabel="ratio",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-35-output-1.png)

The prior lets the scale of a state drift by about $`15\%`$ at the ends of the sample and by about $`7\%`$ in the middle, where the demeaned basis functions are small. The rolling standard deviations of the *Data* section moved by a factor of two, so this prior is tight for these data.

``` python
def stochastic_volatility(h: Horizon, scale: Array) -> tuple[Array, Array]:
    """Scale of every month ``(t_obs, states)`` and of every horizon month ``(future, states)``.

    ``scale`` ``(states,)`` is the level around which the scale of each state moves.
    """
    num_terms = max(1, (h.t_obs + LAGS) // 36)
    basis = low_frequency_basis(h.t_obs, num_terms)  # (t_obs, q)
    xi_loc = numpyro.sample("xi_loc", dist.Normal(0.0, 0.01).expand([num_terms]).to_event(1))
    log_v_xi = numpyro.sample("log_v_xi", dist.Normal(jnp.log(0.01**2), 0.5))
    with numpyro.plate("term", num_terms, dim=-2), numpyro.plate("state", num_states, dim=-1):
        xi_z = numpyro.sample("xi_z", dist.Normal(0.0, 1.0))
    xi = xi_loc[:, None] + jnp.exp(0.5 * log_v_xi) * xi_z  # (q, states)
    log_ratio2 = basis @ xi  # (t_obs, states): ln(sigma_{j,t}^2 / sigma_j^2)
    if h.future == 0:
        return scale * jnp.exp(0.5 * log_ratio2), scale
    # Over the horizon the log variance continues as a random walk with step variance v_xi.
    with (
        numpyro.plate("time_future", h.future, dim=-2),
        numpyro.plate("state", num_states, dim=-1),
    ):
        step = numpyro.sample("log_var_z_future", dist.Normal(0.0, 1.0))
    log_ratio2_future = log_ratio2[-1] + jnp.exp(0.5 * log_v_xi) * jnp.cumsum(step, axis=0)
    return scale * jnp.exp(0.5 * log_ratio2), scale * jnp.exp(0.5 * log_ratio2_future)


def model_5(covariates: Array, data: Array | None = None) -> None:
    """Model V: Model IV with a low-frequency stochastic volatility."""
    h = Horizon.from_data(covariates, data)
    mu, log_omega2 = level_and_common_scale()
    phi = pooled_coefficients()
    scale, scale_future = stochastic_volatility(h, pooled_scales(log_omega2))
    nu = degrees_of_freedom()
    outlier = additive_outliers(h, log_omega2)
    past, future = outlier[: h.t_obs], outlier[h.t_obs :]
    r = ar_path(h, covariates[: h.t_obs] - past, mu, phi, dist.StudentT(nu, 0.0, scale_future))
    observe(
        h,
        dist.StudentT(nu, r.mu + past, scale),
        r.y_future + future,
        dist.StudentT(nu, r.mu_future + future, scale_future),
    )


rng_key, key_fit, key_tree = random.split(rng_key, 3)
mcmc_5, seconds_5 = fit_nuts(key_fit, model_5, growth, outlier_start(growth))
tree_5 = export(key_tree, model_5, mcmc_5)

pc = az.plot_trace_dist(
    tree_5,
    var_names=["log_v_xi", "xi_loc", "kappa_loc", "nu_loc"],
    compact=True,
    figure_kwargs={"figsize": (12, 9)},
)
pc.viz["figure"].item().suptitle(
    fit_title("Model V", mcmc_5, seconds_5), fontsize=14, fontweight="bold", y=1.02
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-36-output-1.png)

Model V takes $`115`$ seconds and has no divergent transition. `kappa_loc` mixes worse than in Model IV: one chain stays near $`-3.0`$ and the other three near $`-2.4`$, with $`\hat R`$ of $`1.37`$ and a bulk ESS of $`9`$. The reading of the last section applies: the data hold little information on this parameter. The other three hyperparameters agree across the chains.

The data move the volatility hyperparameters far from their priors:

- `log_v_xi` is near $`-6.9`$, against a prior center of $`\ln 0.01^2 = -9.2`$. The departures of a state from the common path are about three times as large as the prior median.
- The nine centers `xi_loc` are between $`-0.05`$ and $`0.06`$, up to six prior standard deviations from zero.
- `nu_loc` rises from $`0.89`$ to $`1.24`$, a common $`\nu`$ of $`5.5`$ against $`4.4`$. Part of what Model III read as heavy tails is a scale that changes over time.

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

The common path starts at $`1.13`$ in 1991, falls to $`0.96`$ in 2005, peaks at $`1.14`$ in 2009m5 and falls to $`0.79`$ at the end of the sample. The paper's Figure 5 also peaks in 2009 to 2010. It differs in two periods: its lowest values are in the late 1990s, where the path here is above one, and it rises again after 2015. The rolling standard deviations of the *Data* section end the sample well below their values of 2009 to 2010 in the four smooth states, which agrees with the end of the path here.

The next figure repeats the coverage check for Model V.

``` python
plot_coverage(tree_5, "Model V")
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-38-output-1.png)

The time-varying scale removes part of the failure. The lowest coverage rises from $`61\%`$ to $`66\%`$, still in the window to 2010m9, and the highest falls from $`92\%`$ to $`88\%`$. In the 2010s the observed line is closer to the replicated band, because the common path lowers the scale there. The collapse of 2009 remains: nine cosines with periods above six years cannot follow a change that takes a few months.

### The checks across the ladder

The next figure shows three statistics for every rung, observed against replicated:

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
RUNG_COLORS = {"0": "C5", "I": "C0", "II": "C1", "III": "C2", "IV": "C3", "V": "C4"}
CI_TAILS = ((1.0 - CI_PROB) / 2.0, (1.0 + CI_PROB) / 2.0)  # the central 94% interval
CHECKS = {
    "share of errors beyond 4": (partial(check_statistic, statistic=tail_share), "{:.2%}"),
    "lowest 24-month coverage of the 90-10 interval": (lowest_coverage, "{:.0%}"),
    "signed error after the 20 largest shocks": (
        partial(check_statistic, statistic=reversal),
        "{:.2f}",
    ),
}

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(16, 5), layout="constrained")

for ax, (name, (check, fmt)) in zip(axes, CHECKS.items(), strict=True):
    for position, (rung, tree) in enumerate(TREES.items()):
        observed, replicated = check(tree)
        low, high = np.quantile(replicated, CI_TAILS)
        center = np.median(replicated)
        ax.errorbar(
            position,
            center,
            yerr=[[center - low], [high - center]],
            fmt="o",
            color=RUNG_COLORS[rung],
            capsize=5,
        )
        ax.plot(position, np.median(observed), marker="x", markersize=12, color="black")
        ax.annotate(
            fmt.format(float(np.median(observed))),
            (position, float(np.median(observed))),
            xytext=(8, -4),
            textcoords="offset points",
        )

    ax.set(title=name, xticks=range(len(TREES)), xticklabels=[f"Model {rung}" for rung in TREES])

axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=2))
axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
axes[1].axhline(INTERVAL_LEVEL, color="black", lw=0.5)
axes[2].axhline(0.0, color="black", lw=0.5)
handles = [
    axes[0].plot([], [], marker="o", color="C7", linestyle="none")[0],
    axes[0].plot([], [], marker="x", markersize=12, color="black", linestyle="none")[0],
]
fig.legend(
    handles,
    [r"replicated: median and $94\%$ interval", "observed"],
    loc="outside lower center",
    ncols=2,
)
fig.suptitle("Posterior predictive checks across the ladder", fontsize=16, fontweight="bold");
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-39-output-1.png)

- **Tails.** Models I and II fail, with $`0.33\%`$ and $`0.32\%`$ observed against $`0.01\%`$ replicated. Models III to V pass: $`1.49\%`$, $`1.50\%`$ and $`0.99\%`$ observed, each inside its replicated interval.
- **Coverage.** No rung passes. The lowest 24-month coverage is $`65\%`$, $`64\%`$, $`59\%`$, $`61\%`$ and $`66\%`$ for Models I to V, against $`77\%`$ replicated. Models III and IV fall lowest, and the volatility of Model V brings the statistic back to where Model I began.
- **Reversal.** Every rung fails. The observed statistic is between $`-1.1`$ and $`-3.3`$, and the replicated one is within $`\pm 0.7`$ of zero. After one of the twenty largest errors, the next error has the opposite sign: the series moves back. This is the signature of a one-month change in the level of employment, like the election spikes of West Virginia, which the next month undoes. Neither kind of outlier produces it. After a large innovation the model expects the next month near $`\phi_{j,1}`$ times the shock, and after an additive outlier it expects an ordinary month. A level outlier would be the component for it, and no rung has one.

## Pseudo-out-of-sample forecasts

The five Bayesian rungs now run the experiment of *The forecasting task* at the 19 origins. `make_forecast_fn` builds the `forecast_fn` of [`backtest`](../../reference/evaluate.backtest.md) for one rung. On every training window it

- fits the rung with four chains of $`1{,}000`$ warmup iterations and $`250`$ draws, from the start computed on that window,
- draws the six-month forecast with `Predictive`, together with the location and the scale of the one-step predictive of each draw,
- stores a `Fold` record with the diagnostics of the fit.

[backtest](../../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) passes the same key to every window, so `forecast_fn` folds the window length into the key. Without this, an unlucky start would repeat in every fold.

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
            return_sites.append("outlier_eta_future")
        draws = Predictive(model, posterior, return_sites=return_sites, parallel=True)(
            key_forecast, full_covariates, train_data
        )
        loc = np.asarray(draws["forecast_loc"][:, 0])  # (samples, states): the first month
        # The location of Models IV and V contains next month's outlier, a fresh draw that is
        # noise across the chains. The R-hat of the forecast is computed without it.
        center = loc
        if "kappa" in posterior:
            center = loc - np.asarray(posterior["kappa"] * draws["outlier_eta_future"][:, 0])
        r_hat = az.rhat(hyperparameters(mcmc)).max()
        site = max(r_hat.data_vars, key=lambda name: float(r_hat[name]))
        outlier_r_hat, outlier_site = np.nan, ""
        if "outlier" in posterior:
            # NumPyro's split R-hat is vectorized over the (months, states) values.
            values = numpyro.diagnostics.split_gelman_rubin(
                np.asarray(mcmc.get_samples(group_by_chain=True)["outlier"])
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

The first result is the paper's Tables 2 and 3: every loss at every horizon, pooled over the 19 origins and the 51 states, relative to Model 0. A relative loss is a ratio of two averages over a small number of origins, so each ratio gets a **bootstrap band over origins**: we resample the 19 origins with replacement $`1{,}000`$ times and recompute the ratio. The bootstrap treats the origins as independent, which is reasonable because no two windows share a forecast month. It keeps the 51 states of an origin together, because their errors are correlated.

`origin_losses` scores each origin on its own with the `by` argument of the package metrics, and `relative_losses` does the resampling. The paper's values are the hollow markers.

``` python
QUANTILES = (0.05, 0.10, 0.25, 0.75, 0.90, 0.95)
LOSSES: dict[str, Callable[..., Array]] = {
    "RMSE": eval_rmse,
    **{f"quantile {q:.2f}": partial(eval_pinball, quantile=q) for q in QUANTILES},
    "90-10 interval": partial(eval_interval_score, alpha=INTERVAL_LEVEL),
    "CRPS": eval_crps,
}
NUM_BOOTSTRAP = 1_000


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
    model: dict[str, np.ndarray], benchmark: dict[str, np.ndarray], resample: np.ndarray
) -> dict[str, np.ndarray]:
    """Relative loss of ``model`` per horizon: rows point, lower and upper band, ``(3, 3)``."""
    every_origin = np.arange(resample.shape[1])
    relative = {}

    for name in LOSSES:
        point = pooled(name, model[name], every_origin) / pooled(
            name, benchmark[name], every_origin
        )
        ratios = pooled(name, model[name], resample) / pooled(name, benchmark[name], resample)
        relative[name] = np.stack([point, *np.quantile(ratios, CI_TAILS, axis=0)])

    return relative


rng_key, key_bootstrap = random.split(rng_key)
resample = np.asarray(
    random.randint(key_bootstrap, (NUM_BOOTSTRAP, len(origins)), 0, len(origins))
)  # (1000, 19): origins drawn with replacement
per_origin_losses = {label: origin_losses(results) for label, results in backtest_results.items()}
relative = {
    label: relative_losses(per_origin_losses[label], per_origin_losses["0"], resample)
    for label in LADDER
}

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

fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(14, 14), sharex=True, layout="constrained")
positions = np.arange(len(LOSSES))
width = 0.15

for ax, (column, h) in zip(axes, enumerate(HORIZONS), strict=True):
    for offset, label in enumerate(LADDER):
        point, low, high = np.stack([relative[label][name][:, column] for name in LOSSES], axis=1)
        x = positions + (offset - 2) * width
        ax.errorbar(
            x,
            point,
            yerr=[point - low, high - point],
            fmt="o",
            color=RUNG_COLORS[label],
            capsize=3,
            label=f"Model {label}",
        )
        ax.plot(
            x[: len(PAPER_RELATIVE[h][label])],  # the paper has no CRPS
            PAPER_RELATIVE[h][label],
            marker="o",
            markerfacecolor="none",
            markeredgecolor=RUNG_COLORS[label],
            linestyle="none",
            markersize=9,
        )

    ax.axhline(1.0, color="black", lw=1)
    ax.set(
        title=f"h = {h}",
        ylabel="loss relative to Model 0",
        xticks=positions,
        xticklabels=list(LOSSES),
    )

axes[0].plot(
    [],
    [],
    marker="o",
    markerfacecolor="none",
    markeredgecolor="black",
    linestyle="none",
    markersize=9,
    label="paper, Tables 2 and 3",
)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=6)
fig.suptitle(
    r"Pooled losses relative to Model 0 at 19 origins, with $94\%$ bootstrap bands",
    fontsize=16,
    fontweight="bold",
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-41-output-1.png)

- **One month ahead.** Every rung beats Model 0 on every loss, except Model I in the upper quantiles. The relative RMSE is $`0.94`$ to $`0.96`$ with bands below one, and the paper's $`0.96`$ to $`0.98`$ are inside the bands.
- **Model I against the hierarchies.** At $`h = 3`$ and $`h = 6`$ Model I has a relative RMSE of $`1.03`$ and $`1.06`$, with bands that contain one. Models II to V are at $`0.98`$ and $`0.99`$. The paper has the same order: $`1.00`$ and $`1.02`$ for Model I, $`0.95`$ to $`0.96`$ for the others. For the RMSE, the step from Model I to Model II is the largest of the ladder at these horizons.
- **Tails.** Models III and IV lower the losses of Model II by up to $`0.06`$ at $`h = 1`$, most in the upper quantiles. At $`h = 6`$ they lower them by at most $`0.03`$, and at the $`0.95`$ quantile their loss is up to $`0.01`$ higher. Model IV is within $`0.01`$ of Model III in every cell.
- **Volatility.** Model V gains in the upper quantiles. Its losses at the $`0.90`$ and $`0.95`$ quantiles are $`0.89`$ at $`h = 1`$ and $`0.92`$ to $`0.93`$ at $`h = 3`$ and $`h = 6`$, with bands below one. The paper reports $`0.88`$ to $`0.92`$ in these cells. In the lower quantiles Model V is no better than Models III and IV.
- **Where the paper gains more.** The paper's losses of Models II to V at the $`0.05`$ and $`0.10`$ quantiles at $`h = 6`$ are $`0.88`$ to $`0.94`$, below our bands. Its RMSE of $`0.95`$ at $`h = 3`$ for the same models is just below our bands, which start near $`0.955`$.

The table has the point values, in the layout of the paper's Tables 2 and 3.

``` python
pd.DataFrame(
    {
        f"Model {label}": np.concatenate([relative[label][name][0] for name in LOSSES])
        for label in LADDER
    },
    index=pd.MultiIndex.from_product(
        [list(LOSSES), [f"h = {h}" for h in HORIZONS]], names=["loss", "horizon"]
    ),
).round(3)
```

|                |         | Model I | Model II | Model III | Model IV | Model V |
|----------------|---------|---------|----------|-----------|----------|---------|
| loss           | horizon |         |          |           |          |         |
| RMSE           | h = 1   | 0.958   | 0.954    | 0.941     | 0.944    | 0.942   |
|                | h = 3   | 1.031   | 0.981    | 0.979     | 0.979    | 0.977   |
|                | h = 6   | 1.063   | 0.992    | 0.990     | 0.991    | 0.988   |
| quantile 0.05  | h = 1   | 0.945   | 0.965    | 0.957     | 0.965    | 0.986   |
|                | h = 3   | 1.059   | 0.980    | 0.959     | 0.968    | 0.995   |
|                | h = 6   | 1.106   | 0.983    | 0.953     | 0.954    | 0.985   |
| quantile 0.10  | h = 1   | 0.946   | 0.970    | 0.958     | 0.963    | 0.994   |
|                | h = 3   | 1.045   | 0.991    | 0.976     | 0.978    | 0.985   |
|                | h = 6   | 1.095   | 1.005    | 0.980     | 0.982    | 0.985   |
| quantile 0.25  | h = 1   | 0.950   | 0.962    | 0.953     | 0.959    | 0.967   |
|                | h = 3   | 1.016   | 0.980    | 0.968     | 0.970    | 0.973   |
|                | h = 6   | 1.069   | 1.009    | 0.990     | 0.995    | 0.994   |
| quantile 0.75  | h = 1   | 1.004   | 0.978    | 0.925     | 0.929    | 0.911   |
|                | h = 3   | 1.024   | 0.991    | 0.970     | 0.969    | 0.942   |
|                | h = 6   | 1.027   | 1.001    | 0.994     | 0.995    | 0.956   |
| quantile 0.90  | h = 1   | 1.016   | 0.979    | 0.921     | 0.925    | 0.886   |
|                | h = 3   | 1.052   | 0.999    | 0.978     | 0.977    | 0.930   |
|                | h = 6   | 1.036   | 1.000    | 0.994     | 1.001    | 0.930   |
| quantile 0.95  | h = 1   | 1.012   | 0.972    | 0.944     | 0.949    | 0.888   |
|                | h = 3   | 1.066   | 1.002    | 0.994     | 0.994    | 0.931   |
|                | h = 6   | 1.040   | 0.999    | 1.004     | 1.010    | 0.923   |
| 90-10 interval | h = 1   | 0.981   | 0.974    | 0.940     | 0.944    | 0.940   |
|                | h = 3   | 1.048   | 0.994    | 0.977     | 0.977    | 0.961   |
|                | h = 6   | 1.073   | 1.003    | 0.985     | 0.989    | 0.965   |
| CRPS           | h = 1   | 0.973   | 0.966    | 0.942     | 0.947    | 0.943   |
|                | h = 3   | 1.021   | 0.984    | 0.973     | 0.973    | 0.965   |
|                | h = 6   | 1.050   | 1.000    | 0.988     | 0.990    | 0.977   |

The CRPS, which the paper does not report, summarizes the quantile losses of a rung in one number. It is $`0.94`$ to $`0.97`$ at $`h = 1`$ and $`0.98`$ to $`1.05`$ at $`h = 6`$, and Model V has the lowest value at $`h = 3`$ and $`h = 6`$.

The pooled RMSE weights each state by the size of its squared errors, so a few states can decide it. The left panel is the paper's Figure 2 at $`h = 3`$: the RMSE of each state relative to Model 0 for that state. The right panel shows how much one state matters: the pooled relative RMSE with and without Louisiana.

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
other_states = np.delete(every_state, louisiana)
# Keeping the horizon and state axes gives (6, states); row 2 is h = 3.
state_rmse = {label: relative_rmse(label, every_state, (1, 2))[2] for label in LADDER}

fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(16, 5), layout="constrained")
axes[0].boxplot(
    [state_rmse[label] for label in LADDER],
    tick_labels=[f"{label}\n{np.median(state_rmse[label]):.3f}" for label in LADDER],
)
axes[0].axhline(1.0, color="black", lw=1)
axes[0].set(
    title="RMSE per state at h = 3 relative to Model 0",
    xlabel="rung, with the median over the 51 states",
    ylabel="relative RMSE",
)

for offset, label in enumerate(LADDER):
    with_la = relative_rmse(label, every_state, 1)[horizon_steps]
    without_la = relative_rmse(label, other_states, 1)[horizon_steps]
    x = np.arange(len(HORIZONS)) + (offset - 2) * 0.15
    axes[1].plot(
        x, with_la, marker="o", linestyle="none", color=RUNG_COLORS[label], label=f"Model {label}"
    )
    axes[1].plot(
        x, without_la, marker="x", markersize=10, linestyle="none", color=RUNG_COLORS[label]
    )

    for position, value in zip(x, without_la, strict=True):
        axes[1].annotate(
            f"{value:.3f}",
            (position, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            rotation=90,
        )

axes[1].plot(
    [], [], marker="x", markersize=10, linestyle="none", color="black", label="without Louisiana"
)
axes[1].axhline(1.0, color="black", lw=1)
axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
axes[1].margins(y=0.2)
axes[1].set(
    title="pooled relative RMSE with and without Louisiana",
    xticks=range(len(HORIZONS)),
    xticklabels=[f"h = {h}" for h in HORIZONS],
)
fig.suptitle("Where the RMSE differences come from", fontsize=16, fontweight="bold");
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-43-output-1.png)

- **The median state gains little.** The median of the per-state ratios at $`h = 3`$ is $`1.03`$ for Model I and $`0.99`$ for Models II to V. Every box straddles one: a rung helps some states and hurts others. The paper's Figure 2 has the boxes of Models II to V below one.
- **Louisiana decides the pooled result at six months.** With Louisiana, Models II to V are at $`0.99`$ at $`h = 6`$. Without it they are at $`1.005`$ to $`1.010`$, and Model I moves from $`1.06`$ to $`1.09`$. At $`h = 1`$ and $`h = 3`$ the state moves the ratios by less than $`0.01`$.

The weight of Louisiana comes from the hurricane. The six-month target of the 2005m5 origin contains it, and the lag window of the next origin, 2006m6, contains the two Katrina months. One state moves the pooled ratio by $`0.02`$, which is more than the gain of the best rung at $`h = 6`$.

### Calibration

The interval loss rewards narrow intervals and penalizes misses, so a model can score well with intervals that are a little too narrow. The **coverage** separates the two: the share of the $`19 \times 51`$ realized growth rates inside the 90-10 interval of each rung, which is $`80\%`$ for a calibrated forecast. [`eval_coverage`](../../reference/evaluate.eval_coverage.md) computes it per origin, and the bands are again the bootstrap over origins.

``` python
fig, ax = plt.subplots(figsize=(12, 5))

for offset, (label, results) in enumerate(backtest_results.items()):
    draws, truth = stack_windows(results)
    per_origin = np.asarray(eval_coverage(draws, truth, alpha=INTERVAL_LEVEL, by=(0, 1)))[
        :, horizon_steps
    ]  # (origins, 3)
    means = per_origin.mean(axis=0)
    low, high = np.quantile(per_origin[resample].mean(axis=1), CI_TAILS, axis=0)
    ax.errorbar(
        np.arange(len(HORIZONS)) + 0.1 * (offset - 2.5),
        means,
        yerr=[means - low, high - means],
        fmt="o",
        color=RUNG_COLORS[label],
        capsize=3,
        label=f"Model {label}: " + ", ".join(rf"${100 * value:.1f}\%$" for value in means),
    )

ax.scatter(
    np.arange(len(HORIZONS)) - 0.35,
    ols_coverage_235,
    marker="x",
    color=RUNG_COLORS["0"],
    label="Model 0, 235 origins: "
    + ", ".join(rf"${100 * value:.1f}\%$" for value in ols_coverage_235),
)
ax.axhline(INTERVAL_LEVEL, color="black", lw=1)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), title="coverage at h = 1, 3, 6")
ax.set(
    title="Coverage of the 90-10 interval over 19 origins and 51 states, "
    + r"with $94\%$ bootstrap bands",
    xticks=range(len(HORIZONS)),
    xticklabels=[f"h = {h}" for h in HORIZONS],
);
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-44-output-1.png)

- **Every rung covers more than $`80\%`$ at these origins.** Models I and II cover $`84\%`$ to $`88\%`$, Models III and IV $`82\%`$ to $`85\%`$, and Model V $`80.6\%`$ to $`82.5\%`$. Among the Bayesian rungs, Model V is the closest to $`80\%`$ at every horizon. At $`h = 6`$ Model 0 is closer, with $`81.9\%`$ against $`82.5\%`$.
- **The bands are wide.** They are about $`\pm 4`$ points at $`h = 1`$ and $`\pm 10`$ points at $`h = 6`$. At $`h = 1`$ the bands of Models I and II are more than $`4`$ points above $`80\%`$, and the bands of Models III and IV end just above it. At $`h = 3`$ and $`h = 6`$ every band contains $`80\%`$.
- **The origins matter.** Model 0 covers $`86.2\%`$ at $`h = 1`$ at the 19 origins and $`83.9\%`$ at the 235 origins. The $`2.3`$ points between the two come from the choice of origins alone, and they are inside the bootstrap band.

### Leave-future-out log score and stacking

The backtest is a **leave-future-out cross-validation**: every fit sees the data up to the origin and is scored on what came after. The log score of the one-step forecast is computed from densities. Given a posterior draw, the one-step predictive is a Student-t (a Normal for Models I and II) with the location and the scale that the `Fold` record kept, and the predictive density is the average of these densities over the draws. A higher log score is better.

The same densities give **stacking weights** in the sense of [Yao et al. (2018)](https://doi.org/10.1214/17-BA1091): the weights $`w_m \ge 0`$ with $`\sum_m w_m = 1`$ that maximize the log score of the mixture $`\sum_m w_m p_m`$ of the five predictive densities $`p_m`$. A mixture scored on the cases its weights were fit to cannot do worse than the best single rung. To score it as a forecast, the weights for an origin are fit on the earlier origins only.

We do not use PSIS-LOO here. Leaving out one month given the months before and after it is not a forecasting criterion, and Models IV and V have a latent value per month.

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
score_mean = log_scores.mean(axis=(0, 1))  # (rungs,)
score_band = np.quantile(log_scores.mean(axis=1)[resample].mean(axis=1), CI_TAILS, axis=0)

# Weights fit on all origins: which rungs the mixture uses.
stacking_weights = np.exp(stacking_log_weights(log_scores.reshape(-1, num_rungs)))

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
gain_mean = stacking_gain.mean(axis=0)
gain_band = np.quantile(stacking_gain[resample_later].mean(axis=1), CI_TAILS, axis=0)

rung_labels = list(LADDER)
rung_colors = [RUNG_COLORS[label] for label in rung_labels]
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 5), layout="constrained")

for ax, values, band in ((axes[0], score_mean, score_band), (axes[2], gain_mean, gain_band)):
    ax.errorbar(
        rung_labels,
        values,
        yerr=[values - band[0], band[1] - values],
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    ax.scatter(rung_labels, values, color=rung_colors, zorder=3)

    for position, value in enumerate(values):
        ax.annotate(f"{value:+.3f}", (position, value), xytext=(8, -4), textcoords="offset points")

axes[0].set(title=r"mean one-step log score, with $94\%$ bootstrap bands", ylabel="log score")
bars = axes[1].bar(rung_labels, stacking_weights, color=rung_colors)
axes[1].bar_label(bars, fmt="%.2f")
axes[1].set(title="stacking weights, fit on all 19 origins", ylabel="weight", ylim=(0, 1))
axes[2].axhline(0.0, color="black", lw=1)
axes[2].set(
    title="mixture minus rung, weights from earlier origins\n"
    + f"mixture {held_out_score.mean():.3f} over the last 18 origins",
    ylabel="log score difference",
)
fig.suptitle("Leave-future-out log score at h = 1 and stacking", fontsize=16, fontweight="bold");
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-45-output-1.png)

- **Log score.** The one-step log scores are $`-2.432`$ (I), $`-2.423`$ (II), $`-2.377`$ (III), $`-2.380`$ (IV) and $`-2.376`$ (V). The Student-t rungs are ahead of the Normal rungs by about $`0.05`$ nats per case. The bands of the left panel overlap because they hold the differences between origins, which all rungs share. The paired comparison of the right panel removes them.
- **Weights.** Fit on all 19 origins, the weights are $`0.62`$ on Model V, $`0.33`$ on Model III and $`0.05`$ on Model I. Models II and IV get zero: next to Models III and V they add nothing to the mixture.
- **The mixture as a forecast.** With weights from earlier origins only, the mixture scores $`-2.374`$ over the last 18 origins. It beats Models I and II by $`0.051`$ and $`0.041`$ nats, with bands above zero. It is $`0.006`$ to $`0.011`$ nats below Models III, IV and V, with bands that contain zero. Stacking does not beat the best single rung here.

### Diagnostics and cost of the backtest fits

The last check is on the fits themselves. The figure shows four quantities for every fold:

- the largest $`\hat R`$ over the hyperparameters, with the site of the largest value of each rung in the legend,
- the largest $`\hat R`$ over the states of the **center of the one-step forecast**, which is its location without the draw of next month's outlier. It tells us whether the four chains agree on the location of the forecast. It does not check the spread that next month's outlier adds,
- the number of divergent transitions,
- the wall time of the fit.

A fold where the forecast $`\hat R`$ is above $`1.1`$ has a label: the outlier with the largest $`\hat R`$ of that fit for Models IV and V, and the number of divergent transitions for the other rungs.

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

# Room on the right for the labels of the last folds (the four panels share the x axis).
axes[3].set_xlim(right=origins[-1] + np.timedelta64(900, "D"))
locator = mdates.AutoDateLocator()
axes[3].xaxis.set_major_locator(locator)
axes[3].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
fig.suptitle("Diagnostics and cost of the backtest fits", fontsize=16, fontweight="bold");
```

![](related_time_series_files/figure-html/_src-related_time_series-cell-46-output-1.png)

- **Models I to III.** Model I has no fit with an $`\hat R`$ above $`1.03`$. Models II and III have one failed fit each: Model II at the 2016m3 origin, with $`251`$ divergent transitions and a forecast $`\hat R`$ of $`1.37`$, and Model III at the 2007m7 origin, with $`181`$ and $`1.33`$. In trial fits with other seeds, a fit of this kind had one chain whose adaptation ended with a step size that was too large. The other $`36`$ fits of the two rungs have a forecast $`\hat R`$ below $`1.1`$.
- **Divergent transitions.** Model II has them in $`16`$ of its $`19`$ fits and Model III in $`7`$. Outside the two failed fits, Model II has at most about $`45`$ in $`1{,}000`$ draws and Model III at most $`5`$. Model I has them in $`2`$ fits, and Models IV and V have none.
- **Models IV and V.** The largest $`\hat R`$ of both rungs is that of `kappa_loc`, $`1.30`$ and $`1.65`$. Each rung has one fit with a forecast $`\hat R`$ above $`1.1`$, and both come from an outlier with two modes. For Model IV it is the 2016m3 origin, with $`1.12`$: the chains disagree on the outlier of Louisiana in 2005m10. For Model V it is the 2018m5 origin, with $`1.29`$: the chains disagree on an outlier for Florida in 2017m9, the month of Hurricane Irma. In the other fits the forecast $`\hat R`$ is below $`1.05`$, also where `kappa_loc` has an $`\hat R`$ above $`1.2`$. In these fits a slow `kappa_loc` does not move the center of the forecast. The 2018m5 fit of Model V has both problems: $`1.65`$ for `kappa_loc` and $`1.29`$ for the forecast.
- **Cost.** The $`95`$ fits take $`50`$ minutes: $`2.4`$, $`4.1`$ and $`5.3`$ minutes for Models I to III, and $`16.4`$ and $`21.6`$ minutes for Models IV and V. The full-sample fits take $`11`$, $`18`$ and $`24`$ seconds for Models I to III and $`106`$ and $`115`$ seconds for Models IV and V.

The scores of the last sections include the four fits with a forecast $`\hat R`$ above $`1.1`$.

## Discussion

With NUTS instead of the paper's Gibbs sampler, and 19 of its 235 origins, the ladder reproduces the paper's benchmark, its estimated priors for the AR coefficients and the degrees of freedom, and the order of its RMSE comparison. The gains are smaller here at three and six months, and the common volatility path differs from the paper's outside 2009.

What the results say about modeling data of this kind:

- **Pool the coefficients first.** For the RMSE, the step from Model I to Model II is the largest of the ladder beyond one month. The relative RMSE falls from $`1.03`$ to $`0.98`$ at $`h = 3`$ and from $`1.06`$ to $`0.99`$ at $`h = 6`$. A prior centered at zero shrinks the coefficients at lags two to six in the wrong direction, and a center estimated from the 51 states does not.
- **Heavy tails pay one month ahead and in the density.** Student-t innovations pass the tail check that the Normal rungs fail. They lower the one-step losses by up to $`0.06`$ and raise the one-step log score by $`0.05`$ nats per case.
- **An additive outlier component needs an event, and time after it.** In the full-sample fit of Model IV the component takes one event, Hurricane Katrina. It improves the forecast for Louisiana six months after the event and not one month after it. In the pooled losses Model IV is within $`0.01`$ of Model III, at three to five times the cost.
- **Time-varying volatility pays in the upper quantiles.** Model V has the lowest losses at the $`0.90`$ and $`0.95`$ quantiles at every horizon and the largest stacking weight. Among the Bayesian rungs its coverage is the closest to $`80\%`$.
- **Stacking adds nothing to the best rung.** The mixture beats the two Normal rungs and is level with the three Student-t rungs.
- **A pooled loss can rest on one series.** Louisiana moves the relative RMSE at $`h = 6`$ by $`0.02`$, more than the gain of the best rung.

Open weaknesses:

- **19 origins.** The bands of the relative RMSE of Models II to V are about $`\pm 0.02`$ at $`h = 1`$ and $`\pm 0.04`$ at $`h = 6`$, and those of Model I are wider. The paper's RMSE gains at $`h = 3`$ and its lower-quantile gains at $`h = 6`$ are larger than ours and outside these bands. We cannot tell if the cause is the choice of origins, the data vintage or one of the departures listed below.
- **Two checks fail for every rung.** No rung reaches the coverage of 2009, and no rung has a component for a one-month change in the level, like the election spikes of West Virginia.
- **Sampling of Models IV and V.** `kappa_loc` has an $`\hat R`$ of $`1.14`$ and $`1.37`$ in the full-sample fits and up to $`1.65`$ in the backtest. Two large shocks have two modes that the chains do not mix: October 2005 in Louisiana and September 2017 in Florida. In the two backtest fits where the chains split on them, the forecast $`\hat R`$ is $`1.12`$ and $`1.29`$.
- **Two failed fits in the backtest.** One fit of Model II and one of Model III have about $`200`$ divergent transitions and a forecast $`\hat R`$ above $`1.3`$. Their forecasts are in the scores.
- **The volatility path.** The common path agrees with the paper's Figure 5 at the peak of 2009 and differs from it in the late 1990s and after 2015.
- **No comovement of the growth rates.** The states move together, with a mean correlation of $`0.64`$ for the 12-month rates, and no rung uses it. The paper's Models VI and VII add time-varying parameters and common factors.

Fairness notes on the evaluation:

- No fit uses data after its origin. The windows expand to the origin, and the starting values, the outlier start and the volatility basis are computed on the training window.
- The data are the revised series of the 2026-11-09 vintage, not the vintages that were available at each origin. The paper also uses revised data.
- Model 0 at the paper's 235 origins reproduces the paper's RMSE, so the benchmark is the same.
- The origins are 13 months apart and the horizon is six months, so no two windows share a forecast month. The 51 states of an origin are correlated, and the bootstrap keeps them together.
- The in-sample checks of Models IV and V use latent values that are estimated with the month that they explain. The backtest does not have this advantage.

The departures from the paper's specification:

1.  The common scale $`\omega`$ is the center of the priors of $`\ln \sigma_j^2`$ and $`\ln \kappa_j^2`$, not a factor of the observation equation.
2.  The priors on $`\mu_j`$ and $`\ln \omega^2`$ are $`\text{Normal}(0, 10^2)`$, not flat.
3.  The initial conditions are fixed: the growth rates of 1990m2 to 1991m1 seed the lag window. The paper puts a stationary prior on the twelve values before the sample.
4.  The sampler is NUTS on the joint posterior, not Gibbs and Metropolis steps. The Student-t distributions enter through their densities, not through scale-mixture latent values, and $`\ln(\nu_j - 2)`$ has a cap at $`6`$.
5.  The Bayesian rungs are estimated at 19 origins, not 235.
6.  $`\nu^o`$ is fixed at $`4`$, the paper's prior median, not estimated per state.
7.  The interval loss uses the constant $`2/\alpha`$, where the paper's display prints $`1/\alpha`$.
8.  Over the horizon, $`\ln \sigma^2_{j,t}`$ continues as a random walk with step variance $`v_\xi`$. The paper's sentence names $`\ln \sigma_{j,t}`$.
9.  $`q`$ counts the seed rows, as the paper counts $`T`$, and the volatility basis covers the likelihood rows only: 347 months for the full sample, where the paper's basis covers 359.
10. The chains start at values computed from the data: the state means, the mean log variance and, for Models IV and V, the outlier start.

## References

- Müller, U. K., Watson, M. W. (2026). [*Forecasting related time series*](https://doi.org/10.1002/jae.70050). Journal of Applied Econometrics, 41(4), 481 to 498. Author version: [Princeton, October 2025](https://www.princeton.edu/~mwatson/papers/MW_RTS_20251022.pdf).
- Doan, T., Litterman, R., Sims, C. (1984). [*Forecasting and conditional projection using realistic prior distributions*](https://doi.org/10.1080/07474938408800053). Econometric Reviews, 3(1).
- Yao, Y., Vehtari, A., Simpson, D., Gelman, A. (2018). [*Using stacking to average Bayesian predictive distributions*](https://doi.org/10.1214/17-BA1091). Bayesian Analysis, 13(3).
- Data: U.S. Bureau of Labor Statistics, Current Employment Statistics (state and area), total nonfarm employees, seasonally adjusted, series `<state>NA` (for example [CANA](https://fred.stlouisfed.org/series/CANA)), retrieved from FRED, Federal Reserve Bank of St. Louis, on 2026-11-09.
- Related examples: [vector autoregression](var.md) (the Minnesota prior and the VAR building blocks), [hierarchical forecasting I](hierarchical_forecasting_1.md) (pooling across series), [trend inflation](trend_inflation.md) (stochastic volatility and a NUTS backtest ladder).
