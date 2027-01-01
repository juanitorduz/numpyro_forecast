# Unobserved components and the business cycle with `numpyro_forecast`

The output of an economy grows over decades, and it rises and falls around this growth in booms and recessions. An **unobserved components model** splits a series into a **trend**, a **cycle** and noise, and it gives each part its own equation. [Harvey and Jaeger (1993)](https://doi.org/10.1002/jae.3950080302) use this model to describe the business cycle of the United States.

In this notebook we port the [statsmodels](https://www.statsmodels.org/stable/index.html) example [Detrending, Stylized Facts and the Business Cycle](https://www.statsmodels.org/devel/examples/notebooks/generated/statespace_structural_harvey_jaeger.html), which fits the model of Harvey and Jaeger by maximum likelihood, to NumPyro and `numpyro_forecast`. We use the data, the two trends and the five fits of the example. We first fit the models with statsmodels, as the example does. Then we write the model as one function per component, and the Kalman filter of [`dynestyx`](https://github.com/BasisResearch/dynestyx) computes its likelihood through the [`state_space`](../../reference/contrib.dynestyx.state_space.md) building block of the package. We sample the posterior, and we show the estimates of statsmodels on every posterior plot. At the end, we forecast output for the quarters after the sample of the example.

## Prepare Notebook

The first lines turn on double precision, because we compare our log-likelihood with the one of statsmodels to six decimals. All randomness comes from one key, `rng_key`, which we split before every use. Every interval in this notebook is an **equal-tailed interval (ETI)**: the $`94\%`$ ETI of a set of draws runs from their $`3\%`$ quantile to their $`97\%`$ quantile.

``` python
import warnings

# tqdm warns at import that ipywidgets is not installed; this notebook shows no progress bars.
warnings.filterwarnings("ignore", message="IProgress not found")
# preliz warns at import time when PyMC is not installed; this example does not use PyMC.
warnings.filterwarnings("ignore", message="PyMC not installed", category=UserWarning)
# The prior check gives the filter one quarter. Its 1 by 1 noise covariance then has the shape
# (quarters, quarters), and cd_dynamax warns that it reads it as constant, which is right.
warnings.filterwarnings("ignore", message="Emission covariance has shape", category=UserWarning)
# arviz-plots warns whenever `aes` maps `alpha`, even to `["prob"]` as the band plots below do.
warnings.filterwarnings(
    "ignore", message="When multiple credible intervals are plotted", category=UserWarning
)

import numpyro

numpyro.enable_x64()
# one device per chain, so the chains run in parallel; this comes before JAX starts
NUM_CHAINS = 4
numpyro.set_host_device_count(NUM_CHAINS)

import urllib.request
from datetime import date
from time import perf_counter
from typing import NamedTuple

import arviz as az
import arviz_plots as azp
import blackro
import jax
import jax.numpy as jnp
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import polars as pl
import preliz as pz
import statsmodels.api as sm
import xarray as xr
from dynestyx import DiscreteTimeSimulator, DynamicalModel, Filter, Smoother
from dynestyx.configs import KFConfig, KFSmootherConfig
from dynestyx.models import LinearGaussianObservation, LinearGaussianStateEvolution
from jax import random
from jax.scipy.linalg import block_diag
from jaxtyping import Array, Float
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from numpyro import handlers
from numpyro.infer import MCMC, Predictive
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.structural import UnobservedComponentsResultsWrapper

from numpyro_forecast import (
    Horizon,
    eval_coverage,
    eval_crps,
    forecast,
    predict_in_sample,
    predictions_to_datatree,
)
from numpyro_forecast.arrays import pad_future
from numpyro_forecast.contrib.dynestyx import state_space
from numpyro_forecast.typing import ForecastModel

CI_PROB = 0.94

az.style.use("arviz-darkgrid")
az.rcParams["stats.ci_kind"] = "eti"
az.rcParams["stats.ci_prob"] = CI_PROB
plt.rcParams["figure.figsize"] = [12, 6]
plt.rcParams["figure.dpi"] = 100
plt.rcParams["figure.facecolor"] = "white"

rng_key = random.PRNGKey(seed=42)

%load_ext autoreload
%autoreload 2
%load_ext jaxtyping
%jaxtyping.typechecker beartype.beartype
%config InlineBackend.figure_format = "retina"
```

## Read Data

We use the three series of the example, which come from [FRED](https://fred.stlouisfed.org/), for the same quarters, 1948Q1 to 2008Q1:

- **Output:** real gross national product, [`GNPC96`](https://fred.stlouisfed.org/series/GNPC96).
- **Prices:** the implicit price deflator of the gross national product, [`GNPDEF`](https://fred.stlouisfed.org/series/GNPDEF).
- **Money:** the monetary base, [`AMBSL`](https://fred.stlouisfed.org/series/AMBSL). This series is monthly, and the example takes the mean of the months of every quarter.

The three series are seasonally adjusted. The example also downloads [`USRECQ`](https://fred.stlouisfed.org/series/USRECQ), which marks the quarters of the recessions that the National Bureau of Economic Research (NBER) dates. The function `read_fred` downloads one series and returns its quarterly values. FRED revises its series, so a later run of this notebook can give slightly different numbers. The stored outputs use the data of 2026-12-30.

``` python
START, END = date(1948, 1, 1), date(2008, 1, 1)  # the sample of the example
SERIES = {"output": "GNPC96", "prices": "GNPDEF", "money": "AMBSL"}  # our names, FRED series


def read_fred(series_id: str, end: date = END) -> pl.DataFrame:
    """Download a series from FRED and return its quarterly values, by default over the sample."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

    with urllib.request.urlopen(url, timeout=60) as response:
        table = pl.read_csv(response.read(), try_parse_dates=True)

    return (
        table.filter(pl.col("observation_date").is_between(START, end))
        # the mean of every quarter, which changes only the monthly series; as in the example,
        # the last quarter of the monetary base is January 2008 alone
        .group_by(pl.col("observation_date").dt.truncate("1q"), maintain_order=True)
        .agg(pl.col(series_id).mean())
    )


tables = {name: read_fred(series_id) for name, series_id in SERIES.items()}
# (quarters,): whether a quarter is in a recession
recession = read_fred("USRECQ")["USRECQ"].to_numpy() > 0
dates = tables["output"]["observation_date"].to_numpy()  # the first day of every quarter
date_num = mdates.date2num(dates)  # as matplotlib date numbers
```

As the example does, we model the logarithm of every series. Let $`x_t`$ be the value of a series in quarter $`t`$. We work with

``` math
y_t = 100 \, (\log x_t - \log x_1),
```

the growth since the first quarter in percent, on the log scale. A change of $`1`$ in $`y_t`$ is a change of about $`1\%`$ in $`x_t`$. The example models $`\log x_t`$. Our series is a shifted and rescaled copy of it, so the model is the same, and one set of priors serves the three series.

Time is at axis $`-2`$ and the series at axis $`-1`$, the layout of the package. A model call gets one series as a `(quarters, 1)` array.

``` python
# (quarters, 3): the three series in the order of `SERIES`
levels = jnp.stack(
    [jnp.asarray(tables[name][series_id].to_numpy()) for name, series_id in SERIES.items()],
    axis=-1,
)
data = 100 * (jnp.log(levels) - jnp.log(levels[0]))  # (quarters, 3)
num_quarters = data.shape[0]

assert data.shape == (241, 3)
assert recession.shape == (num_quarters,)
```

The next figure shows the three series, with the recessions as shaded spans.

``` python
TITLE = {"fontsize": 18, "fontweight": "bold"}
SERIES_COLORS = dict(zip(SERIES, ("C0", "C1", "C2"), strict=True))


def format_dates(ax: Axes) -> None:
    """Label the date numbers of the x axis as dates."""
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def shade_recessions(ax: Axes, x: np.ndarray = date_num, flags: np.ndarray = recession) -> Artist:
    """Shade the recessions, label the dates of the axis, and return the patch for a legend."""
    format_dates(ax)
    return ax.fill_between(
        x,
        0,
        1,
        # a span ends at the start of the quarter after the recession
        where=flags | np.append(False, flags[:-1]),
        transform=ax.get_xaxis_transform(),  # the full height of the axis
        color="black",
        alpha=0.12,
        linewidth=0,
        label="NBER recession",
    )


fig, ax = plt.subplots()

for j, (name, color) in enumerate(SERIES_COLORS.items()):
    growth = data[-1, j] / (num_quarters - 1)
    ax.plot(date_num, data[:, j], color=color, label=f"{name}: {growth:.2f} per quarter")

shade_recessions(ax)
fig.legend(loc="outside lower center", ncols=4)
ax.set(ylabel="growth since 1948Q1 (percent, log scale)")
ax.set_title("Output, prices and money", **TITLE);
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-5-output-1.png)

The three series grow over the $`60`$ years, at different speeds and not along straight lines. Output grows by $`0.84`$ percent per quarter on average, prices by $`0.83`$ and money by $`1.35`$. Output falls or stops in every shaded span, and it recovers after it. So the growth rate of a series changes over the decades, which a trend with a moving slope can describe. The falls of output in the recessions are short next to these changes, which a cycle can describe.

## Model Specification

The data are seasonally adjusted, and the example has no explanatory variables. Its model is a sum of three components:

``` math
y_t = \underbrace{\mu_t}_{\text{trend}} + \underbrace{c_t}_{\text{cycle}} + \underbrace{\varepsilon_t}_{\text{irregular}}.
```

We write $`\text{Normal}(m, s)`$ for a Normal distribution with the mean $`m`$ and the standard deviation $`s`$.

The trend is a **local linear trend**. It has a **level** $`\mu_t`$ and a **slope** $`\nu_t`$, which is the growth of the level per quarter. Both are random walks:

``` math
\begin{align*}
\mu_{t+1} &= \mu_t + \nu_t + \eta_{t+1}, & \eta_t &\sim \text{Normal}(0, \sigma_\eta) \\
\nu_{t+1} &= \nu_t + \zeta_{t+1}, & \zeta_t &\sim \text{Normal}(0, \sigma_\zeta)
\end{align*}
```

The slope disturbances $`\zeta_t`$ bend the trend slowly, and the level disturbances $`\eta_t`$ shift it from one quarter to the next. Harvey and Jaeger also fit a restricted model with $`\sigma_\eta = 0`$, which gives a **smooth trend**.

The cycle is a **damped stochastic cycle**. It has a second state $`c^*_t`$, and the pair turns by the angle $`\lambda`$ every quarter and shrinks by the factor $`\rho`$:

``` math
\begin{align*}
c_{t+1} &= \rho \, (c_t \cos \lambda + c^*_t \sin \lambda) + \kappa_{t+1}, & \kappa_t &\sim \text{Normal}(0, \sigma_\kappa) \\
c^*_{t+1} &= \rho \, (-c_t \sin \lambda + c^*_t \cos \lambda) + \kappa^*_{t+1}, & \kappa^*_t &\sim \text{Normal}(0, \sigma_\kappa)
\end{align*}
```

The **damping** $`\rho`$ is between $`0`$ and $`1`$. Without the disturbances the cycle is a cosine wave that dies out. The disturbances keep it alive and change its amplitude and its phase. One turn takes $`p = 2 \pi / \lambda`$ quarters, the **period**.

The **irregular** component is white noise, $`\varepsilon_t \sim \text{Normal}(0, \sigma_\varepsilon)`$.

## Maximum Likelihood with statsmodels

The example fits five models: output with the local linear trend, and prices and money with each of the two trends. The function `statsmodels_model` repeats the call of the example for one series with its quarterly dates. The example fits $`\log x_t`$ with the method of Powell as the optimizer. statsmodels (Seabold and Perktold, 2010) computes the likelihood with the **Kalman filter** (Harvey, 1989), which goes through the quarters once and integrates the level, the slope and the cycle out. It assumes almost nothing about the first quarter: every curve starts from a Normal distribution with the variance $`10^6`$, and the likelihood leaves the first four quarters out. We keep the five results, and we show them on every posterior plot below.

``` python
# the five fits of the example: a label, the series and its trend
FITS = {
    f"{name}, {trend}": (name, trend)
    for name, trend in (
        ("output", "local linear trend"),
        ("prices", "local linear trend"),
        ("prices", "smooth trend"),
        ("money", "local linear trend"),
        ("money", "smooth trend"),
    )
}
OUTPUT = "output, local linear trend"


def statsmodels_model(series: np.ndarray, trend: str) -> sm.tsa.UnobservedComponents:
    """Build the model of the example for one series."""
    return sm.tsa.UnobservedComponents(
        series,
        level=trend,
        cycle=True,
        damped_cycle=True,
        stochastic_cycle=True,
        dates=dates,
        freq="QS",
    )


statsmodels_fits = {
    label: statsmodels_model(np.log(tables[name][SERIES[name]].to_numpy()), trend).fit(
        method="powell", disp=False
    )
    for label, (name, trend) in FITS.items()
}
```

## State Space Form

The direct translation of the model to NumPyro samples the level, the slope and the cycle of every quarter, for example with the building blocks [`innovations`](../../reference/models.innovations.md) and [`markov_series`](../../reference/models.markov_series.md) of the package. We tried it for the output series in six runs that are not part of this notebook, and the chains did not agree in any of them. The convergence statistic $`\hat{R}`$ is below $`1.01`$ when the chains agree, and its largest value over the parameters was between $`2.43`$ and $`3.65`$. The data fix the sum $`\mu_t + c_t`$ in every quarter almost exactly, while each of the two curves is free, and this shape is hard for a sampler.

So we integrate the curves out, as statsmodels does. We collect the four curves in the **state** vector $`\alpha_t = (\mu_t, \nu_t, c_t, c^*_t)^\top`$. The equations of *Model Specification* then are two matrix equations, the **state space form** of the model (Durbin and Koopman, 2012):

``` math
\begin{align*}
y_t &= Z \alpha_t + \varepsilon_t \\
\alpha_{t+1} &= T \alpha_t + \omega_{t+1}
\end{align*}
```

- The **design** vector $`Z`$ holds the weight of every state in the series.
- The **transition** matrix $`T`$ moves the states by one quarter.
- The vector $`\omega_t`$ holds the disturbances of the states. They are independent, and the vector $`q`$ holds their standard deviations.
- In the first quarter, the states are independent Normal variables, each with its own mean and standard deviation.

The Kalman filter works for every model of this form. We do not write it: `dynestyx` has one, and [state_space](../../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) connects it to a model function. A component of our model is a function that samples its parameters and returns these five arrays for its own states, as a `StateSpace`.

## Prior Elicitation

For each prior, we state what we believe on the scale of the data. `pz.maxent` of [PreliZ](https://preliz.readthedocs.io/) takes a family, two bounds and a mass. It returns the member of the family with the largest entropy that puts this mass between the bounds. We use the mass $`94\%`$ for every prior. Recall that $`y_t`$ is in percent, so a value of $`1`$ is one percent of the series.

- **Initial level** $`\mu_1`$: the series starts at zero. A Normal with the mean $`0`$, between $`-10`$ and $`10`$.
- **Initial slope** $`\nu_1`$: the growth per quarter is between $`-1`$ and $`3`$ percent. A Normal.
- **Level disturbance** $`\sigma_\eta`$: a shock moves the level by less than one percent in a quarter. A HalfNormal, below $`1`$.
- **Slope disturbance** $`\sigma_\zeta`$: the growth rate changes by less than half a percentage point from one quarter to the next. A HalfNormal, below $`0.5`$.
- **Cycle scale** $`s_c`$: the standard deviation of the cycle, which is easier to judge than $`\sigma_\kappa`$. It is between $`0.2`$ and $`5`$ percent of the series. A Gamma, which has no mass at zero: with a cycle of size zero, the data say nothing about the period and the damping.
- **Damping** $`\rho`$: a business cycle lasts for years, so a shock to the cycle does not die in a quarter. A Beta, between $`0.5`$ and $`0.99`$.
- **Irregular** $`\sigma_\varepsilon`$: the noise of one quarter is below one percent. A HalfNormal, below $`1`$.
- **Period** $`p`$: we do not elicit it. A business cycle lasts between $`1.5`$ and $`12`$ years (Durbin and Koopman, 2012), and statsmodels bounds the period of a quarterly series by these two values. A Uniform between $`6`$ and $`48`$ quarters.

``` python
# the prior mass between the bounds, fixed here and not tied to the plotted intervals
ELICITATION_MASS = 0.94
PERIOD_BOUNDS = (6.0, 48.0)  # quarters, the bounds of statsmodels
frequency_bounds = np.array(statsmodels_fits[OUTPUT].model.cycle_frequency_bound)
assert np.allclose(2 * np.pi / frequency_bounds, PERIOD_BOUNDS[::-1])

# what we elicit: the family and the two bounds
statements = {
    "level_init": (pz.Normal(mu=0.0), (-10.0, 10.0)),
    "slope_init": (pz.Normal(), (-1.0, 3.0)),
    "sigma_level": (pz.HalfNormal(), (0.0, 1.0)),
    "sigma_slope": (pz.HalfNormal(), (0.0, 0.5)),
    "cycle_scale": (pz.Gamma(), (0.2, 5.0)),
    "cycle_damping": (pz.Beta(), (0.5, 0.99)),
    "sigma_irregular": (pz.HalfNormal(), (0.0, 1.0)),
}
elicited = {
    name: pz.maxent(family, *bounds, mass=ELICITATION_MASS, plot=False)
    for name, (family, bounds) in statements.items()
}
priors = elicited | {"cycle_period": pz.Uniform(*PERIOD_BOUNDS)}

fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(16, 7), layout="constrained")

for ax, (name, prior) in zip(axes.flat, priors.items(), strict=True):
    prior.plot_pdf(ax=ax, color="C0", legend=None)

    for bound in statements.get(name, (None, ()))[1]:
        line = ax.axvline(bound, color="black", linestyle="--")

    ax.set_title(f"{name}\n{prior}")

fig.legend([line], ["elicited bounds"], loc="outside lower center")
fig.suptitle("Priors", **TITLE);
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-7-output-1.png)

In each of the first seven panels, the mass between the two dashed lines is $`94\%`$. With the Uniform prior of the period, the priors are:

``` math
\mu_1 \sim \text{Normal}(0, 5.32)
```

``` math
\nu_1 \sim \text{Normal}(1, 1.06)
```

``` math
\sigma_\eta \sim \text{HalfNormal}(0.532)
```

``` math
\sigma_\zeta \sim \text{HalfNormal}(0.266)
```

``` math
s_c \sim \text{Gamma}(2.77, 1.16)
```

``` math
\rho \sim \text{Beta}(5.95, 1.88)
```

``` math
\sigma_\varepsilon \sim \text{HalfNormal}(0.532)
```

``` math
p \sim \text{Uniform}(6, 48)
```

The two parameters of the Gamma are its shape and its rate. The three HalfNormal priors have their largest density at zero, so they do not push a standard deviation away from zero. The data decide whether the trend needs level disturbances and whether the series has noise. The prior of the cycle scale has its mode close to $`1.5`$ percent, and the prior of the damping has its mode close to $`0.85`$.

## Components

We now write one function per component, with the priors above.

### Trend

The trend has two states, the level and the slope. The series contains the level. The level of the next quarter is the level plus the slope, and the slope stays:

``` math
Z = \begin{pmatrix} 1 & 0 \end{pmatrix}, \qquad
T = \begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}, \qquad
q = (\sigma_\eta, \sigma_\zeta).
```

The initial level and the initial slope have the Normal priors of *Prior Elicitation*. These priors are the distribution of the two states in the first quarter, so we do not sample the two values. The function `local_linear_trend` samples the two standard deviations of the disturbances. For the smooth trend, `stochastic_level=False`, it sets $`\sigma_\eta`$ to the **machine epsilon**, the gap between $`1`$ and the next floating point number, about $`2 \cdot 10^{-16}`$. It is not zero, because `dynestyx` needs a positive variance for every state. A disturbance of this size changes nothing that we can see.

``` python
class StateSpace(NamedTuple):
    """A linear Gaussian state space model, or the part of one component."""

    design: Float[Array, " state"]  # the weight of every state in the series
    transition: Float[Array, "state state"]
    disturbance_sd: Float[Array, " state"]
    initial_mean: Float[Array, " state"]
    initial_sd: Float[Array, " state"]


def local_linear_trend(stochastic_level: bool = True) -> StateSpace:
    """Level and slope of a local linear trend, or of a smooth trend."""
    initial_level, initial_slope = elicited["level_init"], elicited["slope_init"]
    sigma_slope = numpyro.sample("sigma_slope", dist.HalfNormal(elicited["sigma_slope"].sigma))
    sigma_level = jnp.asarray(jnp.finfo(float).eps)  # the smooth trend: dynestyx needs it positive

    if stochastic_level:
        sigma_level = numpyro.sample("sigma_level", dist.HalfNormal(elicited["sigma_level"].sigma))

    return StateSpace(
        design=jnp.array([1.0, 0.0]),  # the series contains the level
        transition=jnp.array([[1.0, 1.0], [0.0, 1.0]]),  # level + slope, and the slope
        disturbance_sd=jnp.stack([sigma_level, sigma_slope]),
        initial_mean=jnp.array([initial_level.mu, initial_slope.mu]),
        initial_sd=jnp.array([initial_level.sigma, initial_slope.sigma]),
    )
```

### Cycle

The cycle has two states, $`c_t`$ and $`c^*_t`$, and the series contains the first one. The transition matrix is the damping times a rotation by the angle $`\lambda`$:

``` math
Z = \begin{pmatrix} 1 & 0 \end{pmatrix}, \qquad
T = \rho \begin{pmatrix} \cos \lambda & \sin \lambda \\ -\sin \lambda & \cos \lambda \end{pmatrix}, \qquad
q = (\sigma_\kappa, \sigma_\kappa), \qquad
\lambda = \frac{2 \pi}{p}.
```

A cycle has no first quarter: the wave was there before the sample. So the two states start from the distribution that the transition keeps from one quarter to the next, the **stationary distribution** of the cycle. Take two independent states with the mean $`0`$ and the variance $`s_c^2`$. A rotation does not change this distribution, so after one quarter the variance is $`\rho^2 s_c^2 + \sigma_\kappa^2`$. It is $`s_c^2`$ again for

``` math
s_c^2 = \frac{\sigma_\kappa^2}{1 - \rho^2}.
```

This standard deviation $`s_c`$ is the cycle scale of *Prior Elicitation*. The function `stochastic_cycle` samples the period, the damping and the cycle scale. It records $`\sigma_\kappa = s_c \sqrt{1 - \rho^2}`$ as the deterministic site `sigma_cycle`, because this is the parameter that statsmodels reports.

``` python
def stochastic_cycle() -> StateSpace:
    """Damped stochastic cycle, which starts from its stationary distribution."""
    period = numpyro.sample("cycle_period", dist.Uniform(*PERIOD_BOUNDS))
    damping = numpyro.sample(
        "cycle_damping", dist.Beta(elicited["cycle_damping"].alpha, elicited["cycle_damping"].beta)
    )
    scale = numpyro.sample(
        "cycle_scale", dist.Gamma(elicited["cycle_scale"].alpha, elicited["cycle_scale"].beta)
    )
    sigma = numpyro.deterministic("sigma_cycle", scale * jnp.sqrt(1 - damping**2))

    angle = 2 * jnp.pi / period
    rotation = jnp.array([[jnp.cos(angle), jnp.sin(angle)], [-jnp.sin(angle), jnp.cos(angle)]])
    return StateSpace(
        design=jnp.array([1.0, 0.0]),  # the series contains the first state
        transition=damping * rotation,
        disturbance_sd=sigma * jnp.ones(2),
        initial_mean=jnp.zeros(2),
        initial_sd=scale * jnp.ones(2),
    )
```

### Irregular

The irregular component has no state: it is the noise $`\varepsilon_t`$ of the first equation of the state space form. The function `irregular` samples its standard deviation.

``` python
def irregular() -> Float[Array, ""]:
    """Sample the standard deviation of the white noise."""
    return numpyro.sample("sigma_irregular", dist.HalfNormal(elicited["sigma_irregular"].sigma))
```

## Model Function

The function `combine` joins the arrays of the components into one state space model. It concatenates the vectors, and it puts the transition matrices on the diagonal of one matrix, because a component does not act on the states of another one. The function `make_model` returns a model function `(covariates, data=None)` for one of the two trends. The model function gives the arrays to `dynestyx` as a `DynamicalModel` with three parts:

- **Initial condition:** the distribution of the states in the first quarter.
- **State evolution:** the transition matrix and the covariance matrix of the disturbances.
- **Observation model:** the design vector and the variance of the irregular component.

[state_space](../../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) then hands this model and the series to `dynestyx`. The model function reads the series from the covariates, so the covariate array of a model call is the series itself, and the length of `data` sets how many quarters are observed. What `dynestyx` computes depends on the **handler** around the call of the model function, a `with` block that changes what the model function does when it runs:

- A `Filter` adds the likelihood of the Kalman filter to the model, which is what a sampler needs.
- A `Smoother` adds the same likelihood. It also records the mean and the variance of every state in every quarter given the whole series, which is what the decomposition needs.

``` python
def combine(*parts: StateSpace) -> StateSpace:
    """Join independent components into one state space model."""
    return StateSpace(
        design=jnp.concatenate([part.design for part in parts]),
        transition=block_diag(*(part.transition for part in parts)),
        disturbance_sd=jnp.concatenate([part.disturbance_sd for part in parts]),
        initial_mean=jnp.concatenate([part.initial_mean for part in parts]),
        initial_sd=jnp.concatenate([part.initial_sd for part in parts]),
    )


def make_model(stochastic_level: bool) -> ForecastModel:
    """Build a `(covariates, data=None)` model with a local linear trend or a smooth trend."""

    def model(
        covariates: Float[Array, "time 1"], data: Float[Array, "t_obs 1"] | None = None
    ) -> None:
        h = Horizon.from_data(covariates, data)
        y = covariates[..., : h.t_obs, :1]  # (t_obs, 1): the series, read from the covariates
        # four states: the level, the slope and the two states of the cycle
        ssm = combine(local_linear_trend(stochastic_level), stochastic_cycle())
        sigma_irregular = irregular()
        dynamics = DynamicalModel(
            initial_condition=dist.MultivariateNormal(
                ssm.initial_mean, jnp.diag(ssm.initial_sd**2)
            ),
            state_evolution=LinearGaussianStateEvolution(
                A=ssm.transition, cov=jnp.diag(ssm.disturbance_sd**2)
            ),
            observation_model=LinearGaussianObservation(
                H=ssm.design[None, :], R=sigma_irregular**2 * jnp.eye(1)
            ),
        )
        state_space(h, "f", y, dynamics)

    return model


MODELS = {"local linear trend": make_model(True), "smooth trend": make_model(False)}
```

## Prior Predictive Check

Before we fit the models, we draw series from the priors alone and compare them with the three observed series. Every series is zero in the first quarter, so we give the model this quarter as its data. `Predictive` draws the parameters from their priors. Under a `DiscreteTimeSimulator` of `dynestyx`, the building block then draws the other $`240`$ quarters from the model given the first one, as the site [forecast](../../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast). We show a distribution over time as two bands, the $`94\%`$ ETI and the $`50\%`$ ETI. The first panel shows the growth since the first quarter, and the second panel shows the growth per quarter, $`y_t - y_{t-1}`$.

``` python
CI_PROBS = (CI_PROB, 0.5)
CI_ALPHAS = (0.3, 0.6)  # the 94% band is lighter than the 50% band


def percent_label(share: float, digits: int = 0) -> str:
    r"""Write a share as a percentage in math mode, for example ``$94\%$``."""
    return rf"${share:.{digits}%}$".replace("%", r"\%")


def eti_label(prob: float) -> str:
    r"""Legend label of an ETI band, for example ``$94\%$ ETI``."""
    return f"{percent_label(prob)} ETI"


def plot_bands(
    draws: Float[Array, "sample time panels"],
    x: np.ndarray,
    panels: list[str],
    *,
    color: str = "C0",
    label: str = "",
    figsize: tuple[int, int] = (12, 6),
) -> tuple[azp.PlotCollection, list[Artist]]:
    """Plot the ETI bands of `draws` against `x`, one panel per entry of `panels`.

    Returns the plot collection and the band handles, labeled with the `label` prefix.
    """
    pc = az.plot_lm(
        predictions_to_datatree(np.asarray(draws), x, panels),
        y="obs",
        x="t",
        plot_dim="time",
        ci_prob=CI_PROBS,
        smooth=False,
        visuals={
            "ci_band": {"color": color},
            "observed_scatter": False,
            "pe_line": False,
            "xlabel": False,
            "ylabel": False,
        },
        aes={"alpha": ["prob"]},
        alpha=CI_ALPHAS,
        col_wrap=1,
        figure_kwargs={"figsize": figsize, "sharex": True},
    )
    handles = []

    for prob in CI_PROBS:
        band = pc.viz["ci_band"]["t"].sel(series=panels[0], prob=prob).item()
        band.set_label(f"{label}{eti_label(prob)}")
        handles.append(band)

    return pc, handles


# the Kalman filter of dynestyx; without a configuration, `Filter()` is an approximate filter
kalman = Filter(filter_config=KFConfig(filter_source="cd_dynamax"))
# (quarters, 1): a series that is zero in the first quarter; the model reads only this quarter
zero_series = jnp.zeros((num_quarters, 1))

rng_key, rng_subkey = random.split(rng_key)
prior_predictive = Predictive(
    MODELS["local linear trend"], num_samples=1_000, return_sites=["forecast"]
)

with DiscreteTimeSimulator(n_simulations=1), kalman:
    # (sample, quarters - 1, 1)
    prior_obs = prior_predictive(rng_subkey, zero_series, zero_series[:1])["forecast"]

# (sample, quarters - 1, 2): the series from the second quarter on, and its growth per quarter
prior_draws = jnp.concatenate([prior_obs, jnp.diff(prior_obs, axis=1, prepend=0.0)], axis=-1)

panels = ["growth since 1948Q1", "growth per quarter"]
pc, handles = plot_bands(
    prior_draws, date_num[1:], panels, color="C3", label="prior ", figsize=(12, 9)
)

observed_growth = jnp.diff(data, axis=0)  # (quarters - 1, 3)
# (quarters - 1, 2): the 94% ETI of the growth per quarter; `az.eti` reduces the last axis
growth_eti = az.eti(np.asarray(prior_draws[..., 1]).T, prob=CI_PROB)
inside = ((growth_eti[:, :1] <= observed_growth) & (observed_growth <= growth_eti[:, 1:])).mean()

for j, (panel, observed) in enumerate(zip(panels, (data[1:], observed_growth), strict=True)):
    ax = pc.get_target("t", {"series": panel})
    lines = ax.plot(date_num[1:], observed, label=list(SERIES))
    format_dates(ax)
    low, high = az.eti(np.asarray(prior_draws[:, -1, j]), prob=CI_PROB)  # the last quarter
    ax.set(ylabel="percent")
    ax.set_title(f"{panel}: prior {eti_label(CI_PROB)} from {low:.0f} to {high:.0f} in 2008Q1")

pc.viz["figure"].item().legend(
    handles=[*handles, *lines],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncols=5,
)
pc.viz["figure"].item().suptitle(
    f"Prior predictive check: {percent_label(float(inside), 1)} of the observed growth rates\n"
    f"are inside the prior {eti_label(CI_PROB)} of their quarter",
    **TITLE,
);
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-12-output-1.png)

The priors are weak on purpose, and the check shows what they permit:

- **Growth since 1948Q1.** In 2008Q1 the $`94\%`$ ETI of the prior runs from $`-990`$ to $`1{,}577`$ percent, where the three series are between $`200`$ and $`323`$. The band is this wide because the slope is a random walk, and its changes add up over $`240`$ quarters.
- **Growth per quarter.** In 2008Q1 the $`94\%`$ ETI runs from $`-9`$ to $`11`$ percent per quarter, and $`100.0\%`$ of the observed growth rates are inside the $`94\%`$ band of their quarter.

So the priors put the growth of one quarter on the scale of the data, and they leave the size of the long swings to the data.

## Inference

We fit the five models of the example. One evaluation of the posterior density is one run of the Kalman filter over the $`241`$ quarters. We sample with **microcanonical Langevin Monte Carlo (MCLMC)** ([Robnik et al., 2023](https://jmlr.org/papers/v24/22-1450.html)). [BlackRo](https://juanitorduz.github.io/blackro/) runs the samplers of BlackJAX on a NumPyro model, and its `blackro.mclmc(model)` is a kernel for the `MCMC` class of NumPyro. MCLMC has no accept or reject step, so its draws have a small bias, which the step size controls. The [comparing inference methods](inference_methods_comparison.md) example describes the sampler.

We run four chains under the `Filter`. Successive steps of MCLMC are close to each other, so we keep every tenth step. For every draw, the filter also records its log-likelihood and the mean and the covariance matrix of the states of every quarter. We do not need these sites here, so `handlers.block` hides them.

``` python
# the deterministic sites of the filter: the covariances alone are 123 MB per fit
RECORDED = (
    "f_marginal_loglik",
    *(f"f_filtered_states_{part}" for part in ("mean", "cov", "cov_diag")),
)


def series_data(name: str) -> Float[Array, "t_obs 1"]:
    """One series as a `(quarters, 1)` array."""
    index = list(SERIES).index(name)
    return data[:, index : index + 1]


rng_key, *fit_keys = random.split(rng_key, len(FITS) + 1)
fits, seconds = {}, {}

for key, (label, (name, trend)) in zip(fit_keys, FITS.items(), strict=True):
    fits[label] = MCMC(
        blackro.mclmc(handlers.block(MODELS[trend], hide=RECORDED)),
        num_warmup=2_000,
        num_samples=10_000,
        thinning=10,
        num_chains=NUM_CHAINS,
        progress_bar=False,
    )
    y = series_data(name)
    start = perf_counter()

    with kalman:
        fits[label].run(key, y, y)  # the series is the covariate array and the data

    jax.block_until_ready(fits[label].get_samples())
    seconds[label] = perf_counter() - start
```

We check every fit with three numbers over all its parameters:

- the largest $`\hat{R}`$ ([Vehtari et al., 2021](https://doi.org/10.1214/20-BA1221)), which compares the chains: a value below $`1.01`$ means that they agree
- the smallest bulk **effective sample size (ESS)**, the number of independent draws with the same information about the center of the posterior
- the smallest tail ESS, the same for the tails of the posterior

The function `diagnose` computes them with ArviZ. The cell asserts for every fit that the largest $`\hat{R}`$ is below $`1.01`$ and that the bulk ESS is above $`400`$. The figure shows the wall time of every fit, with the three numbers.

``` python
def diagnose(draws: xr.DataTree) -> dict[str, float]:
    """Compute the largest r_hat and the smallest bulk and tail ESS over all the variables."""
    summary = az.summary(draws, kind="diagnostics", round_to="none")
    return {
        "r_hat": float(summary["r_hat"].max()),
        "ess_bulk": float(summary["ess_bulk"].min()),
        "ess_tail": float(summary["ess_tail"].min()),
    }


# the draws by chain; `az.from_numpyro` would run the model with no handler around it
idata = {
    label: az.from_dict(
        {"posterior": {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}}
    )
    for label, mcmc in fits.items()
}
diagnostics = {label: diagnose(draws) for label, draws in idata.items()}

bar_labels = [
    f"{seconds[label]:.0f} s: largest r_hat {numbers['r_hat']:.3f}, smallest ESS "
    f"{numbers['ess_bulk']:,.0f} (bulk) and {numbers['ess_tail']:,.0f} (tail)"
    for label, numbers in diagnostics.items()
]

fig, ax = plt.subplots(figsize=(12, 4))
bars = ax.barh(list(fits), list(seconds.values()))
ax.bar_label(bars, labels=bar_labels, padding=4)
ax.invert_yaxis()
ax.set(xlabel="wall time (seconds)", xlim=(0, 3 * max(seconds.values())))
ax.set_title("Diagnostics of the five MCLMC fits", **TITLE)

for numbers in diagnostics.values():
    assert numbers["r_hat"] < 1.01
    assert numbers["ess_bulk"] > 400
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-14-output-1.png)

The five fits pass the checks. A fit takes about $`40`$ seconds. The largest $`\hat{R}`$ is $`1.005`$, the smallest bulk ESS is $`1{,}014`$ and the smallest tail ESS is $`536`$, of $`4{,}000`$ draws.

The next figure shows the draws of the output model, with the estimates of the example as dashed lines. The function `to_sites` gives these estimates the names and the units of our sites: a variance becomes a standard deviation in percent, and the frequency $`\lambda`$ becomes the period.

``` python
ESTIMATE_LABEL = "statsmodels, the fit of the example"


def to_sites(
    result: UnobservedComponentsResultsWrapper, percent: float = 100.0
) -> dict[str, float]:
    """Return the estimates of statsmodels under the names and in the units of our sites.

    `percent` is the factor from the unit of the fitted series to percent: 100 for `log x`.
    """
    estimates = dict(zip(result.model.param_names, result.params, strict=True))
    damping = estimates["damping.cycle"]
    names = {"irregular": "irregular", "level": "level", "slope": "trend", "cycle": "cycle"}
    sites = {
        f"sigma_{ours}": percent * np.sqrt(estimates[f"sigma2.{theirs}"])
        for ours, theirs in names.items()
        if f"sigma2.{theirs}" in estimates  # the smooth trend has no level disturbance
    }
    return sites | {
        "cycle_damping": damping,
        "cycle_period": 2 * np.pi / estimates["frequency.cycle"],
        "cycle_scale": sites["sigma_cycle"] / np.sqrt(1 - damping**2),
    }


estimates = {label: to_sites(result) for label, result in statsmodels_fits.items()}

pc = az.plot_trace_dist(idata[OUTPUT], compact=True, figure_kwargs={"figsize": (12, 17)})
pc.map(
    azp.visuals.vline,
    "statsmodels",
    data=xr.Dataset(estimates[OUTPUT]),
    coords={"column": "dist"},  # the density panels
    ignore_aes="all",
    color="black",
    linestyle="--",
)
fig = pc.viz["figure"].item()
fig.legend(
    [Line2D([], [], color="black", linestyle="--")], [ESTIMATE_LABEL], loc="outside lower center"
)
fig.suptitle("Output, local linear trend: the draws of MCLMC", **TITLE);
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-15-output-1.png)

The four chains have the same densities, and the traces have no trend:

- **Period.** The density of the period has its mode at about $`18`$ quarters and a right tail that reaches the upper bound of $`48`$.
- **statsmodels.** Every estimate of the example is at a value where the posterior has density. The estimates of the period, about $`14`$ quarters, and of the damping, about $`0.87`$, are in the left tails.

## Parameters

Table I of Harvey and Jaeger, which the example reproduces, lists the estimates of the five models. We show it as two forest plots, in the units of our sites: one for the four standard deviations and the damping, and one for the period. A row is one fit. The table reports variances of $`\log x_t`$ times $`10^7`$, which is $`1{,}000 \, \sigma^2`$ for a standard deviation $`\sigma`$ in percent.

The plots have three markers for statsmodels. The crosses are the estimates of the example. The other two are new fits of the two price models, with our series $`y_t`$ in the place of $`\log x_t`$:

- **Diamonds.** A second run of the optimizer for the model of the example. The model does not depend on the unit of the series, but the path of the optimizer does. The cell asserts that this run reaches a higher value of the likelihood of the example than the example itself.
- **Plus signs.** A fit with the initial distribution of our model: the priors of the initial level and of the initial slope, the stationary distribution of the cycle, and a likelihood with all the quarters. The function `with_our_start` sets this distribution.

``` python
def with_our_start(model: sm.tsa.UnobservedComponents) -> sm.tsa.UnobservedComponents:
    """Give a statsmodels model for our series the initial distribution of our model."""
    initial_level, initial_slope = elicited["level_init"], elicited["slope_init"]
    initialization = Initialization(model.k_states)
    initialization.set(
        (0, 2),  # the level and the slope
        "known",
        constant=[initial_level.mu, initial_slope.mu],
        stationary_cov=np.diag([initial_level.sigma**2, initial_slope.sigma**2]),
    )
    initialization.set((2, 4), "stationary")  # the two states of the cycle
    model.ssm.initialization = initialization
    model.loglikelihood_burn = 0  # every quarter counts
    return model


rerun_estimates, twin_estimates = {}, {}  # the two new fits of the price models

for label, (name, trend) in FITS.items():
    if name != "prices":
        continue

    series = np.asarray(series_data(name)[:, 0])  # in percent
    rerun = statsmodels_model(series, trend).fit(method="powell", disp=False)
    twin = with_our_start(statsmodels_model(series, trend)).fit(method="powell", disp=False)
    rerun_estimates[label] = to_sites(rerun, percent=1.0)
    twin_estimates[label] = to_sites(twin, percent=1.0)

    # in the unit of the example: a variance in percent is 100**2 variances of log x
    in_log_units = [
        value / 100**2 if parameter.startswith("sigma2") else value
        for parameter, value in zip(rerun.model.param_names, rerun.params, strict=True)
    ]
    example = statsmodels_fits[label]
    assert example.model.loglike(in_log_units) > example.llf

# marker: the estimates of every fit, and the legend label
markers = {
    "x": (estimates, ESTIMATE_LABEL),
    "D": (rerun_estimates, "statsmodels, a second run of the optimizer (prices)"),
    "+": (twin_estimates, "statsmodels, with the initial distribution of our model (prices)"),
}
rows = list(FITS)
# the draws of all the fits with the dimension `fit`; a smooth trend has no `sigma_level`
posterior = xr.concat(
    [idata[label].posterior.to_dataset() for label in rows], dim="fit"
).assign_coords(fit=rows)


def on_rows(values: dict[str, dict[str, float]]) -> xr.Dataset:
    """Put estimates on the rows of the forest plots, with NaN where a fit has none."""
    return xr.Dataset(
        {
            site: ("fit", [values.get(label, {}).get(site, np.nan) for label in rows])
            for site in posterior.data_vars
        },
        coords={"fit": rows},
    )


def plot_forest(var_names: list[str], figsize: tuple[float, float]) -> plt.Figure:
    """Plot the posterior of `var_names` for every fit, with the estimates of statsmodels."""
    pc = az.plot_forest(
        posterior,
        var_names=var_names,
        combined=True,
        point_estimate="mean",
        figure_kwargs={"figsize": figsize},
    )

    for i, (marker, (values, _)) in enumerate(markers.items()):
        pc.map(
            azp.visuals.scatter_x,
            f"statsmodels_{i}",
            data=on_rows(values)[var_names],
            coords={"column": "forest"},
            color="black",
            marker=marker,
            zorder=3,
        )

    fig = pc.viz["figure"].item()
    interval = Line2D([], [], color="C0", linewidth=3, marker="o", markerfacecolor="white")
    fig.legend(
        [
            interval,
            *(Line2D([], [], color="black", marker=m, linestyle="none") for m in markers),
        ],
        [
            f"posterior mean, {eti_label(0.5)} (thick) and {eti_label(CI_PROB)} (thin)",
            *(label for _, label in markers.values()),
        ],
        loc="outside lower center",
    )
    return fig


fig = plot_forest(
    ["sigma_slope", "sigma_level", "sigma_cycle", "cycle_damping", "sigma_irregular"], (12.0, 10.0)
)
fig.suptitle("Standard deviations (percent) and damping", **TITLE);
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-16-output-1.png)

The figure compares the posterior with the estimates of statsmodels:

- **Output and money.** The crosses are inside the $`94\%`$ ETI, or they are at zero, where no draw of a standard deviation can be. The intervals of `sigma_level` and of `sigma_irregular` start close to zero, so the data do not ask for level disturbances or for noise.
- **Prices.** The crosses of the damping are far from the intervals: the example estimates a cycle that dies fast, with a damping of $`0.43`$, where the $`94\%`$ ETI starts at about $`0.85`$. With the smooth trend, the cross of `sigma_cycle` is also just below its interval. This has two causes. First, the optimizer of the example stops at a local maximum of the likelihood: the diamonds have a higher likelihood and a damping of $`0.92`$. Second, the example lets the cycle start at any value, so one early wave that dies out can take the place of the cycle: at the diamonds, `sigma_cycle` is zero. With the initial distribution of our model, the plus signs, statsmodels estimates a damping of $`0.94`$ and a `sigma_cycle` of $`0.26`$, inside the $`94\%`$ ETI.

The second forest plot shows the period of the cycle.

``` python
fig = plot_forest(["cycle_period"], (12.0, 4.5))
fig.suptitle("Period of the cycle (quarters)", **TITLE);
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-17-output-1.png)

The data leave a wide range for the period:

- **Output.** The $`94\%`$ ETI runs from about $`13`$ to $`30`$ quarters, which is about three to seven and a half years. The estimate of statsmodels, $`14`$ quarters, is at its lower end.
- **Prices.** The crosses are at $`6.6`$ quarters, close to the lower bound of $`6`$, and the diamonds at $`10`$ quarters, where the $`94\%`$ ETI starts at about $`11`$ quarters. The plus signs are at $`18`$ quarters, inside the $`94\%`$ ETI.
- **Money.** The $`94\%`$ ETI runs from about $`13`$ to $`46`$ quarters with the local linear trend, next to the upper bound of the prior. The data say that money has slow swings, and they do not fix their length.

## Decomposition

We now read the components of output. `Predictive` runs the model function once per posterior draw under a `Smoother`, which records the mean and the variance of every state in every quarter given the whole series. The level, the slope and the cycle are the first three states. A draw of a component in one quarter is a draw from the Normal distribution with the recorded mean and variance, so the bands carry the uncertainty of the parameters and of the curve. The black lines are the smoothed components of statsmodels, in percent.

**Remark:** The draws are right for every quarter on its own, which is what a band needs. They are not paths, because we draw the quarters independently.

``` python
COMPONENTS = ("level", "slope", "cycle")  # the first three states
smoother = Smoother(smoother_config=KFSmootherConfig(filter_source="cd_dynamax"))
output = series_data("output")

rng_key, key_smoother, key_noise = random.split(rng_key, 3)
predictive = Predictive(
    MODELS["local linear trend"],
    posterior_samples=fits[OUTPUT].get_samples(group_by_chain=True),
    return_sites=["f_marginal_loglik", "f_smoothed_states_mean", "f_smoothed_states_cov_diag"],
    batch_ndims=2,
)

with smoother:
    smoothed = predictive(key_smoother, output, output)

# (chain, draw, quarters, 3): the mean and the variance of the level, the slope and the cycle
means = smoothed["f_smoothed_states_mean"][..., :3]
variances = smoothed["f_smoothed_states_cov_diag"][..., :3]

component_diagnostics = diagnose(
    az.from_dict(
        {"posterior": {name: np.asarray(means[..., i]) for i, name in enumerate(COMPONENTS)}}
    )
)
assert component_diagnostics["r_hat"] < 1.01
assert component_diagnostics["ess_bulk"] > 400

# (sample, quarters, 3): one draw of every component in every quarter for every posterior draw
component_draws = (means + jnp.sqrt(variances) * random.normal(key_noise, means.shape)).reshape(
    -1, num_quarters, 3
)

# the smoothed components of statsmodels: from log(x) to percent since the first quarter
reference = statsmodels_fits[OUTPUT]
reference_curves = {
    "level": 100 * (reference.level["smoothed"] - np.log(tables["output"]["GNPC96"][0])),
    "slope": 100 * reference.trend["smoothed"],
    "cycle": 100 * reference.cycle["smoothed"],
}

pc, handles = plot_bands(
    component_draws[..., :2], date_num, ["level", "slope"], label="posterior ", figsize=(12, 8)
)

for name in ("level", "slope"):
    ax = pc.get_target("t", {"series": name})
    (line,) = ax.plot(date_num, reference_curves[name], color="black", label="statsmodels")
    shade = shade_recessions(ax)
    ax.set(ylabel="percent")
    ax.set_title(name)

pc.viz["figure"].item().legend(
    handles=[*handles, line, shade],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncols=4,
)
pc.viz["figure"].item().suptitle(
    "The trend of output\ncomponent means: largest r_hat "
    f"{component_diagnostics['r_hat']:.3f}, smallest bulk ESS "
    f"{component_diagnostics['ess_bulk']:,.0f}",
    **TITLE,
);
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-18-output-1.png)

The model splits the trend of output into a level and a slope:

- **Level.** The band of the level and the level of statsmodels are on top of each other at the scale of the panel, except in the first two years, where the line of statsmodels starts below the band.
- **Slope.** The growth of the trend is not constant. The $`50\%`$ band moves between about $`0.3`$ and $`1.5`$ percent per quarter, with peaks in 1950, in the mid 1960s, in 1977, in 1984 and in the late 1990s. The $`94\%`$ band is about $`0.8`$ percentage points wide, so the data fix the growth of the trend only roughly.
- **statsmodels.** The slope of statsmodels starts at $`1.9`$, above the band, and it is inside the $`94\%`$ band after 1950. It moves more from year to year than our bands, because its estimate of `sigma_slope` is in the right tail of the posterior.

The component means pass the checks of the parameters, with the numbers in the title of the figure.

The next figure shows the cycle. Its title has the heteroskedasticity statistic of the statsmodels fit. statsmodels predicts every quarter from the earlier quarters. A **standardized prediction error** is the difference between a quarter and its prediction, divided by the standard deviation of this prediction. The statistic is the mean square of these errors in the last third of the sample over that of the first third.

``` python
pc, handles = plot_bands(component_draws[..., 2:], date_num, ["cycle"], label="posterior ")
ax = pc.get_target("t", {"series": "cycle"})
(line,) = ax.plot(date_num, reference_curves["cycle"], color="black", label="statsmodels")
shade = shade_recessions(ax)
ax.axhline(0.0, color="black", linestyle="--")
pc.viz["figure"].item().legend(
    handles=[*handles, line, shade],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncols=4,
)
ax.set(ylabel="percent of output")
# the heteroskedasticity statistic of the statsmodels fit
variance_ratio = reference.test_heteroskedasticity("breakvar")[0, 0]
ax.set_title(
    "The cycle of output\nstandardized errors of statsmodels: mean square, last "
    f"over first third = {variance_ratio:.2f}",
    fontweight="bold",
);
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-19-output-1.png)

The cycle is the business cycle of the example:

- **Recessions.** The cycle falls in every shaded span. The model does not know the dates of the recessions. It finds them because a recession is a fall of output that is too fast for the slope and too long for the irregular component. In the deep recessions, such as those of 1949, 1958, 1975 and 1982, the $`50\%`$ band reaches below $`-3`$ percent.
- **statsmodels.** The cycle of statsmodels has its peaks and its troughs in almost the same quarters, and it is inside the $`94\%`$ band after 1949. It starts at $`7.5`$ percent, where our band is between about $`-1`$ and $`4`$.
- **Volatility.** The swings are smaller after 1984, and the statistic in the title is $`0.26`$: the standardized prediction errors of statsmodels are much smaller in the last third of the sample than in the first. The model has one variance per disturbance for the whole sample, so it cannot describe this change.

The two models differ in the first quarter, where the cycle of statsmodels can start at any value. The next cell gives statsmodels the initial distribution of our model with `with_our_start`, and it runs the Kalman smoother of statsmodels at the first posterior draw, with no optimization.

``` python
def assert_close(ours: Array, theirs: np.ndarray | float, decimals: int) -> None:
    """Assert that two results agree to a number of decimals."""
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=10.0**-decimals)


# the first posterior draw, with the parameters in the order of statsmodels
first = {site: float(values[0]) for site, values in fits[OUTPUT].get_samples().items()}
# our series and our initial distribution
twin = with_our_start(statsmodels_model(np.asarray(output[:, 0]), "local linear trend"))
twin_smoothed = twin.smooth(
    [
        first["sigma_irregular"] ** 2,
        first["sigma_level"] ** 2,
        first["sigma_slope"] ** 2,
        first["sigma_cycle"] ** 2,
        2 * np.pi / first["cycle_period"],
        first["cycle_damping"],
    ]
)
assert_close(smoothed["f_marginal_loglik"][0, 0], twin_smoothed.llf, decimals=6)

twin_components = (twin_smoothed.level, twin_smoothed.trend, twin_smoothed.cycle)

for i, component in enumerate(twin_components):
    assert_close(means[0, 0, :, i], component["smoothed"], decimals=4)
    assert_close(variances[0, 0, :, i], component["smoothed_cov"], decimals=4)
```

The assertions pass. With the same initial distribution, the log-likelihood of statsmodels equals the one of `dynestyx` to six decimals, and the means and the variances of the smoothed components to four. So the two are one model, and the black lines differ from the bands only through the initial distribution and through the estimation: one set of parameter values against a posterior.

## In-Sample Predictive

We now measure how well the five fits reproduce their series. The **in-sample predictive distribution** of a quarter is the distribution of a new value of the series in this quarter, given the whole observed series. [`predict_in_sample`](../../reference/predictive.predict_in_sample.md) draws from it: under the `Smoother`, [state_space](../../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) draws the states of every quarter given the whole series, and it adds the noise of the irregular component. Two metrics of the package compare these draws with the observed series:

- The **continuous ranked probability score (CRPS)**, with [`eval_crps`](../../reference/evaluate.eval_crps.md). For one quarter, it is the mean absolute difference between the draws and the observed value, minus half the mean absolute difference between two draws. It is in the unit of the series, and lower is better.
- The **coverage** of an interval, with [`eval_coverage`](../../reference/evaluate.eval_coverage.md): the share of the quarters with the observed value inside the interval. For a calibrated distribution, the coverage of the $`94\%`$ ETI is close to $`94\%`$.

The next figure shows the mean CRPS of every fit over its quarters, with the coverage of the two intervals.

``` python
rng_key, *predictive_keys = random.split(rng_key, len(FITS) + 1)
in_sample = {}

with smoother:
    for key, (label, (name, trend)) in zip(predictive_keys, FITS.items(), strict=True):
        y = series_data(name)
        # (sample, quarters, 1)
        draws = predict_in_sample(key, MODELS[trend], fits[label].get_samples(), y)
        in_sample[label] = {
            "crps": float(eval_crps(draws, y)),
            "coverage": [float(eval_coverage(draws, y, alpha=prob)) for prob in CI_PROBS],
        }

bar_labels = [
    f"{scores['crps']:.3f}: coverage "
    + " and ".join(
        f"{percent_label(share, 1)} ({eti_label(prob)})"
        for share, prob in zip(scores["coverage"], CI_PROBS, strict=True)
    )
    for scores in in_sample.values()
]

fig, ax = plt.subplots(figsize=(12, 4))
bars = ax.barh(list(in_sample), [scores["crps"] for scores in in_sample.values()])
ax.bar_label(bars, labels=bar_labels, padding=4)
ax.invert_yaxis()
ax.set(xlabel="in-sample CRPS (percent)", xlim=(0, 3 * bars.datavalues.max()))
ax.set_title("In-sample CRPS and coverage of the five fits", **TITLE);
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-21-output-1.png)

All five fits reproduce their series almost exactly:

- **CRPS.** It is between $`0.011`$ and $`0.021`$ percent, where the series grow by about $`1`$ percent per quarter. It mostly reflects the size of the irregular noise, so it does not rank the models.
- **Coverage.** The $`94\%`$ ETI contains $`100.0\%`$ of the quarters, and the $`50\%`$ ETI at least $`99.6\%`$. This is not an error: the states of a quarter are drawn given the whole series, this quarter included, so the draws are centered almost on the observed value.

So these metrics say nothing about a forecast. The next section forecasts quarters that the model did not see.

## Forecast

The sample of the example ends in 2008Q1, and FRED has the quarters after it. So we forecast output with the posterior of the full sample, with no new fit, and we compare the forecast with what happened. We take the $`12`$ quarters from 2008Q2 to 2011Q1 as the **horizon**, the quarters to forecast. They contain most of the recession of 2008 and 2009, so this is a hard window, and one window is an illustration, not an evaluation of the model.

[`forecast`](../../reference/predictive.forecast.md) needs covariates with one row per quarter of the sample and of the horizon. Our covariate array is the series, so [`pad_future`](../../reference/arrays.pad_future.md) appends $`12`$ rows of zeros to it. The model function does not read these rows: they only set the length of the horizon. Under a `DiscreteTimeSimulator`, [state_space](../../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) then draws the new quarters, starting from the states of the last observed quarter. The figure shows the forecast with the last eight years of the sample.

``` python
HORIZON = 12  # quarters after the sample: 2008Q2 to 2011Q1
horizon_end = date(2011, 1, 1)

# output and the recessions again, from 1948Q1 to the end of the horizon
longer_table = read_fred("GNPC96", end=horizon_end)
longer_recession = read_fred("USRECQ", end=horizon_end)["USRECQ"].to_numpy() > 0
longer_num = mdates.date2num(longer_table["observation_date"].to_numpy())
longer_levels = jnp.asarray(longer_table["GNPC96"].to_numpy())
# (quarters + HORIZON, 1): the transformation of the sample, the growth since 1948Q1 in percent
longer_output = 100 * (jnp.log(longer_levels) - jnp.log(longer_levels[0]))[:, None]
future = longer_output[num_quarters:]  # (HORIZON, 1): the quarters that the model did not see
assert future.shape == (HORIZON, 1)

rng_key, rng_subkey = random.split(rng_key)

with DiscreteTimeSimulator(n_simulations=1), kalman:
    # (sample, HORIZON, 1)
    forecast_draws = forecast(
        rng_subkey,
        MODELS["local linear trend"],
        fits[OUTPUT].get_samples(),
        output,
        pad_future(output, HORIZON),
    )

forecast_crps = float(eval_crps(forecast_draws, future))
forecast_coverage = float(eval_coverage(forecast_draws, future, alpha=CI_PROB))

begin = num_quarters - 32  # the figure starts eight years before the end of the sample
pc, handles = plot_bands(
    forecast_draws, longer_num[num_quarters:], ["output"], color="C1", label="forecast "
)
ax = pc.get_target("t", {"series": "output"})
(observed,) = ax.plot(
    longer_num[begin:], longer_output[begin:, 0], color="black", label="observed"
)
shade = shade_recessions(ax, longer_num[begin:], longer_recession[begin:])
pc.viz["figure"].item().legend(
    handles=[*handles, observed, shade],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncols=4,
)
ax.set(ylabel="growth since 1948Q1 (percent, log scale)")
ax.set_title(
    "Forecast of output for 2008Q2 to 2011Q1\n"
    f"CRPS {forecast_crps:.2f}, {percent_label(forecast_coverage)} of the quarters "
    f"inside the forecast {eti_label(CI_PROB)}",
    fontweight="bold",
);
```

![](dynestyx_unobserved_components_files/figure-html/_src-dynestyx_unobserved_components-cell-22-output-1.png)

The model does not expect the recession:

- **Forecast.** The $`50\%`$ band continues the growth of the trend: it is at about $`202`$ to $`203`$ in 2008Q2 and at about $`206`$ to $`214`$ in 2011Q1. After three years, the $`94\%`$ band is about $`21`$ percentage points wide. The bands widen with the horizon, mostly because the slope of the last quarter is uncertain and its error adds up in every quarter. The new disturbances of the slope widen them further.
- **Recession.** Output falls by about $`4`$ percent from 2008Q2 to 2009Q2. It is below the $`50\%`$ band from 2008Q4 on, and below the $`94\%`$ band in the three quarters from 2008Q4 to 2009Q2. So $`75\%`$ of the $`12`$ quarters are inside the $`94\%`$ band. The forecast returns the cycle to zero and continues the trend with its last slope, so it contains no recession.
- **CRPS.** The mean CRPS over the $`12`$ quarters is $`3.49`$ percent of output, which is the growth of about four average quarters.

## Conclusion

We ported the statsmodels example to NumPyro with the data, the two trends and the five fits of the example:

- **Components in state space form.** A trend and a cycle are two functions that return their part of a state space model. The building block [state_space](../../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) gives the model to the Kalman filter of `dynestyx`, which integrates the states out. With the same initial distribution, its results equal those of statsmodels, which the notebook asserts.
- **A posterior next to every estimate.** For output and money, the estimates of the example are inside the posterior intervals or at zero. For the damping and the period of prices they are not: the optimizer of the example stops at a local maximum, and the example lets the cycle start at any value. The posterior also shows what the data fix badly: the level disturbances, the irregular component and the period of the cycle of money.
- **A forecast from the same model function.** With more rows in the covariates than in the data, [state_space](../../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) draws the new quarters. In the sample, the predictive intervals contain almost every quarter, which is no test of the model. After the sample, the forecast continues the trend, and the recession of 2008 and 2009 takes output below the $`94\%`$ band for three quarters.

The approach has two limits:

- **Normal noise.** The Kalman filter is exact because every disturbance is Normal.
- **Constant variances.** Every disturbance has one variance for the whole sample, and output is less volatile after the mid 1980s.

## References

- Harvey, A. C. and Jaeger, A. (1993). [Detrending, stylized facts and the business cycle](https://doi.org/10.1002/jae.3950080302). Journal of Applied Econometrics, 8(3), 231-247.
- statsmodels. [Detrending, Stylized Facts and the Business Cycle](https://www.statsmodels.org/devel/examples/notebooks/generated/statespace_structural_harvey_jaeger.html). The example that this notebook ports.
- Seabold, S. and Perktold, J. (2010). [Statsmodels: Econometric and statistical modeling with Python](https://doi.org/10.25080/Majora-92bf1922-011). Proceedings of the 9th Python in Science Conference.
- Harvey, A. C. (1989). [Forecasting, Structural Time Series Models and the Kalman Filter](https://doi.org/10.1017/CBO9781107049994). Cambridge University Press.
- Durbin, J. and Koopman, S. J. (2012). [Time Series Analysis by State Space Methods](https://doi.org/10.1093/acprof:oso/9780199641178.001.0001), second edition. Oxford University Press.
- Robnik, J., De Luca, G. B., Silverstein, E. and Seljak, U. (2023). [Microcanonical Hamiltonian Monte Carlo](https://jmlr.org/papers/v24/22-1450.html). Journal of Machine Learning Research, 24(311), 1-34.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Bürkner, P.-C. (2021). [Rank-normalization, folding, and localization: An improved $`\hat{R}`$ for assessing convergence of MCMC](https://doi.org/10.1214/20-BA1221). Bayesian Analysis, 16(2), 667-718.
- Icazatti, A., Abril-Pla, O., Klami, A. and Martin, O. A. (2023). [PreliZ: A tool-box for prior elicitation](https://doi.org/10.21105/joss.05499). Journal of Open Source Software, 8(89), 5499.
- Related examples: [trend inflation](trend_inflation.md), [getting started with dynestyx](dynestyx_getting_started.md), [comparing inference methods](inference_methods_comparison.md).
