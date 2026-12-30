# Unobserved components and the business cycle with `numpyro_forecast`

The output of an economy grows over decades, and it rises and falls around this growth in booms and recessions. To describe the business cycle, we first split a series into a **trend** and a **cycle**. The split is not unique, and the cycle that we get depends on the method. [Harvey and Jaeger (1993)](https://doi.org/10.1002/jae.3950080302) show that a mechanical filter can create cycles that are not in the data. They propose a model in the place of a filter: an **unobserved components model**, also called a structural time series model. The model states how the trend and the cycle evolve, and the data estimate both.

In this notebook we port the statsmodels example [Detrending, Stylized Facts and the Business Cycle](https://www.statsmodels.org/devel/examples/notebooks/generated/statespace_structural_harvey_jaeger.html), which follows the paper with `statsmodels.tsa.UnobservedComponents`, to NumPyro and `numpyro_forecast`. We use the data, the models and the five fits of the example. statsmodels estimates the parameters by maximum likelihood. We give them priors and sample their posterior, so every parameter and every component comes with its uncertainty.

We proceed as follows:

1.  **Read Data.** The three quarterly US series of the example: output, prices and money.
2.  **Model Specification.** The model of the example, the idea that makes it easy to fit, and the priors.
3.  **Components.** One function per component (trend, cycle, irregular), each explained and drawn on its own, and the function that adds them.
4.  **Prior Predictive Check.** What the priors say before the data.
5.  **Inference.** The five fits of the example, and their diagnostics.
6.  **Decomposition.** The trend, its slope and the cycle of output.
7.  **Residual Check.** The one-step-ahead prediction errors.
8.  **Comparison with statsmodels.** The same model in statsmodels, the two estimates of the cycle and the table of the parameters.

We do not port the `UnobservedComponents` class. The example needs a trend, a cycle and an irregular component, and we write these three. The class of statsmodels also has seasonal, autoregressive and regression components.

## Prepare Notebook

The first lines turn on double precision, which the Cholesky factor of the covariance matrix of the series needs. All randomness comes from one key, `rng_key`, which we split before every use.

``` python
import warnings

# tqdm warns at import that ipywidgets is not installed; this notebook shows no progress bars.
warnings.filterwarnings("ignore", message="IProgress not found")
# preliz warns at import time when PyMC is not installed; this example does not use PyMC.
warnings.filterwarnings("ignore", message="PyMC not installed", category=UserWarning)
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
from collections.abc import Callable
from datetime import date
from functools import partial
from time import perf_counter
from typing import NamedTuple

import arviz as az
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
from arviz_plots import PlotCollection
from IPython.display import display
from jax import random
from jax.scipy.linalg import cho_solve, solve_triangular
from jaxtyping import Array, Float
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from numpyro.infer import MCMC, NUTS, Predictive
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.structural import UnobservedComponentsResultsWrapper

from numpyro_forecast import Horizon, predict, predictions_to_datatree
from numpyro_forecast.acf import acf
from numpyro_forecast.typing import ForecastModel

CI_PROB = 0.94

az.style.use("arviz-darkgrid")
az.rcParams["stats.ci_kind"] = "hdi"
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

The three series are seasonally adjusted. The example also downloads [`USRECQ`](https://fred.stlouisfed.org/series/USRECQ), which marks the quarters of the recessions of the NBER, and shades them in its figures. The function `read_fred` downloads one series and returns its quarterly values. FRED revises its series, so a later run of this notebook can give slightly different numbers. The stored outputs use the data of 2026-12-30.

``` python
START, END = date(1948, 1, 1), date(2008, 1, 1)  # the sample of the example
SERIES = {"output": "GNPC96", "prices": "GNPDEF", "money": "AMBSL"}  # our names, FRED series


def read_fred(series_id: str) -> pl.DataFrame:
    """Download a series from FRED and return its quarterly values over the sample."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

    with urllib.request.urlopen(url, timeout=60) as response:
        table = pl.read_csv(response.read(), try_parse_dates=True)

    return (
        table.filter(pl.col("observation_date").is_between(START, END))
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

the growth since the first quarter in percent, on the log scale. A change of $`1`$ in $`y_t`$ is a change of about $`1\%`$ in $`x_t`$. The example models $`\log x_t`$. Our series is a shifted and rescaled copy of it, so the model is the same. The three series start at zero and have the same units. So one set of priors serves the three. In *Comparison with statsmodels* we report the parameters in the units of the example.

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


def shade_recessions(ax: Axes) -> Artist:
    """Shade the recessions, label the dates of the axis, and return the patch for a legend."""
    format_dates(ax)
    return ax.fill_between(
        date_num,
        0,
        1,
        # a span ends at the start of the quarter after the recession
        where=recession | np.append(False, recession[:-1]),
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
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(ylabel="growth since 1948Q1 (percent, log scale)")
ax.set_title("Output, prices and money", **TITLE);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-5-output-1.png)

The three series grow over the $`60`$ years, at different speeds and not along straight lines:

- **Output** grows by $`0.84`$ percent per quarter on average. It falls or stops in every shaded span, and it recovers after it.
- **Prices** grow by $`0.83`$ percent per quarter on average: slowly before 1965 and after 1985, and fast in the 1970s.
- **Money** grows by $`1.35`$ percent per quarter on average, and faster after 1960 than before.

So the growth rate of every series changes over the decades, which is what a trend with a moving slope can describe. The falls of output in the recessions are short next to these changes, which is what a cycle can describe. Next, we write the model.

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

With $`\sigma_\eta = \sigma_\zeta = 0`$ the trend is a straight line. The slope disturbances $`\zeta_t`$ bend it slowly, and the level disturbances $`\eta_t`$ shift it from one quarter to the next. Harvey and Jaeger fit two versions. The **unrestricted** model has both disturbances. The **restricted** model sets $`\sigma_\eta = 0`$, which gives a **smooth trend**.

The cycle is a **damped stochastic cycle**. It has a second state $`c^*_t`$, and the pair turns by the angle $`\lambda`$ every quarter and shrinks by the factor $`\rho`$:

``` math
\begin{align*}
c_{t+1} &= \rho \, (c_t \cos \lambda + c^*_t \sin \lambda) + \kappa_{t+1}, & \kappa_t &\sim \text{Normal}(0, \sigma_\kappa) \\
c^*_{t+1} &= \rho \, (-c_t \sin \lambda + c^*_t \cos \lambda) + \kappa^*_{t+1}, & \kappa^*_t &\sim \text{Normal}(0, \sigma_\kappa)
\end{align*}
```

The **damping** $`\rho`$ is between $`0`$ and $`1`$. Without the disturbances the cycle is a cosine wave that dies out. The disturbances keep it alive and change its amplitude and its phase. One turn takes $`p = 2 \pi / \lambda`$ quarters, the **period**. The distribution of the cycle is the same in every quarter, with the mean zero and a standard deviation that we call the **cycle scale** $`s_c`$. The *Cycle* section shows that $`s_c = \sigma_\kappa / \sqrt{1 - \rho^2}`$.

The **irregular** component is white noise, $`\varepsilon_t \sim \text{Normal}(0, \sigma_\varepsilon)`$.

### Curves in the Place of States

The model has four unobserved curves over the quarters: the level, the slope, the cycle and the irregular component. A direct translation to NumPyro samples the curves together with the parameters. We tried this with the two samplers of *Inference*, in runs that are not part of this notebook, and the four chains did not agree. The irregular component is small, so the data fix the sum $`\mu_t + c_t`$ in every quarter almost exactly, while each of the two curves is free.

We use a property of the model in the place of a stronger sampler. Every curve is a sum of Normal variables, so the values of a curve in all the quarters are jointly Normal. Such a curve has a mean and a covariance matrix over the quarters. The three components are independent, so their means and their covariance matrices add. Let $`y`$ be the series as a vector, $`K_\mu`$ and $`K_c`$ the covariance matrices of the level and of the cycle, and $`I`$ the identity matrix. Then

``` math
y \sim \text{MultivariateNormal}\left(\text{E}[\mu], \; K_\mu + K_c + \sigma_\varepsilon^2 I\right).
```

The curves are integrated out, and the sampler sees only the parameters. This is the likelihood that the Kalman filter of statsmodels computes. We get the curves back after the fit, in *Decomposition*.

So a component of our model is a function that samples its parameters and returns the mean and the covariance matrix of its curve. The building block [`predict`](../../reference/models.predict.md) of the package takes noise that is correlated over time as a `MultivariateNormal` with the location zero, and it moves the location to the mean.

### Prior Elicitation

For each prior, we state what we believe on the scale of the data. `pz.maxent` of [PreliZ](https://preliz.readthedocs.io/) takes a family, two bounds and a mass. It returns the member of the family with the largest entropy that puts this mass between the bounds. We use the mass $`94\%`$ for every prior. Recall that $`y_t`$ is in percent, so a value of $`1`$ is one percent of the series.

- **Initial level** $`\mu_1`$: the series starts at zero, and the first level is the first value without its cycle and its noise. A Normal with the mean $`0`$, between $`-10`$ and $`10`$.
- **Initial slope** $`\nu_1`$: the growth per quarter is between $`-1`$ and $`3`$ percent, which is $`-4`$ to $`12`$ percent per year. A Normal.
- **Level disturbance** $`\sigma_\eta`$: a shock moves the level by less than one percent in a quarter. A HalfNormal, below $`1`$.
- **Slope disturbance** $`\sigma_\zeta`$: the growth rate changes by less than half a percentage point from one quarter to the next. A HalfNormal, below $`0.5`$.
- **Cycle scale** $`s_c`$: the size of $`\sigma_\kappa`$ is hard to judge, so we state our belief about the standard deviation of the cycle itself. It is between $`0.2`$ and $`5`$ percent of the series. A Gamma, which has no mass at zero. With a cycle of size zero, the data say nothing about the period and the damping, and the posterior gets a second region with no cycle in it.
- **Damping** $`\rho`$: a business cycle lasts for years, so a shock to the cycle does not die in a quarter. A Beta, between $`0.5`$ and $`0.99`$.
- **Irregular** $`\sigma_\varepsilon`$: the noise of one quarter is below one percent. A HalfNormal, below $`1`$.
- **Period** $`p`$: we do not elicit it. A business cycle lasts between $`1.5`$ and $`12`$ years (Durbin and Koopman, 2012), and statsmodels uses these two values as the bounds of the period for quarterly data. A Uniform between $`6`$ and $`48`$ quarters.

``` python
# the prior mass between the bounds, fixed here and not tied to the plotted intervals
ELICITATION_MASS = 0.94
PERIOD_BOUNDS = (6.0, 48.0)  # quarters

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

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-6-output-1.png)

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

The two parameters of the Gamma are its shape and its rate. The three HalfNormal priors have their largest density at zero. So they do not push a standard deviation away from zero. The data decide whether the trend needs level disturbances and whether the series has noise. The prior of the cycle scale has its mode close to $`1.5`$ percent, and the prior of the damping has its mode close to $`0.85`$. Now that we have the priors, we write the components.

## Components

We now write one function per component. Each function samples the parameters of its component with the priors above, and it returns the mean and the covariances of its curve. The functions take the [`Horizon`](../../reference/models.Horizon.md) of the package, which holds the number of quarters.

### Trend

To find the mean and the covariance of the level, we write it as a function of the initial values and of the disturbances. The slope of quarter $`t`$ is the initial slope plus all the slope disturbances up to $`t`$, and the level adds up the slopes and the level disturbances:

``` math
\begin{align*}
\nu_t &= \nu_1 + \sum_{j=2}^{t} \zeta_j \\
\mu_t &= \mu_1 + (t - 1) \, \nu_1 + \sum_{j=2}^{t-1} (t - j) \, \zeta_j + \sum_{j=2}^{t} \eta_j
\end{align*}
```

The disturbance $`\zeta_j`$ changes the slope of every later quarter, so it moves the level of quarter $`t`$ by $`t - j`$ times its size. In matrix form, with the disturbances as vectors and with $`\tau_t = t - 1`$, the number of quarters since the first one,

``` math
\nu = \nu_1 + B \zeta, \qquad \mu = \mu_1 + \nu_1 \tau + A \zeta + B \eta,
```

where $`B_{tj} = 1`$ for $`j \leq t`$ and $`A_{tj} = \max(t - j, 0)`$. The function `trend_weights` builds the two matrices: `walk` is $`B`$, the weights of a random walk, and `integrated` is $`A`$, the weights of a random walk that is added up a second time.

Let's check the matrix form before we use it. The function `trend_recursion` computes the level and the slope from the two equations of the trend, one quarter after the other. We draw five sets of disturbances and assert that the equations and the matrices give the same paths. The figure shows the paths of the level for the two trends, which share the slope disturbances.

``` python
def trend_weights(duration: int) -> tuple[Float[Array, "time steps"], Float[Array, "time steps"]]:
    """Weight of every disturbance in every quarter: a random walk, and one added up twice."""
    t = jnp.arange(duration, dtype=float)
    # (time, time - 1): the first quarter has no disturbance
    walk = (t[:, None] >= t[None, 1:]).astype(float)
    integrated = jnp.clip(t[:, None] - t[None, 1:], 0.0)
    return walk, integrated


def trend_recursion(
    level_init: float,
    slope_init: float,
    level_shocks: Float[Array, " steps"],
    slope_shocks: Float[Array, " steps"],
) -> tuple[Float[Array, " time"], Float[Array, " time"]]:
    """Compute the level and the slope from the two equations of the trend."""

    def step(state: tuple[Array, Array], shocks: tuple[Array, Array]) -> tuple:
        level, slope = state
        eta, zeta = shocks
        state = (level + slope + eta, slope + zeta)
        return state, state

    init = (jnp.asarray(level_init), jnp.asarray(slope_init))
    _, (level, slope) = jax.lax.scan(step, init, (level_shocks, slope_shocks))
    return jnp.append(init[0], level), jnp.append(init[1], slope)


NUM_PATHS = 5
level_init, slope_init = 0.0, 0.8
rng_key, key_level, key_slope = random.split(rng_key, 3)
# (paths, quarters - 1): the disturbances, with the standard deviations 1 and 0.03
level_shocks = 1.0 * random.normal(key_level, (NUM_PATHS, num_quarters - 1))
slope_shocks = 0.03 * random.normal(key_slope, (NUM_PATHS, num_quarters - 1))

recursion = jax.vmap(partial(trend_recursion, level_init, slope_init))
trend_paths = {
    "smooth trend": recursion(jnp.zeros_like(level_shocks), slope_shocks),
    "local linear trend": recursion(level_shocks, slope_shocks),
}

walk, integrated = trend_weights(num_quarters)
quarter = jnp.arange(num_quarters)
level_paths, slope_paths = trend_paths["local linear trend"]  # (paths, quarters) each
assert jnp.allclose(slope_paths, slope_init + slope_shocks @ walk.T)
assert jnp.allclose(
    level_paths,
    level_init + slope_init * quarter + slope_shocks @ integrated.T + level_shocks @ walk.T,
)

fig, axes = plt.subplots(ncols=2, figsize=(14, 5), sharey=True, layout="constrained")

for ax, (name, (level_path, _)) in zip(axes, trend_paths.items(), strict=True):
    lines = ax.plot(date_num, level_path.T)
    (line,) = ax.plot(date_num, level_init + slope_init * quarter, color="black", linestyle="--")
    format_dates(ax)
    ax.set_title(name)

axes[0].set(ylabel="level")
fig.legend(
    [lines[0], line],
    ["path of the level (one color per path)", "no disturbances"],
    loc="outside lower center",
    ncols=2,
)
fig.suptitle("Paths of the level for each trend", **TITLE);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-7-output-1.png)

The dashed line is the trend with no disturbances, a straight line with the slope $`0.8`$. In the left panel, the slope disturbances bend every path away from this line, slowly and with no kinks: after $`60`$ years the five paths end between about $`125`$ and $`280`$. In the right panel the paths have the same bends, because they share the slope disturbances, and the level disturbances add steps from quarter to quarter. The two assertions pass, so the equations and the matrices give the same paths.

The matrix form gives the covariances. For a matrix $`W`$ and independent disturbances $`u`$ with the standard deviation $`\sigma`$, the covariance matrix of $`W u`$ is $`\sigma^2 W W^\top`$. The initial level and the initial slope have the Normal priors of *Prior Elicitation*. Let $`m_1`$ and $`s_1`$ be the mean and the standard deviation of the prior of $`\mu_1`$, and $`n_1`$ and $`r_1`$ those of the prior of $`\nu_1`$. The two initial values enter the level linearly, so they are part of the curve, and we do not sample them. With $`\mathbf{1}`$ the vector of ones:

``` math
\begin{align*}
\text{E}[\mu] &= m_1 \mathbf{1} + n_1 \tau \\
K_\mu &= s_1^2 \, \mathbf{1} \mathbf{1}^\top + r_1^2 \, \tau \tau^\top + \sigma_\zeta^2 \, A A^\top + \sigma_\eta^2 \, B B^\top \\
\text{Cov}(\nu, \mu) &= r_1^2 \, \mathbf{1} \tau^\top + \sigma_\zeta^2 \, B A^\top
\end{align*}
```

A component returns its curve as a `Curve`, which holds what we need to know about a jointly Normal curve:

- [mean](../../reference/numpyro_forecast.typing.Array.mean.md): the mean of every quarter.
- `cross`: the covariance matrix of the curve with the series $`y`$. For a component that is a term of the sum $`y = \mu + c + \varepsilon`$, this is the covariance matrix of the component itself, because the other terms are independent of it.
- [var](../../reference/numpyro_forecast.typing.Array.var.md): the variance of every quarter.

The function `local_linear_trend` samples the two standard deviations of the disturbances and returns two curves, the level and the slope. The slope is not a term of the series, so its `cross` is its covariance with the level. With `stochastic_level=False` the function leaves $`\sigma_\eta`$ out, which is the smooth trend.

``` python
class Curve(NamedTuple):
    """A jointly Normal curve over the quarters."""

    mean: Float[Array, " time"]
    cross: Float[Array, "time time"]  # covariance with the observed series
    var: Float[Array, " time"]


def local_linear_trend(h: Horizon, stochastic_level: bool = True) -> tuple[Curve, Curve]:
    """Level and slope of a local linear trend, or of a smooth trend."""
    initial_level, initial_slope = elicited["level_init"], elicited["slope_init"]
    sigma_slope = numpyro.sample("sigma_slope", dist.HalfNormal(elicited["sigma_slope"].sigma))

    # these arrays depend only on the number of quarters: JAX computes them once, at compile time
    with jax.ensure_compile_time_eval():
        t = jnp.arange(h.duration, dtype=float)  # (time,): quarters since the first one
        walk, integrated = trend_weights(h.duration)
        # (time, time) each: the covariances for disturbances with the standard deviation one
        walk_cov, integrated_cov = walk @ walk.T, integrated @ integrated.T
        cross_cov = walk @ integrated.T  # the slope in the rows, the level in the columns
        # (time, time): the part of the initial level and of the initial slope
        initial_cov = initial_level.sigma**2 + initial_slope.sigma**2 * t[:, None] * t

    level_cov = initial_cov + sigma_slope**2 * integrated_cov

    if stochastic_level:
        sigma_level = numpyro.sample("sigma_level", dist.HalfNormal(elicited["sigma_level"].sigma))
        level_cov = level_cov + sigma_level**2 * walk_cov

    level = Curve(initial_level.mu + initial_slope.mu * t, level_cov, jnp.diagonal(level_cov))
    slope = Curve(
        jnp.full_like(t, initial_slope.mu),
        initial_slope.sigma**2 * t + sigma_slope**2 * cross_cov,
        # the slope of quarter t has the initial slope and t disturbances
        initial_slope.sigma**2 + sigma_slope**2 * t,
    )
    return level, slope


Trend = Callable[[Horizon], tuple[Curve, Curve]]
TRENDS: dict[str, Trend] = {
    "local linear trend": local_linear_trend,
    "smooth trend": partial(local_linear_trend, stochastic_level=False),
}
```

### Cycle

We need the covariance of the cycle between two quarters. Write the two states as a vector $`z_t = (c_t, c^*_t)^\top`$, so that the two equations of the cycle are

``` math
z_{t+1} = \rho \, R \, z_t + (\kappa_{t+1}, \kappa^*_{t+1})^\top, \qquad
R = \begin{pmatrix} \cos \lambda & \sin \lambda \\ -\sin \lambda & \cos \lambda \end{pmatrix}.
```

The matrix $`R`$ is a rotation by the angle $`\lambda`$. Let $`P`$ be the covariance matrix of $`z_t`$, which is the same in every quarter. One step of the equation gives $`P = \rho^2 R P R^\top + \sigma_\kappa^2 I`$. A rotation leaves a multiple of the identity matrix as it is, so the solution is

``` math
P = s_c^2 \, I, \qquad s_c^2 = \frac{\sigma_\kappa^2}{1 - \rho^2}.
```

This is the cycle scale of *Model Specification*. After $`k`$ quarters, the state is $`(\rho R)^k z_t`$ plus disturbances that are independent of $`z_t`$. The matrix $`R^k`$ is a rotation by the angle $`k \lambda`$, whose first entry is $`\cos(k \lambda)`$. So the covariance of the cycle between two quarters that are $`k`$ quarters apart is

``` math
\text{Cov}(c_t, c_{t+k}) = s_c^2 \, \rho^{k} \cos(\lambda k), \qquad \lambda = \frac{2 \pi}{p}.
```

This is a cosine wave of the period $`p`$ that the damping shrinks. The function `stochastic_cycle` samples the period, the damping and the cycle scale. It computes the formula for every distance $`k`$ once and fills the matrix from these values. It also records $`\sigma_\kappa = s_c \sqrt{1 - \rho^2}`$ as the deterministic site `sigma_cycle`, because this is the parameter that statsmodels reports.

``` python
def stochastic_cycle(h: Horizon) -> Curve:
    """Damped stochastic cycle: a stationary curve with a damped cosine covariance."""
    period = numpyro.sample("cycle_period", dist.Uniform(*PERIOD_BOUNDS))
    damping = numpyro.sample(
        "cycle_damping", dist.Beta(elicited["cycle_damping"].alpha, elicited["cycle_damping"].beta)
    )
    scale = numpyro.sample(
        "cycle_scale", dist.Gamma(elicited["cycle_scale"].alpha, elicited["cycle_scale"].beta)
    )
    numpyro.deterministic("sigma_cycle", scale * jnp.sqrt(1 - damping**2))

    t = jnp.arange(h.duration)  # (time,)
    # (time,): the covariance between two quarters that are 0, 1, ... quarters apart
    autocovariance = scale**2 * damping**t * jnp.cos(2 * jnp.pi * t / period)
    cov = autocovariance[jnp.abs(t[:, None] - t)]  # (time, time)
    return Curve(jnp.zeros(h.duration), cov, jnp.diagonal(cov))
```

We check the formula against the equations of the cycle: the covariance over $`k`$ quarters is the first entry of $`s_c^2 (\rho R)^k`$, which the cell computes with matrix powers. Then we draw paths of the cycle for two values of the damping, with a period of $`24`$ quarters and a cycle scale of $`2`$ percent. `numpyro.handlers.condition` fixes the three parameters of the function at these values.

``` python
# (quarters, 0): the model reads no covariates, only the number of quarters
covariates = jnp.zeros((num_quarters, 0))
cycle_period, cycle_scale = 24.0, 2.0
angle = 2 * jnp.pi / cycle_period
rotation = jnp.array([[jnp.cos(angle), jnp.sin(angle)], [-jnp.sin(angle), jnp.cos(angle)]])

rng_key, rng_subkey = random.split(rng_key)
fig, axes = plt.subplots(ncols=2, figsize=(14, 5), sharey=True, layout="constrained")

for ax, damping in zip(axes, (0.7, 0.95), strict=True):
    values = {"cycle_period": cycle_period, "cycle_scale": cycle_scale, "cycle_damping": damping}

    with numpyro.handlers.condition(data={site: jnp.asarray(v) for site, v in values.items()}):
        cycle = stochastic_cycle(Horizon.from_data(covariates, None))

    from_equations = jnp.stack(
        [
            cycle_scale**2 * jnp.linalg.matrix_power(damping * rotation, k)[0, 0]
            for k in range(num_quarters)
        ]
    )
    assert jnp.allclose(cycle.cross[0], from_equations)

    # (3, quarters): the same key for the two panels
    paths = dist.MultivariateNormal(cycle.mean, covariance_matrix=cycle.cross).sample(
        rng_subkey, (3,)
    )
    ax.plot(date_num, paths.T)
    format_dates(ax)
    ax.set_title(rf"damping $\rho = {damping}$")

axes[0].set(ylabel="cycle")
fig.suptitle("Paths of the cycle for two values of the damping", **TITLE);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-10-output-1.png)

The two panels have the same cycle scale, $`2`$ percent, and most values are between $`-4`$ and $`4`$ in both. With the damping $`0.7`$, a shock loses half of its size in two quarters, and the wave is hard to see. With the damping $`0.95`$, a shock needs more than three years to lose half of its size, and the paths show waves of about six years, the period of $`24`$ quarters. The size and the timing of the waves differ from path to path, and they change along a path. A business cycle looks like the right panel, which is why the prior of the damping has most of its mass above $`0.5`$.

### Irregular

The irregular component is independent from quarter to quarter, so its covariance matrix is $`\sigma_\varepsilon^2`$ times the identity matrix.

``` python
def irregular(h: Horizon) -> Curve:
    """White noise."""
    sigma = numpyro.sample("sigma_irregular", dist.HalfNormal(elicited["sigma_irregular"].sigma))
    cov = sigma**2 * jnp.eye(h.duration)
    return Curve(jnp.zeros(h.duration), cov, jnp.diagonal(cov))
```

### The Model Function

The function `components` calls the three functions and adds the means and the covariance matrices of the three terms of the series. The function `make_model` takes the trend as a function, which is the only part that differs between the unrestricted and the restricted model, and it returns a model function `(covariates, data=None)`. The model gives the mean and the covariance to [predict](../../reference/models.predict.md#numpyro_forecast.models.predict), which registers the site `obs`.

``` python
def components(
    h: Horizon, trend: Trend
) -> tuple[dict[str, Curve], Float[Array, " time"], Float[Array, "time time"]]:
    """Return the curves that we decompose, and the mean and the covariance of the series."""
    level, slope = trend(h)
    cycle = stochastic_cycle(h)
    noise = irregular(h)
    curves = {"level": level, "slope": slope, "cycle": cycle}  # the curves that we plot
    # the series is the sum of the level, the cycle and the irregular component
    mean = level.mean + cycle.mean + noise.mean
    cov = level.cross + cycle.cross + noise.cross
    return curves, mean, cov


def make_model(trend: Trend) -> ForecastModel:
    """Build a `(covariates, data=None)` model from a function for the trend."""

    def model(
        covariates: Float[Array, "time 0"], data: Float[Array, "t_obs 1"] | None = None
    ) -> None:
        h = Horizon.from_data(covariates, data)
        _, mean, cov = components(h, trend)
        # noise correlated over time: `predict` moves its location to the mean, (time, 1)
        predict(h, dist.MultivariateNormal(jnp.zeros(h.duration), cov), mean[:, None])

    return model


models = {name: make_model(trend) for name, trend in TRENDS.items()}

numpyro.render_model(
    models["local linear trend"], model_args=(covariates, data[:, :1]), render_distributions=True
)
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-12-output-1.svg)

The graph has no latent curve and no time plate. The six parameters point at the observed node `obs`, whose distribution is the multivariate Normal over the quarters (`_MVNWithObsAxis` is the name that it has after [predict](../../reference/models.predict.md#numpyro_forecast.models.predict) gives it the observation axis). The node `sigma_cycle` is the deterministic site of the cycle. The smooth trend has the same graph without `sigma_level`.

## Prior Predictive Check

Before we fit the models, we draw series from the priors alone and compare them with the three observed series. The check shows whether the priors put the growth of a series and its changes from quarter to quarter on the right scale. With no data, `Predictive` samples the site `obs` over all the quarters.

We show a distribution over time as two bands, the $`94\%`$ and the $`50\%`$ **highest density interval (HDI)**, the narrowest interval with that mass. The first panel shows the growth since the first quarter, and the second panel shows the growth per quarter, $`y_t - y_{t-1}`$.

``` python
HDI_PROBS = (CI_PROB, 0.5)
HDI_ALPHAS = (0.3, 0.6)  # the 94% band is lighter than the 50% band


def percent_label(share: float, digits: int = 0) -> str:
    r"""Write a share as a percentage in math mode, for example ``$94\%$``."""
    return rf"${share:.{digits}%}$".replace("%", r"\%")


def hdi_label(prob: float) -> str:
    r"""Legend label of an HDI band, for example ``$94\%$ HDI``."""
    return f"{percent_label(prob)} HDI"


def quarter_label(index: int) -> str:
    """Name a quarter of the sample, for example ``1948Q1`` for the index 0."""
    year, quarter = divmod(4 * START.year + index, 4)
    return f"{year}Q{quarter + 1}"


def plot_bands(
    draws: Float[Array, "sample time panels"],
    x: np.ndarray,
    panels: list[str],
    *,
    color: str = "C0",
    label: str = "",
    figsize: tuple[int, int] = (12, 6),
) -> tuple[PlotCollection, list[Artist]]:
    """Plot the HDI bands of `draws` against `x`, one panel per entry of `panels`.

    Returns the plot collection and the band handles, labeled with the `label` prefix.
    """
    pc = az.plot_lm(
        predictions_to_datatree(np.asarray(draws), x, panels),
        y="obs",
        x="t",
        plot_dim="time",
        ci_prob=HDI_PROBS,
        smooth=False,
        visuals={
            "ci_band": {"color": color},
            "observed_scatter": False,
            "pe_line": False,
            "xlabel": False,
            "ylabel": False,
        },
        aes={"alpha": ["prob"]},
        alpha=HDI_ALPHAS,
        col_wrap=1,
        figure_kwargs={"figsize": figsize, "sharex": True},
    )
    handles = []

    for prob in HDI_PROBS:
        band = pc.viz["ci_band"]["t"].sel(series=panels[0], prob=prob).item()
        band.set_label(f"{label}{hdi_label(prob)}")
        handles.append(band)

    return pc, handles


rng_key, rng_subkey = random.split(rng_key)
prior_predictive = Predictive(models["local linear trend"], num_samples=1_000)
prior_obs = prior_predictive(rng_subkey, covariates)["obs"]  # (sample, quarters, 1)
# (sample, quarters - 1, 2): the series from the second quarter on, and its growth per quarter
prior_draws = jnp.concatenate([prior_obs[:, 1:], jnp.diff(prior_obs, axis=1)], axis=-1)

panels = ["growth since 1948Q1", "growth per quarter"]
pc, handles = plot_bands(
    prior_draws, date_num[1:], panels, color="C4", label="prior ", figsize=(12, 9)
)

observed_growth = jnp.diff(data, axis=0)  # (quarters - 1, 3)
assert (observed_growth.min().round(1), observed_growth.max().round(1)) == (-2.6, 5.7)
# (quarters - 1, 2): the 94% HDI of the growth per quarter; `az.hdi` reduces the last axis
growth_hdi = az.hdi(np.asarray(prior_draws[..., 1]).T, prob=CI_PROB)
inside = ((growth_hdi[:, :1] <= observed_growth) & (observed_growth <= growth_hdi[:, 1:])).mean()

for j, (panel, observed) in enumerate(zip(panels, (data[1:], observed_growth), strict=True)):
    ax = pc.get_target("t", {"series": panel})
    lines = ax.plot(date_num[1:], observed)
    format_dates(ax)
    low, high = az.hdi(np.asarray(prior_draws[:, -1, j]), prob=CI_PROB)  # the last quarter
    ax.set(ylabel="percent")
    ax.set_title(
        f"{panel}: prior {hdi_label(CI_PROB)} from {low:.0f} to {high:.0f} in "
        f"{quarter_label(num_quarters - 1)}"
    )

pc.viz["figure"].item().legend(
    [*handles, *lines],
    [handle.get_label() for handle in handles] + list(SERIES),
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncols=5,
)
pc.viz["figure"].item().suptitle(
    f"Prior predictive check: {percent_label(float(inside), 1)} of the observed growth rates\n"
    f"are inside the prior {hdi_label(CI_PROB)} of their quarter",
    **TITLE,
);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-13-output-1.png)

The priors are weak on purpose, and the check shows what they permit:

- **Growth since 1948Q1.** In 2008Q1 the $`94\%`$ HDI of the prior runs from $`-953`$ to $`1{,}280`$ percent, where the three series are between $`200`$ and $`323`$. The band is this wide because the slope is a random walk. The prior of its disturbances permits a change of the growth rate of up to half a point per quarter, and these changes add up over $`240`$ quarters.
- **Growth per quarter.** In 2008Q1 the $`94\%`$ HDI runs from $`-9`$ to $`9`$ percent per quarter. The observed growth rates are between $`-2.6`$ and $`5.7`$, and all of them are inside the $`94\%`$ band of their quarter. The $`50\%`$ band, from about $`-1`$ to $`3`$, contains most of them.

So the priors put the growth of one quarter on the scale of the data, and they leave the size of the long swings to the data. Now that we know what the priors say, we fit the models.

## Inference

The example fits five models: output with the local linear trend, and prices and money with each of the two trends. We fit the same five.

The posterior has five or six dimensions, and one evaluation of its density needs the Cholesky factor of a $`241`$ by $`241`$ matrix, so a gradient is the expensive part. We sample with **microcanonical Langevin Monte Carlo (MCLMC)** ([Robnik et al., 2023](https://jmlr.org/papers/v24/22-1450.html)). [BlackRo](https://juanitorduz.github.io/blackro/) runs the samplers of BlackJAX on a NumPyro model, and its `blackro.mclmc(model)` is a kernel for the `MCMC` class of NumPyro. A step of MCLMC costs two gradients. MCLMC has no accept or reject step. So its draws have a small bias, which the step size controls, and it reports no divergent transitions. The [comparing inference methods](inference_methods_comparison.md) example describes the sampler.

The function `fit` runs four chains. Successive steps of MCLMC are close to each other, so we keep every tenth step.

``` python
FITS = (
    ("output", "local linear trend"),
    ("prices", "local linear trend"),
    ("prices", "smooth trend"),
    ("money", "local linear trend"),
    ("money", "smooth trend"),
)


def series_data(name: str) -> Float[Array, "t_obs 1"]:
    """One series as a `(quarters, 1)` array."""
    index = list(SERIES).index(name)
    return data[:, index : index + 1]


def fit(rng_key: Array, model: ForecastModel, y: Float[Array, "t_obs 1"]) -> tuple[MCMC, float]:
    """Run four MCLMC chains and return the sampler and the wall time in seconds."""
    mcmc = MCMC(
        blackro.mclmc(model),
        num_warmup=2_000,
        num_samples=10_000,
        thinning=10,
        num_chains=NUM_CHAINS,
        progress_bar=False,
    )
    start = perf_counter()
    mcmc.run(rng_key, covariates, y)
    jax.block_until_ready(mcmc.get_samples())
    return mcmc, perf_counter() - start


rng_key, *fit_keys = random.split(rng_key, len(FITS) + 1)
fits, seconds = {}, {}

for key, (name, trend) in zip(fit_keys, FITS, strict=True):
    fits[name, trend], seconds[name, trend] = fit(key, models[trend], series_data(name))
```

We check every fit with three numbers over all its parameters:

- the largest $`\hat{R}`$ ([Vehtari et al., 2021](https://doi.org/10.1214/20-BA1221)), which compares the chains: a value below $`1.01`$ means that they agree
- the smallest bulk **effective sample size (ESS)**, the number of independent draws with the same information about the center of the posterior
- the smallest tail ESS, the same for the tails of the posterior

The function `diagnose` computes them with ArviZ, and the cell asserts them for every fit. The figure shows the wall time of every fit, with the three numbers.

``` python
def diagnose(mcmc: MCMC) -> dict[str, float]:
    """Compute the largest r_hat and the smallest bulk and tail ESS over the parameters."""
    summary = az.summary(az.from_numpyro(mcmc), kind="diagnostics", round_to="none")
    return {
        "r_hat": float(summary["r_hat"].max()),
        "ess_bulk": float(summary["ess_bulk"].min()),
        "ess_tail": float(summary["ess_tail"].min()),
    }


def diagnostics_label(numbers: dict[str, float], seconds: float) -> str:
    """Write the diagnostics of a fit as one line of text."""
    return (
        f"{seconds:.0f} s: largest r_hat {numbers['r_hat']:.3f}, smallest ESS "
        f"{numbers['ess_bulk']:,.0f} (bulk) and {numbers['ess_tail']:,.0f} (tail)"
    )


diagnostics = {key: diagnose(mcmc) for key, mcmc in fits.items()}

for numbers in diagnostics.values():
    assert numbers["r_hat"] < 1.01
    assert numbers["ess_bulk"] > 400

fit_labels = [f"{name}, {trend}" for name, trend in FITS]
fig, ax = plt.subplots(figsize=(12, 4))
bars = ax.barh(fit_labels, list(seconds.values()), color="C0")
ax.bar_label(
    bars,
    labels=[diagnostics_label(diagnostics[key], seconds[key]) for key in FITS],
    padding=4,
)
ax.invert_yaxis()
# room for the labels of the bars
ax.set(xlabel="wall time (seconds)", xlim=(0, 3.2 * max(seconds.values())))
ax.set_title("Diagnostics of the five fits", **TITLE);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-15-output-1.png)

Every fit passes the checks: the largest $`\hat{R}`$ is $`1.006`$, and the smallest bulk ESS is $`799`$ of $`4{,}000`$ draws. Every fit takes about one minute or less, with the compilation. The tail ESS is lower, down to $`278`$ for the price model with the smooth trend, so the ends of the $`94\%`$ intervals of this model are less exact than their centers.

The next figure shows the fit of the output model as a trace plot: the density of the draws of every chain on the left, and the draws in the order of the sampling on the right.

``` python
output_key = ("output", "local linear trend")

pc = az.plot_trace_dist(
    az.from_numpyro(fits[output_key]), compact=True, figure_kwargs={"figsize": (12, 14)}
)
pc.viz["figure"].item().suptitle("Output, local linear trend: the draws of MCLMC", **TITLE);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-16-output-1.png)

The four chains have the same densities, and the traces have no trend. The densities of `sigma_irregular` and `sigma_level` are highest at zero: the data do not ask for noise or for level disturbances in output. The density of the period has its mode at about $`18`$ quarters and a right tail that reaches the upper bound of $`48`$. Near draw $`600`$, one chain stays close to this bound for a short time, so the tail of the period is the part of the posterior that the chains explore the slowest.

MCLMC has no accept step, so we check it once against a sampler that has one: we fit the output model again with the NUTS of NumPyro. The figure has one panel per parameter, in the order and the units of Table I of Harvey and Jaeger and of the example: the variances of the disturbances of the slope, of the level and of the cycle, the damping, the period, and the variance of the irregular component. The variances are those of the series $`\log x_t`$, times $`10^7`$, which is $`1{,}000 \, \sigma^2`$ for a standard deviation $`\sigma`$ of our series in percent.

``` python
# the columns of Table I: the site, its symbol, and whether the site is a standard deviation
TABLE_COLUMNS = {
    "slope": ("sigma_slope", r"$\sigma_\zeta^2 \times 10^7$", True),
    "level": ("sigma_level", r"$\sigma_\eta^2 \times 10^7$", True),
    "cycle": ("sigma_cycle", r"$\sigma_\kappa^2 \times 10^7$", True),
    "damping": ("cycle_damping", r"$\rho$", False),
    "period": ("cycle_period", r"$2 \pi / \lambda$ (quarters)", False),
    "irregular": ("sigma_irregular", r"$\sigma_\varepsilon^2 \times 10^7$", True),
}


def table_units(values: Array, is_scale: bool) -> Array:
    """Turn a standard deviation in percent into a variance of the log series times 1e7."""
    return 1_000 * values**2 if is_scale else values


def plot_parameters(
    rows: dict[str, dict[str, Array]], colors: list[str], figsize: tuple[int, int]
) -> tuple[plt.Figure, np.ndarray, Artist]:
    """Plot the posterior of the parameters of Table I, one row per entry of `rows`.

    Every value of `rows` maps the sites to their draws. Returns the figure, the axes and
    a handle for the legend.
    """
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=figsize, sharey=True, layout="constrained")

    for ax, (name, (site, symbol, is_scale)) in zip(axes.flat, TABLE_COLUMNS.items(), strict=True):
        for row, (draws, color) in enumerate(zip(rows.values(), colors, strict=True)):
            if site not in draws:  # the smooth trend has no level disturbance
                continue

            values = np.asarray(table_units(draws[site], is_scale))

            for prob, width in zip(HDI_PROBS, (1.5, 4.0), strict=True):
                ax.plot(az.hdi(values, prob=prob), [row, row], color=color, linewidth=width)

            ax.plot(values.mean(), row, "o", color=color, markeredgecolor="white")

        ax.set_title(f"{name} {symbol}")

    axes[0, 0].set_yticks(range(len(rows)), list(rows))
    axes[0, 0].invert_yaxis()
    glyph = Line2D([], [], color="black", linewidth=4.0, marker="o", markeredgecolor="white")
    glyph.set_label(
        f"posterior mean, {hdi_label(HDI_PROBS[1])} (thick) and {hdi_label(HDI_PROBS[0])} (thin)"
    )
    return fig, axes, glyph


rng_key, rng_subkey = random.split(rng_key)
nuts = MCMC(
    NUTS(models[output_key[1]], dense_mass=True, target_accept_prob=0.9),
    num_warmup=1_000,
    num_samples=1_000,
    num_chains=NUM_CHAINS,
    progress_bar=False,
)
start = perf_counter()
nuts.run(rng_subkey, covariates, series_data("output"), extra_fields=("diverging",))
jax.block_until_ready(nuts.get_samples())
nuts_seconds = perf_counter() - start
divergences = int(nuts.get_extra_fields()["diverging"].sum())

samplers = {"MCLMC": fits[output_key].get_samples(), "NUTS": nuts.get_samples()}
# the largest difference of the posterior means, in posterior standard deviations of NUTS
mean_gap = max(
    float(jnp.abs(samplers["MCLMC"][site].mean() - draws.mean()) / draws.std())
    for site, draws in samplers["NUTS"].items()
)
assert mean_gap < 0.2

fig, axes, glyph = plot_parameters(samplers, ["C0", "C3"], figsize=(14, 5))
fig.legend(handles=[glyph], loc="outside lower center")
fig.suptitle(
    f"Output: the posterior means differ by at most {mean_gap:.2f} posterior standard deviations\n"
    f"NUTS: {divergences} divergent transitions, "
    f"{diagnostics_label(diagnose(nuts), nuts_seconds)}",
    fontweight="bold",
);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-17-output-1.png)

NUTS is the weaker of the two fits. It takes about twice as long as the MCLMC fit of the same model, and it misses the three limits of a NUTS fit:

- It has $`4`$ divergent transitions, where the limit is none.
- Its largest $`\hat{R}`$ is $`1.022`$, above the limit of $`1.01`$.
- Its smallest bulk ESS is $`233`$, below the limit of $`400`$.

So this check is coarse. The posterior means of the two samplers differ by at most $`0.10`$ posterior standard deviations, which the cell asserts to be below $`0.2`$, and the intervals are close to each other in every panel. A larger bias of MCLMC would show here, and a smaller one would not. Now that the fits are checked, we use them.

## Decomposition

The fit gives the parameters. We now get the curves back. A curve $`f`$ of the model (the level, the slope or the cycle) and the series $`y`$ are jointly Normal. Let $`m_f`$ and $`m_y`$ be the means of the curve and of the series, $`K_{yy}`$ the covariance matrix of the series, $`K_{ff}`$ the covariance matrix of the curve, and $`K_{fy}`$ the covariance of the curve with the series, which is the field `cross` of a `Curve`. Given the parameters, the distribution of the curve given the data is Normal too (Rasmussen and Williams, 2006, equation A.6):

``` math
\begin{align*}
\text{E}[f \mid y] &= m_f + K_{fy} K_{yy}^{-1} (y - m_y) \\
\text{Cov}[f \mid y] &= K_{ff} - K_{fy} K_{yy}^{-1} K_{yf}
\end{align*}
```

These are the formulas of Gaussian process regression. For this model, the Kalman smoother of statsmodels computes the same means and variances. We check the means in *Comparison with statsmodels*.

The function `make_decomposition` builds a second model function from the same components. For every curve, it registers the mean of the first formula as the site `<name>_mean`, and it samples every quarter from a Normal with this mean and with the variance on the diagonal of the second formula. `Predictive` runs this function once per posterior draw, so the draws of a curve carry the uncertainty of the parameters and of the curve.

**Remark:** The draws are right for every quarter on its own, which is what a band needs. They are not paths, because we draw the quarters independently. A quantity of several quarters, such as the change of the cycle over a year, needs draws from the full covariance matrix.

The function also records the vector $`e = L^{-1} (y - m_y)`$, where $`L`$ is the Cholesky factor of $`K_{yy}`$. We use it in *Residual Check*.

``` python
def make_decomposition(trend: Trend) -> ForecastModel:
    """Build a function that draws the curves of a model given the data and the parameters."""

    def decomposition(
        covariates: Float[Array, "time 0"], data: Float[Array, "t_obs 1"] | None = None
    ) -> None:
        h = Horizon.from_data(covariates, data)
        curves, mean, cov = components(h, trend)
        cholesky = jnp.linalg.cholesky(cov[: h.t_obs, : h.t_obs])
        residual = data[:, 0] - mean[: h.t_obs]  # (t_obs,)
        numpyro.deterministic("error", solve_triangular(cholesky, residual, lower=True))

        for name, curve in curves.items():
            cross = curve.cross[:, : h.t_obs]  # (time, t_obs): covariance with the observations
            gain = cho_solve((cholesky, True), cross.T).T  # (time, t_obs): cross @ inv(cov)
            curve_mean = numpyro.deterministic(f"{name}_mean", curve.mean + gain @ residual)
            # round-off can make a small variance negative
            variance = jnp.clip(curve.var - (gain * cross).sum(axis=-1), 1e-12)
            numpyro.sample(name, dist.Normal(curve_mean, jnp.sqrt(variance)).to_event(1))

    return decomposition


def decompose(
    rng_key: Array, trend: str, parameters: dict[str, Array], y: Float[Array, "t_obs 1"]
) -> dict[str, Array]:
    """Draw the curves of a model, one draw per set of parameter values."""
    predictive = Predictive(make_decomposition(TRENDS[trend]), posterior_samples=parameters)
    return predictive(rng_key, covariates, y)


rng_key, rng_subkey = random.split(rng_key)
output = decompose(
    rng_subkey, output_key[1], fits[output_key].get_samples(), series_data("output")
)
```

The next figure shows the decomposition of output: the level with the observed series, the slope, and the cycle. Its title has the largest $`\hat{R}`$ and the smallest bulk ESS of the means of the three curves over all the quarters, which `curve_diagnostics` computes.

``` python
curve_names = ["level", "slope", "cycle"]


def curve_diagnostics(draws: dict[str, Array]) -> tuple[float, float]:
    """Compute the largest r_hat and the smallest bulk ESS of the curve means."""
    means = az.from_dict(
        {
            "posterior": {
                name: np.asarray(draws[f"{name}_mean"]).reshape(NUM_CHAINS, -1, num_quarters)
                for name in curve_names
            }
        }
    )
    r_hat = az.rhat(means)
    ess = az.ess(means, method="bulk")
    return (
        max(float(value.max()) for value in r_hat.data_vars.values()),
        min(float(value.min()) for value in ess.data_vars.values()),
    )


curve_r_hat, curve_ess = curve_diagnostics(output)
assert curve_r_hat < 1.01
assert curve_ess > 400

# (sample, quarters, 3)
curve_draws = jnp.stack([output[name] for name in curve_names], axis=-1)
pc, handles = plot_bands(curve_draws, date_num, curve_names, figsize=(12, 11))

for name in curve_names:
    ax = pc.get_target("t", {"series": name})
    shade = shade_recessions(ax)
    curve_mean = output[f"{name}_mean"].mean(axis=0)  # (quarters,): the posterior mean
    low, high = int(curve_mean.argmin()), int(curve_mean.argmax())
    ax.set(ylabel="percent")
    ax.set_title(
        f"{name}: posterior mean from {curve_mean[low]:.2f} in {quarter_label(low)} "
        f"to {curve_mean[high]:.2f} in {quarter_label(high)}"
    )

ax = pc.get_target("t", {"series": "level"})
(observed,) = ax.plot(date_num, series_data("output")[:, 0], color="black", linewidth=1)
zero = pc.get_target("t", {"series": "cycle"}).axhline(0.0, color="black", linestyle="--")
pc.viz["figure"].item().legend(
    [*handles, observed, zero, shade],
    [handle.get_label() for handle in handles] + ["observed output", "zero", shade.get_label()],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncols=5,
)
pc.viz["figure"].item().suptitle(
    "Decomposition of output\n"
    f"curve means: largest r_hat {curve_r_hat:.3f}, smallest bulk ESS {curve_ess:,.0f}",
    **TITLE,
);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-19-output-1.png)

The model splits output into three curves with clear roles:

- **Level.** The level follows output and leaves out its short swings. Its band is narrow at the scale of the panel.
- **Slope.** The growth of the trend is not constant. Its posterior mean is highest in 1950Q2, at $`1.35`$ percent per quarter, and lowest in 1980Q1, at $`0.45`$. The bands show a second peak in the mid 1960s, and values of about $`0.7`$ after 2001. The $`94\%`$ band is about one percentage point wide, so the data fix the growth of the trend only roughly.
- **Cycle.** The cycle falls in every shaded span. Its posterior mean is lowest in 1949Q4, at $`-5.37`$ percent of output. In the recessions of 1954, 1958, 1975 and 1982 the $`50\%`$ band reaches below $`-3`$. The posterior mean is highest in 1973Q2, at $`3.49`$, before the recession of 1974. After 1984 the swings are smaller, and the $`50\%`$ band stays above $`-2.5`$.

The model does not know the dates of the recessions. It finds them because a recession is a fall of output that is too fast for the slope and too long for the irregular component. The means of the three curves pass the same checks as the parameters, with the numbers in the title of the figure.

## Residual Check

A decomposition always adds up to the data, so it cannot show whether the model is wrong. We check the model with its **one-step-ahead prediction errors**. The vector $`e = L^{-1} (y - m_y)`$ of *Decomposition* holds them. The matrix $`L`$ is lower triangular, so $`e_t`$ depends only on the quarters up to $`t`$. It is the difference between $`y_t`$ and its prediction from the earlier quarters, divided by the standard deviation of this prediction. Harvey (1989) calls this the prediction error decomposition. If the model is right, the $`e_t`$ are independent draws from a standard Normal distribution, for every value of the parameters. The tests at the end of the `summary` of statsmodels, which the example prints for output, check the same errors.

We check three consequences with the errors of every posterior draw of the output model:

- **Size.** About $`4.6\%`$ of the errors are larger than $`2`$ in absolute value.
- **Constant variance.** The errors of the first $`80`$ quarters and of the last $`80`$ quarters have the same variance.
- **No autocorrelation.** For white noise, the autocorrelation at $`95\%`$ of the lags is between $`\pm 1.96 / \sqrt{T}`$, with $`T = 241`$ quarters. We compute the autocorrelations with [`acf`](../../reference/acf.acf.md) of the package.

``` python
MAX_LAG = 16
errors = output["error"]  # (sample, quarters)
# (sample, lags, 1): the autocorrelation of the errors of every draw, without the lag zero
error_acf = acf(errors, MAX_LAG)[:, 1:, None]
lags = np.arange(1, MAX_LAG + 1)
# the 95% bounds of the autocorrelation of white noise
bound = 1.96 / np.sqrt(num_quarters)
outside = (jnp.abs(errors) > 2).mean()
variance_ratio = errors[:, -80:].var() / errors[:, :80].var()

pc, handles = plot_bands(error_acf, lags, ["autocorrelation"], label="posterior ")
ax = pc.get_target("t", {"series": "autocorrelation"})
upper = ax.axhline(bound, color="black", linestyle="--")
ax.axhline(-bound, color="black", linestyle="--")
ax.legend(
    [*handles, upper],
    [handle.get_label() for handle in handles] + [r"$95\%$ bounds of white noise"],
    loc="upper left",
    bbox_to_anchor=(1.01, 1.0),
)
ax.set(xlabel="lag (quarters)", ylabel="autocorrelation")
ax.set_title(
    f"Standardized errors of output: {percent_label(float(outside), 1)} are larger than 2 in absolute "
    f"value,\nvariance of the last 80 quarters over the first 80: {variance_ratio:.2f}",
    fontweight="bold",
);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-20-output-1.png)

The model passes the first check, fails the second, and fails the third at two of the $`16`$ lags:

- **Size.** $`5.5\%`$ of the errors are larger than $`2`$ in absolute value, close to the $`4.6\%`$ of a standard Normal.
- **Constant variance.** The variance of the errors of the last $`80`$ quarters is $`0.23`$ times that of the first $`80`$. Output is much less volatile after the mid 1980s, and the model has one variance per disturbance for the whole sample, so its bands are too narrow early and too wide late. The heteroskedasticity test in the `summary` of the example rejects a constant variance for the same reason.
- **No autocorrelation.** The autocorrelations are small, between about $`-0.2`$ and $`0.2`$, and they are not all inside the bounds. The $`50\%`$ band is below the lower bound at the lags $`13`$ and $`15`$, and it reaches a bound at the lags $`1`$, $`3`$, $`5`$, $`10`$ and $`12`$.

So the model describes the trend and the cycle of output, and it does not describe the change of its volatility. Next, we compare our results with statsmodels.

## Comparison with statsmodels

We now fit the five models with statsmodels, in two ways:

- **The example.** The series is $`\log x_t`$ with its quarterly dates, and the settings are those of the example: the optimizer of Powell, and the default start of the states. The model has four states: the level, the slope and the two states of the cycle. In the first quarter, statsmodels gives each state a Normal distribution with the variance $`10^6`$. It leaves the first four quarters out of the likelihood. These are the fits of the page of the example.
- **Our initial distribution.** The series is our $`y_t`$. The level and the slope start from the Normal priors of *Prior Elicitation*, the cycle starts from its distribution with the cycle scale $`s_c`$, and every quarter counts in the likelihood. From its default start, the optimizer of Powell stops at different points for small changes of the data. So we start the fit with the local linear trend at the estimates of the smooth trend, which is the same model with a level variance of zero.

The second way makes the model of statsmodels the same as ours, and the cell checks this at the estimates of statsmodels. The function `to_sites` gives the estimates the names and the units of our sites, and `log_likelihood` evaluates our likelihood. The assertions say that:

- our log likelihood equals the log likelihood of statsmodels, for the five models
- our means of the level, of the slope and of the cycle given the data equal the smoothed states of statsmodels, for the output model
- our standardized errors equal the standardized one-step-ahead errors of statsmodels, for the output model

``` python
def fit_statsmodels(name: str, trend: str, same_start: bool) -> UnobservedComponentsResultsWrapper:
    """Fit a model with statsmodels by maximum likelihood, with the optimizer of the example.

    Without `same_start`, the series and the settings are those of the example. With it, the
    series is ours and the states start from the initial distribution of our model.
    """
    index = list(SERIES).index(name)
    model = sm.tsa.UnobservedComponents(
        np.asarray(data[:, index] if same_start else jnp.log(levels[:, index])),
        level=trend,
        cycle=True,
        damped_cycle=True,
        stochastic_cycle=True,
        # with quarterly dates, statsmodels bounds the period of the cycle by 1.5 and 12 years
        dates=dates,
        freq="QS",
    )
    assert np.allclose(2 * np.pi / np.array(model.cycle_frequency_bound), PERIOD_BOUNDS[::-1])
    start_params = None

    if same_start:
        # the four states are the level, the slope and the two states of the cycle
        initial_level, initial_slope = elicited["level_init"], elicited["slope_init"]
        initialization = Initialization(model.k_states)
        initialization.set(
            (0, 2),
            "known",
            constant=[initial_level.mu, initial_slope.mu],
            stationary_cov=np.diag([initial_level.sigma**2, initial_slope.sigma**2]),
        )
        initialization.set((2, 4), "stationary")
        model.ssm.initialization = initialization
        # with a proper initial distribution, every quarter counts in the likelihood
        model.loglikelihood_burn = 0

        if trend == "local linear trend":
            # the estimates of the smooth trend, with a level variance of zero in the second place
            smooth = fit_statsmodels(name, "smooth trend", same_start=True)
            start_params = np.insert(smooth.params, 1, 0.0)

    return model.fit(start_params=start_params, method="powell", disp=False)


def to_sites(result: UnobservedComponentsResultsWrapper, scale: float) -> dict[str, Array]:
    """Return the estimates of statsmodels under the names of our sites, each as one draw.

    `scale` turns a standard deviation in the units of the fitted series into percent.
    """
    estimates = dict(zip(result.model.param_names, result.params, strict=True))
    damping = estimates["damping.cycle"]
    sites = {
        "sigma_irregular": scale * np.sqrt(estimates["sigma2.irregular"]),
        "sigma_slope": scale * np.sqrt(estimates["sigma2.trend"]),
        "sigma_cycle": scale * np.sqrt(estimates["sigma2.cycle"]),
        "cycle_period": 2 * np.pi / estimates["frequency.cycle"],
        "cycle_damping": damping,
        "cycle_scale": scale * np.sqrt(estimates["sigma2.cycle"] / (1 - damping**2)),
    }

    if "sigma2.level" in estimates:
        sites["sigma_level"] = scale * np.sqrt(estimates["sigma2.level"])

    return {site: jnp.asarray([value]) for site, value in sites.items()}


def log_likelihood(trend: str, parameters: dict[str, Array], y: Float[Array, "t_obs 1"]) -> Array:
    """Compute the log likelihood of our model at one set of parameter values."""
    values = {site: draws[0] for site, draws in parameters.items()}

    with numpyro.handlers.condition(data=values):
        _, mean, cov = components(Horizon.from_data(covariates, y), TRENDS[trend])

    return dist.MultivariateNormal(mean, covariance_matrix=cov).log_prob(y[:, 0])


# the example: the series log(x) and the settings of statsmodels; ours: our series and start
results = {
    start: {
        (name, trend): fit_statsmodels(name, trend, same_start=start == "ours")
        for name, trend in FITS
    }
    for start in ("example", "ours")
}
estimates = {
    start: {
        key: to_sites(result, scale=100.0 if start == "example" else 1.0)
        for key, result in fitted.items()
    }
    for start, fitted in results.items()
}

for key, (name, trend) in zip(results["ours"], FITS, strict=True):
    ours = log_likelihood(trend, estimates["ours"][key], series_data(name))
    assert jnp.allclose(ours, results["ours"][key].llf, atol=1e-4)

rng_key, rng_subkey = random.split(rng_key)
result = results["ours"][output_key]
at_estimates = decompose(
    rng_subkey, output_key[1], estimates["ours"][output_key], series_data("output")
)

for name, component in (("level", result.level), ("slope", result.trend), ("cycle", result.cycle)):
    assert jnp.allclose(at_estimates[f"{name}_mean"][0], component["smoothed"], atol=1e-6)

assert jnp.allclose(at_estimates["error"][0], result.standardized_forecasts_error[0], atol=1e-6)
```

The assertions pass: with the same initial distribution, the Kalman filter and smoother of statsmodels and our multivariate Normal are one model. The differences that remain come from the start of the states and from the estimation.

The next figure compares the cycle of output: our posterior bands, and the smoothed cycle of the fit of the example in black, in percent.

``` python
pc, handles = plot_bands(output["cycle"][..., None], date_num, ["cycle"], label="posterior ")
ax = pc.get_target("t", {"series": "cycle"})
# (quarters,): the smoothed cycle of the example, from the units of log(x) to percent
example_cycle = 100 * results["example"][output_key].cycle["smoothed"]
cycle_mean = output["cycle_mean"].mean(axis=0)  # (quarters,): our posterior mean
# the correlation over all the quarters, and without the first two years
correlations = [jnp.corrcoef(cycle_mean[k:], example_cycle[k:])[0, 1] for k in (0, 8)]

(line,) = ax.plot(date_num, example_cycle, color="black")
shade = shade_recessions(ax)
ax.axhline(0.0, color="black", linestyle="--")
ax.legend(
    [*handles, line, shade],
    [handle.get_label() for handle in handles] + ["statsmodels, example", shade.get_label()],
    loc="upper left",
    bbox_to_anchor=(1.01, 1.0),
)
ax.set(ylabel="percent of output")
ax.set_title(
    "The cycle of output: correlation of our posterior mean with the example\n"
    f"{correlations[0]:.2f} over all the quarters, {correlations[1]:.2f} without the first eight",
    fontweight="bold",
);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-22-output-1.png)

The two cycles have their peaks and their troughs in the same quarters, and they differ in two ways:

- **Start.** The cycle of the example starts above $`7`$ percent in 1948Q1, where our band is between about $`-1`$ and $`4.5`$. With a variance of $`10^6`$ for its first value, the cycle of statsmodels takes whatever the first quarters leave, and ours starts from a distribution with the standard deviation $`s_c`$. The correlation of the two curves is $`0.84`$ over all the quarters and $`0.94`$ without the first eight.
- **Size.** After the first years, the cycle of the example is inside our $`94\%`$ band, and its troughs are less deep than ours. The estimates below show why: the example gives the cycle of output a smaller variance and a shorter period.

We end with Table I of Harvey and Jaeger and of the example, in the units of the figure of *Inference*. The table has three rows per model: the estimates of the two statsmodels fits, and our posterior means.

``` python
STARTS = {
    "example": ("X", "statsmodels, the example"),
    "ours": ("P", "statsmodels, our initial distribution"),
}
# the values of every model by source: one draw for an estimate, all the draws for the posterior
sources = {label: estimates[start] for start, (_, label) in STARTS.items()} | {
    "posterior mean": {key: fits[key].get_samples() for key in FITS}
}
rows = [
    {"series": name, "trend": trend, "source": source}
    | {
        column: float(table_units(values[name, trend][site], is_scale).mean())
        if site in values[name, trend]
        else None  # the smooth trend has no level disturbance
        for column, (site, _, is_scale) in TABLE_COLUMNS.items()
    }
    for name, trend in FITS
    for source, values in sources.items()
]
table = pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(2))

with pl.Config(tbl_rows=len(rows), tbl_cols=len(table.columns), fmt_str_lengths=40):
    display(table)
```

shape: (15, 9)

| series | trend | source | slope | level | cycle | damping | period | irregular |
|----|----|----|----|----|----|----|----|----|
| str | str | str | f64 | f64 | f64 | f64 | f64 | f64 |
| "output" | "local linear trend" | "statsmodels, the example" | 31.99 | 27.7 | 387.12 | 0.87 | 13.98 | 13.99 |
| "output" | "local linear trend" | "statsmodels, our initial distribution" | 12.74 | 0.0 | 524.83 | 0.91 | 18.39 | 0.0 |
| "output" | "local linear trend" | "posterior mean" | 16.05 | 103.98 | 453.56 | 0.91 | 19.21 | 10.9 |
| "prices" | "local linear trend" | "statsmodels, the example" | 61.92 | 0.0 | 20.71 | 0.43 | 6.56 | 0.0 |
| "prices" | "local linear trend" | "statsmodels, our initial distribution" | 17.16 | 0.0 | 67.28 | 0.94 | 18.06 | 0.0 |
| "prices" | "local linear trend" | "posterior mean" | 30.49 | 12.93 | 45.69 | 0.93 | 18.05 | 2.68 |
| "prices" | "smooth trend" | "statsmodels, the example" | 61.9 | null | 20.7 | 0.43 | 6.55 | 0.0 |
| "prices" | "smooth trend" | "statsmodels, our initial distribution" | 17.14 | null | 67.25 | 0.94 | 18.05 | 0.0 |
| "prices" | "smooth trend" | "posterior mean" | 28.47 | null | 56.99 | 0.93 | 18.74 | 2.83 |
| "money" | "local linear trend" | "statsmodels, the example" | 18.79 | 69.84 | 192.21 | 0.89 | 23.19 | 0.0 |
| "money" | "local linear trend" | "statsmodels, our initial distribution" | 10.48 | 0.0 | 286.19 | 0.95 | 33.55 | 0.0 |
| "money" | "local linear trend" | "posterior mean" | 28.53 | 70.44 | 192.52 | 0.9 | 29.71 | 5.47 |
| "money" | "smooth trend" | "statsmodels, the example" | 18.93 | null | 247.15 | 0.89 | 23.8 | 0.0 |
| "money" | "smooth trend" | "statsmodels, our initial distribution" | 10.28 | null | 286.45 | 0.95 | 33.53 | 0.0 |
| "money" | "smooth trend" | "posterior mean" | 26.27 | null | 252.92 | 0.9 | 31.29 | 5.53 |

The rows of the example reproduce the table on its page (the development version of the documentation, as of 2026-12-30). The damping agrees with the page to its printed digits for the five models, and the period to within $`0.04`$ quarters. The variances differ from the page by less than $`1\%`$, except in the money model with the local linear trend. There we get a level variance of $`69.84`$ where the page has $`63.68`$, and the slope variance and the cycle variance differ by $`1\%`$ and $`2\%`$.

In the table of the page, the first two columns of the three unrestricted rows are swapped: the column with the header $`\sigma_\zeta^2`$ holds the variance of the level disturbances. We read the estimates by their names.

The last figure shows the table with the posterior in the place of a point estimate. The two markers are the estimates of the two statsmodels fits.

``` python
fig, axes, glyph = plot_parameters(
    {label: fits[key].get_samples() for label, key in zip(fit_labels, FITS, strict=True)},
    [SERIES_COLORS[name] for name, _ in FITS],
    figsize=(14, 7),
)

markers = {}

for ax, (site, _, is_scale) in zip(axes.flat, TABLE_COLUMNS.values(), strict=True):
    for row, key in enumerate(FITS):
        for start, (marker, _) in STARTS.items():
            if site in estimates[start][key]:
                value = table_units(estimates[start][key][site][0], is_scale)
                (markers[start],) = ax.plot(value, row, marker, color="black")
                markers[start].set(markersize=9, markerfacecolor="none")

fig.legend(
    [glyph, *markers.values()],
    [glyph.get_label(), *(label for _, label in STARTS.values())],
    loc="outside lower center",
    ncols=3,
)
fig.suptitle("Table I: the parameters of the five models", **TITLE);
```

![](unobserved_components_files/figure-html/_src-unobserved_components-cell-24-output-1.png)

The figure shows what the data fix and what they do not:

- **Output.** The three sets of results agree on a persistent cycle. The damping is $`0.87`$ in the example, and $`0.91`$ with our initial distribution and in the posterior mean. The period is $`13.98`$ quarters in the example, $`18.39`$ with our initial distribution and $`19.21`$ in the posterior mean. Its $`94\%`$ HDI runs from about $`12`$ to $`27`$ quarters, which is three to seven years.
- **Level disturbances.** The $`50\%`$ HDI of the level variance starts at zero for the three series. With our initial distribution, the maximum likelihood fit starts at a level variance of zero and stays there for the three series. The damping and the period of prices and of money change little between the two trends. The posterior mean of the cycle variance is larger with the smooth trend, because the cycle takes over what the level disturbances explained. The data do not ask for level disturbances, so the restriction of Harvey and Jaeger costs little.
- **Irregular.** The $`50\%`$ HDI of the irregular variance starts at zero for every model. The series have almost no noise that the trend and the cycle do not explain.
- **Prices.** The example estimates a short and weak cycle, with a damping of $`0.43`$ and a period of $`6.55`$ to $`6.56`$ quarters. With our initial distribution, maximum likelihood gives a damping of $`0.94`$ and a period of about $`18`$ quarters, close to the posterior means. The two statsmodels fits differ in the start of the states, in the units of the series and in the path of the optimizer, and we did not separate the three. So the maximum likelihood estimate of the cycle of prices changes with the settings of the fit. The posterior puts the damping of prices between about $`0.87`$ and $`0.99`$, far from the estimate of the example.
- **Money.** The $`94\%`$ HDI of the period runs from about $`14`$ to $`47`$ quarters with the local linear trend and from about $`17`$ to $`48`$ with the smooth trend, next to the upper bound of the prior. The data say that money has slow swings, and they do not fix their length.
- **Maximum likelihood and the posterior.** The estimates with our initial distribution are inside the $`94\%`$ HDI of every parameter, or at zero, the lower end of the interval of a variance. A point estimate shows one value, and for a variance this value is often zero. The posterior shows how wide the range of plausible values is, which matters most for the parameters that the data fix badly.

## Conclusion

We ported the statsmodels example to NumPyro with the data, the two trends and the five fits of the example:

- **Components as curves.** A trend, a cycle and an irregular component are three functions that return a mean and a covariance matrix. The model adds them and gives the sum to [predict](../../reference/models.predict.md#numpyro_forecast.models.predict) as one multivariate Normal distribution. The parameters are the only sample sites, so the fit has five or six dimensions.
- **The same model as statsmodels.** With the same initial distribution, our likelihood, our decomposition and our prediction errors equal those of the Kalman filter and smoother of statsmodels, which the notebook asserts.
- **Uncertainty.** The posterior shows that the data fix the damping of the three cycles, and that they say little about the level disturbances, the irregular component and the period of the cycle of money. The maximum likelihood estimates of the cycle of prices change with the settings of the fit.
- **Stylized facts.** The cycle of output falls in every recession of the NBER, and the posterior mean of the growth of its trend moves between $`0.45`$ and $`1.35`$ percent per quarter.

The approach has these limits:

- **Cost.** The likelihood needs the Cholesky factor of a matrix with one row per quarter, so its cost grows with the cube of the length of the series. For a long series, a Kalman filter has a cost that is linear in the length: see [getting started with dynestyx](dynestyx_getting_started.md) for the [state_space](../../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) building block of the package.
- **Normal noise.** The curves can be integrated out because every disturbance is Normal. A model with other disturbances needs the curves as sample sites.
- **Constant variances.** Every disturbance has one variance for the whole sample, and the residual check shows that output is less volatile after the mid 1980s.
- **No forecast.** The example estimates and decomposes, and so does this notebook. No result here measures the quality of a forecast, which [`backtest`](../../reference/evaluate.backtest.md) does in the [trend inflation](trend_inflation.md) example for a related model.

Two next steps are short:

1.  **Forecast.** Pass covariates with more rows than the data. [predict](../../reference/models.predict.md#numpyro_forecast.models.predict) then conditions the multivariate Normal on the observed quarters, [`forecast`](../../reference/predictive.forecast.md) draws the new quarters, and the function that `make_decomposition` builds returns the curves over the horizon, because every `Curve` has its covariance with the observed quarters.
2.  **More components.** A seasonal component or a regression term is one more function that returns a `Curve`, added in `components`.

## References

- Harvey, A. C. and Jaeger, A. (1993). [Detrending, stylized facts and the business cycle](https://doi.org/10.1002/jae.3950080302). Journal of Applied Econometrics, 8(3), 231-247.
- statsmodels. [Detrending, Stylized Facts and the Business Cycle](https://www.statsmodels.org/devel/examples/notebooks/generated/statespace_structural_harvey_jaeger.html). The example that this notebook ports.
- Seabold, S. and Perktold, J. (2010). [Statsmodels: Econometric and statistical modeling with Python](https://doi.org/10.25080/Majora-92bf1922-011). Proceedings of the 9th Python in Science Conference.
- Harvey, A. C. (1989). [Forecasting, Structural Time Series Models and the Kalman Filter](https://doi.org/10.1017/CBO9781107049994). Cambridge University Press.
- Durbin, J. and Koopman, S. J. (2012). [Time Series Analysis by State Space Methods](https://doi.org/10.1093/acprof:oso/9780199641178.001.0001), second edition. Oxford University Press.
- Rasmussen, C. E. and Williams, C. K. I. (2006). [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/). MIT Press.
- Robnik, J., De Luca, G. B., Silverstein, E. and Seljak, U. (2023). [Microcanonical Hamiltonian Monte Carlo](https://jmlr.org/papers/v24/22-1450.html). Journal of Machine Learning Research, 24(311), 1-34.
- Robnik, J. and Seljak, U. (2024). [Fluctuation without dissipation: Microcanonical Langevin Monte Carlo](https://arxiv.org/abs/2303.18221). arXiv:2303.18221.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Bürkner, P.-C. (2021). [Rank-normalization, folding, and localization: An improved $`\hat{R}`$ for assessing convergence of MCMC](https://doi.org/10.1214/20-BA1221). Bayesian Analysis, 16(2), 667-718.
- Icazatti, A., Abril-Pla, O., Klami, A. and Martin, O. A. (2023). [PreliZ: A tool-box for prior elicitation](https://doi.org/10.21105/joss.05499). Journal of Open Source Software, 8(89), 5499.
- Data: [GNPC96](https://fred.stlouisfed.org/series/GNPC96) and [GNPDEF](https://fred.stlouisfed.org/series/GNPDEF) of the U.S. Bureau of Economic Analysis, and [AMBSL](https://fred.stlouisfed.org/series/AMBSL) and [USRECQ](https://fred.stlouisfed.org/series/USRECQ) of the Federal Reserve Bank of St. Louis. All four are retrieved from FRED, Federal Reserve Bank of St. Louis.
- Related examples: [trend inflation](trend_inflation.md), [getting started with dynestyx](dynestyx_getting_started.md), [comparing inference methods](inference_methods_comparison.md).
