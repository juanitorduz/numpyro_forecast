# Kernel-based time-varying regression (KTR) with `numpyro_forecast`

A regression coefficient is not always constant in time. For example, the effect of an advertising channel on sales can decrease when the audience saturates, and it can increase again after a new campaign. A model with a **time-varying coefficient** gives every time step its own coefficient, and a prior makes the coefficients of neighboring time steps similar.

**Kernel-based time-varying regression (KTR)** is such a model. [Ng, Wang and Dai (2021)](https://arxiv.org/abs/2106.03322) developed it at Uber for marketing mix models, and it is part of [Orbit](https://github.com/uber/orbit), the package of Uber for Bayesian time series forecasting ([Ng et al., 2020](https://arxiv.org/abs/2004.08492)). KTR does not sample one coefficient per time step. It samples the coefficient at a small number of time points, the **knots**, and a **kernel** turns the knot values into a smooth curve over all time steps.

In this notebook we write the KTR model of Orbit ([`orbit/pyro/ktr.py`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/pyro/ktr.py)) as a NumPyro ([Phan et al., 2019](https://arxiv.org/abs/1912.11554)) model function, and we reproduce the three results of the Orbit tutorial [Kernel-based Time-varying Regression - Part IV](https://orbit-ml.readthedocs.io/en/stable/tutorials/ktr4.html) on the simulated data of that tutorial:

- **Coefficient curves.** The posterior of the two coefficient curves against the true curves.
- **Regressor sign.** The same curves when the model knows that the coefficients are positive.
- **Time-point coefficient priors.** The same curves when we also know the coefficients on some days, for example from an experiment.

We do not port the whole Orbit API. We elicit the priors with [PreliZ](https://preliz.readthedocs.io/), we sample the posterior with the No-U-Turn sampler (NUTS) through [BlackRo](https://juanitorduz.github.io/blackro/), and we score the forecast of 30 days that the fit does not see. The *Appendix* replaces the kernel with a Hilbert space Gaussian process.

## Prepare notebook

BlackRo (`pip install blackro`) runs the samplers of [BlackJAX](https://blackjax-devs.github.io/blackjax/) on a NumPyro model. All randomness of the model fits comes from one key, `rng_key`, which we split before every use.

``` python
import warnings

# tqdm warns at import that ipywidgets is not installed; this notebook shows no progress bars.
warnings.filterwarnings("ignore", message="IProgress not found")
# preliz warns at import time when PyMC is not installed; this example does not use PyMC.
warnings.filterwarnings("ignore", message="PyMC not installed", category=UserWarning)
# arviz-plots warns whenever `aes` maps `alpha`, even to `["prob"]` as the plots below do.
warnings.filterwarnings(
    "ignore", message="When multiple credible intervals are plotted", category=UserWarning
)

import numpyro

# one device per chain, so the chains run in parallel; this comes before JAX starts
NUM_CHAINS = 4
numpyro.set_host_device_count(NUM_CHAINS)
# BlackJAX recommends double precision for the low-rank warmup
numpyro.enable_x64()

import math
from collections.abc import Callable
from functools import partial
from typing import Any

import arviz as az
import blackjax
import blackro
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import preliz as pz
import xarray as xr
from arviz_plots import PlotCollection
from blackjax.adaptation.low_rank_adaptation import build_growing_window_schedule
from jax import random
from jaxtyping import Array, Float
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from numpyro.contrib.hsgp.approximation import hsgp_squared_exponential
from numpyro.infer import MCMC, Predictive

from numpyro_forecast import (
    Horizon,
    eval_coverage,
    eval_crps,
    predict,
    predictions_to_datatree,
    to_datatree,
)
from numpyro_forecast.names import future_site
from numpyro_forecast.typing import ForecastModel

az.style.use("arviz-darkgrid")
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

## Kernel smoothing

We start with the construction that gives KTR its name, because the data of the next section and the model use it.

Let $`T`$ be the number of training days. KTR measures time as a fraction of the training window: day $`i`$ has the time $`t_i = i / T`$, so the last training day has the time $`1`$ and the days of the forecast horizon have times above $`1`$. A smooth curve $`f`$ over time is a weighted average of $`K`$ values $`b_1, \dots, b_K`$:

``` math
f(t) = \sum_{k=1}^{K} w_k(t) \, b_k, \qquad \sum_{k=1}^{K} w_k(t) = 1.
```

Each value $`b_k`$ belongs to a time $`\tau_k`$, the **knot**, and $`b_k`$ is the **knot value**. The **kernel weight** $`w_k(t)`$ says how much the knot $`k`$ counts at the time $`t`$, and it is large when $`t`$ is close to $`\tau_k`$. The model samples the $`K`$ knot values, and the curve follows from them. For the coefficient curves, KTR uses the **Gaussian kernel**, whose weight decreases with the squared distance to the knot:

``` math
w_k(t) = \frac{\exp\left(-(t - \tau_k)^2 / (2 \rho^2)\right)}{\sum_{l=1}^{K} \exp\left(-(t - \tau_l)^2 / (2 \rho^2)\right)}.
```

The **bandwidth** $`\rho`$ sets how far the influence of a knot reaches. Every knot has a positive weight at every time, so the curve is smooth. The function `knot_times` places the knots at equal distances from the first to the last training day, on whole days. The function `gaussian_kernel` computes the matrix of the weights with one broadcast, with one row per time and one column per knot.

We use the grid of this notebook for the example: 300 days, of which the first $`T = 270`$ are the training days. The coefficients have $`K = 6`$ knots and the bandwidth $`\rho = 0.15`$, the defaults of Orbit.

``` python
N_DAYS = 300  # days of the series
T_OBS = 270  # training days
COEF_SEGMENTS = 5  # the six knots bound five segments
COEF_RHO = 0.15


def knot_times(t_obs: int, num_segments: int) -> Float[Array, " knots"]:
    """Knots at equal distances from the first to the last training day, as fractions."""
    return (1 + jnp.round(jnp.linspace(0, t_obs - 1, num_segments + 1))) / t_obs


def gaussian_kernel(
    t: Float[Array, " time"], knots: Float[Array, " knots"], rho: float
) -> Float[Array, "time knots"]:
    """Gaussian kernel weights of every knot at every time; each row sums to one."""
    # (time, knots): distance of every time to every knot, in units of the bandwidth
    distance = (t[:, None] - knots) / rho
    weights = jnp.exp(-0.5 * distance**2)
    return weights / weights.sum(axis=-1, keepdims=True)


days = np.arange(1, N_DAYS + 1)
t = jnp.asarray(days / T_OBS)  # (days,), one at the last training day
coef_knots = knot_times(T_OBS, COEF_SEGMENTS)  # (6,)
```

The next figure shows the weights of the six knots over the 300 days, with one line per knot. For the days after the last training day, the weights are those of the last training day: this is the forecast rule of Orbit for the coefficients, and `jnp.minimum(t, 1.0)` is all that it needs.

``` python
# (days, 6): over the horizon, the weights of the last training day
coef_weights = gaussian_kernel(jnp.minimum(t, 1.0), coef_knots, COEF_RHO)

# the weights of the knots 2, 3 and 4 on the day of knot 3
knot_day = round(float(coef_knots[2]) * T_OBS)
neighbor, own, _ = coef_weights[knot_day - 1, 1:4]

_, ax = plt.subplots()
lines = ax.plot(days, coef_weights, color="C0")
dots = ax.scatter(coef_knots * T_OBS, jnp.zeros_like(coef_knots), color="black", zorder=3)
split = ax.axvline(T_OBS, color="black", linestyle="--")
ax.legend(
    [lines[0], dots, split],
    ["weight of a knot\n(one line per knot)", "knot", "last training day"],
    loc="upper left",
    bbox_to_anchor=(1.01, 1.0),
)
ax.set(xlabel="day", ylabel="kernel weight")
ax.set_title(
    f"Kernel weights on day {knot_day}: {own:.2f} for its knot, {neighbor:.2f} for each neighbor",
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-4-output-1.png)

The weights of neighboring knots overlap. On day 109, the day of the third knot, this knot has the weight $`0.53`$ and each of its two neighbors has the weight $`0.22`$. So the curve on a day is an average of several knot values. Now that we have the kernel, we use it to build the data.

## Data

We use the simulation of the Orbit tutorial. The series has 300 days and two regressors $`x_1`$ and $`x_2`$, which are independent standard normal draws. The mean of the response is a level plus the regressors times their coefficients, and the level and the two coefficients change over time:

``` math
y_i = \ell_i + \beta_{i1} \, x_{i1} + \beta_{i2} \, x_{i2} + \varepsilon_i, \qquad \varepsilon_i \sim \text{Normal}(0, 0.1).
```

Here $`y_i`$ is the response of day $`i`$, $`\ell_i`$ is the **level**, which is the part of the mean that does not depend on the regressors, and $`\beta_{ij}`$ is the coefficient of the regressor $`j`$. The three true curves come from a Gaussian kernel with the bandwidth $`0.2`$ and four knots, on the days 1, 100, 200 and 300. The simulation measures time as a fraction of all 300 days.

We draw the regressors and the noise as the Orbit tutorial does, with the legacy generator of NumPy and the seed 2021, so our data are the data of the tutorial. This is the only place where the randomness does not come from `rng_key`.

The Orbit tutorial fits all 300 days. We fit the first 270 days and keep the last 30 days to score the forecast.

``` python
REGRESSORS = ["x1", "x2"]
# knot values of the Orbit tutorial, (knots, 3): the level and the two coefficients
TRUE_KNOT_DAYS = jnp.array([1, 100, 200, 300])
TRUE_KNOT_VALUES = jnp.array(
    [[1.0, 0.1, 0.15], [3.0, 0.01, 0.05], [3.0, 0.01, 0.05], [2.0, 0.05, 0.02]]
)

# (days, 3): the true level and the two true coefficients of every day
true_weights = gaussian_kernel(jnp.asarray(days / N_DAYS), TRUE_KNOT_DAYS / N_DAYS, rho=0.2)
true_curves = true_weights @ TRUE_KNOT_VALUES
true_level, true_coef = true_curves[:, 0], true_curves[:, 1:]

# the regressors and then the noise, in the order of the Orbit tutorial
np.random.seed(2_021)
covariates = jnp.asarray(np.random.normal(0.0, 1.0, (N_DAYS, len(REGRESSORS))))  # (days, 2)
noise = jnp.asarray(np.random.normal(0.0, 0.1, N_DAYS))  # (days,)

# (days, 1): time at axis -2 and one observation dimension at axis -1;
# the regression term is the row-wise product of the regressors and the coefficients
data = (true_level + jnp.einsum("tp,tp->t", covariates, true_coef) + noise)[:, None]

x_train, y_train, y_test = covariates[:T_OBS], data[:T_OBS], data[T_OBS:]
```

The next figure shows the response with the true level in the top panel and the two true coefficient curves in the bottom panel. The dashed line separates the 270 training days from the 30 test days.

``` python
fig, axes = plt.subplots(nrows=2, figsize=(12, 8), sharex=True, layout="constrained")

ax = axes[0]
ax.plot(days, data[:, 0], color="black", linewidth=1, label="response")
ax.plot(days, true_level, color="C3", linewidth=2, label="true level")
ax.set(ylabel="response")

ax = axes[1]

for j, (name, style) in enumerate(zip(REGRESSORS, ("-", ":"), strict=True)):
    ax.plot(
        days, true_coef[:, j], color="black", linestyle=style, label=f"true coefficient of {name}"
    )

ax.set(xlabel="day", ylabel="coefficient", ylim=(0, None))

for ax in axes:
    ax.axvline(T_OBS, color="black", linestyle="--")

axes[0].plot([], [], color="black", linestyle="--", label="last training day")
fig.legend(loc="outside lower center", ncols=5)
fig.suptitle("Simulated response and true coefficients", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-6-output-1.png)

The level explains most of the response, and the regressors explain little:

- The level increases from $`1.4`$ on the first day to $`2.9`$ on day 160, and it decreases to $`2.2`$ on the last day.
- The coefficient of $`x_1`$ decreases from $`0.08`$ to $`0.01`$ on day 162, and it increases to $`0.04`$ on the last day. The coefficient of $`x_2`$ decreases from $`0.13`$ to $`0.03`$.
- The noise has the standard deviation $`0.1`$. A regressor has the standard deviation $`1`$, so the part of the response that comes from a regressor has a standard deviation equal to its coefficient. The coefficient of $`x_1`$ is below $`0.1`$ on all the days, and the coefficient of $`x_2`$ is above $`0.1`$ only on about the first 50 days. So on most days the effect of a regressor is smaller than the noise.

One day therefore holds little information about its coefficients, and a model must combine many days to estimate a coefficient curve. Next, we write the model.

## The model

The model has the structure of the simulation. The coefficients are kernel curves as in *Kernel smoothing*, and the level is a curve through knot values of its own. For day $`i`$ with the time $`t_i = i / T`$:

``` math
\begin{align*}
\ell_i &= \sum_{r=0}^{R} v_r(t_i) \, u_r, \qquad u_r = u_{r-1} + \delta_r \quad (r = 1, \dots, R) \\
\beta_{ij} &= \sum_{k=1}^{K} w_k(t_i) \, b_{jk} \\
\mu_i &= \ell_i + \sum_{j=1}^{2} \beta_{ij} \, x_{ij} \\
y_i &\sim \text{StudentT}(30, \mu_i, \sigma)
\end{align*}
```

The symbols are:

- $`u_r`$ is the level at the level knot $`r`$. The level has $`R + 1 = 11`$ knots, and their values form a random walk with the **increments** $`\delta_r`$.
- $`v_r`$ are the weights of the linear interpolation between two neighboring level knots, so the level is a piecewise linear curve through the knot values. Orbit calls these weights the sandwich kernel.
- $`w_k`$ are the Gaussian weights of the $`K = 6`$ coefficient knots, and $`b_{jk}`$ is the value of the knot $`k`$ for the regressor $`j`$.
- $`\mu_i`$ is the mean of the response, and $`\sigma`$ is the **noise scale**. The Student-t likelihood with 30 degrees of freedom is the default of Orbit.

The priors are:

``` math
u_0 \sim \text{Normal}(c_0, s_0)
```

``` math
\delta_r \sim \text{Laplace}(0, s_\delta)
```

``` math
a_j \sim \text{Normal}(0, s_b)
```

``` math
b_{jk} \sim \text{Normal}(a_j, s_b)
```

``` math
\sigma \sim \text{LogNormal}(c_\sigma, s_\sigma)
```

The prior of the knot values is hierarchical: each regressor $`j`$ has a mean $`a_j`$, and its knot values lie around this mean. So $`a_j`$ is the size of the coefficient over the whole period, and the knot values are the changes around it. The six numbers $`c_0`$, $`s_0`$, $`s_\delta`$, $`s_b`$, $`c_\sigma`$ and $`s_\sigma`$ are fixed, and we choose them in *Prior elicitation*.

The Orbit tutorial fits three variants of this model, and so do we:

- **No sign restriction.** The model above.
- **Positive coefficients.** The knot values get a prior on the positive numbers, which we give below the list.
- **Time-point priors.** We know the coefficient of some days from another source, and we add this knowledge as extra likelihood terms on the coefficient of these days. As in the Orbit tutorial, the known values are the true coefficients, on the days 151 to 200 for $`x_1`$ and on the days 201 to 250 for $`x_2`$, with the standard deviation $`0.1`$. These 50 days are the **span** of the regressor. Orbit compares the coefficient of every day of a span with each of the 50 known values, which is equal to one term per day, $`\beta_{ij} \sim \text{Normal}(\bar{\beta}^{0}_{j}, s_p)`$, where $`\bar{\beta}^{0}_{j}`$ is the mean of the 50 known values and $`s_p = 0.1 / \sqrt{50} \approx 0.014`$. *Time-point coefficient priors* derives this.

For positive coefficients, each regressor has a scale $`\kappa_j`$ in the place of the mean $`a_j`$:

``` math
\kappa_j \sim \text{HalfNormal}(s_b)
```

``` math
b_{jk} \sim \text{HalfNormal}(\kappa_j)
```

With positive knot values the coefficients are positive, because the kernel weights are positive. A small scale $`\kappa_j`$ makes all the knot values of a regressor small, so this prior permits a coefficient that is close to zero.

The unrestricted coefficients, the time-point priors and the likelihood follow the Pyro model of Orbit. Four parts differ:

- **Level.** Orbit takes the level from a first fit with no regressors ([`ktrlite.stan`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/stan/ktrlite.stan)), which has the Laplace random walk above as its prior, and its Pyro model then keeps each level knot close to the value of that fit. We sample the level and the coefficients in one fit.
- **Positive coefficients.** Orbit folds the Normal priors of $`a_j`$ and $`b_{jk}`$ at zero, which means that it takes their absolute values. A coefficient is a weighted average of several knot values, and an average of folded values is rarely close to zero. That prior therefore says that a positive coefficient is not small, which is false for the coefficient of $`x_1`$ here. The scale $`\kappa_j`$ does not make this statement.
- **Noise scale.** Orbit gives the noise scale a $`\text{Beta}(5, 1)`$ prior times an upper bound that it computes from the first fit. We elicit a LogNormal prior.
- **Left out.** We do not port the option for negative coefficients, the seasonality of the first fit, the mask for missing responses and the centering of the response.

### Prior elicitation

We do not copy the six prior parameters from Orbit. For each prior we state what we believe on the scale of the response, and PreliZ turns the statement into a distribution: `pz.maxent` returns the member of a family that puts a given mass between two bounds and has the largest entropy among these members, so it adds nothing beyond the statement. The response takes values between $`1.3`$ and $`3.1`$, and a regressor has the standard deviation $`1`$, so a coefficient is the change of the response when the regressor moves by one standard deviation.

- **Initial level** $`u_0`$: the level on the first day lies between $`0`$ and $`5`$, a wide range around the values of the response. We ask for a Normal with $`94\%`$ of its mass between these bounds.
- **Level increment** $`\delta_r`$: two level knots are 27 days apart, and in this time the level moves by less than $`0.5`$ up or down, about a quarter of the range of the response. We ask for a Laplace with the center $`0`$ and $`94\%`$ of its mass between $`-0.5`$ and $`0.5`$.
- **Coefficient scale** $`s_b`$: a move of one standard deviation of a regressor changes the response by less than $`0.2`$ in either direction. We ask for a Normal with the center $`0`$ and $`94\%`$ of its mass between $`-0.2`$ and $`0.2`$, and we use its scale for the mean $`a_j`$ and for the knot values around it. For positive coefficients it is the scale of the prior of $`\kappa_j`$, which then has $`94\%`$ of its mass below $`0.2`$.
- **Noise scale** $`\sigma`$: the noise standard deviation lies between $`0.02`$ and $`0.5`$, from a small part of the changes of the level to a size that would hide them. We ask for a LogNormal with $`94\%`$ of its mass between these bounds.

We run the four elicitations and plot the densities with the bounds.

``` python
# the prior mass between the bounds, fixed here and not tied to the plotted intervals
ELICITATION_MASS = 0.94

# what we elicit, the family and the two bounds
statements = {
    "initial level": (pz.Normal(), (0.0, 5.0)),
    "level increment": (pz.Laplace(mu=0.0), (-0.5, 0.5)),
    "coefficient": (pz.Normal(mu=0.0), (-0.2, 0.2)),
    "noise scale": (pz.LogNormal(), (0.02, 0.5)),
}
elicited = {
    name: pz.maxent(family, *bounds, mass=ELICITATION_MASS, plot=False)
    for name, (family, bounds) in statements.items()
}

fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 7), layout="constrained")

for ax, (name, prior) in zip(axes.flat, elicited.items(), strict=True):
    prior.plot_pdf(ax=ax, color="C0", legend=None)

    for bound in statements[name][1]:
        line = ax.axvline(bound, color="black", linestyle="--")

    ax.set_title(f"{name}\n{prior}")

fig.legend([line], ["elicited bounds"], loc="outside lower center")
fig.suptitle("Elicited priors", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-7-output-1.png)

In each panel the mass between the two dashed lines is $`94\%`$. The three symmetric priors have $`3\%`$ of their mass beyond each bound, and the LogNormal has almost all of its other $`6\%`$ above the upper bound. The scale of the coefficients is $`0.106`$, close to the $`0.1`$ of the Orbit tutorial. The scale of the level increments is $`0.178`$, wider than the default $`0.1`$ of Orbit.

### Components

We write the model as one function per component. Each function samples the sites of its component, with the priors that we elicited, and returns what the next step needs.

We start with the level. The function `local_level` samples the initial level and one increment per segment, and it interpolates linearly between the knot values. The argument `num_segments` has the default of Orbit, 10. The function takes the [`Horizon`](../../reference/models.Horizon.md) of the package, which holds the number of training days `t_obs` and the number of forecast days `future`. When the model forecasts, the level needs knots after the last training day, because the interpolation is constant after the last knot. The function adds knots at the same distance until they cover the horizon, and it samples their increments in a second site, whose name [`future_site`](../../reference/names.future_site.md) builds. The fit never sees this site, so the forecast draws it from the prior.

``` python
def local_level(
    h: Horizon, t: Float[Array, " time"], num_segments: int = 10
) -> Float[Array, " time"]:
    """Level: a random walk on the knots, interpolated linearly between them."""
    knots = knot_times(h.t_obs, num_segments)  # (segments + 1,)
    initial_prior = dist.Normal(elicited["initial level"].mu, elicited["initial level"].sigma)
    increment_prior = dist.Laplace(0.0, elicited["level increment"].b)
    initial = numpyro.sample("level_initial", initial_prior)

    with numpyro.plate("level_segment", num_segments):
        increment = numpyro.sample("level_increment", increment_prior)  # (segments,)

    if h.future > 0:
        # new knots at the knot distance until they cover the horizon
        knot_distance = (h.t_obs - 1) / num_segments  # in days
        num_new = math.ceil(h.future / knot_distance)
        new_knots = knots[-1] + knot_distance * jnp.arange(1, num_new + 1) / h.t_obs

        # the fit has no draws of this site, so the forecast samples it from the prior
        with numpyro.plate("level_segment_future", num_new):
            new_increment = numpyro.sample(future_site("level_increment"), increment_prior)

        knots = jnp.concatenate([knots, new_knots])
        increment = jnp.concatenate([increment, new_increment])

    # (knots,): the level at a knot is the initial level plus the increments up to it
    knot_values = initial + jnp.concatenate([jnp.zeros(1), jnp.cumsum(increment)])
    return jnp.interp(t, knots, knot_values)
```

Next come the coefficients. The function `kernel_coefficients` samples the mean $`a_j`$ of every regressor, or the scale $`\kappa_j`$ for positive coefficients, and the knot values $`b_{jk}`$ in two nested plates. The deterministic site `coef` records the coefficient curves, so a fit stores them with the sampled values.

``` python
def kernel_coefficients(
    h: Horizon, t: Float[Array, " time"], num_regressors: int, positive: bool = False
) -> Float[Array, "time regressors"]:
    """Coefficient curves: Gaussian kernel weights times the knot values of every regressor."""
    knots = knot_times(h.t_obs, COEF_SEGMENTS)  # (knots,)
    # (time, knots): over the horizon, the weights of the last training day
    weights = gaussian_kernel(jnp.minimum(t, 1.0), knots, COEF_RHO)
    scale = elicited["coefficient"].sigma

    with numpyro.plate("regressor", num_regressors, dim=-1):
        if positive:
            # (regressors,): the scale of the knot values of every regressor
            knot_scale = numpyro.sample("coef_scale", dist.HalfNormal(scale))
            knot_prior = dist.HalfNormal(knot_scale)
        else:
            # (regressors,): the mean of the knot values of every regressor
            mean = numpyro.sample("coef_mean", dist.Normal(0.0, scale))
            knot_prior = dist.Normal(mean, scale)

        with numpyro.plate("coef_knot_id", knots.shape[0], dim=-2):
            # (knots, regressors)
            knot_values = numpyro.sample("coef_knot", knot_prior)

    # (time, knots) times (knots, regressors) gives (time, regressors)
    return numpyro.deterministic("coef", weights @ knot_values)
```

The last two parts are the noise and the time-point priors:

- `observation_noise` samples the noise scale and returns the Student-t noise with the location zero. The building block [`predict`](../../reference/models.predict.md) of the package moves this location to the mean of the response. The degrees of freedom are the argument `df`, with the default of Orbit, 30. To learn them from the data, give them a prior and pass the sampled value as `df`. We keep 30, because the noise of the simulation is Normal, which is the limit of the Student-t distribution for a large `df`.
- `time_point_priors` adds the extra likelihood terms on the coefficient curves. We write them as the example [Electricity demand forecasting: prior calibration](electricity_forecast_calibration.md) of this package does: one observed site with a Normal distribution, inside `numpyro.handlers.mask`. The mask keeps the days and the regressors with a known coefficient, so one site holds all the terms. The mask covers all 300 days and is `False` on the test days, so the same code runs when the model forecasts. The mean and the standard deviation of the site reproduce the terms of Orbit, as *Time-point coefficient priors* derives.

``` python
def observation_noise(df: float | Array = 30.0) -> dist.Distribution:
    """Student-t noise with the location zero, `df` degrees of freedom and a sampled scale."""
    prior = elicited["noise scale"]
    sigma = numpyro.sample("sigma", dist.LogNormal(prior.mu, prior.sigma))
    return dist.StudentT(df, 0.0, sigma)


ORBIT_PRIOR_SD = 0.1  # the `prior_sd` of the Orbit tutorial
WINDOW_DAYS = 50  # days with a time-point prior, for each regressor
# Orbit compares the coefficient of a day with each of the 50 known values of its span:
# 50 Normal terms with the standard deviation 0.1 equal one term with 0.1 / sqrt(50)
PRIOR_SCALE = ORBIT_PRIOR_SD / WINDOW_DAYS**0.5

day_index = jnp.arange(N_DAYS)[:, None]  # (days, 1)
window_start = jnp.array([150, 200])  # (regressors,): index of the first day with a prior
# (days, regressors): indices 150 to 199 for x1 and 200 to 249 for x2, and no test day
known_days = (day_index >= window_start) & (day_index < window_start + WINDOW_DAYS)
# (regressors,): the mean of the 50 known values of a span, the center of the one term
prior_mean = true_coef.mean(axis=0, where=known_days)


def time_point_priors(coef: Float[Array, "time regressors"]) -> None:
    """Add the Normal term of Orbit on the coefficient of every day that has a prior."""
    with numpyro.handlers.mask(mask=known_days[: coef.shape[0]]):
        numpyro.sample("coef_prior", dist.Normal(prior_mean, PRIOR_SCALE), obs=coef)
```

The function `make_model` puts the parts together. It takes the component of the coefficients as a function, and the priors on the coefficient curves as an optional second function. The three variants differ only in these two arguments, and the *Appendix* passes another function for the coefficients to the same builder. The model gives its mean to [predict](../../reference/models.predict.md#numpyro_forecast.models.predict), which registers the site `obs` over the training days and the site [forecast](../../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) over the horizon.

``` python
def make_model(
    coefficients: Callable[[Horizon, Float[Array, " time"], int], Float[Array, "time regressors"]],
    coef_priors: Callable[[Float[Array, "time regressors"]], None] | None = None,
) -> ForecastModel:
    """Build a `(covariates, data=None)` model from a function for the coefficient curves."""

    def model(
        covariates: Float[Array, "time regressors"], data: Float[Array, "t_obs 1"] | None = None
    ) -> None:
        h = Horizon.from_data(covariates, data)
        # (time,): the time of every day, one at the last training day
        t = jnp.arange(1, h.duration + 1) / h.t_obs
        level = local_level(h, t)
        coef = coefficients(h, t, covariates.shape[-1])

        if coef_priors is not None:
            coef_priors(coef)

        # (time,): the regression term is the row-wise product of regressors and coefficients
        mean = level + jnp.einsum("tp,tp->t", covariates, coef)
        predict(h, observation_noise(), mean[:, None])

    return model


positive_coefficients = partial(kernel_coefficients, positive=True)
models: dict[str, ForecastModel] = {
    "no sign restriction": make_model(kernel_coefficients),
    "positive": make_model(positive_coefficients),
    "positive + time-point priors": make_model(positive_coefficients, time_point_priors),
}
```

`numpyro.render_model` draws the graph of a model, with the distribution of every site next to it. A gray node is observed, and a dashed node is deterministic. The first graph is the model with no sign restriction.

``` python
numpyro.render_model(
    models["no sign restriction"], model_args=(x_train, y_train), render_distributions=True
)
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-12-output-1.svg)

The response `obs` depends on the two level sites, on the noise scale `sigma` and on the coefficient curves `coef`. The curves come from the knot values `coef_knot`, which depend on the mean `coef_mean`.

The second graph is the model with positive coefficients.

``` python
numpyro.render_model(models["positive"], model_args=(x_train, y_train), render_distributions=True)
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-13-output-1.svg)

The scale `coef_scale` takes the place of the mean, and the two sites of the coefficients are HalfNormal.

The third graph is the model with the time-point priors.

``` python
numpyro.render_model(
    models["positive + time-point priors"],
    model_args=(x_train, y_train),
    render_distributions=True,
)
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-14-output-1.svg)

The graph has a second observed node, `coef_prior`. No arrow points to it, because an arrow follows the parameters of a distribution, and the coefficient curve is the observed value of this site. The term still acts on the knot values through `coef`.

### Prior predictive check

Before we fit the models, we draw from the priors alone and compare the draws with the training data. The check shows whether the priors put the response and the coefficients on the right scale, with room for what the data could show. With no data, `Predictive` samples the site `obs` over the whole training window.

We show every distribution over time as two bands, the $`94\%`$ and the $`50\%`$ **equal-tailed interval (ETI)**. An equal-tailed interval runs between two percentiles: the $`94\%`$ ETI runs from the $`3\%`$ percentile to the $`97\%`$ percentile. The function `plot_bands` draws the two bands of a set of draws with `az.plot_lm`, with one panel per series, the $`94\%`$ ETI as the lighter outer band and the $`50\%`$ ETI as the darker inner band.

``` python
CI_PROBS = (0.94, 0.5)
CI_ALPHAS = (0.3, 0.6)  # the 94% band is lighter than the 50% band
# the two quantiles that bound the outer band
ETI_QUANTILES = jnp.array([(1 - CI_PROBS[0]) / 2, (1 + CI_PROBS[0]) / 2])


def eti_label(prob: float) -> str:
    r"""Legend label of an ETI band, for example ``$94\%$ ETI``."""
    return rf"${prob:.0%}$ ETI".replace("%", r"\%")


def plot_bands(
    draws: Float[Array, "sample time series"] | np.ndarray,
    x: np.ndarray,
    series: list[str],
    *,
    color: str = "C0",
    label: str = "",
    pc: PlotCollection | None = None,
    col_wrap: int = 4,
    **figure_kwargs: Any,
) -> tuple[PlotCollection, list[PolyCollection]]:
    r"""Plot the $94\%$ and $50\%$ ETI of ``draws`` against ``x``, one panel per series.

    With ``pc``, the bands go on the panels of that plot collection. Without it, the panels
    fill rows of ``col_wrap`` columns, and ``figure_kwargs`` go to ``plt.subplots``. Returns
    the plot collection and the band handles, labeled ``f"{label}{eti_label(prob)}"``.
    """
    visuals = {
        "ci_band": {"color": color},
        "observed_scatter": False,
        "pe_line": False,
        "xlabel": False,
        "ylabel": False,
    }
    # the first call creates the panels and maps the interval to the transparency
    layout = (
        {
            "aes": {"alpha": ["prob"]},
            "alpha": CI_ALPHAS,
            "col_wrap": col_wrap,
            "figure_kwargs": {"figsize": (12, 6), **figure_kwargs},
        }
        if pc is None
        else {"plot_collection": pc}
    )
    pc = az.plot_lm(
        predictions_to_datatree(np.asarray(draws), x, series),
        y="obs",
        x="t",
        plot_dim="time",
        ci_kind="eti",
        ci_prob=CI_PROBS,
        smooth=False,
        visuals=visuals,
        **layout,
    )
    handles = []

    for prob in CI_PROBS:
        band = pc.viz["ci_band"]["t"].sel(series=series[0], prob=prob).item()
        band.set_label(f"{label}{eti_label(prob)}")
        handles.append(band)

    return pc, handles
```

The first figure shows the prior predictive distribution of the response for the model with no sign restriction, with the observed response.

``` python
rng_key, *prior_keys = random.split(rng_key, 3)
# for each prior family, 1,000 prior draws of the response and of the coefficient curves
prior_draws = {
    name: Predictive(models[name], num_samples=1_000, return_sites=["obs", "coef"])(key, x_train)
    for key, name in zip(prior_keys, ("no sign restriction", "positive"), strict=True)
}

pc, handles = plot_bands(
    prior_draws["no sign restriction"]["obs"], days[:T_OBS], ["response"], label="prior "
)
ax = pc.viz["figure"].item().axes[0]
(observed,) = ax.plot(days[:T_OBS], y_train[:, 0], color="black", linewidth=1, label="observed")
ax.legend(handles=[*handles, observed], loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(xlabel="day", ylabel="response")
ax.set_title("Prior predictive check of the response", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-16-output-1.png)

The priors put the response on the right scale and leave room around the data. On the first days the $`94\%`$ ETI runs from about $`0`$ to about $`5`$, which is the statement about the initial level. It widens over time, because the level increments add up, and on the last training days it runs from about $`-0.5`$ to about $`5.4`$. The $`50\%`$ ETI runs from about $`1.5`$ to about $`3.4`$, and the observed response is inside it after the first 30 days.

The second figure shows the prior of a coefficient curve for the two prior families, with the two true curves. The two regressors have the same prior, so we show the draws of $`x_1`$.

``` python
variants = list(prior_draws)
# (sample, t_obs, variants): the prior draws of the coefficient of x1 for each prior family
prior_coef = jnp.stack([prior_draws[name]["coef"][..., 0] for name in variants], axis=-1)
# (t_obs, variants): the edges of the 94% ETI of the prior on every training day
lower, upper = jnp.quantile(prior_coef, ETI_QUANTILES, axis=0)
# (t_obs, regressors, variants): the two true curves are inside the band of each family
target = true_coef[:T_OBS, :, None]
assert ((lower[:, None] <= target) & (target <= upper[:, None])).all()

middle = T_OBS // 2 - 1  # index of day 135
pc, handles = plot_bands(prior_coef, days[:T_OBS], variants, label="prior ", figsize=(14, 5))

for i, name in enumerate(variants):
    ax = pc.get_target("t", {"series": name})
    truths = [
        ax.plot(days[:T_OBS], true_coef[:T_OBS, j], color="black", linestyle=style)[0]
        for j, style in enumerate(("-", ":"))
    ]
    zero = ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="day", ylabel="coefficient")
    ax.set_title(
        f"{name}: {eti_label(CI_PROBS[0])} on day {middle + 1} "
        f"from {lower[middle, i]:.3f} to {upper[middle, i]:.3f}"
    )

fig = pc.viz["figure"].item()
fig.legend(
    [*handles, *truths, zero],
    [handle.get_label() for handle in handles]
    + [f"true coefficient of {r}" for r in REGRESSORS]
    + ["zero"],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncols=5,
)
fig.suptitle("Prior of a coefficient curve", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-17-output-1.png)

The two prior families leave room for the true curves:

- **No sign restriction.** The prior of a coefficient is symmetric around zero. On day 135, the middle of the training window, the $`94\%`$ ETI runs from $`-0.219`$ to $`0.235`$, which is several times the size of the true coefficients, so this prior leaves the sign and the size to the data.
- **Positive.** On day 135 the $`94\%`$ ETI runs from $`0.002`$ to $`0.222`$. The prior has mass close to zero, and its upper end is close to that of the first family.

The $`94\%`$ ETI of both families contains the two true curves on all the training days, which the cell asserts. We can make this check because the data are simulated.

The folded priors of Orbit do not pass this check: in a trial run, the true curve of $`x_1`$ was below the $`94\%`$ ETI of the prior on more than half of the training days. Now that we know what the priors say, we fit the models.

## Inference

We sample the posterior of the three models with NUTS ([Hoffman and Gelman, 2014](https://arxiv.org/abs/1111.4246)) through BlackRo. Every chain starts from a point that Pathfinder finds ([Zhang et al., 2022](https://arxiv.org/abs/2108.03782)), and the warmup uses the low-rank mass matrix adaptation of [Seyboldt, Carlson and Carpenter (2026)](https://arxiv.org/abs/2603.18845). The function `fit` runs four chains with 1,000 warmup steps and 2,000 draws each, with a target acceptance rate of $`0.95`$.

The assertion checks every fit with `az.diagnose` of ArviZ, which reports a divergent transition, an $`\hat{R}`$ above $`1.01`$ and an **effective sample size (ESS)** below 400 ([Vehtari et al., 2021](https://doi.org/10.1214/20-BA1221)).

``` python
def pathfinder_start(rng_key: Array, model: ForecastModel) -> dict[str, Array]:
    """Run one Pathfinder path per chain and return the best point of every path."""
    pathfinder = blackro.pathfinder(model, num_draws=1)
    run = jax.jit(jax.vmap(lambda key: pathfinder.run(key, x_train, y_train)))
    return run(random.split(rng_key, NUM_CHAINS)).state.position


def fit(rng_key: Array, model: ForecastModel) -> MCMC:
    """Run NUTS from Pathfinder starts with the low-rank mass matrix adaptation."""
    key_start, key_nuts = random.split(rng_key)
    adaptation = partial(
        blackjax.window_adaptation_low_rank,
        blackjax.nuts,
        schedule_fn=build_growing_window_schedule,  # warmup windows that grow
        target_acceptance_rate=0.95,
    )
    mcmc = MCMC(
        blackro.nuts(model, adaptation=adaptation),
        num_warmup=1_000,
        num_samples=2_000,
        num_chains=NUM_CHAINS,
        progress_bar=False,
    )
    mcmc.run(key_nuts, x_train, y_train, init_params=pathfinder_start(key_start, model))
    return mcmc


rng_key, *fit_keys = random.split(rng_key, len(models) + 1)
fits = {name: fit(key, models[name]) for key, name in zip(fit_keys, models, strict=True)}

# `az.diagnose` returns `True` when a fit has a problem
assert not any(
    az.diagnose(az.from_numpyro(mcmc), show_diagnostics=False) for mcmc in fits.values()
)
```

The function `export` turns a fit into a `DataTree` with [`to_datatree`](../../reference/convert.to_datatree.md) of the package. The tree holds the posterior draws, which include the coefficient curves `coef`, and the in-sample predictions of the response. It also holds the forecast of the 30 test days, because the covariates are 30 days longer than the training data. The three models get the same key, so a difference between their forecasts does not come from the key.

``` python
knot_days = np.round(coef_knots * T_OBS).astype(int)  # (6,): the days of the coefficient knots


def export(rng_key: Array, model: ForecastModel, mcmc: MCMC) -> xr.DataTree:
    """Export a fit with its in-sample predictions and its forecast of the test days."""
    return to_datatree(
        rng_key,
        model,
        mcmc.get_samples(),
        y_train,
        covariates,
        num_chains=NUM_CHAINS,
        time_coord=days,
        coords={"regressor": REGRESSORS, "knot": knot_days},
        # the names of the axes of the sites that the tables and the figures show
        posterior_dims={
            "coef": ["time", "regressor"],
            "coef_knot": ["knot", "regressor"],
            "coef_mean": ["regressor"],
            "coef_scale": ["regressor"],
        },
    )


rng_key, key_predict = random.split(rng_key)
trees = {name: export(key_predict, models[name], fits[name]) for name in models}
```

Before we compare the models, we look at the fit of the first one. The table is the summary of ArviZ for the noise scale, the two means $`a_j`$ and the 12 knot values, which the table names by the day of the knot and the regressor.

``` python
name = "no sign restriction"
parameters = ["sigma", "coef_mean", "coef_knot"]
az.summary(trees[name], var_names=parameters, ci_kind="eti", ci_prob=CI_PROBS[0])
```

|  | mean | sd | eti94_lb | eti94_ub | ess_bulk | ess_tail | r_hat | mcse_mean | mcse_sd |
|----|----|----|----|----|----|----|----|----|----|
| sigma | 0.09836 | 0.0046 | 0.09 | 0.11 | 10579 | 6259 | 1.00 | 4.5e-05 | 5.4e-05 |
| coef_mean\[x1\] | 0.0296 | 0.041 | -0.047 | 0.1 | 14653 | 5958 | 1.00 | 0.00034 | 0.00056 |
| coef_mean\[x2\] | 0.0537 | 0.041 | -0.024 | 0.13 | 14096 | 5428 | 1.00 | 0.00035 | 0.00052 |
| coef_knot\[1, x1\] | 0.1343 | 0.044 | 0.052 | 0.22 | 10425 | 5982 | 1.00 | 0.00044 | 0.00052 |
| coef_knot\[1, x2\] | 0.0723 | 0.048 | -0.017 | 0.16 | 12537 | 6738 | 1.00 | 0.00043 | 0.00054 |
| coef_knot\[55, x1\] | -0.0169 | 0.049 | -0.11 | 0.074 | 10590 | 6197 | 1.00 | 0.00047 | 0.00055 |
| coef_knot\[55, x2\] | 0.1519 | 0.049 | 0.058 | 0.24 | 12278 | 6266 | 1.00 | 0.00045 | 0.0006 |
| coef_knot\[109, x1\] | 0.0507 | 0.049 | -0.04 | 0.15 | 12325 | 6027 | 1.00 | 0.00044 | 0.00057 |
| coef_knot\[109, x2\] | 0.0187 | 0.045 | -0.067 | 0.1 | 12074 | 5286 | 1.00 | 0.00041 | 0.00054 |
| coef_knot\[162, x1\] | -0.0091 | 0.049 | -0.1 | 0.084 | 10883 | 5458 | 1.00 | 0.00047 | 0.00062 |
| coef_knot\[162, x2\] | 0.0819 | 0.046 | -0.0052 | 0.17 | 11752 | 5655 | 1.00 | 0.00042 | 0.00052 |
| coef_knot\[216, x1\] | 0.0269 | 0.053 | -0.074 | 0.13 | 11611 | 5730 | 1.00 | 0.00049 | 0.00061 |
| coef_knot\[216, x2\] | 0.0689 | 0.046 | -0.018 | 0.16 | 11826 | 6152 | 1.00 | 0.00042 | 0.00051 |
| coef_knot\[270, x1\] | 0.022 | 0.053 | -0.077 | 0.12 | 11274 | 5642 | 1.00 | 0.0005 | 0.00063 |
| coef_knot\[270, x2\] | -0.0143 | 0.0425 | -0.095 | 0.064 | 11907 | 6453 | 1.00 | 0.00039 | 0.00047 |

Every $`\hat{R}`$ in the table is $`1.00`$, and every ESS is above $`5{,}000`$. The noise scale has the posterior mean $`0.098`$, close to the true value $`0.1`$. The knot values are less certain. Their posterior standard deviations are between $`0.042`$ and $`0.053`$, which is the size of the coefficients, and the $`94\%`$ ETI of 10 of the 12 knot values contains zero.

The next figure compares the knot values of the three models. Every row is the knot of one day for one regressor. The dot is the posterior mean, the thick line is the $`50\%`$ ETI and the thin line is the $`94\%`$ ETI, with one color per model. The dashed line is zero.

``` python
# (chain, draw, regressor, knot): the rows of the figure go through the knots of x1 and then of x2
knot_values = {
    name: tree["posterior"]["coef_knot"].transpose(..., "regressor", "knot")
    for name, tree in trees.items()
}
# the divergent transitions of the three fits together
divergences = sum(int(mcmc.get_extra_fields()["diverging"].sum()) for mcmc in fits.values())

pc = az.plot_forest(
    knot_values,
    combined=True,
    ci_kind="eti",
    ci_probs=CI_PROBS[::-1],
    figure_kwargs={"figsize": (12, 7)},
)
pc.add_legend("model")
fig = pc.viz["figure"].item()
fig.axes[-1].axvline(0.0, color="black", linestyle="--", linewidth=1)  # the panel of the values
fig.suptitle(
    f"Knot values of the three models ({divergences} divergent transitions in the three fits)",
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-21-output-1.png)

The figure shows what the sign restriction does to the sampled values:

- **First model.** The knot values of $`x_1`$ go up and down from one knot to the next, and five of its six intervals reach below zero. A knot value is not the coefficient on the day of the knot: the kernel averages each knot with its neighbors, so the curve is smoother than the knot values.
- **Positive models.** All the intervals are to the right of the dashed zero line, and most of them start close to it. They are narrower than those of the first model, most of all for $`x_1`$: for its knot on day 162, the $`94\%`$ ETI is about $`0.19`$ wide in the first model and about $`0.05`$ wide in the second.
- **Time-point priors.** The third model has narrower intervals than the second for the knots next to the days with a prior. For the knot of $`x_1`$ on day 162, the $`94\%`$ ETI is about $`0.025`$ wide. The other knots change little.

In this run no fit has a divergent transition. Now that the fits are checked, we turn the knot values into coefficient curves.

## Coefficient curves

We now read the three results of the Orbit tutorial from the trees. The plotting function and the metrics of the package take draws with one sample axis first, so the function `stack_draws` puts the chains and the draws of a tree variable on one axis. The function `eti_width` computes the width of the $`94\%`$ ETI, the outer band, which we use to compare the models.

``` python
def stack_draws(variable: xr.DataArray) -> np.ndarray:
    """Put the chains and the draws of a tree variable on one leading sample axis."""
    return variable.stack(sample=("chain", "draw")).transpose("sample", ...).to_numpy()


def eti_width(draws: Float[np.ndarray, " sample *shape"]) -> Float[Array, " *shape"]:
    """Width of the 94% ETI of the draws."""
    lower, upper = jnp.quantile(draws, ETI_QUANTILES, axis=0)
    return upper - lower


# (sample, t_obs, regressors): the coefficient curves of every model over the training days
coef_draws = {name: stack_draws(tree["posterior"]["coef"]) for name, tree in trees.items()}
# (t_obs, regressors): the width of the 94% ETI of the coefficient on every training day
widths = {name: eti_width(draws) for name, draws in coef_draws.items()}
```

Every figure of this section has one panel per regressor, with the two bands of the coefficient curve over the training days, the true curve as a solid line and zero as a dashed line. The function `plot_coefficients` draws this figure for one or more models, with one row of panels per model.

### No sign restriction

The first model has the Normal priors, so a knot value can be negative.

``` python
def plot_coefficients(
    curves: dict[str, np.ndarray], windows: bool = False, **figure_kwargs: Any
) -> PlotCollection:
    """Plot the coefficient curves of one or more models, with one row of panels per model.

    Every value of ``curves`` has the draws ``(sample, t_obs, regressors)`` of a model.
    With ``windows``, every panel shades the days that have a time-point prior.
    """
    panels = [f"{model}: coefficient of {r}" for model in curves for r in REGRESSORS]
    # (sample, t_obs, panels): the regressors of the first model, then those of the next one
    draws = np.concatenate(list(curves.values()), axis=-1)
    pc, handles = plot_bands(
        draws, days[:T_OBS], panels, col_wrap=len(REGRESSORS), **figure_kwargs
    )

    for i, panel in enumerate(panels):
        j = i % len(REGRESSORS)  # the regressor of the panel
        ax = pc.get_target("t", {"series": panel})
        (truth,) = ax.plot(
            days[:T_OBS], true_coef[:T_OBS, j], color="black", linewidth=1.5, label="true"
        )
        zero = ax.axhline(0.0, color="black", linestyle="--", linewidth=1, label="zero")
        ax.set_title(panel)

        if i >= len(panels) - len(REGRESSORS):  # the last row of panels
            ax.set_xlabel("day")

        if windows:
            first = int(window_start[j])
            last = first + WINDOW_DAYS - 1
            span = ax.axvspan(days[first], days[last], color="C2", alpha=0.2)
            span.set_label("days with a time-point prior")
            # the 94% ETI of the prior of one day, and of the mean of the curve over the span
            prior_lines = [
                ax.hlines(
                    dist.Normal(prior_mean[j], scale).icdf(ETI_QUANTILES),  # (2,)
                    days[first],
                    days[last],
                    color="black",
                    linestyle=style,
                    label=f"{eti_label(CI_PROBS[0])} of the prior of {target}",
                )
                for target, scale, style in (
                    ("one day", PRIOR_SCALE, ":"),
                    ("the mean over the span", PRIOR_SCALE / WINDOW_DAYS**0.5, "-."),
                )
            ]

    handles = [*handles, truth, zero, *([span, *prior_lines] if windows else [])]
    pc.viz["figure"].item().legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=min(len(handles), 4)
    )
    return pc


def per_regressor(values: Float[Array, " regressors"]) -> str:
    """Format one value per regressor, for example ``0.057 (x1) and 0.051 (x2)``."""
    return " and ".join(f"{v:.3f} ({r})" for v, r in zip(values, REGRESSORS, strict=True))


name = "no sign restriction"
negative_share = (coef_draws[name] < 0).mean()

pc = plot_coefficients({name: coef_draws[name]}, figsize=(14, 5))
pc.viz["figure"].item().suptitle(
    f"{1_000 * negative_share:.0f} of 1,000 coefficient draws are negative, "
    "mean width of the outer band " + per_regressor(widths[name].mean(axis=0)),
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-23-output-1.png)

The model recovers both curves: the true curves are inside the $`94\%`$ ETI on all the training days. The intervals are wide next to the coefficients, as the *Data* section led us to expect. Their mean width is $`0.057`$ for $`x_1`$ and $`0.051`$ for $`x_2`$, and the true coefficients are between $`0.01`$ and $`0.13`$. Where the true coefficient is small, the interval reaches below the zero line: for $`x_1`$ from about day 70 to the last training day, and for $`x_2`$ on about the last 20 days. In total $`4.9\%`$ of the coefficient draws are negative, although all the true coefficients are positive.

### Positive coefficients

The second model has the HalfNormal priors.

``` python
name = "positive"

pc = plot_coefficients({name: coef_draws[name]}, figsize=(14, 5))
pc.viz["figure"].item().suptitle(
    "Mean width of the outer band " + per_regressor(widths[name].mean(axis=0)),
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-24-output-1.png)

The intervals are above zero by construction, and they are narrower: the mean width of the $`94\%`$ ETI is $`0.037`$ for $`x_1`$ and $`0.044`$ for $`x_2`$, against $`0.057`$ and $`0.051`$ in the first model. The gain is larger for $`x_1`$, whose true coefficient is closer to zero, because the prior removes the negative part of the interval. The true curves are still inside the $`94\%`$ ETI on all the training days.

The second model also has a scale $`\kappa_j`$ where the first model has a mean $`a_j`$. In a trial run with the scale $`\kappa_j`$ and no sign restriction, the mean widths were about $`0.053`$ and $`0.051`$, so the sign restriction gives most of the reduction.

### Time-point coefficient priors

The third model adds the time-point priors to the second one. Two other examples use priors of this kind. The Pyro tutorial [Forecasting with Dynamic Linear Model (DLM)](https://pyro.ai/examples/forecasting_dlm.html#Train-a-DLM-with-coefficients-priors-at-various-time-points) adds them to a random walk of the coefficients. The example [Electricity demand forecasting: prior calibration](electricity_forecast_calibration.md) of this package calibrates a coefficient curve with one masked site, as `time_point_priors` does.

The Orbit tutorial gives every day $`d = 1, \dots, 50`$ of the span of the regressor $`j`$ a known value $`\beta^{0}_{dj}`$, the true coefficient of that day, with the standard deviation $`0.1`$. It passes the name of the regressor once per day, and Orbit then compares the coefficient of every day of the span with each of the 50 known values ([`_filter_coef_prior`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/template/ktr.py#L949-L993) and the [sampling statement](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/pyro/ktr.py#L203-L207) of the Pyro model). So the coefficient $`\beta_{ij}`$ of a day $`i`$ of the span gets 50 Normal terms. In the log density, their sum is one Normal term plus a constant that does not depend on the coefficient:

``` math
\sum_{d=1}^{50} \frac{\left(\beta_{ij} - \beta^{0}_{dj}\right)^2}{2 \cdot 0.1^2} = \frac{\left(\beta_{ij} - \bar{\beta}^{0}_{j}\right)^2}{2 \, s_p^2} + \text{constant}, \qquad s_p = \frac{0.1}{\sqrt{50}} \approx 0.014.
```

As in *The model*, $`\bar{\beta}^{0}_{j}`$ is the mean of the 50 known values. So the 50 terms of a day are equal to the one term $`\beta_{ij} \sim \text{Normal}(\bar{\beta}^{0}_{j}, s_p)`$. The function `time_point_priors` adds this term for every day of a span, with `prior_mean` for $`\bar{\beta}^{0}_{j}`$ and `PRIOR_SCALE` for $`s_p`$, so our model has the same posterior as with the $`2{,}500`$ terms that Orbit adds for a span.

The shaded spans mark the days with a prior for each regressor. Inside the spans, two pairs of lines show what this prior says:

- The dotted lines are the $`94\%`$ ETI of the prior of one day, $`\bar{\beta}^{0}_{j} \pm 1.88 \, s_p`$.
- The dash-dotted lines are the $`94\%`$ ETI of the prior of the mean of the coefficient over the span, $`\bar{\beta}^{0}_{j} \pm 1.88 \, s_p / \sqrt{50}`$. The same identity holds for the sum over the 50 days of a span: it is one Normal term for this mean, with the standard deviation $`s_p / \sqrt{50} = 0.002`$, plus a part that pulls the coefficient of every day toward this mean. For the mean over the span, this is the range to expect from the posterior if the response adds nothing.

``` python
name = "positive + time-point priors"
# (regressors,): the mean width over the days with a prior, with and without the priors
window_width = {
    variant: (widths[variant] * known_days[:T_OBS]).sum(axis=0) / known_days.sum(axis=0)
    for variant in (name, "positive")
}

pc = plot_coefficients({name: coef_draws[name]}, windows=True, figsize=(14, 5))
pc.viz["figure"].item().suptitle(
    "Mean width of the outer band inside the spans "
    + per_regressor(window_width[name])
    + ",\nwithout the priors "
    + per_regressor(window_width["positive"]),
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-25-output-1.png)

Inside the two spans the intervals are much narrower than without the priors. The mean width of the $`94\%`$ ETI goes from $`0.030`$ to $`0.009`$ for $`x_1`$ and from $`0.038`$ to $`0.010`$ for $`x_2`$.

The tutorial states the standard deviation $`0.1`$, which is larger than the coefficients, so this reduction needs an explanation. It has two steps, and each step divides the standard deviation by $`\sqrt{50}`$:

- **50 terms per day.** The 50 terms that Orbit gives to a day are equal to one term with the standard deviation $`0.014`$. The dotted lines show this term. They are about $`0.053`$ apart.
- **50 days per span.** The 50 days of a span have the same center $`\bar{\beta}^{0}_{j}`$. So their terms are 50 measurements of one value, the mean of the coefficient over the span, with the standard deviation $`0.002`$ together. The dash-dotted lines show this range. They are about $`0.0075`$ apart.

In total, a span has $`50 \times 50 = 2{,}500`$ terms with the standard deviation $`0.1`$, and they fix the mean of the curve over the span. The curve is smooth, so the coefficient of one day cannot be far from this mean. The intervals of the model are therefore a little wider than the dash-dotted lines, $`0.009`$ and $`0.010`$ against $`0.0075`$.

The dash-dotted lines are a range for the mean over the span, and the curve can still have a slope inside the span. For $`x_2`$ the true curve falls from $`0.045`$ to $`0.036`$ inside its span, so it is outside the dash-dotted lines at the two ends of the span. The band of the model falls with it, and the true curve is inside the $`94\%`$ ETI on all the days.

## Forecast and scores

The coefficient curves are one part of the forecast, and the level is the other. We score the predictions of the response with the **continuous ranked probability score (CRPS)** ([Gneiting and Raftery, 2007](https://doi.org/10.1198/016214506000001437)), which compares the whole predictive distribution with the value that occurred. It is in the units of the value, a lower score is better, and for a point forecast it is the absolute error. [`eval_crps`](../../reference/evaluate.eval_crps.md) of the package averages it over the days. The **in-sample** CRPS is on the 270 training days, and the **out-of-sample** CRPS is on the forecast of the 30 test days.

### Forecast

The next figure shows the response of the three models, with one panel per model: the two bands of the in-sample predictions and of the forecast, with the observed response. The title of every panel has the two CRPS values of the model.

``` python
names = list(trees)
# (sample, time, models): the draws of the response of every model, in-sample and forecast
in_sample = np.concatenate(
    [stack_draws(trees[name]["posterior_predictive"]["obs"]) for name in names], axis=-1
)
forecasts = np.concatenate(
    [stack_draws(trees[name]["predictions"]["obs"]) for name in names], axis=-1
)

pc, in_sample_bands = plot_bands(
    in_sample,
    days[:T_OBS],
    names,
    label="in-sample ",
    col_wrap=1,
    figsize=(12, 10),
    sharex=True,
    sharey=True,
)
_, forecast_bands = plot_bands(
    forecasts, days[T_OBS:], names, color="C1", label="forecast ", pc=pc
)

for i, name in enumerate(names):
    ax = pc.get_target("t", {"series": name})
    (observed,) = ax.plot(days, data[:, 0], color="black", linewidth=1, label="observed")
    split = ax.axvline(T_OBS, color="black", linestyle="--", label="last training day")
    # `[i]` keeps the last axis, so the draws of a model have the shape of the response
    crps_in_sample = eval_crps(in_sample[..., [i]], y_train)
    crps_out_of_sample = eval_crps(forecasts[..., [i]], y_test)
    ax.set(ylabel="response")
    ax.set_title(
        f"{name}: CRPS {crps_in_sample:.4f} in-sample, {crps_out_of_sample:.4f} out-of-sample"
    )

ax.set(xlabel="day")
fig = pc.viz["figure"].item()
fig.legend(
    handles=[*in_sample_bands, *forecast_bands, observed, split],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncols=6,
)
fig.suptitle("Forecasts of the three models", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-26-output-1.png)

The three panels are almost the same, because the three models have the same component for the level, and the level explains most of the response:

- **In-sample.** The CRPS is about $`0.055`$ for the three models. This score uses days that the fit has seen, so it does not measure the forecast.
- **Out-of-sample.** The CRPS is $`0.0976`$ for the first model, $`0.0921`$ for the second and $`0.0904`$ for the third. On these 30 days the positive models score lower than the first model, by $`6\%`$ and $`7\%`$ of the score. This is one split of one series, so it does not show which model forecasts better in general.

The out-of-sample score is higher than the in-sample score because the forecast must extrapolate the level. The forecast draws the increments of the two new level knots from their prior, which has the mean zero, so the bands widen and their center is flat. The true level decreases over the test days, so the observed response is in the lower half of the bands on most of these days.

### Scores

We add two scores to the CRPS of the response. The first is the **coverage** of a forecast interval, which is the share of the test days inside it. [`eval_coverage`](../../reference/evaluate.eval_coverage.md) computes it for a central interval of the draws, which is the ETI of the figures. For a calibrated forecast the coverage is close to the nominal value, $`94\%`$ or $`50\%`$. The second is the CRPS of the coefficient curves on the training days against the true curves.

The function `score` computes these scores from the tree of a model, and `plot_model_bars` draws one bar per model. The first figure shows the coverage, with the nominal coverage as a dashed line.

``` python
MODEL_COLORS = ["C0", "C1", "C2"]
NUM_TEST = N_DAYS - T_OBS


def score(tree: xr.DataTree) -> dict[str, Array]:
    """Coverage of the response forecast, and CRPS and coverage of the coefficient curves."""
    forecast_draws = stack_draws(tree["predictions"]["obs"])  # (sample, horizon, 1)
    coef = stack_draws(tree["posterior"]["coef"])  # (sample, t_obs, regressors)
    return {
        # (2,): the share of the test days inside the 94% and the 50% ETI
        "coverage": jnp.stack(
            [eval_coverage(forecast_draws, y_test, alpha=prob) for prob in CI_PROBS]
        ),
        # (regressors,): `by=-1` keeps the last axis of the truth
        "coef_crps": eval_crps(coef, true_coef[:T_OBS], by=-1),
        "coef_coverage": eval_coverage(coef, true_coef[:T_OBS], alpha=CI_PROBS[0], by=-1),
    }


def plot_model_bars(ax: Axes, values: list[float], labels: list[str]) -> None:
    """Draw one bar per model with its label, the first model at the top."""
    # the bars go from the bottom to the top, so the models come in the reverse order
    bars = ax.barh(names[::-1], values[::-1], color=MODEL_COLORS[::-1])
    ax.bar_label(bars, labels=labels[::-1], label_type="center", color="white", fontsize=12)


scores = {name: score(tree) for name, tree in trees.items()}

fig, axes = plt.subplots(ncols=2, figsize=(12, 4), sharey=True, layout="constrained")

for i, (ax, prob) in enumerate(zip(axes, CI_PROBS, strict=True)):
    # the number of test days inside the interval, for every model
    covered = [round(NUM_TEST * float(s["coverage"][i])) for s in scores.values()]
    plot_model_bars(ax, [c / NUM_TEST for c in covered], [f"{c} of {NUM_TEST}" for c in covered])
    nominal = ax.axvline(prob, color="black", linestyle="--")
    ax.set(xlabel="share of the test days inside the interval", title=eti_label(prob))

fig.legend([nominal], ["nominal coverage"], loc="outside lower center")
fig.suptitle("Coverage of the forecast of the response on the 30 test days", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-27-output-1.png)

The three models have the same coverage. The $`94\%`$ ETI contains all 30 test days, and the $`50\%`$ ETI contains 11 of them, where a calibrated forecast contains 15 on average. The 30 days share one path of the level, so they are not 30 independent checks, and one split cannot show whether the forecast is calibrated.

The second figure shows the CRPS of the coefficient curves, with one panel per regressor.

``` python
# the 94% ETI of every coefficient curve contains the true curve on all the training days
assert all((s["coef_coverage"] == 1).all() for s in scores.values())

fig, axes = plt.subplots(ncols=2, figsize=(12, 4), sharey=True, layout="constrained")

for j, (ax, regressor) in enumerate(zip(axes, REGRESSORS, strict=True)):
    coef_crps = [float(s["coef_crps"][j]) for s in scores.values()]
    plot_model_bars(ax, coef_crps, [f"{c:.4f}" for c in coef_crps])
    ax.set(xlabel="CRPS", title=f"coefficient of {regressor}")

fig.suptitle("CRPS of the coefficient curves on the training days", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-28-output-1.png)

The positive models are closer to the true curves than the first model. The time-point priors lower the score further. They give the model the mean of the true coefficients over 50 days for each regressor, so this gain does not show a better model. Every $`94\%`$ ETI contains the true curve on all the training days, which the cell asserts.

## Discussion

We wrote the KTR model of Orbit as a set of small NumPyro functions, and we reproduced the three results of the Orbit tutorial on its data:

- **Coefficient curves.** The model recovers the two true curves from 270 days on which the effect of a regressor is mostly smaller than the noise.
- **Regressor sign.** With positive coefficients the intervals are narrower, the curves are closer to the true curves, and the forecast of the 30 test days has a lower CRPS. We did not keep the folded priors of Orbit for this variant, because they say that a positive coefficient is not close to zero. On these data they scored better for $`x_1`$: in a trial run, their CRPS for this curve was $`0.0039`$, against $`0.0050`$ for our second model.
- **Time-point priors.** Knowledge about the coefficient of some days is one masked likelihood term, and it narrows the intervals on these days. The tutorial states the standard deviation $`0.1`$, but Orbit applies it $`2{,}500`$ times for each span, which is equal to the standard deviation $`0.002`$ for the mean of the coefficient over the span.

The results have these limits:

- **One series.** The numbers come from one simulated series, one split and one key per fit.
- **Level forecast.** The forecast of the level is a random walk with no drift, so its center is flat, and here the true level decreases. The model has no trend and no seasonal term.
- **Fixed smoothing.** The number of knots and the bandwidth are fixed. The *Appendix* shows a model that samples the corresponding quantity, the length scale.

The evaluation helps the models in three ways:

- The forecast uses the true regressors of the 30 test days. A real forecast must know the future regressors or predict them.
- The third variant gets the mean of the true coefficients over each span through its time-point priors, with a small standard deviation.
- The true curves come from a Gaussian kernel with four knots, which is the form of the KTR coefficients. This also favors KTR in the comparison with the HSGP in the *Appendix*.

For a real series, the next steps are a backtest over several windows with [`backtest`](../../reference/evaluate.backtest.md) and seasonal terms from [`fourier_features`](../../reference/features.fourier_features.md) in the regression.

## Appendix: time-varying coefficients with an HSGP

The Gaussian kernel of KTR is one way to build a smooth curve from a small number of sampled values. A **Hilbert space Gaussian process (HSGP)** is another one ([Solin and Särkkä, 2020](https://arxiv.org/abs/1401.5508); [Riutort-Mayol et al., 2023](https://arxiv.org/abs/2004.11408); see [Orduz, 2024](https://juanitorduz.github.io/hsgp_intro/), for an introduction), which the [electricity demand example](electricity_forecast_calibration.md) also uses. An HSGP approximates a Gaussian process $`f_j`$ with $`M`$ fixed **basis functions** $`\phi_m`$, which are sine functions on an interval $`[-L, L]`$:

``` math
f_j(t) = \sum_{m=1}^{M} \phi_m(t) \, \sqrt{S_j(\omega_m)} \, z_{jm}, \qquad \phi_m(t) = \frac{1}{\sqrt{L}} \sin\left(\omega_m (t + L)\right), \qquad \omega_m = \frac{m \pi}{2 L}.
```

Here $`\omega_m`$ is the frequency of the basis function $`m`$, $`z_{jm}`$ is the weight of this basis function for the regressor $`j`$, and $`S_j`$ is the **spectral density** of the kernel of the Gaussian process, which says how much each frequency counts. So an HSGP has the form of *Kernel smoothing*: a matrix of fixed functions times sampled values. We use the squared exponential kernel with the variance one, whose spectral density is

``` math
S_j(\omega) = \sqrt{2 \pi} \, \lambda_j \exp\left(-\lambda_j^2 \omega^2 / 2\right).
```

The **length scale** $`\lambda_j`$ is the distance in time over which the curve changes. A large length scale gives the high frequencies a small weight, so the curve is smooth. The length scale has the role of the bandwidth of KTR. KTR fixes the bandwidth, and the HSGP samples the length scale.

The curve $`f_j`$ takes positive and negative values. To get positive coefficients, as in the positive KTR variants, we pass it through the **softplus** function, $`\text{softplus}(x) = \log(1 + e^x)`$, and we multiply the result by a **scale** $`\eta_j`$:

``` math
\beta_{ij} = \eta_j \, \text{softplus}\left(f_j(t_i)\right).
```

The scale is outside the softplus because $`\text{softplus}(0) = \log 2 \approx 0.69`$. With the scale inside, a small $`\eta_j`$ would give coefficients close to $`0.69`$, far above those of these data. With the scale outside, $`f_j`$ sets the shape of the coefficient curve and $`\eta_j`$ sets its size. The priors are:

``` math
\eta_j \sim \text{HalfNormal}(s_b)
```

``` math
\lambda_j \sim \text{InverseGamma}(p_\lambda, q_\lambda)
```

``` math
z_{jm} \sim \text{Normal}(0, 1)
```

- **Scale.** We use the coefficient scale $`s_b`$ of *Prior elicitation*, as for the scale $`\kappa_j`$ of the positive KTR variants.
- **Length scale.** We elicit it in the units of the time $`t`$, where $`1`$ is the training window: the length scale lies between $`0.2`$ and $`1`$. The lower bound is the distance between two coefficient knots of KTR, and the upper bound is the whole window. We ask for an Inverse-Gamma with $`94\%`$ of its mass between these bounds, which gives the two parameters $`p_\lambda`$ and $`q_\lambda`$. This family has almost no mass close to zero, where the curve would follow the noise.

The next figure shows the elicited prior of the length scale.

``` python
length_scale_bounds = (0.2, 1.0)
length_scale_prior = pz.maxent(
    pz.InverseGamma(), *length_scale_bounds, mass=ELICITATION_MASS, plot=False
)

_, ax = plt.subplots(figsize=(8, 4))
length_scale_prior.plot_pdf(ax=ax, color="C0", legend=None)

for bound in length_scale_bounds:
    line = ax.axvline(bound, color="black", linestyle="--")

ax.legend([line], ["elicited bounds"], loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(xlabel="length scale, as a fraction of the training window")
ax.set_title(f"Elicited prior of the length scale\n{length_scale_prior}", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-29-output-1.png)

The elicited prior is an $`\text{InverseGamma}(6.66, 3.15)`$. It has its mode close to $`0.4`$, and almost all of the $`6\%`$ of the mass outside the bounds is above $`1`$.

The function `hsgp_coefficients` takes the same three arguments as `kernel_coefficients`, and it does not use the [Horizon](../../reference/models.Horizon.md#numpyro_forecast.models.Horizon). It calls `hsgp_squared_exponential` of NumPyro inside the plate of the regressors, so one call builds the curves $`f_j`$ of all the regressors. The call samples the weights $`z_{jm}`$ as the site `beta`, in a plate of its own. The argument `alpha` is the variance of the Gaussian process, which is one. Two parts of the call need care:

- **Shape of the length scales.** The function reads the last axis of `length` as the dimensions of the input, with one length scale per dimension. Our input has one dimension, the time, so `length` gets a last axis of size one, and the regressors are on the axis before it. The plain vector of the two length scales would be the length scales of one input with two dimensions, and the call would fail with a shape error.
- **Accuracy.** The approximation is accurate only well inside $`[-L, L]`$ and for length scales that are small next to $`L`$ (Riutort-Mayol et al., 2023, give the rules). We center the time at $`0.5`$, so the 300 days are between $`-0.5`$ and $`0.61`$, and we set $`L = 2`$ and $`M = 40`$. With these values, the error of the approximate covariance is at most about $`2\%`$ of the variance for length scales up to $`1`$.

The model gets the time-point priors of the third KTR variant: `make_model` takes the two functions with no change.

``` python
HSGP_L = 2.0  # half-width of the interval on which the basis functions live
HSGP_M = 40  # number of basis functions


def hsgp_coefficients(
    h: Horizon, t: Float[Array, " time"], num_regressors: int
) -> Float[Array, "time regressors"]:
    """Coefficient curves: the softplus of one HSGP per regressor, times a scale."""
    scale_prior = dist.HalfNormal(elicited["coefficient"].sigma)
    length_prior = dist.InverseGamma(length_scale_prior.alpha, length_scale_prior.beta)

    with numpyro.plate("regressor", num_regressors, dim=-1):
        # (regressors,) each
        scale = numpyro.sample("coef_scale", scale_prior)
        length_scale = numpyro.sample("coef_length_scale", length_prior)
        # (time, regressors): `length` is (regressors, 1), one length scale for the time
        curves = hsgp_squared_exponential(
            x=t - 0.5, alpha=1.0, length=length_scale[:, None], ell=HSGP_L, m=HSGP_M
        )

    # the softplus makes the curves positive, and the scale sets their size
    return numpyro.deterministic("coef", scale * jax.nn.softplus(curves))


hsgp_model = make_model(hsgp_coefficients, time_point_priors)
```

The next cell renders the graph of the model.

``` python
numpyro.render_model(hsgp_model, model_args=(x_train, y_train), render_distributions=True)
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-31-output-1.svg)

The sites of the HSGP take the place of the knot values: the scale `coef_scale`, the length scale `coef_length_scale` and the weights `beta` in the plate `basis`. We fit the model with the function `fit` of *Inference*, and the assertion checks the fit with `az.diagnose`.

``` python
rng_key, rng_subkey = random.split(rng_key)
hsgp_fit = fit(rng_subkey, hsgp_model)
assert not az.diagnose(az.from_numpyro(hsgp_fit), show_diagnostics=False)
```

The figure compares the HSGP with the third KTR variant. Both models have positive coefficients and the same time-point priors. The top row has the coefficient curves of KTR and the bottom row those of the HSGP, on the same axes, with the dotted and the dash-dotted lines of *Time-point coefficient priors*. The title of every panel has the CRPS of the curve and the mean width of its $`94\%`$ ETI over the training days.

``` python
hsgp_posterior = hsgp_fit.get_samples()
# (sample, t_obs, regressors) each: the coefficient curves of the two models
curves = {
    "KTR": coef_draws["positive + time-point priors"],
    "HSGP": np.asarray(hsgp_posterior["coef"]),
}

pc = plot_coefficients(curves, windows=True, figsize=(14, 9), sharex=True, sharey=True)

for model, draws in curves.items():
    # (regressors,) each
    coef_crps = eval_crps(draws, true_coef[:T_OBS], by=-1)
    width = eti_width(draws).mean(axis=0)

    for j, regressor in enumerate(REGRESSORS):
        ax = pc.get_target("t", {"series": f"{model}: coefficient of {regressor}"})
        ax.set_title(
            f"{model}, coefficient of {regressor}: "
            f"CRPS {coef_crps[j]:.4f}, mean width {width[j]:.3f}"
        )

# (regressors,): the posterior median of the length scale
posterior_median = jnp.median(hsgp_posterior["coef_length_scale"], axis=0)
pc.viz["figure"].item().suptitle(
    f"Median length scale of the HSGP: {length_scale_prior.median():.3f} in the prior, "
    f"{per_regressor(posterior_median)} in the posterior",
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-33-output-1.png)

The two models recover the curves:

- **Scores.** The CRPS of the HSGP curves is $`0.0053`$ for $`x_1`$ and $`0.0039`$ for $`x_2`$, against $`0.0048`$ and $`0.0043`$ for KTR, so each model is closer to the truth for one regressor. The intervals of the HSGP are narrower, with the mean widths $`0.025`$ and $`0.027`$ against $`0.028`$ and $`0.035`$. The $`94\%`$ ETI of both models contains the true curves on all the training days.
- **What differs.** The two models differ in the construction of the curve, in the prior of its size and in the smoothness, which KTR fixes and the HSGP samples. The true curves also have the form of the KTR curves. So the scores do not show which difference matters.
- **Shape.** The true curve of $`x_2`$ falls fast and then flattens near day 130. After the first 50 days the KTR curve follows this bend. The HSGP curve is close to a straight line, and near day 120 the true curve is in the lower part of its $`94\%`$ ETI. On the first days, where the true coefficient is the largest, the two curves are below it.
- **Length scale.** The posterior median of the length scale is $`0.449`$ for $`x_1`$ and $`0.551`$ for $`x_2`$, next to $`0.497`$ in the prior. The data move the length scale little, so the elicited prior sets most of the smoothness of the curves, as the bandwidth does in KTR.

## References

- Ng, E., Wang, Z. and Dai, A. (2021). [Bayesian Time Varying Coefficient Model with Applications to Marketing Mix Modeling](https://arxiv.org/abs/2106.03322). arXiv:2106.03322. The paper of the KTR model.
- Ng, E., Wang, Z., Chen, H., Yang, S. and Smyl, S. (2020). [Orbit: Probabilistic Forecast with Exponential Smoothing](https://arxiv.org/abs/2004.08492). arXiv:2004.08492. The paper of the Orbit package.
- Uber Technologies. [Orbit](https://github.com/uber/orbit), version 1.1.5.1, Apache License 2.0. We ported the Pyro model [`orbit/pyro/ktr.py`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/pyro/ktr.py) and the level prior of [`orbit/stan/ktrlite.stan`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/stan/ktrlite.stan), with the defaults of [`orbit/template/ktr.py`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/template/ktr.py), and we used the data and the three experiments of the tutorial [Kernel-based Time-varying Regression - Part IV](https://orbit-ml.readthedocs.io/en/stable/tutorials/ktr4.html).
- Hoffman, M. D. and Gelman, A. (2014). [The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo](https://jmlr.org/papers/v15/hoffman14a.html). Journal of Machine Learning Research, 15(47), 1593-1623.
- Zhang, L., Carpenter, B., Gelman, A. and Vehtari, A. (2022). [Pathfinder: Parallel quasi-Newton variational inference](https://jmlr.org/papers/v23/21-0889.html). Journal of Machine Learning Research, 23(306), 1-49.
- Seyboldt, A., Carlson, E. L. and Carpenter, B. (2026). [Preconditioning Hamiltonian Monte Carlo by minimizing Fisher Divergence](https://arxiv.org/abs/2603.18845). arXiv:2603.18845. The low-rank mass matrix adaptation.
- Pyro contributors. [Forecasting with Dynamic Linear Model (DLM)](https://pyro.ai/examples/forecasting_dlm.html), Pyro tutorials. The section *Train a DLM with coefficients priors at various time points* adds priors on the coefficients of some time points.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Bürkner, P.-C. (2021). [Rank-normalization, folding, and localization: An improved $`\hat{R}`$ for assessing convergence of MCMC](https://doi.org/10.1214/20-BA1221). Bayesian Analysis, 16(2), 667-718.
- Gneiting, T. and Raftery, A. E. (2007). [Strictly proper scoring rules, prediction, and estimation](https://doi.org/10.1198/016214506000001437). Journal of the American Statistical Association, 102(477), 359-378.
- Solin, A. and Särkkä, S. (2020). [Hilbert space methods for reduced-rank Gaussian process regression](https://doi.org/10.1007/s11222-019-09886-w). Statistics and Computing, 30, 419-446.
- Riutort-Mayol, G., Bürkner, P.-C., Andersen, M. R., Solin, A. and Vehtari, A. (2023). [Practical Hilbert space approximate Bayesian Gaussian processes for probabilistic programming](https://doi.org/10.1007/s11222-022-10167-2). Statistics and Computing, 33, 17.
- Orduz, J. (2024). [A Conceptual and Practical Introduction to Hilbert Space GPs Approximation Methods](https://juanitorduz.github.io/hsgp_intro/).
- Phan, D., Pradhan, N. and Jankowiak, M. (2019). [Composable Effects for Flexible and Accelerated Probabilistic Programming in NumPyro](https://arxiv.org/abs/1912.11554). arXiv:1912.11554.
- Icazatti, A., Abril-Pla, O., Klami, A. and Martin, O. A. (2023). [PreliZ: A tool-box for prior elicitation](https://doi.org/10.21105/joss.05499). Journal of Open Source Software, 8(89), 5499.
