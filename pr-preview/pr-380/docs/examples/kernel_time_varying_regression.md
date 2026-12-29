# Kernel-based time-varying regression (KTR) with `numpyro_forecast`

A regression coefficient is not always constant in time. For example, the effect of an advertising channel on sales can decrease when the audience saturates, and it can increase again after a new campaign. A model with a **time-varying coefficient** gives every time step its own coefficient, and a prior makes the coefficients of neighboring time steps similar.

**Kernel-based time-varying regression (KTR)** is such a model. [Ng, Wang and Dai (2021)](https://arxiv.org/abs/2106.03322) developed it at Uber for marketing mix models, and it is part of [Orbit](https://github.com/uber/orbit), the package of Uber for Bayesian time series forecasting ([Ng et al., 2020](https://arxiv.org/abs/2004.08492)). KTR does not sample one coefficient per time step. It samples the coefficient at a small number of time points, the **knots**, and a **kernel** turns the knot values into a smooth curve over all time steps.

In this notebook we write the KTR model of Orbit ([`orbit/pyro/ktr.py`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/pyro/ktr.py)) as a NumPyro model function, and we reproduce the three results of the Orbit tutorial [Kernel-based Time-varying Regression - Part IV](https://orbit-ml.readthedocs.io/en/stable/tutorials/ktr4.html) on the simulated data of that tutorial:

- **Coefficient curves.** The posterior of the two coefficient curves against the true curves.
- **Regressor sign.** The same curves when the model knows that the coefficients are positive.
- **Time-point coefficient priors.** The same curves when we also know the coefficients on some days, for example from an experiment.

We do not port the whole Orbit API. We port what a time-varying coefficient needs: the knots, the kernel, the priors of the knot values and the two options above. We elicit the priors with [PreliZ](https://preliz.readthedocs.io/), we sample the posterior with the No-U-Turn sampler (NUTS) through [BlackRo](https://juanitorduz.github.io/blackro/), and we score the forecast of 30 days that the fit does not see. The *Appendix* replaces the kernel with a Hilbert space Gaussian process.

## Prepare notebook

BlackRo runs the samplers of [BlackJAX](https://blackjax-devs.github.io/blackjax/) on a NumPyro model. It is a separate package, installed with `pip install "blackro>=0.2.0"`. All randomness of the model fits comes from one key, `rng_key`, which we split before every use.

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

# BlackJAX starts the JAX backend when it is imported, which fixes the number of devices,
# so the device count comes before the imports of blackjax and blackro.
NUM_CHAINS = 4
numpyro.set_host_device_count(NUM_CHAINS)
# BlackJAX recommends double precision for the warmup that this notebook uses.
numpyro.enable_x64()

import math
import time
from collections.abc import Callable
from functools import partial

import arviz as az
import blackjax
import blackro
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import preliz as pz
from arviz_plots import PlotCollection
from blackjax.adaptation.low_rank_adaptation import build_growing_window_schedule
from jax import random
from jaxtyping import Array, Float
from matplotlib.collections import PolyCollection
from numpyro.contrib.hsgp.laplacian import eigenfunctions
from numpyro.contrib.hsgp.spectral_densities import diag_spectral_density_squared_exponential
from numpyro.infer import MCMC, Predictive

from numpyro_forecast import (
    Horizon,
    eval_coverage,
    eval_crps,
    forecast,
    predict,
    predict_in_sample,
    predictions_to_datatree,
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

We use the grid of this notebook for the example: 300 days, of which the first $`T = 270`$ are the training days. The coefficients have $`K = 6`$ knots and the bandwidth $`\rho = 0.15`$, the defaults of Orbit. The assertion checks that the knots are on the days where Orbit places them for this series.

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
assert jnp.allclose(coef_knots * T_OBS, jnp.array([1, 55, 109, 162, 216, 270]))
```

The next figure shows the weights of the six knots over the 300 days, with one line per knot. For the days after the last training day, the weights are those of the last training day: this is the forecast rule of Orbit for the coefficients, and `jnp.minimum(t, 1.0)` is all that it needs.

``` python
# (days, 6): over the horizon, the weights of the last training day
coef_weights = gaussian_kernel(jnp.minimum(t, 1.0), coef_knots, COEF_RHO)

# the weights of the knots 2, 3 and 4 on the day of knot 3
knot_day = round(float(coef_knots[2]) * T_OBS)
neighbor, own, _ = coef_weights[knot_day - 1, 1:4]

fig, ax = plt.subplots(figsize=(12, 5))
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

We draw the regressors and the noise as the Orbit tutorial does, with the legacy generator of NumPy and the seed 2021, so our data are the data of the tutorial, number for number. The assertion compares the last day with the last row of the table in the tutorial. This is the only place where the randomness does not come from `rng_key`.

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

# the last row of the table in the Orbit tutorial: y, x1, beta1, beta2
last_day = jnp.array([data[-1, 0], covariates[-1, 0], true_coef[-1, 0], true_coef[-1, 1]])
assert jnp.allclose(last_day, jnp.array([2.10795, -0.96160, 0.04192, 0.02606]), atol=1e-5)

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
- **Positive coefficients.** The priors of $`a_j`$ and $`b_{jk}`$ are folded at zero: the absolute value of a Normal variable has the **folded Normal** distribution. All knot values are positive, and so are the coefficients, because the kernel weights are positive.
- **Time-point priors.** We know the coefficient of some days from another source, and we add this knowledge as an extra likelihood term on the coefficient of these days, $`\beta_{ij} \sim \text{Normal}(\beta^{0}_{ij}, 0.1)`$, where $`\beta^{0}_{ij}`$ is the known value. As in the Orbit tutorial, the known values are the true coefficients, on the days 151 to 200 for $`x_1`$ and on the days 201 to 250 for $`x_2`$. This is the calibration likelihood of the [electricity demand example](electricity_forecast_calibration.md), applied to a coefficient over time.

The coefficients and the likelihood follow the Pyro model of Orbit. Four parts differ:

- **Level.** Orbit estimates the level twice. A first model with no regressors ([`ktrlite.stan`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/stan/ktrlite.stan)) finds the level knots by optimization, with the Laplace random walk above as its prior. The Pyro model, which Orbit fits with stochastic variational inference, then gives each level knot a Normal prior with the standard deviation $`0.1`$ around the value of the first fit. We sample the random walk and the coefficients in one fit.
- **Noise scale.** Orbit gives the noise scale a $`\text{Beta}(5, 1)`$ prior times an upper bound that it computes from the first fit. We elicit a LogNormal prior.
- **Time-point priors.** Orbit repeats the term of a day 50 times, so its priors are stronger than ours. The section *Time-point coefficient priors* has the details.
- **Left out.** We do not port the option for negative coefficients, the seasonality of the first fit, the mask for missing responses and the centering of the response.

### Prior elicitation

We do not copy the six prior parameters from Orbit. For each prior we state what we believe on the scale of the response, and PreliZ turns the statement into a distribution: `pz.maxent` returns the member of a family that puts a given mass between two bounds and has the largest entropy among these members, so it adds nothing beyond the statement. The response takes values between $`1.3`$ and $`3.1`$, and a regressor has the standard deviation $`1`$, so a coefficient is the change of the response when the regressor moves by one standard deviation.

- **Initial level** $`u_0`$: the level on the first day lies between $`0`$ and $`5`$, a wide range around the values of the response. We ask for a Normal with $`94\%`$ of its mass between these bounds.
- **Level increment** $`\delta_r`$: two level knots are 27 days apart, and in this time the level moves by less than $`0.5`$ up or down, about a quarter of the range of the response. We ask for a Laplace with the center $`0`$ and $`94\%`$ of its mass between $`-0.5`$ and $`0.5`$.
- **Coefficient scale** $`s_b`$: a move of one standard deviation of a regressor changes the response by less than $`0.2`$ in either direction. We ask for a Normal with the center $`0`$ and $`94\%`$ of its mass between $`-0.2`$ and $`0.2`$, and we use its scale for the mean $`a_j`$ and for the knot values around it. The Orbit tutorial also uses one scale for both.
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

fig, axes = plt.subplots(ncols=4, figsize=(16, 4), layout="constrained")

for ax, (name, prior) in zip(axes, elicited.items(), strict=True):
    prior.plot_pdf(ax=ax, color="C0", legend=None)

    for bound in statements[name][1]:
        line = ax.axvline(bound, color="black", linestyle="--")

    ax.set_title(f"{name}\n{prior}")

fig.legend([line], ["elicited bounds"], loc="outside lower center")
fig.suptitle("Elicited priors", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-7-output-1.png)

In each panel the mass between the two dashed lines is $`94\%`$. The three symmetric priors have $`3\%`$ of their mass beyond each bound, and the LogNormal has almost all of its other $`6\%`$ above the upper bound. The elicited scales are close to the values of Orbit. The scale of the coefficients is $`0.106`$, where the Orbit tutorial sets $`0.1`$. The scale of the level increments is $`0.178`$, where the default of Orbit is $`0.1`$.

### Components

We write the model as one function per component. Each function samples the sites of its component, with the priors that we elicited, and returns what the next step needs.

We start with the level. The function `local_level` samples the initial level and one increment per segment, sums the increments with `jnp.cumsum`, and `jnp.interp` interpolates linearly between the knot values. It takes the [`Horizon`](../../reference/models.Horizon.md) of the package, which holds the number of training days `t_obs` and the number of forecast days `future`. When the model forecasts, the level needs knots after the last training day, because the interpolation is constant after the last knot. The function adds knots at the same distance until they cover the horizon, and it samples their increments in a second site, whose name [`future_site`](../../reference/names.future_site.md) builds. The fit never sees this site, so the forecast draws it from the prior. This is the convention of the package for the latent values of the horizon. For this horizon, Orbit adds one knot after the training window and keeps the level constant after it.

``` python
LEVEL_SEGMENTS = 10


def local_level(h: Horizon, t: Float[Array, " time"]) -> Float[Array, " time"]:
    """Level: a random walk on the knots, interpolated linearly between them."""
    knots = knot_times(h.t_obs, LEVEL_SEGMENTS)  # (segments + 1,)
    initial_prior = dist.Normal(elicited["initial level"].mu, elicited["initial level"].sigma)
    increment_prior = dist.Laplace(0.0, elicited["level increment"].b)
    initial = numpyro.sample("level_initial", initial_prior)

    with numpyro.plate("level_segment", LEVEL_SEGMENTS):
        increment = numpyro.sample("level_increment", increment_prior)  # (segments,)

    if h.future > 0:
        # new knots at the knot distance until they cover the horizon
        knot_distance = (h.t_obs - 1) / LEVEL_SEGMENTS  # in days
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

Next come the coefficients. The function `kernel_coefficients` samples the mean $`a_j`$ of every regressor and the knot values $`b_{jk}`$ in two nested plates, and one `jnp.einsum` applies the Gaussian weights to the knot values of all regressors. The function `knot_prior` returns the Normal prior of a mean or of a knot value or, for a positive coefficient, the folded Normal. The site `coef` records the coefficient curves, so we can read them from a fit.

``` python
def knot_prior(
    loc: float | Float[Array, "..."], scale: float, positive: bool
) -> dist.Distribution:
    """Return the Normal prior of a mean or a knot value, folded at zero if `positive`."""
    normal = dist.Normal(loc, scale)
    return dist.FoldedDistribution(normal) if positive else normal


def kernel_coefficients(
    h: Horizon, t: Float[Array, " time"], num_regressors: int, positive: bool = False
) -> Float[Array, "time regressors"]:
    """Coefficient curves: Gaussian kernel weights times the knot values of every regressor."""
    knots = knot_times(h.t_obs, COEF_SEGMENTS)  # (knots,)
    # (time, knots): over the horizon, the weights of the last training day
    weights = gaussian_kernel(jnp.minimum(t, 1.0), knots, COEF_RHO)
    scale = elicited["coefficient"].sigma

    with numpyro.plate("regressor", num_regressors, dim=-2):
        # (regressors, 1): the mean of the knot values of every regressor
        mean = numpyro.sample("coef_mean", knot_prior(0.0, scale, positive))

        with numpyro.plate("coef_knot_id", knots.shape[0], dim=-1):
            # (regressors, knots)
            knot_values = numpyro.sample("coef_knot", knot_prior(mean, scale, positive))

    # (time, knots) and (regressors, knots) give (time, regressors)
    return numpyro.deterministic("coef", jnp.einsum("tk,pk->tp", weights, knot_values))
```

The last two parts are the noise and the time-point priors:

- `observation_noise` samples the noise scale and returns the Student-t noise with the location zero. The building block [`predict`](../../reference/models.predict.md) of the package moves this location to the mean of the response.
- The time-point priors are one distribution over the coefficient curves of the training days: a Normal around the known values, with a mask that keeps only the days and the regressors with a known coefficient. One observed site then holds all the terms, with no loop over days or regressors.

``` python
DF = 30  # degrees of freedom of the Student-t likelihood
WINDOW_DAYS = 50  # days with a time-point prior, for each regressor


def observation_noise() -> dist.Distribution:
    """Student-t noise with the location zero and a sampled scale."""
    prior = elicited["noise scale"]
    sigma = numpyro.sample("sigma", dist.LogNormal(prior.mu, prior.sigma))
    return dist.StudentT(DF, 0.0, sigma)


day_index = jnp.arange(T_OBS)[:, None]  # (t_obs, 1)
window_start = jnp.array([150, 200])  # (regressors,): index of the first day with a prior
# (t_obs, regressors): indices 150 to 199 for x1 and 200 to 249 for x2
known_days = (day_index >= window_start) & (day_index < window_start + WINDOW_DAYS)
known_coef = dist.Normal(true_coef[:T_OBS], 0.1).mask(known_days).to_event(2)
```

The function `make_model` puts the parts together. It takes the component of the coefficients as a function, so the three variants differ only in this argument and in the time-point priors, and the *Appendix* passes another function to the same builder. The model gives its mean to [predict](../../reference/models.predict.md#numpyro_forecast.models.predict), which registers the site `obs` over the training days and the site [forecast](../../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) over the horizon.

``` python
Coefficients = Callable[[Horizon, Float[Array, " time"], int], Float[Array, "time regressors"]]


def make_model(
    coefficients: Coefficients, known_coef: dist.Distribution | None = None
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

        if known_coef is not None:
            numpyro.sample("coef_prior", known_coef, obs=coef[: h.t_obs])

        # (time,): the regression term is the row-wise product of regressors and coefficients
        mean = level + jnp.einsum("tp,tp->t", covariates, coef)
        predict(h, observation_noise(), mean[:, None])

    return model


positive_coefficients = partial(kernel_coefficients, positive=True)
models: dict[str, ForecastModel] = {
    "no sign restriction": make_model(kernel_coefficients),
    "positive": make_model(positive_coefficients),
    "positive + time-point priors": make_model(positive_coefficients, known_coef),
}
```

### Prior predictive check

Before we fit the models, we draw from the priors alone and compare the draws with the training data. The check shows whether the priors put the response and the coefficients on the right scale, with room for what the data could show. With no data, `Predictive` samples the site `obs` over the whole training window.

We show every distribution over time as two bands, the $`94\%`$ and the $`50\%`$ **equal-tailed interval (ETI)**. An equal-tailed interval runs between two percentiles: the $`94\%`$ ETI runs from the $`3\%`$ percentile to the $`97\%`$ percentile. The function `plot_bands` draws the two bands of a set of draws with `az.plot_lm`, with one panel per series, the $`94\%`$ ETI as the lighter outer band and the $`50\%`$ ETI as the darker inner band. We use it for all the interval plots of this notebook. The first figure shows the prior predictive distribution of the response for the model with no sign restriction, with the observed response.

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
    figsize: tuple[int, int] = (12, 6),
    pc: PlotCollection | None = None,
) -> tuple[PlotCollection, list[PolyCollection]]:
    r"""Plot the $94\%$ and $50\%$ ETI of ``draws`` against ``x``, one panel per series.

    With ``pc``, the bands go on the panels of that plot collection. Returns the plot
    collection and the band handles, labeled ``f"{label}{eti_label(prob)}"``.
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
        {"aes": {"alpha": ["prob"]}, "alpha": CI_ALPHAS, "figure_kwargs": {"figsize": figsize}}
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


def draw_prior(rng_key: Array, model: ForecastModel) -> dict[str, Array]:
    """Draw the response and the coefficient curves of a model from its priors."""
    prior = Predictive(model, num_samples=1_000, return_sites=["obs", "coef"])
    return prior(rng_key, x_train)


rng_key, *prior_keys = random.split(rng_key, 3)
prior_draws = {
    name: draw_prior(key, models[name])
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

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-12-output-1.png)

The priors put the response on the right scale and leave room around the data. On the first day the $`94\%`$ ETI runs from about $`0`$ to about $`5`$, which is the statement about the initial level. It widens over time, because the level increments add up, and on the last training days it runs from about $`-0.5`$ to about $`5.4`$. The $`50\%`$ ETI runs from about $`1.5`$ to about $`3.4`$, and the observed response is inside it after the first 30 days.

The second figure shows the prior of a coefficient curve for the two prior families, with the two true curves. The two regressors have the same prior, so we show the draws of $`x_1`$.

``` python
variants = list(prior_draws)
# (sample, t_obs, variants): the prior draws of the coefficient of x1 for each prior family
prior_coef = jnp.stack([prior_draws[name]["coef"][..., 0] for name in variants], axis=-1)
middle = prior_coef[:, T_OBS // 2 - 1]  # (sample, variants)
lower, upper = jnp.quantile(middle, ETI_QUANTILES, axis=0)

pc, handles = plot_bands(prior_coef, days[:T_OBS], variants, label="prior ", figsize=(14, 5))

for i, name in enumerate(variants):
    ax = pc.get_target("t", {"series": name})
    truths = [
        ax.plot(days[:T_OBS], true_coef[:T_OBS, j], color="black", linestyle=style)[0]
        for j, style in enumerate(("-", ":"))
    ]
    ax.set(xlabel="day", ylabel="coefficient")
    ax.set_title(
        f"{name}: mean {middle[:, i].mean():.2f}, "
        f"{eti_label(CI_PROBS[0])} {lower[i]:.2f} to {upper[i]:.2f}"
    )

fig = pc.viz["figure"].item()
fig.legend(
    [*handles, *truths],
    [handle.get_label() for handle in handles] + [f"true coefficient of {r}" for r in REGRESSORS],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.0),
    ncols=4,
)
fig.suptitle("Prior of a coefficient curve", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-13-output-1.png)

The two prior families differ in more than the sign:

- **No sign restriction.** The prior of a coefficient is symmetric around zero: on day 135, the middle of the training window, the mean is $`0.01`$. The $`94\%`$ ETI runs from $`-0.22`$ to $`0.23`$, which is several times the size of the true coefficients, so this prior leaves the sign and the size to the data.
- **Positive.** The folding moves the prior away from zero. The mean on day 135 is $`0.12`$, and the $`94\%`$ ETI runs from $`0.03`$ to $`0.27`$. In this family $`a_j`$ is not the mean of the knot values, because each of the two folds moves the values up. The true coefficient of $`x_1`$ is below the $`94\%`$ ETI from about day 90 to about day 250.

So the positive variant makes two statements: the coefficients are positive, and they are not close to zero. For $`x_1`$ the second statement is false, and the data must correct it. We keep this prior, because it is the prior of Orbit, and we check the posterior of $`x_1`$ in *Positive coefficients*. Now that we know what the priors say, we fit the models.

## Inference

We sample the posterior with NUTS ([Hoffman and Gelman, 2014](https://arxiv.org/abs/1111.4246)) through BlackRo. NUTS spends its warmup on two tasks: it moves from a start to the region where the posterior has its mass, and it tunes its step size and its **mass matrix**, the matrix that rescales the parameters so that one step size fits every direction. We use one option of BlackRo for each task:

- **Pathfinder start.** Pathfinder ([Zhang et al., 2022](https://arxiv.org/abs/2108.03782)) follows an optimizer from a random start toward the mode of the posterior. Every point of the path gives a normal approximation of the posterior, and Pathfinder keeps the point whose approximation is the closest to the posterior. This point is the start of a chain.
- **Low-rank mass matrix adaptation.** The default mass matrix of `blackro.nuts` is diagonal, with one scale per parameter, and it cannot represent a correlation between parameters. The low-rank adaptation ([Seyboldt, Carlson and Carpenter, 2026](https://arxiv.org/abs/2603.18845)) adds a correction in a small number of directions to the diagonal matrix. It is the `adaptation` argument of `blackro.nuts`, here with the window sizes of the warmup of [nutpie](https://github.com/pymc-devs/nutpie), the sampler where this adaptation comes from.

The model has correlated parameters by construction: the level at a knot is the sum of all the increments before it, so the data fix sums of increments, and the Gaussian weights of neighboring coefficient knots overlap. The model is also small, with 26 parameters, so a dense mass matrix would be cheap too. The low-rank adaptation is made for models with many more parameters, and we use it here to show how to set it up. The two BlackRo notebooks [Pathfinder initialization for NUTS](https://juanitorduz.github.io/blackro/docs/examples/pathfinder_initialization.html) and [Low-rank mass matrix adaptation in the style of nutpie](https://juanitorduz.github.io/blackro/docs/examples/low_rank_adaptation.html) measure what each option changes.

The function `pathfinder_start` runs one path per chain with `jax.vmap`, compiled as one program with `jax.jit`, and returns the four starts in the form that `init_params` of `MCMC.run` takes. The function `fit` builds the adaptation for a target acceptance rate, which sets the step size, and runs four chains with 1,000 warmup steps and 1,000 draws each. The extra field `num_steps` is the number of **leapfrog steps** of each draw. A leapfrog step costs one gradient of the log density, so it measures the cost of a draw. We fit the three variants with one key per model, and we record the wall time of each fit.

``` python
def pathfinder_start(rng_key: Array, model: ForecastModel) -> dict[str, Array]:
    """Run one Pathfinder path per chain and return the best point of every path."""
    pathfinder = blackro.pathfinder(model, num_draws=1)
    run = jax.jit(jax.vmap(lambda key: pathfinder.run(key, x_train, y_train)))
    return run(random.split(rng_key, NUM_CHAINS)).state.position


def fit(rng_key: Array, model: ForecastModel, target_acceptance_rate: float = 0.8) -> MCMC:
    """Run NUTS from Pathfinder starts with the low-rank mass matrix adaptation."""
    key_start, key_nuts = random.split(rng_key)
    # the low-rank adaptation of BlackJAX with the window sizes of nutpie
    adaptation = partial(
        blackjax.window_adaptation_low_rank,
        blackjax.nuts,
        schedule_fn=build_growing_window_schedule,
        target_acceptance_rate=target_acceptance_rate,
    )
    mcmc = MCMC(
        blackro.nuts(model, adaptation=adaptation),
        num_warmup=1_000,
        num_samples=1_000,
        num_chains=NUM_CHAINS,
        progress_bar=False,
    )
    mcmc.run(
        key_nuts,
        x_train,
        y_train,
        init_params=pathfinder_start(key_start, model),
        extra_fields=("num_steps",),
    )
    return mcmc


rng_key, *fit_keys = random.split(rng_key, len(models) + 1)
fits, seconds = {}, {}

for key, (name, model) in zip(fit_keys, models.items(), strict=True):
    start = time.perf_counter()
    fits[name] = fit(key, model)
    seconds[name] = time.perf_counter() - start
```

We check every fit with four numbers over all the parameters and all the days of the coefficient curves:

- the number of **divergent transitions**, which are steps where the simulation of NUTS failed
- the largest $`\hat{R}`$ ([Vehtari et al., 2021](https://doi.org/10.1214/20-BA1221)), which compares the chains: a value below $`1.01`$ means that they agree
- the smallest bulk **effective sample size (ESS)**, the number of independent draws with the same information about the center of the posterior
- the average number of leapfrog steps per draw

The function `diagnose` computes them with ArviZ, and the cell asserts the first three for every fit. The figure shows the leapfrog steps per draw of the three fits.

``` python
def diagnose(mcmc: MCMC) -> dict[str, float]:
    """Compute the convergence and the cost of a fit over all sites."""
    idata = az.from_numpyro(mcmc)
    summary = az.summary(idata, kind="diagnostics", round_to="none")
    stats = idata["sample_stats"]
    return {
        "divergences": float(stats["diverging"].sum()),
        "r_hat": float(summary["r_hat"].max()),
        "ess_bulk": float(summary["ess_bulk"].min()),
        "steps_per_draw": float(stats["n_steps"].mean()),
    }


def assert_converged(numbers: dict[str, float]) -> None:
    """Check a fit: no divergence, chains that agree and enough effective draws."""
    assert numbers["divergences"] == 0
    assert numbers["r_hat"] < 1.01
    assert numbers["ess_bulk"] > 400


diagnostics = {name: diagnose(mcmc) for name, mcmc in fits.items()}

for numbers in diagnostics.values():
    assert_converged(numbers)

fig, ax = plt.subplots(figsize=(12, 4))
bars = ax.barh(list(diagnostics), [d["steps_per_draw"] for d in diagnostics.values()], color="C0")
ax.bar_label(
    bars,
    labels=[
        f"{d['steps_per_draw']:.1f} steps, {seconds[name]:.0f} s: {d['divergences']:.0f} "
        f"divergences, largest r_hat {d['r_hat']:.3f}, smallest bulk ESS {d['ess_bulk']:,.0f}"
        for name, d in diagnostics.items()
    ],
    padding=4,
)
ax.invert_yaxis()
# room for the labels of the bars
ax.set(xlabel="leapfrog steps per draw", xlim=(0, 4.5 * bars.datavalues.max()))
ax.set_title("Diagnostics of the three fits", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-15-output-1.png)

The three fits pass the checks: none has a divergent transition, the largest $`\hat{R}`$ is $`1.004`$, and the smallest bulk ESS is $`1{,}243`$ of 4,000 draws. A draw needs $`22.5`$ leapfrog steps in the model with no sign restriction and $`14.9`$ in the two positive models. Each fit takes a few seconds, with the compilation and the run of Pathfinder. Now that the fits are checked, we read the coefficient curves from them.

## Coefficient curves

We now read the three results of the Orbit tutorial from the fits. For the figures of this section and the scores of the next one, we need two sets of draws from every model, each with the sample axis first:

- [`forecast`](../../reference/predictive.forecast.md) of the package gives the draws of the response over the 30 test days. The three models get the same key, so their draws of the new level increments and of the noise share the randomness, and the comparison of their forecasts has less noise.
- `Predictive` of NumPyro returns the site `coef` over all 300 days. This site is a function of the knot values, so NumPyro computes it again from the posterior draws.

The function `draw_predictions` collects the two arrays of a model in a dictionary.

``` python
def draw_predictions(rng_key: Array, model: ForecastModel, mcmc: MCMC) -> dict[str, Array]:
    """Draw the forecast of the response and the coefficient curves of a fitted model."""
    key_forecast, key_coef = random.split(rng_key)
    posterior = mcmc.get_samples()
    coef = Predictive(model, posterior_samples=posterior, return_sites=["coef"])
    return {
        # (sample, horizon, 1)
        "forecast": jnp.asarray(forecast(key_forecast, model, posterior, y_train, covariates)),
        # (sample, days, regressors)
        "coef": coef(key_coef, covariates, y_train)["coef"],
    }


rng_key, key_predict = random.split(rng_key)
predictions = {name: draw_predictions(key_predict, models[name], fits[name]) for name in models}
```

Every figure of this section has one panel per regressor, with the two bands of the coefficient curve over the training days in blue, the same bands over the test days in orange, and the true curve in black. The function `plot_coefficients` draws this figure from the draws of the curves and returns the plot collection, so the caller can add to it. The function `eti_width` computes the width of the $`94\%`$ ETI, the outer band, which we use to compare the models. The figures of the Orbit tutorial show another interval, from the $`5\%`$ to the $`95\%`$ percentile of 100 draws.

### No sign restriction

The first model has the Normal priors, so a knot value can be negative.

``` python
def plot_coefficients(coef: Float[Array, "sample days regressors"]) -> PlotCollection:
    """Plot the coefficient curves of a model over the training and the test days."""
    pc, in_sample = plot_bands(
        coef[:, :T_OBS], days[:T_OBS], REGRESSORS, label="in-sample ", figsize=(14, 5)
    )
    _, out_of_sample = plot_bands(
        coef[:, T_OBS:], days[T_OBS:], REGRESSORS, color="C1", label="forecast ", pc=pc
    )

    for j, regressor in enumerate(REGRESSORS):
        ax = pc.get_target("t", {"series": regressor})
        (truth,) = ax.plot(days, true_coef[:, j], color="black", linewidth=1.5, label="true")
        split = ax.axvline(T_OBS, color="black", linestyle="--", label="last training day")
        ax.set(xlabel="day", title=f"coefficient of {regressor}")

    pc.viz["figure"].item().legend(
        handles=[*in_sample, *out_of_sample, truth, split],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncols=6,
    )
    return pc


def eti_width(draws: Float[Array, " sample *shape"]) -> Float[Array, " *shape"]:
    """Width of the 94% ETI of the draws."""
    lower, upper = jnp.quantile(draws, ETI_QUANTILES, axis=0)
    return upper - lower


def per_regressor(values: Float[Array, " regressors"], digits: int = 3) -> str:
    """Format one value per regressor, for example ``0.057 (x1) and 0.051 (x2)``."""
    return " and ".join(f"{v:.{digits}f} ({r})" for v, r in zip(values, REGRESSORS, strict=True))


# (t_obs, regressors): the width of the 94% ETI of the coefficient on every training day
widths = {
    name: eti_width(prediction["coef"][:, :T_OBS]) for name, prediction in predictions.items()
}
negative_share = (predictions["no sign restriction"]["coef"][:, :T_OBS] < 0).mean()

pc = plot_coefficients(predictions["no sign restriction"]["coef"])
pc.viz["figure"].item().suptitle(
    f"No sign restriction: {1_000 * negative_share:.0f} of 1,000 coefficient draws are negative, "
    "mean width of the outer band " + per_regressor(widths["no sign restriction"].mean(axis=0)),
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-17-output-1.png)

The model recovers both curves: the true curves are inside the $`94\%`$ ETI on all the training days. The intervals are wide next to the coefficients, as the *Data* section led us to expect. Their mean width is $`0.058`$ for $`x_1`$ and $`0.051`$ for $`x_2`$, and the true coefficients are between $`0.01`$ and $`0.13`$. Where the true coefficient is small, the interval reaches below zero. In total $`4.9\%`$ of the coefficient draws are negative, although all the true coefficients are positive. Over the test days the curve and its interval are constant, at the values of the last training day.

### Positive coefficients

The second model has the folded Normal priors.

``` python
pc = plot_coefficients(predictions["positive"]["coef"])
pc.viz["figure"].item().suptitle(
    "Positive coefficients: mean width of the outer band "
    + per_regressor(widths["positive"].mean(axis=0)),
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-18-output-1.png)

The intervals are above zero by construction, and they are narrower: the mean width of the $`94\%`$ ETI is $`0.039`$ for $`x_1`$ and $`0.045`$ for $`x_2`$, against $`0.058`$ and $`0.051`$ without the sign restriction. The gain is larger for $`x_1`$, whose true coefficient is closer to zero, because the prior removes the negative part of the interval. The true curves are still inside the $`94\%`$ ETI on all the training days. This holds also for $`x_1`$ in the middle of the window, where the true curve is below the $`94\%`$ ETI of the prior: the data correct the prior there. This is the result of the Orbit tutorial for the regressor sign: the curves stay in the positive range, and they are closer to the true curves. The scores of the next section measure how much closer.

### Time-point coefficient priors

The third model adds the time-point priors to the second one. We add one Normal term per day of the window, so each regressor gets 50 terms. The Orbit tutorial passes the name of the regressor once per day, and Orbit then builds a block of 50 by 50 terms per regressor: it compares the coefficient of every day of the window with each of the 50 prior means ([`_filter_coef_prior`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/template/ktr.py#L949-L993) and the [sampling statement](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/pyro/ktr.py#L203-L207) of the Pyro model). For one day, these 50 terms equal one Normal term with the standard deviation $`0.1 / \sqrt{50} \approx 0.014`$ around the mean of the 50 prior means. Our term for one day has the standard deviation $`0.1`$, so the priors of Orbit are 50 times as precise as ours.

The shaded spans mark the days with a prior for each regressor. Inside the spans, the dotted lines are the edges of the $`94\%`$ ETI of the second model, which has no time-point priors.

``` python
name = "positive + time-point priors"
# (regressors,): the mean width over the days with a prior, with and without the priors
window_width = {
    variant: (widths[variant] * known_days).sum(axis=0) / known_days.sum(axis=0)
    for variant in (name, "positive")
}
# (2, t_obs, regressors): the edges of the 94% ETI of the model without the priors
edges = jnp.quantile(predictions["positive"]["coef"][:, :T_OBS], ETI_QUANTILES, axis=0)

pc = plot_coefficients(predictions[name]["coef"])

for j, regressor in enumerate(REGRESSORS):
    ax = pc.get_target("t", {"series": regressor})
    window = slice(int(window_start[j]), int(window_start[j]) + WINDOW_DAYS)
    span = ax.axvspan(days[window][0], days[window][-1], color="C2", alpha=0.2)
    # (days in the window, 2): the lower and the upper edge
    (edge, _) = ax.plot(days[window], edges[:, window, j].T, color="black", linestyle=":")

fig = pc.viz["figure"].item()
# a second row below the legend of `plot_coefficients`
fig.legend(
    [span, edge],
    ["days with a time-point prior", f"{eti_label(CI_PROBS[0])} without the time-point priors"],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.08),
    ncols=2,
)
fig.suptitle(
    "Time-point priors: mean width of the outer band inside the spans "
    + per_regressor(window_width[name])
    + ",\nwithout the priors "
    + per_regressor(window_width["positive"]),
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-19-output-1.png)

Inside the two spans the intervals are narrower than without the priors. The mean width of the $`94\%`$ ETI goes from $`0.032`$ to $`0.027`$ for $`x_1`$ and from $`0.038`$ to $`0.032`$ for $`x_2`$, a reduction of $`15\%`$ to $`17\%`$. Outside the spans the curves change little. The reduction is moderate because our priors hold little information next to the data. The noise of the response also has the standard deviation $`0.1`$ and a regressor has the standard deviation $`1`$, so a prior term with the standard deviation $`0.1`$ holds about as much information about the coefficient of its day as the observation of that day. The 50 terms therefore act like 50 more observations. The intervals in the figure of the Orbit tutorial narrow much more, because its priors are 50 times as precise.

## Forecast and scores

The coefficient curves are one part of the forecast, and the level is the other.

### Forecast

The next figure shows the response of the model with positive coefficients: the two bands of the in-sample predictions, which [`predict_in_sample`](../../reference/predictive.predict_in_sample.md) of the package draws, and of the forecast, with the observed response.

``` python
name = "positive"
rng_key, rng_subkey = random.split(rng_key)
in_sample_draws = predict_in_sample(rng_subkey, models[name], fits[name].get_samples(), x_train)

pc, in_sample = plot_bands(in_sample_draws, days[:T_OBS], ["response"], label="in-sample ")
_, out_of_sample = plot_bands(
    predictions[name]["forecast"], days[T_OBS:], ["response"], color="C1", label="forecast ", pc=pc
)
forecast_width = eti_width(predictions[name]["forecast"][..., 0])  # (horizon,)

ax = pc.viz["figure"].item().axes[0]
(observed,) = ax.plot(days, data[:, 0], color="black", linewidth=1, label="observed")
split = ax.axvline(T_OBS, color="black", linestyle="--", label="last training day")
ax.legend(
    handles=[*in_sample, *out_of_sample, observed, split],
    loc="upper left",
    bbox_to_anchor=(1.01, 1.0),
)
ax.set(xlabel="day", ylabel="response")
ax.set_title(
    f"Forecast: the outer band is {forecast_width[0]:.2f} wide on day {T_OBS + 1} "
    f"and {forecast_width[-1]:.2f} on day {N_DAYS}",
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-20-output-1.png)

The in-sample bands follow the response, and the forecast bands widen over the test days: the $`94\%`$ ETI is $`0.42`$ wide on day 271 and $`1.06`$ wide on day 300. The widening comes from the level. The forecast draws the increments of the two new level knots from their prior, which puts $`94\%`$ of its mass on a move of less than $`0.5`$ between two knots. These increments have the mean zero, so the center of the forecast is flat. The true level decreases over the test days, so the observed response is in the lower half of the bands on most of the test days.

### Scores

We score the three models with two metrics of the package:

- The **continuous ranked probability score (CRPS)** ([Gneiting and Raftery, 2007](https://doi.org/10.1198/016214506000001437)) compares the whole predictive distribution with the value that occurred. It is in the units of the value, a lower score is better, and for a point forecast it is the absolute error. [`eval_crps`](../../reference/evaluate.eval_crps.md) averages it over the days.
- The **coverage** of an interval is the share of the values inside it. [`eval_coverage`](../../reference/evaluate.eval_coverage.md) computes it for a central interval of the draws, which is the ETI of the figures. For a calibrated forecast the coverage is close to the nominal value: about $`94\%`$ of the values are inside the $`94\%`$ ETI, and about half of them are inside the $`50\%`$ ETI.

We apply the metrics to two targets. The first is the forecast of the response on the 30 test days. The second is the coefficient curves on the training days against the true curves, which we know because the data are simulated.

All the models forecast the same 30 days, and a day that is hard for one model is hard for all of them. So we compare two models day by day: we take the difference of their CRPS on every day, and the standard error of the mean of these differences over the 30 days.

``` python
NUM_TEST = N_DAYS - T_OBS


def score(prediction: dict[str, Array]) -> dict[str, Array]:
    """CRPS and coverage of the response forecast and of the coefficient curves of a model."""
    coef = prediction["coef"][:, :T_OBS]
    return {
        # (horizon,): `by=0` keeps the time axis of the truth, so this is the CRPS of every day
        "response_daily_crps": eval_crps(prediction["forecast"], y_test, by=0),
        # (2,): the share of the test days inside the 94% and the 50% ETI
        "response_coverage": jnp.stack(
            [eval_coverage(prediction["forecast"], y_test, alpha=prob) for prob in CI_PROBS]
        ),
        # (regressors,): `by=-1` keeps the last axis of the truth
        "coef_crps": eval_crps(coef, true_coef[:T_OBS], by=-1),
        "coef_coverage": eval_coverage(coef, true_coef[:T_OBS], alpha=CI_PROBS[0], by=-1),
    }


# every leaf gets a leading axis with one entry per model
scores = jax.tree.map(lambda *leaves: jnp.stack(leaves), *map(score, predictions.values()))

# the 94% ETI of every coefficient curve contains the true curve on all the training days
assert (scores["coef_coverage"] == 1).all()

crps = scores["response_daily_crps"].mean(axis=-1)  # (models,)
# (models, horizon): the daily difference to the first model, and the standard error of its mean
difference = scores["response_daily_crps"] - scores["response_daily_crps"][0]
difference_se = difference.std(axis=-1, ddof=1) / jnp.sqrt(NUM_TEST)

names = list(predictions)
positions = np.arange(len(names))
height = 0.4  # two bars per model in the last two panels
fig, axes = plt.subplots(ncols=3, figsize=(16, 4.5), sharey=True, layout="constrained")

ax = axes[0]
bars = ax.barh(positions, crps, color="C1")
ax.bar_label(
    bars,
    labels=[f"{crps[0]:.4f}"]
    + [
        f"{c:.4f} ({d:+.4f} ± {se:.4f})"
        for c, d, se in zip(crps[1:], difference[1:].mean(axis=-1), difference_se[1:], strict=True)
    ],
    padding=4,
)
ax.set(xlabel="CRPS", xlim=(0, 2.2 * float(crps.max())))
ax.set_title("Response, test days: CRPS")

ax = axes[1]

for i, (prob, alpha) in enumerate(zip(CI_PROBS, CI_ALPHAS, strict=True)):
    covered = np.round(NUM_TEST * scores["response_coverage"][:, i])  # (models,)
    bars = ax.barh(
        positions + (i - 0.5) * height,
        covered / NUM_TEST,
        height=height,
        color="C1",
        alpha=alpha,
        label=f"coverage of the {eti_label(prob)}",
    )
    nominal = ax.axvline(prob, color="black", linestyle="--", label="nominal coverage")

    # the count at the base of each bar, away from the two nominal lines
    for bar, count in zip(bars, covered, strict=True):
        ax.text(0.02, bar.get_y() + height / 2, f"{count:.0f} of {NUM_TEST}", va="center")

ax.set(xlabel="share of the test days inside the interval", xlim=(0, 1))
ax.set_title("Response, test days: coverage")
coverage_handles = [*ax.containers, nominal]

ax = axes[2]

for j, (regressor, color) in enumerate(zip(REGRESSORS, ("0.35", "0.65"), strict=True)):
    bars = ax.barh(
        positions + (j - 0.5) * height,
        scores["coef_crps"][:, j],
        height=height,
        color=color,
        label=f"coefficient of {regressor}",
    )
    ax.bar_label(bars, fmt="{:.4f}", padding=4)

ax.set(xlabel="CRPS", xlim=(0, 1.25 * float(scores["coef_crps"].max())))
ax.set_title("Coefficient curves, training days: CRPS")

axes[0].set_yticks(positions, names)
axes[0].invert_yaxis()
fig.legend(handles=[*coverage_handles, *axes[2].containers], loc="outside lower center", ncols=5)
fig.suptitle(
    "CRPS and coverage of the three models\n"
    "In parentheses: the mean daily difference to the first model ± its standard error",
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-21-output-1.png)

The positive models are better than the first model on both targets:

- **Forecast CRPS.** The model with no sign restriction scores $`0.0984`$, and the two positive models score $`0.0921`$ and $`0.0922`$. The differences to the first model are $`-0.0063`$ and $`-0.0062`$, and each is more than four times its standard error of $`0.0014`$. So on these 30 days the two positive models forecast equally well, and better than the first model by about $`6\%`$ of the score. The standard error treats the days as independent and the numbers come from one split, so the size of this gain is uncertain.
- **Forecast coverage.** For every model the $`94\%`$ ETI contains all 30 test days, and the $`50\%`$ ETI contains 10 of them, where a calibrated forecast contains 15 on average. The 30 days share one path of the level, so they are far from 30 independent checks, and one split cannot show whether the forecast is calibrated.
- **Coefficient CRPS.** The sign restriction lowers the CRPS from $`0.0054`$ to $`0.0039`$ for $`x_1`$ and from $`0.0067`$ to $`0.0053`$ for $`x_2`$. The time-point priors lower it again for $`x_1`$, to $`0.0035`$, and leave $`x_2`$ where it is. This last gain is partly circular, because the prior means are the true coefficients and the score compares the curves with the true coefficients.
- **Coefficient coverage.** The $`94\%`$ ETI of every model contains the true curve on all the training days, which the cell asserts. This is not 270 independent checks: a curve comes from six knot values, so it gives about six.

## Discussion

We wrote the KTR model of Orbit as a set of small NumPyro functions, and we reproduced the three results of the Orbit tutorial on its data:

- **Coefficient curves.** A time-varying coefficient needs a matrix of kernel weights and a prior on the knot values. The model recovers the two true curves from 270 days on which the effect of a regressor is mostly smaller than the noise.
- **Regressor sign.** With positive coefficients the intervals are narrower, the curves are closer to the true curves, and the forecast of the 30 test days is better. The folded priors of Orbit also say that the coefficients are not close to zero, which the prior predictive check showed.
- **Time-point priors.** Knowledge about the coefficient of some days is one masked likelihood term, and it narrows the intervals on these days. The effect is smaller than in Orbit, whose priors are 50 times as precise.

The results have these limits:

- **One series.** The numbers come from one simulated series, one split and one key per fit.
- **Level forecast.** The forecast of the level is a random walk with no drift, so its center is flat, and here the true level decreases. The model has no trend and no seasonal term.
- **Fixed smoothing.** The number of knots, the bandwidth and the prior scales are fixed. The *Appendix* shows a model with priors on the corresponding quantities.

The evaluation helps the models in two ways, which a comparison with other models must take into account:

- The forecast uses the true regressors of the 30 test days. A real forecast must know the future regressors or predict them.
- The third variant gets the true coefficients as its prior means, so its coefficient scores are not a fair comparison with the other two variants.

For a real series, the next steps are a backtest over several windows with [`backtest`](../../reference/evaluate.backtest.md) and seasonal terms from [`fourier_features`](../../reference/features.fourier_features.md) in the regression.

## Appendix: time-varying coefficients with an HSGP

The Gaussian kernel of KTR is one way to build a smooth curve from a small number of sampled values. A **Hilbert space Gaussian process (HSGP)** is another one ([Solin and Särkkä, 2020](https://arxiv.org/abs/1401.5508); [Riutort-Mayol et al., 2023](https://arxiv.org/abs/2004.11408)), which the [electricity demand example](electricity_forecast_calibration.md) also uses. It approximates a Gaussian process with $`M`$ fixed **basis functions** $`\phi_m`$, which are sine functions on an interval $`[-L, L]`$:

``` math
\beta_j(t) = \sum_{m=1}^{M} \phi_m(t) \, \sqrt{S_j(\omega_m)} \, z_{jm}, \qquad \phi_m(t) = \frac{1}{\sqrt{L}} \sin\left(\omega_m (t + L)\right), \qquad \omega_m = \frac{m \pi}{2 L}.
```

Here $`\omega_m`$ is the frequency of the basis function $`m`$, $`z_{jm}`$ is the weight of this basis function for the regressor $`j`$, and $`S_j`$ is the **spectral density** of the kernel of the Gaussian process, which says how much each frequency counts. So an HSGP has the form of *Kernel smoothing*: a matrix of fixed functions times sampled values. We use the squared exponential kernel, whose spectral density is

``` math
S_j(\omega) = \eta_j^2 \, \sqrt{2 \pi} \, \lambda_j \exp\left(-\lambda_j^2 \omega^2 / 2\right).
```

It has two parameters per regressor. The **amplitude** $`\eta_j`$ is the standard deviation of the curve, and the **length scale** $`\lambda_j`$ is the distance in time over which the curve changes. A large length scale gives the high frequencies a small weight, so the curve is smooth. KTR fixes the corresponding quantities, which are the prior scale of the knot values and the bandwidth. The HSGP samples them. The priors are:

``` math
\eta_j \sim \text{HalfNormal}(s_b)
```

``` math
\lambda_j \sim \text{InverseGamma}(p_\lambda, q_\lambda)
```

``` math
z_{jm} \sim \text{Normal}(0, 1)
```

- **Amplitude.** We use the coefficient scale $`s_b`$ of *Prior elicitation*, so the statement is the same: the prior puts $`94\%`$ of its mass on amplitudes below $`0.2`$.
- **Length scale.** We elicit it in the units of the time $`t`$, where $`1`$ is the training window: the length scale lies between $`0.2`$ and $`1`$. The lower bound is the distance between two coefficient knots of KTR, and the upper bound is the whole window. We ask for an Inverse-Gamma with $`94\%`$ of its mass between these bounds, which gives the two parameters $`p_\lambda`$ and $`q_\lambda`$. This family has almost no mass close to zero, where the curve would follow the noise.

The next figure shows the elicited prior of the length scale.

``` python
length_scale_bounds = (0.2, 1.0)
length_scale_prior = pz.maxent(
    pz.InverseGamma(), *length_scale_bounds, mass=ELICITATION_MASS, plot=False
)

fig, ax = plt.subplots(figsize=(8, 4))
length_scale_prior.plot_pdf(ax=ax, color="C0", legend=None)

for bound in length_scale_bounds:
    line = ax.axvline(bound, color="black", linestyle="--")

ax.legend([line], ["elicited bounds"], loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(xlabel="length scale, as a fraction of the training window")
ax.set_title(f"Elicited prior of the length scale\n{length_scale_prior}", fontweight="bold");
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-22-output-1.png)

The elicited prior is an $`\text{InverseGamma}(6.66, 3.15)`$. It has its mode close to $`0.4`$, and almost all of the $`6\%`$ of the mass outside the bounds is above $`1`$.

The function `hsgp_coefficients` below takes the same three arguments as `kernel_coefficients`, so `make_model` takes it with no change. It does not use the [Horizon](../../reference/models.Horizon.md#numpyro_forecast.models.Horizon). The two regressors share the matrix of the basis functions, and `jax.vmap` computes the spectral density of every regressor. Two details of the code need an explanation:

- The argument `alpha` of NumPyro is the variance of the Gaussian process, so we pass the square of the amplitude.
- The approximation is accurate only well inside $`[-L, L]`$ and for length scales that are small next to $`L`$ (Riutort-Mayol et al., 2023, give the rules). We center the time at $`0.5`$, so the 300 days are between $`-0.5`$ and $`0.61`$, and we set $`L = 2`$ and $`M = 40`$.

``` python
HSGP_L = 2.0  # half-width of the interval on which the basis functions live
HSGP_M = 40  # number of basis functions


def hsgp_coefficients(
    h: Horizon, t: Float[Array, " time"], num_regressors: int
) -> Float[Array, "time regressors"]:
    """Coefficient curves: one HSGP per regressor on a shared basis."""
    # (time, m): the basis functions at the centered times, the same for all regressors
    phi = eigenfunctions(t - 0.5, ell=HSGP_L, m=HSGP_M)
    amplitude_prior = dist.HalfNormal(elicited["coefficient"].sigma)
    length_prior = dist.InverseGamma(length_scale_prior.alpha, length_scale_prior.beta)

    with numpyro.plate("regressor", num_regressors, dim=-2):
        # (regressors, 1) each
        amplitude = numpyro.sample("coef_amplitude", amplitude_prior)
        length_scale = numpyro.sample("coef_length_scale", length_prior)

        with numpyro.plate("basis", HSGP_M, dim=-1):
            # (regressors, m)
            weight = numpyro.sample("coef_weight", dist.Normal(0.0, 1.0))

    # (regressors, m): the spectral density of every regressor; NumPyro's `alpha` is a variance
    spectral_density = jax.vmap(
        lambda amplitude, length: diag_spectral_density_squared_exponential(
            alpha=amplitude**2, length=length, ell=HSGP_L, m=HSGP_M, dim=1
        )
    )(amplitude[:, 0], length_scale[:, 0])
    # (time, m) and (regressors, m) give (time, regressors)
    curves = jnp.einsum("tm,pm->tp", phi, jnp.sqrt(spectral_density) * weight)
    return numpyro.deterministic("coef", curves)


hsgp_model = make_model(hsgp_coefficients)
```

The fit is the function `fit` of *Inference* with a target acceptance rate of $`0.95`$ and not the default $`0.8`$, which makes the step size smaller. In our trial runs with the key of this notebook, the fit had 8 divergent transitions with the default and 2 with a target of $`0.9`$. The figure shows the coefficient curves of the HSGP, with the numbers of the figures of *Coefficient curves* in its title.

``` python
rng_key, key_fit, key_predict = random.split(rng_key, 3)
hsgp_fit = fit(key_fit, hsgp_model, target_acceptance_rate=0.95)
hsgp_numbers = diagnose(hsgp_fit)
assert_converged(hsgp_numbers)

hsgp_prediction = draw_predictions(key_predict, hsgp_model, hsgp_fit)
# (regressors,): the CRPS of the curves and the mean width of their 94% ETI, on the training days
hsgp_crps = score(hsgp_prediction)["coef_crps"]
hsgp_width = eti_width(hsgp_prediction["coef"][:, :T_OBS]).mean(axis=0)
# (sample, regressors): the posterior draws of the length scale
length_scale = hsgp_fit.get_samples()["coef_length_scale"][..., 0]
```

``` python
pc = plot_coefficients(hsgp_prediction["coef"])
pc.viz["figure"].item().suptitle(
    f"HSGP: mean width of the outer band {per_regressor(hsgp_width)}, "
    f"CRPS {per_regressor(hsgp_crps, digits=4)}\n"
    f"Median length scale: {length_scale_prior.median():.2f} in the prior, "
    f"{per_regressor(jnp.median(length_scale, axis=0), digits=2)} in the posterior\n"
    f"Fit: {hsgp_numbers['divergences']:.0f} divergences, "
    f"{hsgp_numbers['steps_per_draw']:.1f} leapfrog steps per draw",
    fontweight="bold",
);
```

![](kernel_time_varying_regression_files/figure-html/_src-kernel_time_varying_regression-cell-25-output-1.png)

The HSGP has no sign restriction, so we compare it with the first KTR variant:

- **Training days.** The two models recover the curves about equally well. The CRPS of the coefficient curves is $`0.0057`$ for $`x_1`$ and $`0.0064`$ for $`x_2`$, against $`0.0054`$ and $`0.0067`$ for KTR. The HSGP curves are smoother, and their intervals are narrower: the mean width of the $`94\%`$ ETI is $`0.045`$ and $`0.040`$, against $`0.058`$ and $`0.051`$.
- **Test days.** The two models extrapolate in different ways. The kernel curve stays at its last value, with a constant interval. The interval of the HSGP curve widens over the test days. For $`x_1`$ its center stays at about $`0.01`$, where the true coefficient rises to $`0.04`$, and for $`x_2`$ its center continues to decrease. Both $`94\%`$ ETI contain the true curve.
- **Length scale.** The posterior median of the length scale is $`0.53`$ for $`x_1`$ and $`0.61`$ for $`x_2`$, next to $`0.50`$ in the prior. The data move the length scale little, so the elicited prior sets the smoothness of the curves, as the bandwidth does in KTR.

With an HSGP, the choice of the smoothness is a prior on the length scale, which a statement about the data can set, in the place of a bandwidth and a number of knots. Its posterior is harder to sample: the fit needs the higher target acceptance rate and $`36.6`$ leapfrog steps per draw, against $`22.5`$ for the first KTR variant.

## References

- Ng, E., Wang, Z. and Dai, A. (2021). [Bayesian Time Varying Coefficient Model with Applications to Marketing Mix Modeling](https://arxiv.org/abs/2106.03322). arXiv:2106.03322. The paper of the KTR model.
- Ng, E., Wang, Z., Chen, H., Yang, S. and Smyl, S. (2020). [Orbit: Probabilistic Forecast with Exponential Smoothing](https://arxiv.org/abs/2004.08492). arXiv:2004.08492. The paper of the Orbit package.
- Uber Technologies. [Orbit](https://github.com/uber/orbit), version 1.1.5.1, Apache License 2.0. We ported the Pyro model [`orbit/pyro/ktr.py`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/pyro/ktr.py) and the level prior of [`orbit/stan/ktrlite.stan`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/stan/ktrlite.stan), with the defaults of [`orbit/template/ktr.py`](https://github.com/uber/orbit/blob/v1.1.5.1/orbit/template/ktr.py), and we used the data and the three experiments of the tutorial [Kernel-based Time-varying Regression - Part IV](https://orbit-ml.readthedocs.io/en/stable/tutorials/ktr4.html).
- Hoffman, M. D. and Gelman, A. (2014). [The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo](https://jmlr.org/papers/v15/hoffman14a.html). Journal of Machine Learning Research, 15(47), 1593-1623.
- Zhang, L., Carpenter, B., Gelman, A. and Vehtari, A. (2022). [Pathfinder: Parallel quasi-Newton variational inference](https://jmlr.org/papers/v23/21-0889.html). Journal of Machine Learning Research, 23(306), 1-49.
- Seyboldt, A., Carlson, E. L. and Carpenter, B. (2026). [Preconditioning Hamiltonian Monte Carlo by minimizing Fisher Divergence](https://arxiv.org/abs/2603.18845). arXiv:2603.18845. The low-rank mass matrix adaptation of nutpie.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Bürkner, P.-C. (2021). [Rank-normalization, folding, and localization: An improved $`\hat{R}`$ for assessing convergence of MCMC](https://doi.org/10.1214/20-BA1221). Bayesian Analysis, 16(2), 667-718.
- Gneiting, T. and Raftery, A. E. (2007). [Strictly proper scoring rules, prediction, and estimation](https://doi.org/10.1198/016214506000001437). Journal of the American Statistical Association, 102(477), 359-378.
- Solin, A. and Särkkä, S. (2020). [Hilbert space methods for reduced-rank Gaussian process regression](https://doi.org/10.1007/s11222-019-09886-w). Statistics and Computing, 30, 419-446.
- Riutort-Mayol, G., Bürkner, P.-C., Andersen, M. R., Solin, A. and Vehtari, A. (2023). [Practical Hilbert space approximate Bayesian Gaussian processes for probabilistic programming](https://doi.org/10.1007/s11222-022-10167-2). Statistics and Computing, 33, 17.
- Phan, D., Pradhan, N. and Jankowiak, M. (2019). [Composable Effects for Flexible and Accelerated Probabilistic Programming in NumPyro](https://arxiv.org/abs/1912.11554). arXiv:1912.11554.
- Cabezas, A., Corenflos, A., Lao, J., Louf, R. et al. (2024). [BlackJAX: Composable Bayesian inference in JAX](https://arxiv.org/abs/2402.10797). arXiv:2402.10797.
- Icazatti, A., Abril-Pla, O., Klami, A. and Martin, O. A. (2023). [PreliZ: A tool-box for prior elicitation](https://doi.org/10.21105/joss.05499). Journal of Open Source Software, 8(89), 5499.
- Orduz, J. [BlackRo](https://juanitorduz.github.io/blackro/): [Pathfinder initialization for NUTS](https://juanitorduz.github.io/blackro/docs/examples/pathfinder_initialization.html) and [Low-rank mass matrix adaptation in the style of nutpie](https://juanitorduz.github.io/blackro/docs/examples/low_rank_adaptation.html).
