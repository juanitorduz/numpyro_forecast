#   Copyright 2026 - 2027 Juan Camilo Orduz (juanitorduz)
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Shared argument-validation helpers for the functional API submodules."""

import operator
import warnings
from collections.abc import Mapping, Sequence
from functools import partial
from itertools import pairwise
from typing import Any, Literal, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from jax.core import Tracer
from jax.tree_util import keystr, tree_leaves_with_path
from jax.typing import ArrayLike
from numpyro.infer import init_to_uniform

from numpyro_forecast.exceptions import MissingPosteriorSiteWarning
from numpyro_forecast.names import FUTURE_SUFFIX, Site, future_site
from numpyro_forecast.offload import WARNING_SKIP_PREFIXES
from numpyro_forecast.surgery import cell_log_prob
from numpyro_forecast.typing import Array, ForecastModel, IntScalar


def require_positive_num_samples(num_samples: int) -> None:
    """Raise ``ValueError`` if ``num_samples`` is not positive."""
    if num_samples <= 0:
        msg = "num_samples must be positive"
        raise ValueError(msg)


def require_covariates_extend_data(data: Array, covariates: Array) -> None:
    """Raise ``ValueError`` unless ``covariates`` is longer than ``data`` in time."""
    require_time_axis("data", data)
    require_time_axis("covariates", covariates)
    if data.shape[-2] >= covariates.shape[-2]:
        msg = "covariates must extend beyond data along the time axis"
        raise ValueError(msg)


def require_covariates_cover_data(data: Array, covariates: Array) -> None:
    """Raise ``ValueError`` unless ``data`` is non-empty and ``covariates`` cover it in time."""
    require_time_axis("data", data)
    require_time_axis("covariates", covariates)
    if data.shape[-2] == 0:
        msg = (
            f"data has no observed time steps (shape {tuple(data.shape)}); the in-sample "
            "window needs at least one step"
        )
        raise ValueError(msg)
    if covariates.shape[-2] < data.shape[-2]:
        msg = (
            f"covariates cover {covariates.shape[-2]} time steps but data has "
            f"{data.shape[-2]}; covariates must cover at least the in-sample window"
        )
        raise ValueError(msg)


def require_time_axis(name: Literal["data", "covariates"], x: Array | np.ndarray) -> None:
    """Raise ``ValueError`` unless ``x`` has a time axis at ``-2`` and a last axis at ``-1``."""
    if x.ndim >= 2:
        return
    is_covariates = name == "covariates"
    last_axis = "the covariate dim" if is_covariates else "the observation dim"
    layout = "(..., time, k), k may be 0" if is_covariates else "(..., time, obs)"
    if x.ndim == 1:
        hint = "Add the last axis with x[..., None] if the array is one series over time " + (
            "(a model without covariates takes jnp.zeros((duration, 0)))"
            if is_covariates
            else "(a univariate series has shape (time, 1))"
        )
    else:
        hint = "A 0-d value has no time axis: pass " + (
            "a (time, k) array, for example jnp.zeros((duration, 0)) for a model "
            "without covariates"
            if is_covariates
            else "the series as a (time, obs) array (a univariate series has shape (time, 1))"
        )
    msg = (
        f"{name} must have time at axis -2 and {last_axis} at axis -1 "
        f"(shape {layout}); got shape {tuple(x.shape)}. {hint}"
    )
    raise ValueError(msg)


def require_sample_axis(posterior: Mapping[str, ArrayLike]) -> None:
    """Raise ``ValueError`` naming the ``posterior`` leaves that have no leading sample axis."""
    missing = [name for name, leaf in posterior.items() if np.ndim(leaf) == 0]
    if missing:
        msg = (
            f"posterior sites {missing} have no sample axis (0-d leaves); every leaf needs a "
            "leading sample axis, as returned by draw_posterior() or mcmc.get_samples(). "
            "Repeat a point estimate x over the draws with "
            "jnp.broadcast_to(x, (num_samples, *jnp.shape(x)))"
        )
        raise ValueError(msg)


def _is_horizon_site(name: str) -> bool:
    """Whether ``name`` follows the naming of a forecast-horizon site.

    The model building blocks name their horizon sites ``f"{name}_future"``; a
    reparameterization adds a suffix (``drift_future_decentered``), a scope a
    prefix (``z/eps_future``), and `~~numpyro_forecast.models.predict()` adds
    ``obs_future`` and the ``forecast`` deterministic. An in-sample name that
    only contains the letters (``beta_futures``) does not match.
    """
    return name == Site.FORECAST or name.endswith(FUTURE_SUFFIX) or f"{FUTURE_SUFFIX}_" in name


def require_no_horizon_sites(posterior: Mapping[str, ArrayLike]) -> None:
    """Raise ``ValueError`` naming the ``posterior`` keys that hold forecast-horizon values.

    The predictive drivers hand ``posterior`` to ``numpyro.infer.Predictive``,
    which substitutes every sample site of the posterior by name. A
    forecast-horizon key with values (a key that ends in ``"_future"`` or
    contains ``"_future_"``, or the key ``"forecast"``) comes from a
    ``Predictive`` call over a horizon, and a posterior mixed with that output
    pins the draws to its stale values instead of drawing them from the prior,
    with no error (issue #161). ``Predictive`` does not substitute a
    deterministic site such as ``"forecast"``, but only such a call returns it
    with values, so it marks the same mistake. A horizon key with an empty
    leaf passes (see `drop_empty_horizon_sites()`).

    Parameters
    ----------
    posterior
        Posterior samples, sample axis leading.

    Raises
    ------
    ValueError
        If a forecast-horizon key has a non-empty leaf; the message lists every
        such key.
    """
    horizon = sorted(
        name for name, leaf in posterior.items() if _is_horizon_site(name) and np.size(leaf) > 0
    )
    if horizon:
        msg = (
            f"posterior holds values for the forecast-horizon sites {horizon}, which a "
            "numpyro.infer.Predictive call over a horizon returns. The drivers substitute every "
            "posterior sample site by name, so a posterior mixed with such an output pins the "
            "draws to its stale values instead of drawing them from the prior. Pass the "
            "posterior of the training run: mcmc.get_samples() or draw_posterior() of a fit "
            "whose covariates are no longer than data (h.future == 0). Keys that end in "
            "'_future' or contain '_future_', and the key 'forecast', count as forecast-horizon "
            "sites."
        )
        raise ValueError(msg)


def drop_empty_horizon_sites(posterior: Mapping[str, ArrayLike]) -> dict[str, ArrayLike]:
    """Return ``posterior`` without its forecast-horizon keys, which must be empty.

    `require_no_horizon_sites()` rejects a horizon key with values, so every
    horizon key that remains has an empty leaf: a site that the model
    registers on every call (for example ``numpyro.deterministic("forecast",
    r.y_future)`` without the ``h.future > 0`` guard), which a training run
    records with a size-0 time axis. Substituted, an empty leaf of a sample
    site puts no steps where the horizon needs ``future`` of them; dropped,
    ``Predictive`` draws (or, for a deterministic site, computes) the site, as
    for a model that registers it only when ``h.future > 0``. An empty leaf
    never comes from a call over a horizon, so dropping it hides no mistake.

    Parameters
    ----------
    posterior
        Posterior samples, sample axis leading.

    Returns
    -------
    dict[str, ArrayLike]
        ``posterior`` without its forecast-horizon keys.

    Raises
    ------
    ValueError
        If a forecast-horizon key has a non-empty leaf (see
        `require_no_horizon_sites()`).
    """
    require_no_horizon_sites(posterior)
    return {name: leaf for name, leaf in posterior.items() if not _is_horizon_site(name)}


def drop_obs_site(posterior: Mapping[str, ArrayLike]) -> dict[str, ArrayLike]:
    """Return ``posterior`` without its ``"obs"`` key.

    ``numpyro.infer.Predictive`` substitutes every posterior sample site by
    name, so an ``"obs"`` key (the output of a ``Predictive`` call with
    ``data``, merged into the posterior) would make every in-sample draw equal
    to it (issue #260). A prior predictive dict carries ``"obs"`` too: without
    the key, ``obs`` is drawn again from the same latents.

    Parameters
    ----------
    posterior
        Posterior samples, sample axis leading.

    Returns
    -------
    dict[str, ArrayLike]
        ``posterior`` without the ``"obs"`` key.

    Raises
    ------
    ValueError
        If ``"obs"`` is the only key, so no latent site is left to draw from.
    """
    kept = {name: leaf for name, leaf in posterior.items() if name != Site.OBS}
    if not kept and Site.OBS in posterior:
        msg = (
            "posterior holds only the 'obs' site, which the drivers drop because it would pin "
            "every in-sample draw to its values. Pass the posterior of the training run: "
            "mcmc.get_samples() or draw_posterior(), which hold the latent sites."
        )
        raise ValueError(msg)
    return kept


def _has_site_per_weight(
    name: str, value: object, model_trace: Mapping[str, Mapping[str, Any]]
) -> bool:
    """Whether the param ``name`` is a network whose weights are all sites of the model.

    The ``random_*_module`` functions of ``numpyro.contrib.module`` register the
    initial weights as the param ``"<net>$params"`` and then replace each weight
    that has a prior with the site ``"<net>/<weight>"``, so a param with a site
    for every weight has no effect on the draws. A prior dict can cover only some
    weights: the others keep their initial value. The rule knows the default
    divider ``"/"`` and the ``"_"`` that
    `~~numpyro_forecast.convert.to_datatree()` needs. The flax wrappers remove
    the replaced weights from ``value``, so there an empty tree has the same
    meaning. Only a ``sample`` site counts: a site that records a weight of the
    param (``numpyro.deterministic("net_weight", net.weight[0, 0])``) does not
    replace it.
    """
    network = name.removesuffix("$params")
    weights = [keystr(path)[1:] for path, _ in tree_leaves_with_path(value)]
    return name != network and any(
        all(
            model_trace.get(f"{network}{divider}{weight}", {}).get("type") == "sample"
            for weight in weights
        )
        for divider in "/_"
    )


def trace_model_sites(
    rng_key: Array,
    model: ForecastModel,
    posterior: Mapping[str, ArrayLike],
    *model_args: Array,
) -> dict[str, tuple[str, bool]]:
    """Return the type of every site of an abstract model trace, and whether its value is given.

    The model is traced the way the predictive drivers call it: one draw of
    ``posterior`` is substituted for every site that is not deterministic, as
    ``numpyro.infer.Predictive`` does, so a site the posterior provides is
    never sampled from its prior (a prior with no ``sample``, such as
    ``ImproperUniform``, traces as before). The trace runs under
    `jax.eval_shape` on abstract values: the site names, types and flags are
    recorded without drawing or compiling anything, so no draw of the caller
    changes. The drivers run the same substituted model under `jax.jit`, so a
    model they accept traces abstractly.

    Parameters
    ----------
    rng_key
        PRNG key for the ``seed`` handler of the trace (nothing is drawn).
    model
        The forecasting model the caller runs.
    posterior
        The posterior samples the caller substitutes, sample axis leading
        (the abstract draw is one leaf without that axis).
    *model_args
        The model arguments the caller passes: ``(covariates, data)`` for
        `~~numpyro_forecast.predictive.forecast()` and
        `~~numpyro_forecast.predictive.forecast_log_density()`, and
        ``(covariates,)`` for
        `~~numpyro_forecast.predictive.predict_in_sample()`.

    Returns
    -------
    dict[str, tuple[str, bool]]
        The site type (``"sample"``, ``"deterministic"``, ``"plate"``, ...)
        of every traced site, by name, and whether the site is observed or a
        handler inside ``model`` (``numpyro.handlers.substitute``) sets its
        value. A ``substitute`` around the driver call and a
        ``numpyro.handlers.do`` leave no such mark. A param that holds the
        weights of a network counts as given when every weight has a prior
        (see `_has_site_per_weight()`).

    Raises
    ------
    ValueError
        If a ``posterior`` leaf has no leading sample axis (see
        `require_sample_axis()`).
    """
    require_sample_axis(posterior)
    sites: dict[str, tuple[str, bool]] = {}
    preset: set[str] = set()

    @no_type_check
    def record_sites(key: Array, args: tuple[Array, ...], draw: Mapping[str, Array]) -> None:
        def posterior_value(msg: dict[str, Any]) -> Array | None:
            # The handlers inside the model run first, so a value here is not a prior draw.
            if msg["value"] is not None:
                preset.add(msg["name"])
            # numpyro.infer.Predictive substitutes every site but the deterministic ones.
            return draw.get(msg["name"]) if msg["type"] != "deterministic" else None

        substituted = numpyro.handlers.substitute(model, substitute_fn=posterior_value)
        trace = numpyro.handlers.trace(numpyro.handlers.seed(substituted, key)).get_trace(*args)
        for name, site in trace.items():
            given = name in preset or bool(site.get("is_observed"))
            if site["type"] == "param":
                given = given or _has_site_per_weight(name, site["value"], trace)
            sites[name] = (site["type"], given)

    # One abstract draw per posterior key: the shape without the sample axis, in the dtype
    # the drivers would see (jnp.result_type canonicalizes float64 when x64 is off).
    draw = {
        name: jax.ShapeDtypeStruct(np.shape(value)[1:], jnp.result_type(value))
        for name, value in posterior.items()
    }
    jax.eval_shape(record_sites, rng_key, model_args, draw)
    return sites


def missing_posterior_sites(
    sites: Mapping[str, tuple[str, bool]],
    posterior: Mapping[str, ArrayLike],
    *,
    site_type: Literal["sample", "param"] = "sample",
) -> list[str]:
    """Return the sorted latent sites of ``sites`` that ``posterior`` holds no key for.

    A latent site here is a ``sample`` site with no given value (see
    `trace_model_sites()`) other than the likelihood ``"obs"`` and other than
    a forecast-horizon site (see `_is_horizon_site()`), which the drivers draw
    from the prior by design. Only missing sites are reported: an extra
    ``posterior`` key is legitimate (``_auto_latent`` from ``Predictive`` over
    an ``AutoContinuous`` guide, the ``f_filtered_states_*`` keys of a dynestyx
    Filter fit, a derived quantity) and is never read here (issue #277).

    With ``site_type="param"`` the same rules select the ``numpyro.param``
    sites that keep their initial value (issue #404). The horizon rule matters
    there too: ``LocScaleReparam()`` adds the param ``drift_future_centered``,
    which no fit has a value for.

    Parameters
    ----------
    sites
        The traced sites of the model, as `trace_model_sites()` returns them.
    posterior
        The posterior samples the caller substitutes.
    site_type
        The type of the sites to return.

    Returns
    -------
    list[str]
        The names of the sites with no ``posterior`` key, sorted.
    """
    return sorted(
        name
        for name, (kind, given) in sites.items()
        if kind == site_type
        and not given
        and name != Site.OBS
        and not _is_horizon_site(name)
        and name not in posterior
    )


def report_missing_posterior_sites(
    sites: Mapping[str, tuple[str, bool]], posterior: Mapping[str, ArrayLike], *, strict: bool
) -> None:
    """Report the model sites that get no value from the fit, as a warning or an error.

    The drivers substitute posterior sites by name, so a latent site with no
    key is drawn from its prior and its draws still look plausible (issue
    #382). A ``numpyro.param`` site keeps its initial value in the same way,
    because posterior draws do not hold the parameters of the model (issue
    #404). One report names both. The warning is attributed to the caller's
    own line (``skip_file_prefixes``), which is what makes Python's default filter
    report one `~~numpyro_forecast.convert.to_datatree()` call once although
    it runs two drivers, and one `~~numpyro_forecast.evaluate.backtest()` call
    once per calling line over its windows (the line of the driver call in a
    closure, and the ``backtest`` line itself for the density pass of
    ``log_density=True``).

    Parameters
    ----------
    sites
        The traced sites of the model, as `trace_model_sites()` returns them.
    posterior
        The posterior samples the caller substitutes.
    strict
        Whether to raise ``ValueError`` instead of warning. The two texts are
        the same string, and neither names the calling driver.

    Raises
    ------
    ValueError
        If `missing_posterior_sites()` finds a site of either type and
        ``strict`` is true.

    Warns
    -----
    MissingPosteriorSiteWarning
        If `missing_posterior_sites()` finds a site of either type and
        ``strict`` is false.
    """
    problems = []
    if missing := missing_posterior_sites(sites, posterior):
        problems.append(
            f"the sites {missing} of the model have no posterior key. The drivers substitute "
            "posterior sites by name, so these sites are drawn from their prior instead of from "
            "the fit, unless a handler sets them (this check cannot see numpyro.handlers.do, or "
            "numpyro.handlers.substitute around a driver call: use numpyro.handlers.condition) "
            "or they are a second likelihood that takes its observations from data (a normal "
            "predictive draw when the model gets no data). Pass the posterior of this model's "
            "fit with its keys unchanged, or the model the posterior was fit with (the model "
            "wrapped with time_reparam, the model scoped with the divider the keys use, the "
            "model with the reparam of the fit)."
        )
    if params := missing_posterior_sites(sites, posterior, site_type="param"):
        problems.append(
            f"the numpyro.param sites {params} of the model keep their initial value, because "
            "posterior draws do not hold the parameters of the model. After an SVI fit this is "
            "not the fitted value: put the fitted values into the model itself, not around the "
            "driver call, with numpyro.handlers.substitute(model, data={name: fit.params[name] "
            f"for name in {params}}}), where fit is the result of SVI.run. MCMC does not fit "
            "parameters, so after MCMC the initial value is the correct one: put the same "
            "initial values into the model, which clears this report."
        )
    if not problems:
        return
    msg = " Also, ".join(problems)
    if strict:
        raise ValueError(msg)
    warnings.warn(msg, MissingPosteriorSiteWarning, skip_file_prefixes=WARNING_SKIP_PREFIXES)


def require_density_site(
    model_trace: Mapping[str, Mapping[str, Any]], truth_shape: tuple[int, ...]
) -> None:
    """Raise ``ValueError`` unless the trace of a horizon call can be scored per cell.

    The contract of `~~numpyro_forecast.predictive.forecast_log_density()`:
    the trace has a sample site ``"obs_future"``, the ``"forecast"`` site is
    registered with the value of that site (the same array, not a function of
    it), and the value has the shape of the truth. The checks read names,
    object identity and static shapes only, so they also run on tracers under
    ``jit``, ``vmap`` and ``jax.eval_shape``. A posterior that lacks a latent
    site is the job of `report_missing_posterior_sites()`.

    Parameters
    ----------
    model_trace
        The NumPyro trace of one model call with a horizon: site name to
        message.
    truth_shape
        The shape ``(*batch, future, obs)`` of the realized values.

    Raises
    ------
    ValueError
        If the trace has no ``"obs_future"`` sample site, if the ``"forecast"``
        site is missing or holds another array than that site, or if the value
        does not have the shape ``truth_shape``. Each message names the fix.
    """
    name = future_site(Site.OBS)
    site = model_trace.get(name)
    if site is None or site["type"] != "sample":
        msg = (
            f"the model has no sample site {name!r} over the horizon, so it has no forecast "
            f'log density. predict() registers it; an ssoe() model adds numpyro.sample("{name}", '
            f"..., obs=r.y_future) next to its {Site.FORECAST!r} site, with the distribution "
            "of the forecast given the simulated path (for example dist.Normal(r.mu_future, "
            "sigma))."
        )
        raise ValueError(msg)
    forecast = model_trace.get(Site.FORECAST)
    if forecast is None or forecast["value"] is not site["value"]:
        msg = (
            f"the {Site.FORECAST!r} site must be registered with the value of the {name!r} "
            f"site (the same array), but the model registers another array or no "
            f"{Site.FORECAST!r} site. The density of {name!r} then describes another "
            f"distribution than the one forecast() samples. Register the distribution of the "
            f"transformed forecast at {name!r}, or stack from the forecast draws."
        )
        raise ValueError(msg)
    shape = np.shape(site["value"])
    if shape != truth_shape:
        msg = (
            f"the {name!r} site has shape {shape} per draw, but the truth has shape "
            f"{truth_shape}: the site must carry every axis of data. A predictor shared by "
            "the n series of data needs a size-n plate at dim=-1 or shape (duration, n), as "
            "forecast() also requires."
        )
        raise ValueError(msg)


def _trace_model_at_init(
    model: ForecastModel, covariates: Array, data: Array
) -> Mapping[str, Mapping[str, Any]]:
    """Trace ``model`` on one window with ``init_to_uniform`` values at its sample sites.

    For a function that runs under ``jax.eval_shape``: the model then does no
    computation, and a model with improper priors works.
    """
    # This handler order: under seed(substitute(...)) init_to_uniform gets no key.
    seeded = numpyro.handlers.seed(model, rng_seed=0)
    initialized = numpyro.handlers.substitute(seeded, substitute_fn=init_to_uniform)
    return numpyro.handlers.trace(initialized).get_trace(covariates, data)


def _density_at_init(model: ForecastModel, covariates: Array, data: Array, truth: Array) -> Array:
    """Score ``truth`` under the forecast distribution of ``model`` at its initial values.

    The body of `require_scorable_density()`: every check that needs no
    posterior fails here.
    """
    model_trace = _trace_model_at_init(model, covariates, data)
    require_density_site(model_trace, truth.shape)
    return cell_log_prob(model_trace[future_site(Site.OBS)]["fn"], truth)


def require_scorable_density(
    model: ForecastModel, data: Array, covariates: Array, truth: Array
) -> None:
    """Trace ``model`` on the shapes of one window and check that it can be scored.

    The checks of `~~numpyro_forecast.predictive.forecast_log_density()` that
    need no posterior run on abstract values (``jax.eval_shape``), so a model
    without a usable ``"obs_future"`` site raises the same ``ValueError``
    here, before any fit, and nothing is computed. An error of the model
    itself propagates.

    Parameters
    ----------
    model
        The forecasting model.
    data
        Data of one training window.
    covariates
        Covariates over that window and its horizon.
    truth
        Realized values over the horizon.

    Raises
    ------
    ValueError
        If the model fails a check of `require_density_site()` or of
        `~~numpyro_forecast.surgery.cell_log_prob()`.
    """
    jax.eval_shape(partial(_density_at_init, model), covariates, data, truth)


def _latent_site_values(model: ForecastModel, covariates: Array, data: Array) -> dict[str, Array]:
    """Return the value of each latent sample site of ``model`` at its initial values.

    The body of `latent_site_shapes()`: a latent site is a sample site that is
    not observed.
    """
    return {
        name: site["value"]
        for name, site in _trace_model_at_init(model, covariates, data).items()
        if site["type"] == "sample" and not site["is_observed"]
    }


def latent_site_shapes(
    model: ForecastModel, covariates: Array, data: Array
) -> dict[str, tuple[int, ...]]:
    """Map each latent sample site of ``model`` on one training window to its shape.

    The model is traced on abstract values (``jax.eval_shape``), so nothing
    is computed. A latent site is a sample site that is not observed.

    Parameters
    ----------
    model
        The forecasting model.
    covariates
        Covariates of one training window.
    data
        Data of that window.

    Returns
    -------
    dict[str, tuple[int, ...]]
        Site name to the shape of one draw of the site.
    """
    values = jax.eval_shape(partial(_latent_site_values, model), covariates, data)
    return {name: value.shape for name, value in values.items()}


def require_latent_draws(
    posterior: object, shapes: Mapping[str, tuple[int, ...]]
) -> dict[str, Array | np.ndarray]:
    """Return the latent sample sites of a fit, or raise when the fit does not hold them.

    The check of `~~numpyro_forecast.evaluate.make_psis_fit()` on what its
    ``fit_fn`` returns.

    Parameters
    ----------
    posterior
        The return value of a ``fit_fn``.
    shapes
        Shape of one draw of each latent sample site of the model
        (`latent_site_shapes()`).

    Returns
    -------
    dict[str, Array | np.ndarray]
        The draws of the sites of ``shapes``, in that order. A deterministic
        site of the fit is left out, because it holds the values of the window
        of the fit.

    Raises
    ------
    TypeError
        If ``posterior`` is not a mapping.
    ValueError
        If ``posterior`` lacks a site of ``shapes`` or holds it with a shape
        that is not the sample axis followed by the shape of the site.
    """
    if not isinstance(posterior, Mapping):
        msg = (
            "make_psis_fit needs a fit_fn that returns the posterior mapping of an MCMC "
            "run (site name to array, sample axis first), for example mcmc.get_samples(), "
            f"but fit_fn returned a {type(posterior).__name__}"
        )
        raise TypeError(msg)
    wrong = [
        name
        for name, shape in shapes.items()
        # a 0-d value has no sample axis, and its shape without the first axis is also ()
        if name not in posterior
        or np.ndim(posterior[name]) == 0
        or np.shape(posterior[name])[1:] != shape
    ]
    if wrong:
        msg = (
            f"the fit lacks the latent sample sites {wrong} of the model, or holds them "
            "with a shape that is not (sample, *site shape); fit_fn must return the "
            "posterior mapping of an MCMC run, for example mcmc.get_samples()"
        )
        raise ValueError(msg)
    return {name: posterior[name] for name in shapes}


def require_posterior_draws(fit: object, num_samples: int) -> Mapping[str, Array | np.ndarray]:
    """Return ``fit`` as posterior draws, or raise unless it holds ``num_samples`` of them.

    The check of `~~numpyro_forecast.evaluate.posterior_forecast()`, the
    default ``forecast_fn`` of `~~numpyro_forecast.evaluate.backtest()` with a
    ``fit_fn``: the forecast has one draw per posterior draw, so the number of
    posterior draws must be the ``num_samples`` that the results report.

    Parameters
    ----------
    fit
        The return value of a ``fit_fn``.
    num_samples
        The ``num_samples`` argument of the backtest.

    Returns
    -------
    Mapping[str, Array | np.ndarray]
        ``fit`` itself.

    Raises
    ------
    TypeError
        If ``fit`` is not a mapping.
    ValueError
        If ``fit`` is empty or a leaf does not have ``num_samples`` along its
        first axis.
    """
    if not isinstance(fit, Mapping):
        msg = (
            "backtest without forecast_fn forecasts from the posterior that fit_fn returns, "
            "so fit_fn must return a mapping of site name to draws (sample axis first), for "
            f"example mcmc.get_samples() or draw_posterior(...), but it returned a "
            f"{type(fit).__name__}; return the draws or pass forecast_fn"
        )
        raise TypeError(msg)
    counts = {name: np.shape(value)[:1] for name, value in fit.items()}
    if not counts or any(count != (num_samples,) for count in counts.values()):
        found = sorted({count[0] if count else None for count in counts.values()}, key=str)
        msg = (
            f"backtest without forecast_fn draws one forecast per posterior draw, so the "
            f"fit must hold num_samples={num_samples} draws of every site, but it holds "
            f"{found}; pass num_samples as the number of posterior draws, or pass forecast_fn"
        )
        raise ValueError(msg)
    return fit


def _require_weights_broadcast(
    weights_shape: tuple[int, ...], cells_shape: tuple[int, ...]
) -> None:
    """Raise ``ValueError`` when weights of ``weights_shape`` would enlarge the cells.

    The check reads shapes only, so it also runs under ``jax.jit`` and
    ``jax.vmap``.
    """
    try:
        fits = jnp.broadcast_shapes(weights_shape, cells_shape) == cells_shape
    except ValueError:
        fits = False
    if not fits:
        msg = (
            f"weights of shape {weights_shape} do not broadcast to the cells and models "
            f"of shape {cells_shape} without enlarging them; write per-step weights "
            "with every axis to their right, for example (future, 1, models)"
        )
        raise ValueError(msg)


def require_simplex_weights(weights: ArrayLike) -> None:
    r"""Raise ``ValueError`` when concrete ``weights`` are not on the simplex.

    Weights are on the simplex when they are finite, not negative, and sum to
    one along the last axis. The sum is taken on the host in float64 and may
    differ from one by $\sqrt{\epsilon}$, with $\epsilon$ the machine epsilon
    of the float dtype that the weights are computed in (about
    $3.4 \cdot 10^{-4}$ for ``float32`` and $1.5 \cdot 10^{-8}$ for
    ``float64``). This is the usual tolerance for a value that is exact up to
    rounding: it accepts weights that a solver normalized and weights that
    were rounded to six decimals in ``float32``, and it rejects weights that
    were never normalized.

    The check reads values, so it does nothing for traced weights (under
    ``jax.jit`` or ``jax.vmap``).

    Parameters
    ----------
    weights
        Weights with the model axis last.

    Raises
    ------
    ValueError
        If concrete weights are not on the simplex.
    """
    if isinstance(weights, Tracer):
        return
    # NumPy, because a jax operation on a constant is traced inside jax.jit
    host = np.asarray(weights)
    floating = np.issubdtype(host.dtype, np.floating)
    dtype = jax.dtypes.canonicalize_dtype(host.dtype if floating else float)
    tolerance = float(np.sqrt(jnp.finfo(dtype).eps))
    total = host.sum(axis=-1, dtype=np.float64)
    if not (
        np.isfinite(host).all() and (host >= 0).all() and (np.abs(total - 1.0) <= tolerance).all()
    ):
        msg = (
            "weights must be finite, not negative, and sum to one along the model axis "
            f"within {tolerance:.1e} (the square root of the machine epsilon of {dtype}); "
            "divide them by their sum"
        )
        raise ValueError(msg)


def require_mixture_weights(weights: ArrayLike, cells_shape: tuple[int, ...]) -> None:
    """Raise ``ValueError`` unless ``weights`` are mixture weights for ``cells_shape``.

    The shapes must broadcast to ``cells_shape`` (this check also runs under
    ``jax.jit`` and ``jax.vmap``), and the values must pass
    `require_simplex_weights()`.

    Parameters
    ----------
    weights
        Weights with the model axis last.
    cells_shape
        Shape ``(*cells, models)`` of the array that the weights apply to.

    Raises
    ------
    ValueError
        If the weights would enlarge the cells, or if concrete weights are not
        on the simplex.
    """
    _require_weights_broadcast(jnp.shape(weights), cells_shape)
    require_simplex_weights(weights)


def _require_same_blocks(blocks: Mapping[str, Sequence[tuple[int, int]]]) -> None:
    """Raise ``ValueError`` unless every model scored the test blocks of the first model."""
    if not blocks:
        msg = "results is empty: pass the backtest results of at least one model"
        raise ValueError(msg)
    first_name, first = next(iter(blocks.items()))
    for name, model_blocks in blocks.items():
        if not model_blocks:
            msg = f"model {name!r} has no window"
            raise ValueError(msg)
        if len(model_blocks) != len(first):
            msg = (
                f"model {name!r} has {len(model_blocks)} windows, but model {first_name!r} has "
                f"{len(first)}: the models must score the same (t1, t2) test blocks"
            )
            raise ValueError(msg)
        for window, (block, first_block) in enumerate(zip(model_blocks, first, strict=True)):
            if block != first_block:
                msg = (
                    f"model {name!r}, window {window}: the test block (t1, t2) is {block}, but "
                    f"model {first_name!r} scored {first_block}; the models must score the "
                    "same test blocks"
                )
                raise ValueError(msg)


def _require_equal_block_lengths(name: str, blocks: Sequence[tuple[int, int]]) -> None:
    """Raise ``ValueError`` unless the test blocks of one model have one length."""
    length = blocks[0][1] - blocks[0][0]
    for window, (t1, t2) in enumerate(blocks):
        if t2 - t1 != length:
            msg = (
                f"model {name!r}, window {window}: the test block (t1, t2) = ({t1}, {t2}) "
                f"has {t2 - t1} steps, but window 0 has {length}; pass test_window to the "
                "backtest so that every block has the same length"
            )
            raise ValueError(msg)


def _require_disjoint_blocks(name: str, blocks: Sequence[tuple[int, int]]) -> None:
    """Raise ``ValueError`` when two test blocks of one model overlap, in any order."""
    order = sorted(range(len(blocks)), key=blocks.__getitem__)
    for before, after in pairwise(order):
        if blocks[after][0] < blocks[before][1]:
            msg = (
                f"model {name!r}: the test blocks of windows {before} and {after} "
                f"overlap, (t1, t2) = {blocks[before]} and {blocks[after]}; run the backtest "
                "with stride >= test_window, or keep every thin-th window with thin"
            )
            raise ValueError(msg)


def require_stackable_blocks(blocks: Mapping[str, Sequence[tuple[int, int]]]) -> None:
    """Raise ``ValueError`` unless the test blocks of several backtests can be stacked.

    Every model must have the blocks of the first one, and those blocks must
    have one length and must not overlap, so that each cell counts once. The
    training start ``t0`` is not part of a block, so a rolling and an
    expanding backtest pass.

    Parameters
    ----------
    blocks
        Model name to the ``(t1, t2)`` test blocks of its windows, in window
        order.

    Raises
    ------
    ValueError
        If one of the three checks fails.
    """
    _require_same_blocks(blocks)
    first_name, first = next(iter(blocks.items()))
    _require_equal_block_lengths(first_name, first)
    _require_disjoint_blocks(first_name, first)


def require_pred_truth_shapes(pred: ArrayLike, truth: ArrayLike) -> None:
    """Raise when ``pred`` has no samples or ``truth.shape`` is not ``pred.shape[1:]``.

    Every metric scores at least one sample from ``pred`` of shape
    ``(sample, *batch)`` against ``truth`` of shape ``(*batch)``. The
    jaxtyping annotations check the shapes only while the runtime type hook is
    on; with ``JAXTYPING_DISABLE=1`` a mismatched ``truth`` (for example
    ``(f,)`` against ``(sample, f, 1)``) broadcasts into a wrong grid and
    returns a silently wrong value. The check reads static shapes only, so it
    costs nothing and also works on tracers under ``jit`` and ``vmap``.

    Parameters
    ----------
    pred
        Forecast samples with the sample axis first.
    truth
        Ground-truth values.

    Raises
    ------
    ValueError
        If ``pred`` has no sample axis, its sample axis is empty, or
        ``truth.shape != pred.shape[1:]``.
    """
    pred_shape, truth_shape = np.shape(pred), np.shape(truth)
    if not pred_shape:
        msg = (
            "pred must have the sample axis first, shape (sample, *batch), got a scalar; "
            "pass the forecast draws, not a point forecast"
        )
        raise ValueError(msg)
    if pred_shape[0] == 0:
        msg = (
            f"pred has no forecast samples: its sample axis (the first axis) has length 0, "
            f"shape {pred_shape}; pass at least one draw"
        )
        raise ValueError(msg)
    if pred_shape[1:] != truth_shape:
        msg = (
            f"truth must have shape pred.shape[1:] = {pred_shape[1:]}, got {truth_shape}. "
            "pred has shape (sample, *batch) and truth has shape (*batch): remove only "
            "the sample axis, and restore any axis dropped from truth (for example "
            "truth[..., None] for a missing obs axis)"
        )
        raise ValueError(msg)


def normalize_by(
    by: IntScalar | Sequence[IntScalar] | None, ndim: int
) -> tuple[tuple[int, ...], tuple[int, ...]] | tuple[None, None]:
    """Validate the ``by`` axes of a metric against a ``truth`` with ``ndim`` axes.

    This is the one place that interprets ``by``. The metric functions reduce
    their per-cell values with `mean_by()`, which keeps the ``by`` axes in the
    order given.

    Parameters
    ----------
    by
        One axis of ``truth`` or a sequence of axes; a negative axis counts
        from the end. NumPy integers are converted with ``operator.index``.
        ``None`` averages over every cell.
    ndim
        Number of axes of ``truth``.

    Returns
    -------
    tuple[tuple[int, ...], tuple[int, ...]] | tuple[None, None]
        ``(rest, order)``: the axes not in ``by``, in increasing order, and
        the permutation that puts the kept axes in the order of ``by``;
        ``(None, None)`` for ``by=None``.

    Raises
    ------
    ValueError
        If ``by`` is an empty sequence, names an axis outside
        ``[-ndim, ndim)``, or names an axis twice after normalization.
    """
    if by is None:
        return None, None
    axes = [operator.index(by)] if isinstance(by, IntScalar) else [operator.index(a) for a in by]
    if not axes:
        msg = f"by={by!r} names no axis; pass an axis of truth, a sequence of axes, or None"
        raise ValueError(msg)
    if any(not -ndim <= axis < ndim for axis in axes):
        msg = f"by={by!r} names an axis outside truth, which has {ndim} axes"
        raise ValueError(msg)
    kept = [axis % ndim for axis in axes]
    if len(set(kept)) != len(kept):
        msg = f"by={by!r} names the same axis of truth twice (truth has {ndim} axes)"
        raise ValueError(msg)
    rest = tuple(axis for axis in range(ndim) if axis not in kept)
    ascending = sorted(kept)
    return rest, tuple(ascending.index(axis) for axis in kept)


def mean_by(
    values: Array | np.ndarray,
    rest: tuple[int, ...] | None,
    order: tuple[int, ...] | None,
    dtype: type[np.floating] | None = None,
) -> Array:
    """Average per-cell metric values over ``rest`` and put the kept axes in ``order``.

    ``(rest, order)`` comes from `normalize_by()`; ``(None, None)`` averages
    over every cell with the plain ``values.mean()``. ``dtype`` is the dtype of
    the mean (``float64`` for the coverage count on the host). ``values`` is a
    jax array inside the jitted cores or a NumPy array on the chunked path.
    """
    if rest is None:
        return jnp.asarray(values.mean(dtype=dtype))
    return jnp.asarray(values.mean(axis=rest, dtype=dtype).transpose(order))


def scalar_metric_value(name: str, value: object) -> Array:
    """Return the result of the metric ``name`` as a 0-d array with a floating dtype.

    The drivers call this on every metric result, so the
    `~~numpyro_forecast.typing.Metric` contract (a 0-d result) holds whatever the
    other metrics are. A bool or integer result, or a ``float8`` or ``float4``
    result, is cast to the default float dtype: JAX does not promote those
    floats with the other floating types, so the drivers could not join them
    with the other results. Any other floating jax ``Array`` (``float16``,
    ``bfloat16``, ``float32``, ``float64``, and ``float6``, which XLA on CPU
    cannot convert) is returned as is (the same object), so its value and
    dtype do not change; a NumPy or Python float (a host-side metric in
    `backtest()`) is converted with ``jnp.asarray`` (a ``float64`` value is
    canonicalized to ``float32`` with x64 off, as every host value in
    `evaluate_forecast()` was before). The check reads the static shape and
    dtype only, so it costs nothing and also works on tracers under ``jit``,
    ``vmap`` and ``jax.eval_shape``, where it sees the value of one window.

    Parameters
    ----------
    name
        Name of the metric in the ``metrics`` mapping, used in the error message.
    value
        What the metric returned.

    Returns
    -------
    Array
        ``value`` as a 0-d array with a floating dtype.

    Raises
    ------
    ValueError
        If ``value`` is not 0-d, or its dtype is not bool, integer or floating
        (for example complex, a PRNG key, or the object dtype of ``None``), or
        it is a tuple or list of arrays (the ``(pred, truth)`` pair of a
        transform, or two statistics) instead of one array.
    """
    # A tuple or list (the (pred, truth) pair of a transform, two statistics) is
    # rejected before any conversion: NumPy would either raise its own error for
    # a ragged pair or pull every element to the host to build an array that is
    # rejected anyway, and under vmap it cannot convert tracers at all.
    if isinstance(value, tuple | list):
        msg = (
            f"metric {name!r} returned a {type(value).__name__} of {len(value)} values; a "
            "Metric must return one 0-d array (see numpyro_forecast.typing.Metric)"
        )
        raise ValueError(msg)
    # A jax Array (also a tracer) or a NumPy value is read as is, without a device
    # sync. Anything else (a Python scalar or None from a host-side metric in
    # backtest()) has no dtype of its own: NumPy gives it one, the object dtype for
    # None. jnp.result_type is not used because it maps None to float32.
    arr = value if isinstance(value, Array | np.ndarray | np.generic) else np.asarray(value)
    shape, dtype = arr.shape, arr.dtype
    is_float = jnp.issubdtype(dtype, jnp.floating)
    # np.timedelta64 subclasses np.signedinteger, so it would pass as an integer.
    is_int = jnp.issubdtype(dtype, jnp.integer) and not np.issubdtype(dtype, np.timedelta64)
    is_real = is_float or is_int or jnp.issubdtype(dtype, jnp.bool_)
    if shape != () or not is_real:
        msg = (
            f"metric {name!r} returned shape {shape} and dtype {dtype}; a Metric must return "
            "a 0-d array with a bool, integer or floating dtype (see "
            "numpyro_forecast.typing.Metric). Reduce a per-cell function such as "
            "crps_empirical() to one value, or use its metric counterpart, for example "
            "eval_crps()"
        )
        raise ValueError(msg)
    # A float8 or float4 result has no type promotion with the other floats, so the
    # dtype join of the drivers would raise next to a float32 result. float6 has none
    # either, but XLA on CPU cannot convert it, so it is returned as is.
    if is_float and jnp.finfo(dtype).bits not in (4, 8):
        return jnp.asarray(arr)
    return jnp.asarray(arr, dtype=float)
