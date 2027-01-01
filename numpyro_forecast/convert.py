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
"""Convert fits into ArviZ-schema `xarray.DataTree` objects.

ArviZ (>= 1.0, the DataTree line) is a hard dependency of this package, so
``arviz_base`` and ``xarray`` are imported at module top like any other
dependency.

The single normative construction rule (enforced by
``tests/test_convert.py::test_all_groups_via_dict_to_dataset``) is that **every**
group is built with `arviz_base.dict_to_dataset()`: it owns dim naming,
``sample_dims`` handling, and schema evolution, so hand-rolling
`xarray.Dataset` objects would silently drift from the ArviZ schema. The
groups are then assembled with `xarray.DataTree.from_dict()`.
"""

from collections.abc import Collection, Mapping, Sequence
from typing import Any, cast, get_args

import arviz_base
import jax
import numpy as np
import xarray
from jax import random
from jax.typing import ArrayLike
from jaxtyping import Num, Real

from numpyro_forecast.exceptions import CovariateDimsError
from numpyro_forecast.names import (
    DEFAULT_COVARIATE_DIMS,
    DEFAULT_OBS_DIMS,
    RESERVED_PREDICTION_GROUPS,
    SAMPLE_DIMS,
    Dim,
    Group,
    Var,
)
from numpyro_forecast.offload import resolve_device
from numpyro_forecast.predictive import forecast, predict_in_sample
from numpyro_forecast.reparam import TimeTransform
from numpyro_forecast.typing import Array, ForecastModel
from numpyro_forecast.validation import (
    drop_empty_horizon_sites,
    drop_obs_site,
    missing_posterior_sites,
    require_covariates_cover_data,
    require_no_horizon_sites,
    require_sample_axis,
    trace_model_sites,
)

_TIME_REPARAM_SUFFIXES = tuple(f"_{transform}" for transform in get_args(TimeTransform))
"""The suffixes of the auxiliary sites of `~~numpyro_forecast.reparam.time_reparam()`."""

_LOC_SCALE_SUFFIX = "_decentered"
"""The suffix ``numpyro.infer.reparam.LocScaleReparam`` gives the site it samples."""


def _candidate_site_names(key: str) -> set[str]:
    """Return ``key`` and the site names it can stand for once reparam suffixes are removed.

    `~~numpyro_forecast.reparam.time_reparam()` adds the outer suffix
    (``drift_decentered_haar``) and ``LocScaleReparam`` the inner one
    (``drift_decentered``). Removing either or both gives the site of a model
    without that reparam: ``drift_decentered`` (no time suffix),
    ``drift_haar`` (a ``time_reparam`` model without ``LocScaleReparam``) or
    ``drift`` (neither).
    """
    names = {key}
    for suffix in _TIME_REPARAM_SUFFIXES:
        if key.endswith(suffix):
            base = key.removesuffix(suffix)
            names.add(base)
            if base.endswith(_LOC_SCALE_SUFFIX):
                names.add(base.removesuffix(_LOC_SCALE_SUFFIX) + suffix)
    names |= {
        name.removesuffix(_LOC_SCALE_SUFFIX) for name in names if name.endswith(_LOC_SCALE_SUFFIX)
    }
    return names


def _resolve_covariate_dims(covariates: Array, covariate_dims: Sequence[str] | None) -> list[str]:
    """Validate and normalize the covariate dimension names.

    Parameters
    ----------
    covariates
        The covariates array the names must match.
    covariate_dims
        One dimension name per covariates axis, or ``None`` for the default
        2-D ``("time", "covariate_dim")`` layout.

    Returns
    -------
    list[str]
        The dimension names to hand to `arviz_base.dict_to_dataset()`.

    Raises
    ------
    CovariateDimsError
        If the number of names does not match ``covariates.ndim``.
    """
    dims = DEFAULT_COVARIATE_DIMS if covariate_dims is None else covariate_dims
    ndim = np.asarray(covariates).ndim
    if len(dims) != ndim:
        msg = (
            f"covariate_dims has {len(dims)} names {list(dims)} but covariates "
            f"has {ndim} dimensions; pass one name per axis"
        )
        raise CovariateDimsError(msg)
    return list(dims)


def _resolve_obs_dims(ndim: int, obs_dims: Sequence[str] | None) -> list[str]:
    """Validate and normalize the dimension names of the ``obs`` variables.

    Parameters
    ----------
    ndim
        Number of axes of one ``obs`` draw (``data.ndim``).
    obs_dims
        One dimension name per axis, or ``None`` for the default:
        ``obs_batch_0``, ``obs_batch_1``, ... for the leading batch axes, then
        ``("time", "obs_dim")``.

    Returns
    -------
    list[str]
        The dimension names to hand to `arviz_base.dict_to_dataset()`.

    Raises
    ------
    ValueError
        If the number of names does not match ``ndim``, if axis ``-2`` is not
        named ``"time"``, if a name repeats, or if a name is a sample
        dimension (``"chain"`` or ``"draw"``).
    """
    if obs_dims is None:
        return [*(f"obs_batch_{i}" for i in range(ndim - 2)), *DEFAULT_OBS_DIMS]
    dims = list(obs_dims)
    if len(dims) != ndim:
        msg = (
            f"obs_dims has {len(dims)} names {dims} but data has {ndim} dimensions; "
            "pass one name per axis, with 'time' at axis -2"
        )
        raise ValueError(msg)
    if dims[-2] != Dim.TIME:
        msg = (
            "obs_dims must name the time axis (axis -2) 'time', which carries the "
            f"tree-wide time coordinate, got {dims[-2]!r}"
        )
        raise ValueError(msg)
    if len(set(dims)) != len(dims):
        msg = f"obs_dims repeats a name: {dims}; pass one distinct name per axis"
        raise ValueError(msg)
    reserved = [dim for dim in dims if dim in SAMPLE_DIMS]
    if reserved:
        msg = (
            f"obs_dims uses the sample dimension names {reserved}, which ArviZ reserves "
            f"for {list(SAMPLE_DIMS)}; rename those axes"
        )
        raise ValueError(msg)
    return dims


def _require_no_slash_in_site_names(posterior: Mapping[str, ArrayLike]) -> None:
    """Raise ``ValueError`` naming the ``posterior`` keys that contain ``"/"`` (issue #238).

    Every key becomes a variable of the ``posterior`` group, and
    `xarray.DataTree` rejects a variable name that contains its path separator
    ``"/"``. `numpyro.handlers.scope` joins its prefix and the site name with
    ``"/"`` by default, so a scoped latent (``trend/drift``) has such a name.
    xarray raises only when the groups are assembled, after the host transfer
    of the posterior and the in-sample and forecast draws, and its message does
    not name the cause. This check reads the keys only (no array is touched),
    so `to_datatree()` runs it before any of that work. It applies xarray's
    rule: a name that contains ``"/"`` (the ``Mapping[str, ...]`` hint keeps
    the keys ``str``). It runs after ``require_no_horizon_sites``, so a
    horizon key with values gets the Predictive-over-horizon message first;
    `to_datatree()` keeps an empty horizon key (``trend/drift_future``) as a
    ``posterior`` variable, so such a key with ``"/"`` is rejected here too.

    The message gives the two halves of the fix (model and posterior change
    together). See the ``posterior`` parameter of `to_datatree()`.

    Parameters
    ----------
    posterior
        Posterior samples, sample axis leading, with the keys that become the
        ``posterior`` variables.

    Raises
    ------
    ValueError
        If a key contains ``"/"``; the message lists every such key and says
        to rename the sites in the model and in the posterior together.
    """
    offending = sorted(name for name in posterior if "/" in name)
    if offending:
        example = offending[0]
        msg = (
            f"posterior sites {offending} have names that contain '/', which xarray.DataTree "
            "uses as its path separator, so to_datatree() cannot store them as variables. "
            "numpyro.handlers.scope joins its prefix and the site name with '/' by default: "
            f"pass divider='_' to every scope call (for example "
            f"{example.replace('/', '_')!r} instead of {example!r}), or rename a site that "
            "you named with '/' yourself. Scope the latent building blocks only and keep "
            "predict outside every scope: the drivers read the 'obs' and 'forecast' sites by "
            "name. The divider changes only the site names, so you do "
            "not have to fit the model again, but the model and the posterior must change "
            "together: pass the model scoped with divider='_' and the posterior with its keys "
            "renamed the same way: to_datatree() raises for a renamed key that matches no "
            "site of the model, while forecast() and predict_in_sample() ignore such a key "
            "and draw that site from the prior with a UserWarning (strict=True raises "
            "ValueError instead)."
        )
        raise ValueError(msg)


def _require_posterior_names_match_sites(
    rng_key: Array,
    model: ForecastModel,
    posterior: Mapping[str, ArrayLike],
    covariates: Array,
) -> None:
    """Raise ``ValueError`` when a ``posterior`` key misses the model site it was meant for.

    The drivers substitute posterior sites by name and ignore a key that
    matches no site, so the site it was meant for is drawn from the prior,
    which they report as a ``UserWarning`` (``strict=True`` raises
    ``ValueError``; issue #382). Three realistic mistakes produce that: a
    half-applied divider rename (the keys renamed to ``trend_drift`` while
    the model still scopes with ``"/"``, issue #238), the posterior of a
    `~~numpyro_forecast.reparam.time_reparam()` fit passed with the plain
    model (a ``drift_haar`` key and no ``drift``), and the posterior of a fit
    whose innovations use ``LocScaleReparam`` passed with a model that does
    not (a ``drift_decentered`` key and no ``drift``). Extra keys are
    otherwise legitimate: ``_auto_latent`` from ``Predictive`` over an
    ``AutoContinuous`` guide, the ``f_filtered_states_*`` keys of a dynestyx
    Filter fit exported under a Smoother, and derived quantities. So only a
    key that names a missing site raises.

    The model is traced the way
    `~~numpyro_forecast.predictive.predict_in_sample()` calls it: on the
    in-sample covariates only (so ``data=None``), with the empty horizon keys
    dropped and one draw of the posterior substituted for every site that is
    not deterministic, as ``numpyro.infer.Predictive`` does, so a site the
    posterior provides is never sampled from its prior (a prior with no
    ``sample``, such as ``ImproperUniform``, exports as before). The trace
    runs under `jax.eval_shape` on abstract values: the site names, types and
    flags are recorded without computing or compiling
    anything, and no draw changes. The drivers run the same substituted model
    under `jax.jit`, so a model they accept traces abstractly.

    Parameters
    ----------
    rng_key
        PRNG key for the ``seed`` handler of the trace (nothing is drawn).
    model
        The forecasting model of the export.
    posterior
        Posterior samples, with the keys the drivers substitute by name.
    covariates
        The in-sample covariates that
        `~~numpyro_forecast.predictive.predict_in_sample()` gets.

    Raises
    ------
    ValueError
        If a key that is not a site of the model, or that key with a trailing
        ``"_haar"`` or ``"_dct"`` removed, with an inner ``"_decentered"``
        removed, or both, equals the name of an unobserved ``sample`` site
        other than ``"obs"`` with no posterior key once ``"/"`` is replaced by
        ``"_"`` in that name. The message lists each such key with its site.
    """
    # The empty horizon keys are the ones predict_in_sample drops before it substitutes.
    sites = trace_model_sites(rng_key, model, drop_empty_horizon_sites(posterior), covariates)
    missing = missing_posterior_sites(sites, posterior)
    pairs = []
    for key in posterior:
        if key in sites:
            continue
        stems = _candidate_site_names(key)
        pairs.extend((key, site) for site in missing if site.replace("/", "_") in stems)
    if pairs:
        listed = ", ".join(f"{key!r} for site {site!r}" for key, site in pairs)
        msg = (
            "posterior keys match no site of the model but name a latent site that has no "
            f"posterior key: {listed}. The drivers substitute posterior sites by name, so the "
            "export would draw those sites from the prior. A key with '_' where the site has "
            "'/' is a half-applied divider rename: pass the model scoped with divider='_' "
            "together with the renamed posterior. A key that ends in '_haar' or '_dct' is "
            "the auxiliary site of a time_reparam model: pass the model wrapped with "
            "time_reparam that the posterior was fit with. A key with '_decentered' "
            "(drift_decentered, drift_decentered_haar) comes from a site reparameterized "
            "with LocScaleReparam(...) (innovations(..., reparam=...), a markov_series "
            "reparam_config or handlers.reparam): pass the model with that reparam."
        )
        raise ValueError(msg)


def _require_draws_match_obs_dims(
    label: str, draws: "Array | np.ndarray", obs_dims: Sequence[str]
) -> None:
    """Raise ``ValueError`` unless every draw of ``draws`` has one axis per ``obs_dims`` name.

    ArviZ assigns the listed names from the left and auto-names any extra axis,
    so a draw with more axes than names would put ``time`` on the wrong axis
    without an error.
    """
    shape = tuple(draws.shape[1:])
    if len(shape) != len(obs_dims):
        msg = (
            f"{label} have shape {shape} per draw ({len(shape)} axes), but the obs "
            f"dimension names {list(obs_dims)} name {len(obs_dims)} axes; every obs "
            "draw must have the (*batch, time, obs) layout of data"
        )
        raise ValueError(msg)


def _require_in_sample_draws_like_data(draws: "Array | np.ndarray", data: Array) -> None:
    """Raise ``ValueError`` unless every in-sample draw has the shape of ``data``.

    `~~numpyro_forecast.predictive.predict_in_sample()` calls the model with
    ``data=None``, so a model whose predictor lacks the series axis of the data
    (a ``(duration, 1)`` predictor over ``(time, n)`` data, without a series
    plate) draws one column, and the export would store it next to the ``n``
    observed columns (issue #259).
    """
    shape = tuple(draws.shape[1:])
    if shape != tuple(data.shape):
        msg = (
            f"the in-sample predictive draws have shape {shape} per draw, but data has shape "
            f"{tuple(data.shape)}. The model draws obs without data, so the predictor or the "
            "plates around predict must carry every axis of data: for a predictor shared by n "
            "series, call predict inside numpyro.plate('series', n, dim=-1) or broadcast the "
            "predictor to (duration, n)."
        )
        raise ValueError(msg)


def _reconcile_tree_covariate_layout(
    tree: "xarray.DataTree",
    covariates_future: Array,
    covariate_dims: Sequence[str] | None,
) -> tuple[Sequence[str] | None, dict[str, Any]]:
    """Inherit or validate ``covariate_dims`` against the tree's stored covariates.

    `add_forecast_groups()` must name and label the future covariates' axes
    exactly like the in-sample ones already stored on
    ``constant_data["covariates"]``, or the two groups silently disagree. When
    the tree carries stored covariates, an omitted ``covariate_dims`` inherits
    their names and an explicit one is cross-checked; trees without stored
    covariates pass through unchanged (the downstream default applies).

    Parameters
    ----------
    tree
        The tree being extended.
    covariates_future
        The future covariates whose axes the names must cover.
    covariate_dims
        The user-supplied dimension names, or ``None`` to inherit.

    Returns
    -------
    tuple[Sequence[str] | None, dict[str, Any]]
        The reconciled dimension names (``None`` only when the tree has no
        stored covariates and none were supplied), and the coordinate labels of
        every non-time axis of the stored covariates (empty without them).

    Raises
    ------
    CovariateDimsError
        If inherited names do not cover every ``covariates_future`` axis, or if
        explicit names disagree with the stored ones.
    """
    constant_node = tree.children.get(Group.CONSTANT_DATA)
    if constant_node is None or Var.COVARIATES not in constant_node.dataset:
        return covariate_dims, {}
    stored = constant_node.dataset[Var.COVARIATES]
    stored_dims = [str(dim) for dim in stored.dims]
    if covariate_dims is None:
        ndim = np.asarray(covariates_future).ndim
        if len(stored_dims) != ndim:
            msg = (
                f"covariates_future has {ndim} dimensions but the tree's "
                f"constant_data covariates carry {len(stored_dims)} axis names "
                f"{stored_dims}; pass covariates_future with the same layout as "
                "the in-sample covariates (time at axis -2) or explicit "
                "covariate_dims"
            )
            raise CovariateDimsError(msg)
        return stored_dims, _non_time_labels(stored)
    if list(covariate_dims) != stored_dims:
        msg = (
            f"covariate_dims {list(covariate_dims)} disagree with the names "
            f"{stored_dims} already stored on the tree's constant_data covariates "
            "(set by the earlier to_datatree(covariate_dims=...) call); omit "
            "covariate_dims to inherit them, or pass matching names"
        )
        raise CovariateDimsError(msg)
    return covariate_dims, _non_time_labels(stored)


def _non_time_labels(variable: "xarray.DataArray") -> dict[str, Any]:
    """Return the coordinate labels of every non-time axis of ``variable``.

    The time axis is skipped by position (axis ``-2``, the package-wide
    convention) and by name, so a time axis named otherwise never hands its
    in-sample labels to a forecast variable.
    """
    time_axis = variable.ndim - 2
    return {
        str(dim): variable.coords[dim].values
        for axis, dim in enumerate(variable.dims)
        if axis != time_axis and dim != Dim.TIME and dim in variable.coords
    }


def _require_in_sample_sizes(
    argument: str,
    source: str,
    dims: Sequence[str],
    shape: Sequence[int],
    labels: Mapping[str, Any],
) -> None:
    """Raise ``ValueError`` unless every labeled axis of a forecast variable keeps its size.

    `add_forecast_groups()` attaches the in-sample ``labels`` (from
    `_non_time_labels()`) to the forecast variable, so an axis of another size
    than its labels is reported here, by argument and axis name, instead of
    by xarray when the dataset is built.

    Parameters
    ----------
    argument
        The argument name to report on a mismatch.
    source
        The stored in-sample variable to report on a mismatch.
    dims
        The dimension names of the non-sample axes of the forecast variable.
    shape
        The sizes of those axes.
    labels
        The in-sample labels per dimension name.
    """
    for dim, size in zip(dims, shape, strict=True):
        values = labels.get(dim)
        if values is not None and len(values) != size:
            msg = (
                f"{argument} has size {size} along {dim!r} but the tree's {source} has size "
                f"{len(values)} along it; every non-time axis of {argument} must keep its "
                "in-sample size"
            )
            raise ValueError(msg)


def _tree_obs_layout(tree: "xarray.DataTree", ndim: int) -> tuple[list[str], dict[str, Any]]:
    """Inherit the ``obs`` dimension names and labels stored on the tree's ``observed_data``.

    `add_forecast_groups()` must lay out the forecast ``obs`` like the in-sample
    one, or the groups disagree on axis names and labels. The stored
    ``observed_data["obs"]`` is inherited when it follows the package layout
    (``time`` at axis ``-2``). A tree without a stored ``obs``, or with one
    that does not follow the layout (an ``observed_data`` squeezed to one
    series before plotting), falls back to the default names of
    `_resolve_obs_dims()` and no labels.

    Parameters
    ----------
    tree
        The tree being extended.
    ndim
        Number of axes of one forecast draw, for the fallback names.

    Returns
    -------
    tuple[list[str], dict[str, Any]]
        The dimension names, and the coordinate labels of every non-time axis
        to share with the forecast ``obs``.
    """
    observed = tree[Group.OBSERVED_DATA].dataset
    if Var.OBS in observed:
        stored = observed[Var.OBS]
        dims = [str(dim) for dim in stored.dims]
        if len(dims) >= 2 and dims[-2] == Dim.TIME:
            return dims, _non_time_labels(stored)
    return _resolve_obs_dims(ndim, None), {}


def _reshape_chains(array: "Array | np.ndarray", num_chains: int) -> "np.ndarray":
    """Split a flattened leading sample axis into ``(num_chains, draw, ...)``.

    Applied to every posterior leaf and to the in-sample/forecast predictive
    draws alike: both are drawn with a sample count equal to the posterior's,
    so the same ``num_chains`` reshape recovers a consistent ``(chain, draw,
    ...)`` layout across all groups.

    Parameters
    ----------
    array
        Draws with a single flattened sample axis leading, of length
        ``num_chains * draw``.
    num_chains
        Number of chains to split the leading axis into (``1`` for a fit with
        no chain structure, e.g. SVI or Pathfinder).

    Returns
    -------
    numpy.ndarray
        ``array`` reshaped to ``(num_chains, draw, *array.shape[1:])``.

    Raises
    ------
    ValueError
        If ``num_chains`` is not a positive integer (``bool`` included), or if
        the leading axis length is not evenly divisible by ``num_chains``.

    Notes
    -----
    NumPyro's flattened ``mcmc.get_samples()`` (the default,
    ``group_by_chain=False``) concatenates chains in a fixed order, so this
    plain reshape recovers the exact per-chain layout. ``to_datatree`` (and
    hence this helper) only accepts that flattened, chain-major layout;
    ``mcmc.get_samples(group_by_chain=True)`` output, whose leaves already
    carry explicit ``(chain, draw, ...)`` axes, is not a valid input here. If
    the flattened ordering guarantee is a concern, draw with
    ``group_by_chain=True`` upstream only to disambiguate chain order for
    yourself, then flatten back before passing samples to ``to_datatree``.
    """
    if isinstance(num_chains, bool) or num_chains < 1:
        msg = (
            f"num_chains must be a positive integer, got {num_chains}; pass the num_chains "
            "the sampler was run with (1 for SVI or Pathfinder draws)"
        )
        raise ValueError(msg)
    reshaped = np.asarray(array)
    n = reshaped.shape[0]
    if n % num_chains != 0:
        msg = f"posterior sample count {n} is not evenly divisible by num_chains {num_chains}"
        raise ValueError(msg)
    return reshaped.reshape(num_chains, n // num_chains, *reshaped.shape[1:])


def _coordinate_values(name: str, values: Collection[Any]) -> "np.ndarray":
    """Convert one user coordinate to a one-dimensional NumPy array.

    A named ``pd.Index`` handed to xarray as is becomes a coordinate on a
    dimension named after ``Index.name``, which ``arviz_base.dict_to_dataset()``
    rejects. ``np.asarray`` drops the name and keeps the zone of a
    timezone-aware index (an object array of aware timestamps), where
    ``index.values`` would shift the clock to naive UTC.

    A set or a mapping is a ``Collection`` too, but not a sequence of labels:
    ``np.asarray`` makes it a 0-d object array. A ``pd.MultiIndex`` (also a
    single-level one) would become one tuple per position and lose its
    levels, and ragged input cannot become an array at all. All of them raise
    here, by name, instead of failing later inside NumPy or xarray.
    """
    levels = getattr(values, "levels", None)
    if levels is not None:
        msg = (
            f"{name} is a pandas MultiIndex with {len(levels)} level(s), but a coordinate "
            "holds one label per position: pass one level (index.get_level_values(level)) "
            "or join the levels into one label per position"
        )
        raise ValueError(msg)
    try:
        array = np.asarray(values)
    except ValueError as exc:
        msg = (
            f"{name} must be a one-dimensional collection of labels, but NumPy cannot "
            f"convert it to an array ({exc}); pass one label per position"
        )
        raise ValueError(msg) from exc
    if array.ndim != 1:
        msg = (
            f"{name} must be a one-dimensional collection of labels (a list, a tuple, a "
            f"NumPy array or a pandas index), got {type(values).__name__} that converts to "
            f"shape {array.shape}; pass one label per position (a set or a mapping is not "
            "a sequence of labels)"
        )
        raise ValueError(msg)
    return array


def _time_label_type(name: str, times: "np.ndarray") -> str:
    """Classify time labels as ``numeric``, ``datetime64``, ``aware (<zone>)`` or ``other``.

    Object labels are aware when every label carries the same ``tzinfo``.
    Naive datetimes are ``datetime64``, as xarray stores them; other labels
    without a ``tzinfo`` (strings, Python dates) are ``other``. Raises
    ``ValueError``, naming ``name``, when object labels mix time zones, or
    aware and naive times: xarray would store one object coordinate whose
    labels do not share a clock.
    """
    kind = times.dtype.kind
    if kind in "biuf":
        return "numeric"
    if kind == "M":
        return "datetime64"
    if kind != "O":
        return "other"
    zones = {
        "naive" if (tz := getattr(label, "tzinfo", None)) is None else str(tz)
        for label in times.tolist()
    }
    if len(zones) > 1:
        msg = (
            f"{name} mixes time zones {sorted(zones)} (naive means a time without a zone); "
            "convert every time to one zone, for example with tz_convert()"
        )
        raise ValueError(msg)
    zone = zones.pop() if zones else "naive"
    if zone != "naive":
        return f"aware ({zone})"
    return "datetime64" if xarray.Variable((Dim.TIME,), times).dtype.kind == "M" else "other"


def _continue_time(name: str, times: "np.ndarray", steps: int, remedy: str) -> "np.ndarray":
    """Continue integer time labels by ``steps`` labels from the last label plus one.

    Raises ``ValueError``, naming ``name`` and the dtype and ending with
    ``remedy``, for any other dtype: continuing a datetime or string label
    would have to guess the frequency.
    """
    if not np.issubdtype(times.dtype, np.integer):
        msg = f"{name} is non-integer (dtype {times.dtype}); {remedy}"
        raise ValueError(msg)
    start = int(times[-1]) + 1
    return np.arange(start, start + steps)


def _dimension_names(argument: str, names: Collection[str]) -> list[str]:
    """Convert user dimension names to a list of Python ``str``.

    A NumPy array or a pandas index of names passes the ``Collection[str]``
    hint, but the beartype hook checks only the first item of a collection:
    a non-``str`` first name raises ``jaxtyping.TypeCheckError`` before this
    function runs, and every later name is checked here. The conversion uses
    ``dtype=object`` so that NumPy cannot turn a non-string name into a
    string. A set, a mapping or one of its views, and a ``str`` are not
    sequences of names: each converts to a 0-d array and raises.
    ``str.__str__`` (not ``str()``) gives the string value of a ``str``
    subclass: ``str()`` of a ``(str, Enum)`` member is ``"Axis.TIME"``.
    """
    array = np.asarray(names, dtype=object)
    if array.ndim != 1:
        msg = (
            f"{argument} must be a one-dimensional collection of dimension names (a list, a "
            f"tuple, a NumPy array or a pandas index), got {type(names).__name__} that converts "
            f"to shape {array.shape}; pass one name per axis (a set or a mapping is not a "
            "sequence of names, and a str is one name)"
        )
        raise ValueError(msg)
    values = array.tolist()
    wrong = [name for name in values if not isinstance(name, str)]
    if wrong:
        msg = f"{argument} must hold str dimension names, got {wrong!r}"
        raise TypeError(msg)
    return [str.__str__(name) for name in values]


def _normalize_coords(coords: Mapping[str, Collection[Any]] | None) -> dict[str, "np.ndarray"]:
    """Convert every user coordinate with `_coordinate_values()`."""
    if coords is None:
        return {}
    return {
        name: _coordinate_values(f"coords[{name!r}]", values) for name, values in coords.items()
    }


def _merge_coords(time: "np.ndarray", coords: Mapping[str, "np.ndarray"]) -> dict[str, Any]:
    """Merge coordinates with precedence user ``coords`` > generated ``time``."""
    return {Dim.TIME: time, **coords}


def _forecast_group_datasets(
    forecast_draws: "np.ndarray",
    covariates_future: Array,
    future_time: "np.ndarray",
    *,
    obs_dims: Sequence[str],
    obs_coords: Mapping[str, Any] | None = None,
    covariate_coords: Mapping[str, Any] | None = None,
    covariate_dims: Sequence[str] | None = None,
) -> tuple["xarray.Dataset", "xarray.Dataset"]:
    """Build the ``predictions`` and ``predictions_constant_data`` datasets.

    ``forecast_draws`` must already carry the ``(chain, draw, *batch, future,
    obs)`` layout; callers own the chain reshape (`to_datatree()` applies the
    fit's ``num_chains``, `add_forecast_groups()` the layout of the tree's
    posterior). ``obs_dims`` names the non-sample axes of ``forecast_draws``.

    ``obs_coords`` and ``covariate_coords`` are the coordinates of the two
    datasets. They are separate because a dimension name that both variables
    use can carry different labels in each (for example default integer labels
    of different lengths, or the labels `add_forecast_groups()` copies from
    the in-sample counterparts). In both, ``future_time`` always wins over a
    ``time`` entry of the coordinates given here (the precedence of
    `_merge_coords()` is inverted): `to_datatree()` passes its user
    ``coords``, whose ``time`` entry labels the in-sample window, and derives
    ``future_time`` from ``time_coord``, from ``coords["time"]`` (continued
    as `add_forecast_groups()` continues its in-sample time) or from the
    default integer range. ``covariate_dims`` names the axes of
    ``covariates_future`` (default ``("time", "covariate_dim")``).
    """
    dims = _resolve_covariate_dims(covariates_future, covariate_dims)
    obs_future: dict[Any, Any] = {**(obs_coords or {}), Dim.TIME: future_time}
    covariates_future_coords: dict[Any, Any] = {**(covariate_coords or {}), Dim.TIME: future_time}
    predictions_ds = arviz_base.dict_to_dataset(
        {Var.OBS: forecast_draws},
        sample_dims=list(SAMPLE_DIMS),
        dims={Var.OBS: list(obs_dims)},
        coords=obs_future,
    )
    predictions_constant_ds = arviz_base.dict_to_dataset(
        {Var.COVARIATES: np.asarray(covariates_future)},
        sample_dims=[],
        dims={Var.COVARIATES: dims},
        coords=covariates_future_coords,
    )
    return predictions_ds, predictions_constant_ds


def _tree_sample_layout(
    tree: "xarray.DataTree", num_samples: int
) -> tuple[int, dict[str, "np.ndarray"]]:
    """Read the ``(chain, draw)`` layout and labels that forecast draws must take.

    The reference is the tree's ``posterior`` group or, without one, its
    ``posterior_predictive`` group: the first of the two that has a ``draw``
    dimension. `to_datatree()` gives both groups the same layout. A group
    without a ``chain`` dimension (for example after ``tree.isel(chain=0)``)
    counts as one chain, labeled by its scalar ``chain`` coordinate if it has
    one.

    Parameters
    ----------
    tree
        The tree that `add_forecast_groups()` extends.
    num_samples
        The length of the flattened sample axis of the forecast draws.

    Returns
    -------
    tuple[int, dict[str, numpy.ndarray]]
        The number of chains and the ``chain`` and ``draw`` labels of the
        reference group, or ``(1, {})`` (one pseudo-chain with default labels)
        when the tree has no reference group.

    Raises
    ------
    ValueError
        If ``num_samples`` is not the number of chains times the number of
        draws of the reference group.
    """
    for group in (Group.POSTERIOR, Group.POSTERIOR_PREDICTIVE):
        node = tree.children.get(group)
        if node is None or Dim.DRAW not in node.dataset.sizes:
            continue
        num_chains = node.dataset.sizes.get(Dim.CHAIN, 1)
        num_draws = node.dataset.sizes[Dim.DRAW]
        if num_samples != num_chains * num_draws:
            msg = (
                f"forecast_samples has {num_samples} draws but the tree's {group} group has "
                f"{num_chains * num_draws} (chain x draw = {num_chains} x {num_draws}); draw "
                "one forecast per draw of that group, in the order of "
                f'tree["{group}"].stack(sample=("chain", "draw")), and to attach fewer '
                "draws, subset the tree first (for example with tree.isel(draw=...))"
            )
            raise ValueError(msg)
        coords = node.dataset.coords
        labels = {dim: np.atleast_1d(coords[dim].values) for dim in SAMPLE_DIMS if dim in coords}
        return num_chains, labels
    return 1, {}


def to_datatree(
    rng_key: Array,
    model: ForecastModel,
    posterior: Mapping[str, ArrayLike],
    data: Array,
    covariates: Array,
    *,
    num_chains: int = 1,
    batch_size: int | None = None,
    device: jax.Device | str | None = "host",
    coords: Mapping[str, Collection[Any]] | None = None,
    time_coord: Collection[Any] | None = None,
    posterior_dims: Mapping[str, Collection[str]] | None = None,
    covariate_dims: Collection[str] | None = None,
    obs_dims: Collection[str] | None = None,
    strict: bool = False,
) -> "xarray.DataTree":
    r"""Convert an already-drawn posterior into an ArviZ-schema `xarray.DataTree`.

    Posterior-first: callers draw their own posterior (``mcmc.get_samples()``
    for MCMC, `~~numpyro_forecast.predictive.draw_posterior()` for a
    variational fit) and pass it in; ``to_datatree`` never draws a posterior of
    its own. ``rng_key`` is consumed only by the in-sample posterior-predictive
    draws and, when a forecast horizon is present, the forecast draws.

    Parameters
    ----------
    rng_key
        PRNG key for the in-sample predictive draws and, when a horizon is
        present, the forecast draws.
    model
        The forecasting model that produced ``posterior``, with the fitted
        values of its ``numpyro.param`` sites (see
        `~~numpyro_forecast.predictive.forecast()`).
    posterior
        Posterior samples of the latent sites of the training run, with a
        single flattened sample axis leading (NumPyro's ``mcmc.get_samples()``
        order, or the output of
        `~~numpyro_forecast.predictive.draw_posterior()`).
        Host-committed leaves (the output of ``draw_posterior(...,
        device="host")``) and NumPy leaves are accepted directly.
        The draws of an ``AutoDelta`` guide from
        `~~numpyro_forecast.predictive.draw_posterior()` hold only the latent
        sites, so the ``posterior`` group then has no deterministic sites and
        ignores a ``posterior_dims`` entry for one. To export them, first add
        to ``posterior`` the output of ``numpyro.infer.Predictive(model,
        posterior, return_sites=[...])`` called with the arguments of the fit
        (the in-sample covariates and ``data``).
        The draws of a deterministic site are exported as they are, also when
        ``model`` has the fitted values of its ``numpyro.param`` sites: for a
        deterministic site that reads such a parameter, see the Notes of
        `~~numpyro_forecast.predictive.draw_posterior()`.
        Forecast-horizon keys follow the rule of
        `~~numpyro_forecast.predictive.forecast()`: one with values (a key
        that ends in ``"_future"`` or contains ``"_future_"``, or
        ``"forecast"``) raises ``ValueError``. One with an empty leaf (a site
        that the model registers on every call, recorded by the training run
        with a size-0 time axis) is kept in the ``posterior`` group as a
        size-0 variable, and the predictive drivers drop it. An ``"obs"``
        key is dropped, as in
        `~~numpyro_forecast.predictive.predict_in_sample()`: it is not in the
        ``posterior`` group, and the in-sample draws come from the latent
        sites. Every other key becomes a ``posterior`` variable, and
        `xarray.DataTree` rejects a variable name that contains ``"/"``, so a
        key that contains ``"/"`` raises ``ValueError`` before any draw.
        `numpyro.handlers.scope` joins its prefix and the site name with
        ``"/"`` by default (``trend/drift``): pass ``divider="_"`` to every
        ``scope`` call of a model you export (``trend_drift``). The divider
        changes only the names: a fit drawn under ``"/"`` exports without a
        refit once the model uses ``divider="_"`` and the posterior keys are
        renamed the same way. Both must change: the drivers substitute
        posterior sites by name, and `~~numpyro_forecast.predictive.forecast()`
        and `~~numpyro_forecast.predictive.predict_in_sample()` ignore a key
        that matches no site and draw that site from the prior, which they
        report as a ``UserWarning`` (``strict=True`` raises ``ValueError``).
        ``to_datatree`` traces the in-sample model call of
        `~~numpyro_forecast.predictive.predict_in_sample()` abstractly, with
        the posterior substituted as the driver does (no draw, no compile),
        and raises ``ValueError`` before any draw when such
        a key names a latent ``sample`` site that has no key of its own: the
        key equals the site name with ``"/"`` replaced by ``"_"`` (a
        half-applied rename, ``trend_drift`` with a model that still has
        ``trend/drift``), or does so without a trailing ``"_haar"`` or
        ``"_dct"`` (the posterior of a
        `~~numpyro_forecast.reparam.time_reparam()` fit that holds
        ``drift_haar`` but no ``drift``, passed with the plain model) or
        without an inner ``"_decentered"`` (a fit of a site reparameterized
        with ``LocScaleReparam``, such as ``drift_decentered`` or
        ``drift_decentered_haar``, passed with a model without that reparam).
        Any other key that matches no site, such as ``_auto_latent`` from
        ``Predictive`` over an ``AutoContinuous`` guide or a derived quantity
        you add, is stored in the ``posterior`` group and changes no draw.
    data
        In-sample data shaped ``(*batch, time, obs)``: time at axis ``-2``,
        the observation dim at axis ``-1`` and any batch axes to the left
        (``obs_dims`` names them).
    covariates
        Covariates with time at axis ``-2``. When ``covariates`` extends beyond
        ``data`` along the time axis (the package-wide shape convention for a
        forecast horizon), the trailing rows are treated as future covariates:
        the returned tree additionally carries ``predictions`` (forecast ``obs``
        draws from `~~numpyro_forecast.predictive.forecast()`) and
        ``predictions_constant_data`` groups.
    num_chains
        Number of chains to split ``posterior``'s flattened sample axis into
        (and, identically, the in-sample/forecast predictive draws, which are
        drawn with the same sample count). Defaults to ``1`` (a single
        pseudo-chain, correct for a posterior with no chain structure, e.g.
        SVI or Pathfinder draws). For an MCMC posterior, pass the
        ``num_chains`` the sampler was run with; see `_reshape_chains()`
        for the reshape contract and its divisibility requirement. Must be a
        positive integer.
    batch_size
        Optional chunk size that bounds how many draws touch the accelerator
        at once, across both the in-sample and forecast predictive sampling.
        When set, sampling runs in chunks of this many draws, each chunk moved
        to ``device`` before the next is drawn. The per-chunk
        accelerator footprint is a handful of ``(batch_size, time, series)``
        buffers, so it scales linearly with this value times the panel width:
        on wide panels lower it until a chunk fits. The batch size must be
        strictly below the draw count for that bound to hold: at or above it,
        sampling falls back to the single-shot path and the full array is
        materialized on the default device before the single transfer.
        Chunking changes the PRNG stream layout of the predictive draws, so
        results are reproducible per ``(rng_key, batch_size)``.
        ``None`` (default) samples everything in one shot (the results are
        still moved to ``device``).
    device
        Where the predictive draws are moved as they are sampled, forwarded to
        the ``device`` argument of
        `~~numpyro_forecast.predictive.predict_in_sample()` and
        `~~numpyro_forecast.predictive.forecast()` (the placement contract
        of `~~numpyro_forecast.predictive.draw_posterior()`). It is resolved
        once and the same placement is handed to both, so an unmet ``"cpu"``
        warns once per export. The default ``"host"`` keeps the predictive
        draws in pageable host memory (jax Arrays the tree views as NumPy
        without a copy, or NumPy arrays when no CPU backend is initialized),
        which is what bounds accelerator memory when ``batch_size``
        is set; pass ``None`` to keep the draws on the default device (chunked
        compute without per-chunk host transfers, for when the draws fit on
        the accelerator and transfers would dominate runtime).
    coords
        Optional extra coordinates. They also propagate to the forecast
        groups. A ``time`` entry labels the in-sample window in place of the
        default integer labels, needs one label per ``data`` row, and cannot
        be combined with ``time_coord``. With a forecast horizon, an integer
        ``time`` entry is continued from its last label plus one, as
        `add_forecast_groups()` does, and a non-integer one (for example
        ``datetime64``) raises, because the frequency is not guessed: pass
        ``time_coord`` instead, with labels for the in-sample window and the
        horizon. Each value is a one-dimensional
        collection of labels (a list, a NumPy array, a pandas index) and is
        stored as ``np.asarray(value)``, so the name of a pandas index is
        dropped.
    time_coord
        Optional explicit time coordinate values. Without a forecast horizon it
        covers the in-sample window (defaults to ``range(n_time)``); with a
        horizon it must cover the full ``covariates`` length and is split into
        the in-sample and forecast time coordinates (the default is the integer
        continuation). It cannot be combined with a ``time`` entry of
        ``coords``. Any one-dimensional collection is accepted (a list, a
        NumPy array, a pandas index) and stored as ``np.asarray(time_coord)``.
        A timezone-aware ``pd.DatetimeIndex`` keeps
        its zone and clock time, as an object array of aware ``pd.Timestamp``
        values (``arviz_base.dict_to_dataset()`` cannot store a zoned datetime
        dtype). xarray does not treat that coordinate as a datetime: ``.dt``,
        ``resample()`` and selection by a date string fail (select with a
        ``pd.Timestamp``), and ``to_netcdf()`` cannot write it. For a datetime
        coordinate pass ``index.tz_convert("UTC").tz_localize(None)`` (UTC
        times), or ``index.tz_localize(None)`` (local clock times, which
        repeat an hour when daylight saving time ends).
    posterior_dims
        Optional mapping from a posterior site name to its non-sample dimension
        names, e.g. ``{"drift": ["time"]}``. Sites listed here share the tree-wide
        ``time`` coordinate; unlisted sites keep ArviZ's auto-named dims. This is
        an explicit opt-in on purpose: inferring time-indexed sites from trace
        shapes is fragile (a coincidental ``n_params == n_time`` would misattribute
        the axis). Each value, like ``covariate_dims`` and ``obs_dims``, is any
        ordered one-dimensional collection of ``str`` (a list, a tuple, a NumPy
        array, a pandas index).
    covariate_dims
        Optional dimension names for the stored covariates, one per axis, as
        any ordered one-dimensional collection of ``str``; defaults to the 2-D
        ``("time", "covariate_dim")`` layout. Use this when
        ``covariates`` carries extra batch axes, e.g. a panel tensor shaped
        ``(channel, time, series)`` with ``covariate_dims=["channel", "time",
        "series"]``. The time axis is always ``-2`` (the package-wide
        convention), so its entry should be named ``"time"`` to share the
        tree-wide time coordinate.
    obs_dims
        Optional dimension names for the ``obs`` variables of
        ``observed_data``, ``posterior_predictive`` and ``predictions``, one per
        ``data`` axis, as any ordered one-dimensional collection of ``str``.
        Defaults to ``("time", "obs_dim")`` for 2-D ``data`` and
        names the leading batch axes of a panel ``obs_batch_0``,
        ``obs_batch_1``, ..., e.g. ``("obs_batch_0", "time", "obs_dim")`` for
        ``(batch, time, obs)`` data. Give a batch axis the name of the
        matching ``covariate_dims`` entry so the groups share it, e.g.
        ``obs_dims=["origin", "time", "destin"]`` with
        ``covariate_dims=["origin", "time", "covariate_dim"]``; ``coords``
        labels and ``posterior_dims`` entries refer to the same names. Axis
        ``-2`` must be named ``"time"`` (it carries the tree-wide time
        coordinate), the names must be distinct, and ``"chain"`` and
        ``"draw"`` are reserved for the sample dims.
    strict
        Whether a latent site of the model that ``posterior`` holds no key for
        raises ``ValueError`` instead of warning. It is passed to the two
        predictive drivers this function runs, so ``strict=True`` raises from
        the first driver that finds a missing site: a site that only the
        `~~numpyro_forecast.predictive.forecast()` call samples (a
        hand-written horizon site without the ``"_future"`` suffix) raises
        after the in-sample draws. A model with a second likelihood site
        other than ``"obs"`` that takes its observations from ``data`` cannot
        use ``strict=True``, because the in-sample call gets no data (see
        `~~numpyro_forecast.predictive.predict_in_sample()`). Both drivers
        report the same text from the same caller line, so one export warns
        once under Python's default filter.

    Returns
    -------
    xarray.DataTree
        A tree with ``posterior`` (``(chain, draw, ...)``, split per
        ``num_chains``), ``posterior_predictive`` (in-sample ``obs``),
        ``observed_data``, and ``constant_data`` groups. When ``covariates``
        extends beyond ``data``, also ``predictions`` and
        ``predictions_constant_data`` groups (sharing the same ``num_chains``
        split). The ``obs`` variable has dims ``obs_dims`` in
        ``observed_data`` and ``(chain, draw, *obs_dims)`` in
        ``posterior_predictive`` and ``predictions``.

    Raises
    ------
    ValueError
        If ``data`` or ``covariates`` has fewer than two axes (time must be at
        axis ``-2``), if ``data`` has no time steps, if ``covariates`` is
        shorter than ``data`` along the time axis, if ``posterior`` is empty,
        a ``posterior`` leaf has no sample axis, the shared sample axis has no
        draws, or the leaves disagree on the sample-axis length, if a
        forecast-horizon key of ``posterior`` (one that ends in ``"_future"``
        or contains ``"_future_"``, or ``"forecast"``) has a non-empty leaf, if
        ``"obs"`` is the only key of ``posterior``, if
        a ``posterior`` key contains ``"/"`` (a site scoped with the default
        divider of `numpyro.handlers.scope`; an empty forecast-horizon key
        counts, because the export keeps it as a variable; see ``posterior``
        above), if a ``posterior`` key that matches no site of the model names
        a latent site that has no key (a half-applied divider rename, or a
        `~~numpyro_forecast.reparam.time_reparam()` or ``LocScaleReparam``
        key with a model without that reparam; see ``posterior`` above), if
        ``time_coord`` or a ``coords`` value is not a one-dimensional
        collection of labels (a set, a dict, a scalar, a 2-D array, ragged
        input) or is a ``pd.MultiIndex``, if ``time_coord`` mixes time zones
        (or aware and naive times), if ``obs_dims``, ``covariate_dims`` or a
        ``posterior_dims`` value is not an ordered one-dimensional collection
        (a set, a dict, a single ``str``), if ``time_coord`` is given but its
        length does not match the in-sample window plus the forecast horizon,
        if ``time_coord`` and a ``time`` entry of ``coords`` are both given,
        if ``coords["time"]`` does not have one label per ``data`` row, if
        ``coords["time"]`` is non-integer while ``covariates`` extends beyond
        ``data`` and ``time_coord`` is omitted,
        if ``num_chains`` is not a positive integer (``bool`` included), if
        ``posterior``'s sample count is not evenly divisible by
        ``num_chains``, if a ``posterior`` value of an
        `~~numpyro_forecast.models.innovations()` site does not have one step
        per ``data`` row (a posterior drawn for a different training length),
        or if the in-sample draws do not have one time step per ``data`` row or
        the forecast draws one per ``covariates`` row past ``data`` (see
        `~~numpyro_forecast.predictive.predict_in_sample()` and
        `~~numpyro_forecast.predictive.forecast()`), or, with ``strict=True``,
        if a latent ``sample`` site of the model has no ``posterior`` key or a
        ``numpyro.param`` site keeps its initial value (the
        text of the ``UserWarning`` below). Also if ``obs_dims`` does
        not name every ``data`` axis, does not name axis ``-2`` ``"time"``,
        repeats a name or uses ``"chain"`` or ``"draw"``, if the in-sample
        or forecast draws do not have one axis per ``obs_dims`` name (the
        model's ``obs`` site must have the layout of ``data``), or if an
        in-sample draw does not have the shape of ``data`` (a predictor shared
        by the series of ``data`` without a series plate draws one column).
    TypeError
        If a name in ``obs_dims``, ``covariate_dims`` or a ``posterior_dims``
        value is not a ``str``.
    CovariateDimsError
        If ``covariate_dims`` does not name every ``covariates`` axis.
    HostMemoryKindError
        If ``device="pinned_host"`` is requested on a device that
        exposes no host memory kind (see
        `~~numpyro_forecast.offload._host_memory_kind()`).
    DevicePlatformError
        If ``device`` names a platform whose backend is not
        initialized (see `~~numpyro_forecast.offload.resolve_device()`).

    Warns
    -----
    UserWarning
        If ``device="cpu"`` is requested and the JAX CPU backend is
        not initialized, so the predictive draws take the NumPy path of
        ``"host"`` instead (once per call).
    MissingPosteriorSiteWarning
        If a latent ``sample`` site of the model has no ``posterior`` key
        (``strict=True`` raises ``ValueError`` with the same text instead), so
        the site is drawn from its prior instead of from the fit. Also if a
        ``numpyro.param`` site of the model keeps its initial value. A partial
        posterior warns on purpose: the in-sample draws of a posterior with
        only the global sites take the latent path from the prior, and a
        filter on this category silences the warning around the export (see
        `~~numpyro_forecast.predictive.forecast()`). A hand-written horizon
        sample site stays out of the check only when its name carries the
        ``"_future"`` suffix, and a second likelihood site other than
        ``"obs"`` that takes its observations from ``data`` is reported
        because `~~numpyro_forecast.predictive.predict_in_sample()` calls the
        model without data.

    Notes
    -----
    When a forecast horizon is present, ``rng_key`` is split internally into a
    predictive subkey and a forecast subkey, so passing the same key twice
    never correlates the two sample sets. When there is no horizon, ``rng_key``
    is used unsplit for the in-sample predictive draw. ``batch_size``
    is the built-in route to memory-bounded predictive sampling; for fully
    manual control over the forecast draws, build the in-sample tree with
    matching-length covariates and attach the horizon with
    `add_forecast_groups()`.
    """
    require_covariates_cover_data(data, covariates)
    cov_dims = _resolve_covariate_dims(
        covariates,
        None if covariate_dims is None else _dimension_names("covariate_dims", covariate_dims),
    )
    resolved_obs_dims = _resolve_obs_dims(
        data.ndim, None if obs_dims is None else _dimension_names("obs_dims", obs_dims)
    )
    posterior_dim_names = (
        None
        if posterior_dims is None
        else {
            site: _dimension_names(f"posterior_dims[{site!r}]", names)
            for site, names in posterior_dims.items()
        }
    )
    n_time = data.shape[-2]
    horizon = covariates.shape[-2] - n_time

    if horizon > 0:
        key_pred, key_forecast = random.split(rng_key, 2)
    else:
        key_pred, key_forecast = rng_key, None

    user_coords = _normalize_coords(coords)
    user_time = user_coords.get(Dim.TIME)
    user_time_name = f"coords[{Dim.TIME!r}]"
    full_time_coord = (
        f"pass time_coord with one label per covariates row ({n_time + horizon}: {n_time} "
        f"in-sample plus {horizon} forecast) instead of {user_time_name}"
    )
    if time_coord is not None:
        if user_time is not None:
            msg = (
                f"{user_time_name} and time_coord both label the time axis; pass only one "
                "of them (time_coord when it must also label the forecast steps)"
            )
            raise ValueError(msg)
        time_values = _coordinate_values("time_coord", time_coord)
        _time_label_type("time_coord", time_values)
        expected = n_time + horizon
        if time_values.shape[0] != expected:
            msg = (
                f"time_coord has length {time_values.shape[0]} but must cover "
                f"{expected} steps ({n_time} in-sample plus {horizon} forecast)"
            )
            raise ValueError(msg)
        time = time_values[:n_time]
        future_time = time_values[n_time:]
    else:
        time = np.arange(n_time)
        future_time = np.arange(n_time, n_time + horizon)
        if user_time is not None:
            if user_time.shape[0] != n_time:
                msg = (
                    f"{user_time_name} has length {user_time.shape[0]} but must cover the "
                    f"{n_time} in-sample steps"
                )
                if horizon > 0:
                    msg += f"; to label the {horizon} forecast steps too, {full_time_coord}"
                raise ValueError(msg)
            if horizon > 0:
                future_time = _continue_time(user_time_name, user_time, horizon, full_time_coord)
    merged_arg = cast("dict[Any, Any]", _merge_coords(time, user_coords))

    require_sample_axis(posterior)
    require_no_horizon_sites(posterior)
    posterior = drop_obs_site(posterior)
    # Before the host transfer and the predictive draws: xarray would raise only
    # when the groups are assembled at the end (issue #238). After
    # require_no_horizon_sites, so a horizon key with values gets its own
    # message; an empty horizon key with "/" is still rejected, because the
    # export keeps it as a variable.
    _require_no_slash_in_site_names(posterior)
    covariates_insample = covariates[..., :n_time, :]
    # Trace the in-sample model call of predict_in_sample abstractly, with the posterior
    # substituted as Predictive does: a key that names a site the model has under another
    # name would leave that site prior-drawn.
    _require_posterior_names_match_sites(key_pred, model, posterior, covariates_insample)
    posterior_reshaped = {
        name: _reshape_chains(cast("Array | np.ndarray", value), num_chains)
        for name, value in posterior.items()
    }
    posterior_ds = arviz_base.dict_to_dataset(
        posterior_reshaped,
        sample_dims=list(SAMPLE_DIMS),
        dims=cast("dict[Any, Any] | None", posterior_dim_names),
        coords=merged_arg,
    )

    # Resolve once so the two predictive drivers share one placement (and an
    # unmet explicit "cpu" request warns once per export).
    resolved_device = resolve_device(device)
    predictive = predict_in_sample(
        key_pred,
        model,
        posterior,
        covariates_insample,
        batch_size=batch_size,
        device=resolved_device,
        strict=strict,
    )
    _require_in_sample_draws_like_data(predictive, data)
    pp_ds = arviz_base.dict_to_dataset(
        {Var.OBS: _reshape_chains(predictive, num_chains)},
        sample_dims=list(SAMPLE_DIMS),
        dims={Var.OBS: resolved_obs_dims},
        coords=merged_arg,
    )

    observed_ds = arviz_base.dict_to_dataset(
        {Var.OBS: np.asarray(data)},
        sample_dims=[],
        dims={Var.OBS: resolved_obs_dims},
        coords=merged_arg,
    )
    constant_ds = arviz_base.dict_to_dataset(
        {Var.COVARIATES: np.asarray(covariates_insample)},
        sample_dims=[],
        dims={Var.COVARIATES: cov_dims},
        coords=merged_arg,
    )

    groups: dict[str, Any] = {
        Group.POSTERIOR: posterior_ds,
        Group.POSTERIOR_PREDICTIVE: pp_ds,
        Group.OBSERVED_DATA: observed_ds,
        Group.CONSTANT_DATA: constant_ds,
    }
    if key_forecast is not None:
        forecast_samples = forecast(
            key_forecast,
            model,
            posterior,
            data,
            covariates,
            batch_size=batch_size,
            device=resolved_device,
            strict=strict,
        )
        _require_draws_match_obs_dims("the forecast draws", forecast_samples, resolved_obs_dims)
        predictions_ds, predictions_constant_ds = _forecast_group_datasets(
            _reshape_chains(forecast_samples, num_chains),
            covariates[..., n_time:, :],
            future_time,
            obs_dims=resolved_obs_dims,
            obs_coords=user_coords,
            covariate_coords=user_coords,
            covariate_dims=cov_dims,
        )
        groups[Group.PREDICTIONS] = predictions_ds
        groups[Group.PREDICTIONS_CONSTANT_DATA] = predictions_constant_ds

    tree = xarray.DataTree.from_dict(groups)
    tree.attrs.update(
        {
            "inference_library": "numpyro",
            "creation_library": "numpyro_forecast",
            "sample_dims": list(SAMPLE_DIMS),
        }
    )
    return tree


def add_forecast_groups(
    tree: "xarray.DataTree",
    forecast_samples: Num[ArrayLike, " sample *batch future obs"],
    covariates_future: Array,
    *,
    time_coord: Collection[Any] | None = None,
    covariate_dims: Collection[str] | None = None,
) -> "xarray.DataTree":
    """Attach out-of-sample forecast groups to a copy of ``tree``.

    Adds a ``predictions`` group (the forecast ``obs`` draws) and a
    ``predictions_constant_data`` group (the future covariates). The forecast
    ``time`` coordinate continues the in-sample one: integer continuation by
    default, or explicit values via ``time_coord``. This is the step-by-step
    route for draws you produced yourself; `to_datatree()` attaches the same
    groups automatically when its ``covariates`` extend beyond ``data``. Both
    routes give the forecast groups the ``(chain, draw)`` layout of the
    posterior and the dimension names and labels of the in-sample ``obs`` and
    covariates on every non-time axis, so xarray aligns the forecast with the
    rest of the tree draw by draw and label by label.

    Parameters
    ----------
    tree
        A tree from `to_datatree()`. The forecast continues its
        ``observed_data`` time coordinate, takes the ``(chain, draw)`` layout
        and labels of its ``posterior`` group, and copies the labels of the
        non-time axes of ``observed_data["obs"]`` and
        ``constant_data["covariates"]`` to the same axes of ``predictions`` and
        ``predictions_constant_data``.
    forecast_samples
        Forecast draws shaped ``(num_samples, *batch, future, obs)`` from
        `~~numpyro_forecast.predictive.forecast()`, with the layout of the
        tree's in-sample ``obs``, one per draw of the tree's ``posterior``
        group as it is now, in the order of
        ``tree["posterior"].stack(sample=("chain", "draw"))`` (for a tree
        straight from `to_datatree()`, the order of the flattened posterior it
        was built from). They are split into the ``(chain, draw)`` layout of
        that group; a group without a ``chain`` dimension (for example after
        ``tree.isel(chain=0)``) counts as one chain. A tree with no
        ``posterior`` group uses its ``posterior_predictive`` group instead,
        and a tree with neither gets one pseudo-chain. The ``predictions``
        ``obs`` takes the dimension names and the non-time coordinate labels
        of the tree's ``observed_data["obs"]`` (set by
        ``to_datatree(obs_dims=..., coords=...)``), so each non-time axis must
        have the size of the stored one. If the tree's stored ``obs`` is
        missing or has no ``time`` axis at ``-2`` (an ``observed_data``
        squeezed to one series), it takes the default names of
        `to_datatree()` and no labels instead.
    covariates_future
        Future covariates shaped ``(future, covariate_dim)``, or any layout
        with time at axis ``-2`` when ``covariate_dims`` names the axes, with
        one time step per forecast step.
    time_coord
        Optional explicit forecast time coordinate; defaults to integer
        continuation of the in-sample time. Required when the in-sample time
        coordinate is non-integer (e.g. datetime64): auto-continuing would have
        to guess the frequency, so explicit values are demanded instead. Any
        one-dimensional collection is accepted (a list, a NumPy array,
        a pandas index) and stored as ``np.asarray(time_coord)``. A
        timezone-aware ``pd.DatetimeIndex`` keeps its zone, as an object array
        of aware timestamps that xarray does not treat as a datetime. The
        forecast times must be of the same type as the in-sample ones
        (numbers, ``datetime64``, or aware times in the same zone); see
        ``time_coord`` of `to_datatree()` for the costs and the alternatives.
    covariate_dims
        Optional dimension names for ``covariates_future``, one per axis, as
        any ordered one-dimensional collection of ``str`` (a list, a tuple, a
        NumPy array, a pandas index). When omitted, the names are inherited
        from the tree's ``constant_data["covariates"]`` variable (falling back to
        ``("time", "covariate_dim")`` if the tree carries no stored
        covariates), so the forecast covariates always share the in-sample
        axis names. When given explicitly, the names must match the stored
        ones. The future covariates also take the non-time coordinate labels
        of the stored covariates. See `to_datatree()`.

    Returns
    -------
    xarray.DataTree
        A new tree with the ``predictions`` and ``predictions_constant_data``
        groups added.

    Raises
    ------
    ValueError
        If ``forecast_samples`` does not have one draw per draw of the tree's
        posterior (to attach fewer draws, subset the tree first, for example
        with ``tree.isel(draw=...)``), if it does not have one axis per
        inherited ``obs`` dimension name after the sample axis, if a non-time
        axis of ``forecast_samples`` or ``covariates_future`` differs in size
        from the same axis of the tree's in-sample ``obs`` or covariates, if
        ``covariates_future`` does not have one time step per forecast step,
        if ``time_coord`` is not a one-dimensional collection of labels (a
        set, a dict, a scalar, a 2-D array, ragged input) or is a
        ``pd.MultiIndex``, if it mixes time zones, if its time type (numbers,
        ``datetime64``, aware times and their zone) differs from that of the
        in-sample time coordinate, if ``covariate_dims`` is not an ordered
        one-dimensional collection (a set, a dict, a single ``str``), if
        ``time_coord`` is given but its length differs from the forecast
        horizon, or if it is omitted while the in-sample time coordinate is
        non-integer.
    TypeError
        If a name in ``covariate_dims`` is not a ``str``.
    CovariateDimsError
        If the resolved ``covariate_dims`` (explicit or inherited) do not name
        every ``covariates_future`` axis, or if explicit names disagree with
        the dimension names already stored on the tree's
        ``constant_data["covariates"]``.
    """
    explicit_dims = (
        None if covariate_dims is None else _dimension_names("covariate_dims", covariate_dims)
    )
    reconciled_dims, covariate_coords = _reconcile_tree_covariate_layout(
        tree, covariates_future, explicit_dims
    )
    resolved_covariate_dims = _resolve_covariate_dims(covariates_future, reconciled_dims)
    in_time = np.asarray(tree[Group.OBSERVED_DATA].coords[Dim.TIME].values)
    forecast_samples_arr = np.asarray(forecast_samples)
    covariates_future_arr = np.asarray(covariates_future)
    obs_dims, obs_coords = _tree_obs_layout(tree, forecast_samples_arr.ndim - 1)
    _require_draws_match_obs_dims("forecast_samples", forecast_samples_arr, obs_dims)
    _require_in_sample_sizes(
        "forecast_samples",
        "observed_data obs",
        obs_dims,
        forecast_samples_arr.shape[1:],
        obs_coords,
    )
    _require_in_sample_sizes(
        "covariates_future",
        "constant_data covariates",
        resolved_covariate_dims,
        covariates_future_arr.shape,
        covariate_coords,
    )
    future_len = forecast_samples_arr.shape[-2]
    if covariates_future_arr.shape[-2] != future_len:
        msg = (
            f"covariates_future has length {covariates_future_arr.shape[-2]} along the time "
            f"axis (-2) but forecast_samples has length {future_len} along it; pass the "
            "covariate rows of the forecast horizon only, e.g. covariates[..., n_time:, :]"
        )
        raise ValueError(msg)
    if time_coord is not None:
        future_time = _coordinate_values("time_coord", time_coord)
        if future_time.shape[0] != future_len:
            msg = (
                f"time_coord has length {future_time.shape[0]} but "
                f"forecast_samples spans {future_len} future steps"
            )
            raise ValueError(msg)
        future_type = _time_label_type("time_coord", future_time)
        in_type = _time_label_type("the in-sample time coordinate", in_time)
        if future_type != in_type:
            msg = (
                f"time_coord holds {future_type} times (dtype {future_time.dtype}) but the "
                f"in-sample time coordinate holds {in_type} times (dtype {in_time.dtype}); "
                "pass forecast times of the same type and time zone"
            )
            raise ValueError(msg)
    else:
        future_time = _continue_time(
            "the in-sample time coordinate",
            in_time,
            future_len,
            "pass explicit time_coord for the forecast horizon",
        )
    num_chains, sample_labels = _tree_sample_layout(tree, forecast_samples_arr.shape[0])
    predictions_ds, predictions_constant_ds = _forecast_group_datasets(
        _reshape_chains(forecast_samples_arr, num_chains),
        covariates_future,
        future_time,
        obs_dims=obs_dims,
        obs_coords={**sample_labels, **obs_coords},
        covariate_coords=covariate_coords,
        covariate_dims=resolved_covariate_dims,
    )

    groups: dict[str, Any] = {name: node.dataset for name, node in tree.children.items()}
    groups[Group.PREDICTIONS] = predictions_ds
    groups[Group.PREDICTIONS_CONSTANT_DATA] = predictions_constant_ds
    new_tree = xarray.DataTree.from_dict(groups)
    new_tree.attrs.update(dict(tree.attrs))
    return new_tree


def predictions_to_datatree(
    predictions: Real[ArrayLike, " sample time series"],
    x: Num[ArrayLike, " time"],
    series: Collection[Any],
    *,
    group: str = Group.POSTERIOR_PREDICTIVE,
    observed: Real[ArrayLike, " time series"] | None = None,
) -> "xarray.DataTree":
    """Pack prediction draws into a DataTree laid out for per-series ``plot_lm`` faceting.

    The array-level counterpart of `to_datatree()`: instead of a fit, it takes
    prediction draws from **any** predictive group (prior predictive, posterior
    predictive, or forecasts), possibly already transformed (rescaled to original
    units, clipped at zero, subset to a few series). The draws get a single
    pseudo-chain, and ``constant_data`` carries the independent variable ``"t"``
    broadcast to ``(time, series)`` so that
    ``arviz.plot_lm(tree, y="obs", x="t", plot_dim="time", ...)`` facets one panel
    per series; band artists are then reachable via ``pc.viz["ci_band"]["t"]`` and
    axes via ``pc.get_target("t", {"series": label})``.

    ``plot_lm`` requires an ``observed_data`` group even when the observation
    scatter is disabled, so when ``observed`` is ``None`` a zeros placeholder is
    stored; it is never drawn under ``visuals={"observed_scatter": False}``.

    Parameters
    ----------
    predictions
        Prediction draws with the sample axis first, shape ``(sample, time, series)``.
        Integer or floating; the integer draws of a count model are stored as
        they are, keeping their dtype (``plot_lm`` draws them unchanged).
    x
        Independent-variable values, shape ``(time,)``. Must be numeric:
        ``plot_lm`` cannot draw ``datetime64`` values (it concatenates ``x`` with
        the predictions internally), so pass
        `matplotlib.dates.date2num()` floats and re-format the tick labels
        with `matplotlib.dates.ConciseDateFormatter`.
    series
        One label per series, defining the ``series`` coordinate. Any
        one-dimensional collection is accepted (a list, a NumPy
        array, a pandas index) and stored as ``np.asarray(series)``.
    group
        Predictive group to store the draws under, ``"posterior_predictive"`` by
        default (also ``"prior_predictive"`` or ``"predictions"``). ``"observed_data"`` and
        ``"constant_data"`` are reserved: the function always writes those two
        groups. The name must be a direct child of the tree: not empty, without
        ``"/"``, and not ``"."`` or ``".."``.
    observed
        Optional observations, shape ``(time, series)``, stored in
        ``observed_data``; when ``None`` a zeros placeholder is stored instead.
        Integer or floating, stored with its own dtype, so the integer
        observations of a count model need no cast.

    Returns
    -------
    xarray.DataTree
        A tree with the ``group``, ``observed_data``, and ``constant_data``
        groups; ``obs`` has dims ``(chain, draw, time, series)`` and ``t`` has
        dims ``(time, series)``.

    Raises
    ------
    ValueError
        If ``group`` is ``"observed_data"`` or ``"constant_data"`` (reserved
        names), if ``group`` is empty, contains ``"/"``, or is ``"."`` or
        ``".."`` (the draws would not be stored in a direct child named
        ``group``), if ``series`` is not a one-dimensional collection of labels
        (a set, a dict, a scalar, a 2-D array, ragged input) or is a
        ``pd.MultiIndex``, or if ``series`` does not have one label per
        series in ``predictions``.
    """
    if group in RESERVED_PREDICTION_GROUPS:
        msg = (
            f"group={group!r} is reserved: predictions_to_datatree() always writes the "
            "'observed_data' and 'constant_data' groups. Store the draws under another "
            "name, for example 'posterior_predictive', 'prior_predictive' or 'predictions'"
        )
        raise ValueError(msg)
    if group in {"", ".", ".."} or "/" in group:
        msg = (
            "group must be a non-empty direct-child name without '/' and cannot be '.' or '..'; "
            f"got {group!r}"
        )
        raise ValueError(msg)
    preds = np.asarray(predictions)[None]
    series_values = _coordinate_values("series", series)
    if series_values.shape[0] != preds.shape[-1]:
        msg = (
            f"series has length {series_values.shape[0]} but predictions carry "
            f"{preds.shape[-1]} series"
        )
        raise ValueError(msg)
    x_values = np.asarray(x)
    x_grid = np.broadcast_to(x_values[:, None], preds.shape[2:])
    coords = cast("dict[Any, Any]", {Dim.TIME: x_values, "series": series_values})
    predictive_ds = arviz_base.dict_to_dataset(
        {Var.OBS: preds},
        sample_dims=list(SAMPLE_DIMS),
        dims={Var.OBS: [Dim.TIME, "series"]},
        coords=coords,
    )
    observed_values = np.zeros(preds.shape[2:]) if observed is None else np.asarray(observed)
    observed_ds = arviz_base.dict_to_dataset(
        {Var.OBS: observed_values},
        sample_dims=[],
        dims={Var.OBS: [Dim.TIME, "series"]},
        coords=coords,
    )
    constant_ds = arviz_base.dict_to_dataset(
        {"t": x_grid},
        sample_dims=[],
        dims={"t": [Dim.TIME, "series"]},
        coords=coords,
    )
    tree = xarray.DataTree.from_dict(
        {group: predictive_ds, Group.OBSERVED_DATA: observed_ds, Group.CONSTANT_DATA: constant_ds}
    )
    tree.attrs.update({"creation_library": "numpyro_forecast", "sample_dims": list(SAMPLE_DIMS)})
    return tree
