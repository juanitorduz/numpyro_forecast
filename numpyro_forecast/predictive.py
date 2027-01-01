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
"""Producing draws: posterior sampling from a fitted guide and predictive sampling.

`draw_posterior()` draws posterior samples of the latent sites from a fitted
variational guide (an `numpyro.infer.autoguide.AutoGuide`) and its learned
parameters, as returned by ``AutoGuide``/``SVI.run`` (``guide``/``state.params``).
It is guide-only on purpose: MCMC users already hold their posterior samples via
``mcmc.get_samples()``, and hand-written-guide users draw with a single
``numpyro.infer.Predictive(guide, params=params, num_samples=n)(rng_key,
covariates, data)`` call; neither needs this function.

`forecast()` samples forecasts over the horizon from posterior draws, and
`predict_in_sample()` samples the in-sample posterior predictive of the
``obs`` site. Each call jit-compiles a ``Predictive`` wrapper of the model once
(`_compiled_predictive()`) and drives it through the shared chunking driver
``_chunked_draws``, which caps peak memory while reusing that one program for
every chunk. Nothing is cached across calls: like ``numpyro.infer.Predictive``,
a driver call sees the model as it is at call time (including the globals,
closure cells and attributes it reads), and the model need not be hashable.
With ``device`` set (e.g. ``"host"``: pageable host memory, as jax Arrays on
the CPU backend device or as NumPy arrays when that backend is not
initialized), every chunk is moved off the accelerator before the next one is
drawn, so accelerator memory is bounded by a single chunk instead of the full
draw array. The ``device`` contract is documented once, on
`draw_posterior()`; the predictive drivers share it.

`forecast_log_density()` scores realized values in place of drawing them: it
returns the log density of each cell of the horizon under the forecast
distribution of each posterior draw, through the same chunking driver.
"""

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, cast, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
from jax import random
from jax.scipy.special import logsumexp
from jax.tree_util import tree_map
from jax.typing import ArrayLike
from jaxtyping import Float, Num, PyTree, Shaped
from numpyro.handlers import seed, substitute, trace
from numpyro.infer import Predictive
from numpyro.infer.autoguide import AutoDelta, AutoGuide

from numpyro_forecast.names import Site, future_site
from numpyro_forecast.offload import (
    ResolvedDevice,
    chunk_indices,
    draw_chunked,
    float_view,
    leaf_view,
    oom_advice,
    resolve_device,
    stitch_chunks,
    transfer,
)
from numpyro_forecast.surgery import cell_log_prob
from numpyro_forecast.typing import Array, ForecastModel, LogPredictiveDensity
from numpyro_forecast.validation import (
    drop_empty_horizon_sites,
    drop_obs_site,
    report_missing_posterior_sites,
    require_covariates_extend_data,
    require_density_site,
    require_positive_num_samples,
    require_sample_axis,
    require_time_axis,
    trace_model_sites,
)


def _ensure_sample_axis_for_delta(samples: dict[str, Array], num_samples: int) -> dict[str, Array]:
    """Tile ``AutoDelta`` point estimates to a leading sample axis.

    Called only when the guide is an ``AutoDelta`` (guide-type dispatch, never
    shape inspection): every leaf is broadcast to ``(num_samples, *leaf.shape)``
    unconditionally. For all other Auto guides ``sample_posterior`` already
    returns the axis and this is never invoked.

    Parameters
    ----------
    samples
        The MAP point estimate, one leaf per latent site.
    num_samples
        The leading sample-axis size to tile to.

    Returns
    -------
    dict[str, Array]
        Each leaf broadcast to ``(num_samples, *leaf.shape)``.
    """
    return {
        name: jnp.broadcast_to(leaf, (num_samples, *jnp.shape(leaf)))
        for name, leaf in samples.items()
    }


def _index_tree[Leaf: Array | np.ndarray](
    tree: Mapping[str, Leaf], index: Array | slice
) -> dict[str, Leaf]:
    """Index every leaf of a posterior-sample pytree along its sample axis."""
    return tree_map(lambda leaf: leaf[index], tree)


def _sample_posterior(
    rng_key: Array,
    params: dict[str, PyTree[Array]],
    *,
    guide: AutoGuide,
    sample_shape: tuple[int, ...],
) -> dict[str, Array]:
    """Sample ``guide`` with the ``numpyro.param`` sites of the model set from ``params``.

    Without the ``substitute`` handler, ``AutoNormal`` computes the
    deterministic sites at the initial values of these parameters, and the
    ``AutoContinuous`` guides apply the constraint of a parameter to its
    constrained value (issue #405). The parameters of the guide are not set:
    ``AutoLaplaceApproximation`` differentiates through them.

    Parameters
    ----------
    rng_key
        PRNG key.
    params
        The learned parameters of the model and the guide.
    guide
        The fitted autoguide.
    sample_shape
        The shape of the sample axes.

    Returns
    -------
    dict[str, Array]
        The draws of ``guide.sample_posterior``.
    """
    # The trace is None until the guide has run, and the guide reports that itself.
    model_trace = guide.prototype_trace or {}
    model_params = {
        name: value
        for name, value in params.items()
        if model_trace.get(name, {}).get("type") == "param"
    }
    with substitute(data=model_params):
        return guide.sample_posterior(rng_key, params, sample_shape=sample_shape)


def _jitted_sample_posterior(guide: AutoGuide) -> Callable[..., dict[str, Array]]:
    """Return a freshly jitted ``sample_posterior`` of ``guide`` with static ``sample_shape``.

    Eagerly, ``sample_posterior`` materializes every latent and deterministic
    site (and their intermediates) at full sample size with no buffer planning,
    which is what blows accelerator memory on wide panels. Under ``jax.jit``
    XLA schedules and reuses those buffers. `draw_posterior()` builds it once
    per call and reuses it for every chunk, so a call compiles a single
    program whatever the number of chunks.

    Like the predictive drivers (`_compiled_predictive()`), nothing is cached
    across calls. An ``AutoContinuous`` guide such as ``AutoNormal`` re-runs the
    model through ``Predictive`` inside ``sample_posterior`` to recompute its
    deterministic sites (for example the ``<name>`` site of a
    `~~numpyro_forecast.reparam.time_reparam()` model), so a program cached on
    the guide would replay the first trace of the model and return stale
    deterministic draws after a global, closure value or attribute the model
    reads changes (issue #167). The guide also need not be hashable.

    Parameters
    ----------
    guide
        The fitted autoguide whose ``sample_posterior`` is wrapped
        (`_sample_posterior()`).

    Returns
    -------
    Callable[..., dict[str, Array]]
        The jitted ``sample_posterior``; call it exactly like the eager bound
        method (``sample_shape`` must be passed by keyword).
    """
    return jax.jit(partial(_sample_posterior, guide=guide), static_argnames=("sample_shape",))


def draw_posterior(
    rng_key: Array,
    guide: AutoGuide,
    params: dict[str, PyTree[Array]],
    num_samples: int,
    *,
    batch_size: int | None = None,
    device: jax.Device | str | None = None,
) -> dict[str, Array | np.ndarray]:
    """Draw ``num_samples`` posterior samples of the latent sites from a fitted guide.

    The returned dict has the sample axis leading and is ready to pass to
    `forecast()` or NumPyro's ``Predictive``.
    An ``AutoDelta`` guide is a MAP point estimate: its latent MAP point is read and
    tiled to ``num_samples`` (`_ensure_sample_axis_for_delta()`), since it carries
    no posterior spread of its own. Every other ``AutoGuide`` is sampled through a
    jitted ``sample_posterior`` (`_jitted_sample_posterior()`) that the call
    compiles once and shares across its chunks; nothing is cached across calls,
    so the draws (deterministic sites included) reflect the model as it is at
    call time. A deterministic site that reads a ``numpyro.param`` site of the
    model is computed with the value of that parameter in ``params``.

    Parameters
    ----------
    rng_key
        PRNG key.
    guide
        The fitted variational guide, e.g. the ``AutoGuide`` instance passed to
        ``SVI``.
    params
        The learned variational parameters, e.g. the trained parameters from
        ``svi.run``'s result. A value may be any pytree of arrays, not only
        an array: the flow weights of ``AutoIAFNormal`` and ``AutoBNAFNormal``
        are lists of per-layer tuples of arrays, with an empty tuple for each
        parameter-free layer. ``params`` only reaches the guide's posterior
        summary or sampler; ``device`` and ``batch_size`` act on the draws.
    num_samples
        Number of posterior draws.
    batch_size
        Optional chunk size for the drawing itself. Sampling a variational
        posterior materializes every latent and deterministic site for all
        draws at once, which on a wide panel is the largest allocation of the
        whole workflow. With ``batch_size`` set (strictly below
        ``num_samples``), the draws are sampled in chunks of exactly this many
        samples, each chunk is moved per ``device`` before the next is drawn,
        and the final chunk's overdraw is discarded, so accelerator memory is
        bounded by one chunk. Chunking changes the PRNG stream layout: draws
        are reproducible per ``(rng_key, batch_size)``.
    device
        Where each chunk of draws is moved as soon as it is drawn. ``"host"``
        keeps every leaf in pageable host memory, so nothing of the result
        occupies accelerator memory: with the JAX CPU backend initialized it
        commits each leaf to ``jax.devices("cpu")[0]`` and returns committed
        `jax.Array` leaves (``np.asarray`` on one is a zero-copy view);
        without it (for example after ``numpyro.set_platform("cuda")``, or a
        ``JAX_PLATFORMS`` preset) it copies each chunk with
        `jax.device_get()` and returns NumPy arrays, since a CUDA client
        offers no pageable ``jax.Array`` container. It therefore needs no CPU
        backend and never pins memory. ``"numpy"`` forces the NumPy path;
        ``"pinned_host"`` commits to the accelerator's pinned host memory kind
        instead, a pool capped by ``XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB`` (64 GB
        by default on CUDA), so prefer ``"host"`` for large panels. A
        `jax.Device` or platform name like ``"cpu"`` commits the draws
        to that device (``"cpu"`` warns and takes the NumPy path when the CPU
        backend is missing). ``None`` keeps everything on the default device.
        ``device`` never changes the draw values. A host-committed jax result
        is not a drop-in replacement for a device array in your own ``jnp``
        code: mixed with an uncommitted array an op runs on the CPU and
        returns a CPU-committed array, mixed with an accelerator-committed
        array it raises, and a pinned array raises on any mix. Feed a host
        posterior (in either container) straight into
        `forecast()`,
        `predict_in_sample()`, or
        `~~numpyro_forecast.convert.to_datatree()` (all of which already
        accept it), or convert explicitly first with ``np.asarray(x)`` (stays
        on host) or ``jax.device_put(x, device)`` (moves it to an accelerator).

    Returns
    -------
    dict[str, Array | np.ndarray]
        Posterior samples of the latent sites, sample axis leading. With
        ``device="host"`` the leaves are committed to the CPU device, or NumPy
        arrays when no CPU backend is initialized.

    Raises
    ------
    ValueError
        If ``num_samples`` or ``batch_size`` is not positive.
    HostMemoryKindError
        If ``device="pinned_host"`` is requested on a device that exposes no
        host memory kind (see
        `~~numpyro_forecast.offload._host_memory_kind()`).
    DevicePlatformError
        If ``device`` names a platform whose backend is not initialized (see
        `~~numpyro_forecast.offload.resolve_device()`).

    Warns
    -----
    UserWarning
        If ``device="cpu"`` is requested and the JAX CPU backend is not
        initialized, so the draws take the NumPy path of ``"host"`` instead.

    Notes
    -----
    For an MCMC fit, use its samples directly (``mcmc.get_samples()``); this
    function draws afresh from a variational guide, and chunks drawn from
    independent subkeys remain valid i.i.d. posterior samples.
    For ``AutoDelta``, deterministic sites are left out of the result; `forecast()` and
    `predict_in_sample()` compute them internally from the latent sites, and
    ``numpyro.infer.Predictive(model, posterior, return_sites=[...])``, called with the
    arguments of the fit (the in-sample covariates and ``data``), returns them.
    ``AutoNormal`` computes a deterministic site that reads a ``numpyro.param``
    site of the model from the initial value of the parameter. The forecasts do
    not use these draws. To get them at the fitted value, call this function
    inside ``with numpyro.handlers.substitute(data={"level": params["level"]}):``
    for a parameter ``"level"``.
    """
    require_positive_num_samples(num_samples)
    is_delta = isinstance(guide, AutoDelta)
    sample = None if is_delta else _jitted_sample_posterior(guide)

    @no_type_check
    def draw_fn(key: Array, n: int) -> dict[str, Array]:
        if sample is None:
            point = guide.median(params)
            return _ensure_sample_axis_for_delta(point, n)
        return sample(key, params, sample_shape=(n,))

    return draw_chunked(
        rng_key,
        draw_fn,
        num_samples,
        batch_size=batch_size,
        device=device,
        stage="posterior drawing",
    )


def _sample_axis_size(posterior: Mapping[str, Array | np.ndarray]) -> int:
    """Validate and return the shared sample-axis length of a posterior.

    Parameters
    ----------
    posterior
        Posterior samples, sample axis leading (all leaves must agree on that
        axis).

    Returns
    -------
    int
        The sample-axis length shared by every leaf.

    Raises
    ------
    ValueError
        If ``posterior`` is empty, a leaf has no sample axis (a 0-d leaf), the
        shared sample axis has no draws, or the leaves disagree on the sample-axis
        length (the message names the offending sites).
    """
    if not posterior:
        msg = "posterior must be non-empty"
        raise ValueError(msg)
    require_sample_axis(posterior)
    sizes = {name: leaf.shape[0] for name, leaf in posterior.items()}
    distinct = set(sizes.values())
    if len(distinct) != 1:
        msg = f"posterior leaves disagree on the sample axis: {sizes}"
        raise ValueError(msg)
    size = distinct.pop()
    if size == 0:
        msg = "posterior leaves must contain at least one draw; got a sample axis of length 0"
        raise ValueError(msg)
    return size


def _chunked_draws(
    rng_key: Array,
    predict_fn: Callable[[Array, Mapping[str, Array | np.ndarray]], Array],
    posterior: Mapping[str, ArrayLike],
    batch_size: int | None,
    device: ResolvedDevice = None,
) -> Array | np.ndarray:
    """Run ``predict_fn`` over fixed-size posterior chunks and stitch the draws.

    Shared chunk driver for `forecast()` and `predict_in_sample()`.
    With ``batch_size`` ``None`` (or at least the sample count) ``predict_fn``
    is called once on the full posterior with ``rng_key`` itself. Otherwise the
    posterior is gathered into wrapped index blocks of exactly ``batch_size``
    rows (`chunk_indices()`) so every chunk shares one shape and the
    jitted ``predict_fn`` compiles exactly once; one subkey is split per chunk,
    and the wrapped draws are discarded by a final slice (skipped when the
    sample count is an exact multiple of ``batch_size``, since JAX slices copy
    and nothing wrapped). Every leaf of ``posterior`` is first normalized with
    `~~numpyro_forecast.offload.leaf_view()`, so a
    host-committed posterior (the output of a previous ``device="host"`` stage)
    is gathered on the host and only the chunk reaches the accelerator. When
    ``device`` is given, every chunk is moved there (`transfer()`) before
    the next one is drawn and the stitched result lives on ``device``, bounding
    accelerator memory by a single chunk; every host target (the CPU device,
    the ``"numpy"`` sentinel, and the ``"pinned_host"`` sentinel) stitches
    through NumPy so the result never touches an accelerator. ``device`` is the
    *resolved* value: the public drivers run ``"host"`` through
    `~~numpyro_forecast.offload.resolve_device()` first.

    Parameters
    ----------
    rng_key
        PRNG key; consumed directly when unchunked, split per chunk otherwise.
    predict_fn
        ``(rng_key, posterior) -> draws`` with the sample axis leading.
    posterior
        Posterior samples of the latent sites, sample axis leading.
    batch_size
        Optional chunk size (caps peak memory).
    device
        Optional resolved device (or the ``"numpy"``/``"pinned_host"``
        sentinel) each chunk and the stitched result are moved to.

    Returns
    -------
    Array | np.ndarray
        The stitched draws for the original sample count (committed to
        ``device`` when one is given; NumPy for ``"numpy"``).
    """
    # Before `leaf_view()`: a Python scalar leaf would fail its type check unnamed.
    require_sample_axis(posterior)
    staged = {
        name: leaf_view(cast("Array | np.ndarray", leaf)) for name, leaf in posterior.items()
    }
    num = _sample_axis_size(staged)
    if batch_size is None or batch_size >= num:
        with oom_advice("predictive sampling", batch_size):
            return transfer(predict_fn(rng_key, staged), device)
    indices = chunk_indices(num, batch_size)
    keys = random.split(rng_key, len(indices))
    with oom_advice("predictive sampling", batch_size):
        chunks = [
            transfer(predict_fn(keys[i], _index_tree(staged, idx)), device)
            for i, idx in enumerate(indices)
        ]
        return stitch_chunks(chunks, num, device)


def _compiled_predictive(
    model: ForecastModel, site: str, *, parallel: bool
) -> Callable[..., Array]:
    """Return a freshly jitted ``Predictive`` of ``model`` that returns the ``site`` draws.

    The returned callable takes ``(rng_key, posterior, *model_args)`` and returns
    ``Predictive(model, ...)(rng_key, *model_args)[site]``. `forecast()` and
    `predict_in_sample()` build it once per call and reuse it for every
    ``batch_size`` chunk, so a call compiles a single program whatever the
    number of chunks.

    ``model`` is closed over, not a static ``jax.jit`` argument: it is never
    hashed (any callable model works, for example a plain ``@dataclass`` with
    ``__call__``), and no compiled program outlives the driver call. A
    module-level jit with a static model would key its cache on the model
    object and replay the first trace, so a model that reads a global, a
    closure cell or a mutable attribute would silently return stale draws after
    that value changes (issue #167). The model arguments (``data``,
    ``covariates``) stay traced jit arguments rather than closed-over constants.

    Parameters
    ----------
    model
        The forecasting model callable.
    site
        Name of the site to return (``"forecast"`` or ``"obs"``).
    parallel
        ``Predictive``'s sample-axis mapping (``vmap`` when ``True``, serial
        ``lax.map`` when ``False``).

    Returns
    -------
    Callable[..., Array]
        The jitted ``(rng_key, posterior, *model_args) -> draws`` function.
    """

    @no_type_check
    def run(
        rng_key: Array, posterior: Mapping[str, Array | np.ndarray], *model_args: Array
    ) -> Array:
        predictive = Predictive(
            model, posterior_samples=dict(posterior), return_sites=[site], parallel=parallel
        )
        return predictive(rng_key, *model_args)[site]

    return jax.jit(run)


def _require_time_steps(
    shape: tuple[int, ...], *, driver: str, site: str, steps: int, rule: str, train_rows: int
) -> None:
    """Raise unless every draw of ``site`` has ``steps`` rows at axis ``-2``.

    The drivers pass the shape from ``jax.eval_shape`` of the jitted
    predictive, which shares its trace with the call that follows, so a
    mismatch raises before anything is compiled or drawn. A model that writes
    its own sites, or keeps time latents outside
    `~~numpyro_forecast.models.innovations()` (which checks its own sites),
    can otherwise return draws of the wrong length without an error (issue
    #168).

    Parameters
    ----------
    shape
        The shape of the draws of ``site``, sample axis leading.
    driver
        Name of the calling driver, for the message.
    site
        Name of the site the draws come from (``"forecast"`` or ``"obs"``).
    steps
        The required number of time steps at axis ``-2``.
    rule
        How ``steps`` follows from the driver's arguments, for the message.
    train_rows
        The training length the posterior must come from, for the message.

    Raises
    ------
    ValueError
        If a draw has fewer than two axes or not ``steps`` rows at axis ``-2``.
    """
    per_draw = tuple(shape[1:])
    if len(per_draw) < 2:
        msg = (
            f"{driver} expects each draw of the model's {site!r} site to have shape (..., time, "
            "obs), with time at axis -2 and the observation axis at -1, but it has shape "
            f"{per_draw} per draw. A univariate series keeps a size-1 observation axis: "
            "(time, 1), not (time,)."
        )
        raise ValueError(msg)
    if per_draw[-2] != steps:
        msg = (
            f"{driver} expects the model's {site!r} site to have {steps} time steps at axis -2 "
            f"({rule}), but it has shape {per_draw} per draw. Check that time is at axis -2, "
            "that the model slices the correct rows, and that each exogenous input spans the "
            "covariates. A posterior drawn for a different training length also causes this "
            f"when its time latents are not innovations() sites: they must have {train_rows} "
            "rows."
        )
        raise ValueError(msg)


def _require_data_axes(shape: tuple[int, ...], data_shape: tuple[int, ...], steps: int) -> None:
    """Raise unless every forecast draw ends in the ``(*batch, steps, obs)`` axes of ``data``.

    Runs after `_require_time_steps()`, so only the axes other than time can
    differ. The ``"obs"`` log density broadcasts the observation distribution
    against ``data``, so a model whose predictor lacks the series axis (a
    ``(duration, 1)`` predictor over ``(time, n)`` data, without a series
    plate) or a batch axis of ``data`` scores every series in training but
    draws one forecast for all of them (issue #259). The draw includes the axes
    of the plates around the site, so a ``(duration, 1)`` predictor inside a
    size-``n`` plate at ``dim=-1`` passes. Extra leading axes pass too, for
    example a scenario axis that batched covariates add over unbatched data.

    Parameters
    ----------
    shape
        The shape of the ``"forecast"`` draws, sample axis leading.
    data_shape
        The shape of the observed data.
    steps
        The number of forecast steps.

    Raises
    ------
    ValueError
        If a draw does not end in the axes
        ``(*data_shape[:-2], steps, data_shape[-1])``.
    """
    per_draw = tuple(shape[1:])
    expected = (*data_shape[:-2], steps, data_shape[-1])
    if per_draw[-len(expected) :] == expected:
        return
    msg = (
        f"forecast expects the model's 'forecast' site to end in the axes {expected} per draw, "
        f"the axes of data (shape {tuple(data_shape)}) over {steps} steps, but it has shape "
        f"{per_draw}. The usual cause is a predictor shared by the n series of data without "
        "the series axis, which draws one forecast for all of them: call predict inside a "
        "size-n plate at dim=-1, numpyro.plate('series', n, dim=-1), or give the predictor "
        "shape (duration, n), for example jnp.broadcast_to(prediction, (h.duration, n)). A "
        "batch axis of data needs a plate at its dim or that axis on the predictor, and a "
        "size-1 batch axis that the model does not use can be removed from data."
    )
    raise ValueError(msg)


def forecast(
    rng_key: Array,
    model: ForecastModel,
    posterior: Mapping[str, ArrayLike],
    data: Array,
    covariates: Array,
    *,
    batch_size: int | None = None,
    parallel: bool = True,
    device: jax.Device | str | None = None,
    strict: bool = False,
) -> Num[Array | np.ndarray, " sample *batch future obs"]:
    """Sample forecasts for the steps in ``[t, duration)`` from a posterior.

    Runs ``Predictive`` with full-horizon ``covariates`` and the in-sample
    ``data``: the in-sample latent sites are drawn from ``posterior`` while the
    ``_future`` suffix is drawn from the prior, and the ``"forecast"`` site is
    returned. The number of forecast samples equals the leading (sample) axis of
    ``posterior`` (see `~~numpyro_forecast.predictive.draw_posterior()`).

    **Model parameters.** ``posterior`` holds draws of the sample sites, and not
    the values that SVI fitted for the ``numpyro.param`` sites of the model
    (which include the weights of an ``eqx_module`` network). Such a site keeps
    its initial value, and the driver reports it. Put the fitted values into the
    model before the call:

    ```python
    fitted = numpyro.handlers.substitute(model, data={"level": fit.params["level"]})
    draws = forecast(rng_key, fitted, posterior, data, covariates)
    ```

    MCMC does not fit parameters, it runs with their initial values, so after
    MCMC put the same initial values into the model. The ``mutable`` sites of a
    model have the same limit, and the driver does not report them.

    Parameters
    ----------
    rng_key
        PRNG key.
    model
        The forecasting model callable (the same one that produced
        ``posterior``, with the fitted values of its ``numpyro.param`` sites).
    posterior
        Posterior samples of the latent sites of the training run, sample axis
        leading (``mcmc.get_samples()`` of the fit, or `draw_posterior()`). The
        output of a ``device="host"`` stage (CPU-committed jax leaves or NumPy
        leaves) is accepted directly. A forecast-horizon key with values (one
        that ends in ``"_future"`` or contains ``"_future_"``, or
        ``"forecast"``) raises ``ValueError``: it comes from a
        ``numpyro.infer.Predictive`` call over a horizon, whose sample sites
        would pin the horizon instead of drawing it from the prior, since the
        driver substitutes every posterior sample site by name. Such a key with
        an empty leaf (a site that the model registers on every call, recorded
        by the training run with a size-0 time axis) is dropped, so the model
        draws or computes the site as if the key were absent.
    data
        Observed data with time at axis ``-2`` and length ``t``. When
        ``posterior`` holds in-sample time latents, ``t`` must be the training
        length that ``posterior`` was drawn for; a
        `~~numpyro_forecast.models.innovations()` site of another length
        raises ``ValueError``.
    covariates
        Covariates with time at axis ``-2`` and length ``duration > t``.
    batch_size
        Optional chunk size for sampling (caps peak memory).
    parallel
        Whether ``Predictive`` vectorizes over the sample axis with ``vmap``
        (``True``, faster, higher peak memory) or maps it serially with
        ``lax.map`` (``False``). With ``parallel=True`` the samples in each
        ``batch_size`` chunk are vectorized while the chunks are looped over, so
        ``batch_size`` remains the peak-memory governor. The two settings produce
        the same draws up to floating-point reduction order.
    device
        Where each chunk of draws is placed as soon as it is drawn and where
        the stitched result lives; the same placement contract as the
        ``device`` argument of `draw_posterior()` (``"host"`` for pageable
        host memory as a CPU-committed `jax.Array`, or a NumPy array
        when no CPU backend is initialized; ``"numpy"``; ``"pinned_host"``; a
        `jax.Device` or platform name; ``None`` for the default device),
        including its mixing rules for host-committed results. With
        ``batch_size`` set on an accelerator, any host target bounds
        accelerator memory by a single chunk instead of the full
        ``(sample, future, obs)`` array; the draw values are unchanged, only where
        the result lives. The bound requires ``batch_size`` strictly below the
        sample count: at or above it, the single-shot path runs and the full
        array is materialized on the default device before the one transfer.
        The result feeds straight into `~~numpyro_forecast.convert.to_datatree()`
        and the ``batch_size``-chunked evaluation metrics in
        `~~numpyro_forecast.evaluate`, which accept host-resident draws.
    strict
        Whether a latent site of the model that ``posterior`` holds no key for
        raises ``ValueError`` instead of warning. The driver substitutes
        posterior sites by name, so such a site is drawn from its prior
        instead of from the fit, and its draws still look plausible: the
        default ``False`` reports it as a
        `~~numpyro_forecast.exceptions.MissingPosteriorSiteWarning` before any
        draw. A partial posterior warns on purpose (see the ``Warns``
        section). A site that ``numpyro.handlers.substitute`` or
        ``numpyro.handlers.condition`` sets inside ``model`` needs no key. It
        must not have one either: a posterior key replaces the value that a
        handler inside ``model`` sets, with no warning. A handler around the
        driver call is applied after the posterior, so it also sets a site
        that has a key. For a site with no key use ``condition`` there: the
        check cannot see a ``substitute`` around the call or a
        ``numpyro.handlers.do``, and reports the site. A ``numpyro.param``
        site that keeps its initial value is reported by the same rules, but
        ``condition`` does not set it: apply ``substitute`` to the model.

    Returns
    -------
    Num[Array, " sample *batch future obs"]
        Forecast samples over the ``future = duration - t`` horizon (floating
        point for continuous observations, integer for discrete/count models
        built with `~~numpyro_forecast.models.predict()`;
        with ``device="host"`` committed to the CPU device, or a NumPy array
        when no CPU backend is initialized).

    Raises
    ------
    ValueError
        If ``data`` or ``covariates`` has fewer than two axes (time must be at
        axis ``-2``), if ``data`` has no time steps, if ``covariates`` does not
        extend beyond ``data`` along the time axis, if ``posterior`` is
        empty, a ``posterior`` leaf has no sample axis, the shared sample axis
        has no draws, or the leaves disagree on the sample-axis length, if a
        forecast-horizon key of ``posterior`` (one that ends in ``"_future"``
        or contains ``"_future_"``, or
        ``"forecast"``) has a non-empty leaf, if a ``posterior`` value of an
        `~~numpyro_forecast.models.innovations()` site does not have ``t``
        steps (a posterior drawn for a different training length), if the
        ``"forecast"`` draws do not have time at axis ``-2`` with
        ``duration - t`` steps, or if they do not have the other axes of
        ``data`` (a predictor shared by the ``n`` series of ``data`` needs a
        size-``n`` plate at ``dim=-1`` or shape ``(duration, n)``; without
        either, the model draws one forecast for all series), or, with
        ``strict=True``, if a latent ``sample`` site of the model has no
        ``posterior`` key or a ``numpyro.param`` site keeps its initial value
        (the text of the ``UserWarning`` below).
    HostMemoryKindError
        If ``device="pinned_host"`` is requested on a device that exposes no
        host memory kind (see
        `~~numpyro_forecast.offload._host_memory_kind()`).
    DevicePlatformError
        If ``device`` names a platform whose backend is not initialized (see
        `~~numpyro_forecast.offload.resolve_device()`).

    Warns
    -----
    UserWarning
        If ``device="cpu"`` is requested and the JAX CPU backend is not
        initialized, so the draws take the NumPy path of ``"host"`` instead.
    MissingPosteriorSiteWarning
        If a latent ``sample`` site of the model has no ``posterior`` key
        (``strict=True`` raises ``ValueError`` with the same text instead), so
        the site is drawn from its prior instead of from the fit. Also if a
        ``numpyro.param`` site of the model keeps its initial value. The param
        ``"net$params"`` of ``random_eqx_module`` is reported when a weight has
        no prior, or when ``scope_divider`` is not ``"/"`` or ``"_"``. A partial
        posterior warns on purpose: silence the warning around such a call
        with ``warnings.simplefilter("ignore", MissingPosteriorSiteWarning)``
        inside ``warnings.catch_warnings()``. A hand-written horizon sample
        site stays out of the check only when its name carries the
        ``"_future"`` suffix, and a second likelihood site other than
        ``"obs"`` that takes its observations from ``data`` is reported when
        the model gets no data (see `predict_in_sample()`). The check reads
        site names under `jax.eval_shape`, so it draws nothing, compiles
        nothing and leaves every draw unchanged; it runs once per call, before
        the ``batch_size`` chunks, and under a caller's ``jax.jit`` at trace
        time, so a repeated call of the compiled function reports on the first
        call only.

    Notes
    -----
    Chunking is a memory knob, not a reproducibility knob: reproducibility is
    per ``(rng_key, batch_size)``. Every chunk shares the exact ``batch_size``
    shape (the final chunk wraps around to re-used draws that are discarded),
    so each call compiles the predictive exactly once, but changing
    ``batch_size`` changes the PRNG stream layout and therefore the exact
    draws. ``device`` never changes the draws, only where they live.

    Each call traces and compiles the model once and keeps no compiled program
    afterwards. In exchange, like a plain ``numpyro.infer.Predictive`` call
    (which re-runs the model every time), the draws always reflect the model
    as it is at call time (a changed global, closure value or attribute it
    reads takes effect on the next call), and ``model`` can be any callable,
    hashable or not. A repeated call with the same model and shapes, for
    example in a scenario loop, therefore compiles again; so does
    `~~numpyro_forecast.convert.to_datatree()`, which runs the drivers itself.
    To compile a loop over forecasts of the same shapes once, wrap the call in
    one ``jax.jit`` and map it over the scenarios with ``jax.vmap``. Keep the
    ``batch_size`` and ``device`` arguments of this function at their defaults
    (a ``batch_size`` of this function inside ``jax.jit`` raises a tracer
    error). To limit the memory of that form, map over the scenarios with
    ``jax.lax.map(f, xs, batch_size=n)`` in place of ``jax.vmap``. The program
    is then traced once, so it keeps the model as it was at that trace.
    """
    require_covariates_extend_data(data, covariates)
    posterior = drop_empty_horizon_sites(posterior)
    sites = trace_model_sites(rng_key, model, posterior, covariates, data)
    report_missing_posterior_sites(sites, posterior, strict=strict)
    steps = covariates.shape[-2] - data.shape[-2]
    predictive = _compiled_predictive(model, Site.FORECAST, parallel=parallel)

    @no_type_check
    def predict_fn(key: Array, post: Mapping[str, Array | np.ndarray]) -> Array:
        shape = jax.eval_shape(predictive, key, post, covariates, data).shape
        _require_time_steps(
            shape,
            driver=forecast.__name__,
            site=Site.FORECAST,
            steps=steps,
            rule="covariates.shape[-2] - data.shape[-2]",
            train_rows=data.shape[-2],
        )
        _require_data_axes(shape, data.shape, steps)
        return predictive(key, post, covariates, data)

    return _chunked_draws(rng_key, predict_fn, posterior, batch_size, resolve_device(device))


def predict_in_sample(
    rng_key: Array,
    model: ForecastModel,
    posterior: Mapping[str, ArrayLike],
    covariates: Array,
    *,
    batch_size: int | None = None,
    parallel: bool = True,
    device: jax.Device | str | None = None,
    strict: bool = False,
) -> Num[Array | np.ndarray, " sample *batch time obs"]:
    """Sample the in-sample posterior predictive of the ``obs`` site.

    Runs ``Predictive`` with the in-sample ``covariates`` and the supplied posterior
    latent draws. Unlike `forecast()` there is no forecast horizon: ``covariates``
    span only the observed window, so the model's ``obs`` site is sampled at every
    step. The number of predictive samples equals the leading (sample) axis of
    ``posterior`` (see `~~numpyro_forecast.predictive.draw_posterior()`).
    The model gets ``data=None``, so the draws have the axes that the model
    gives ``obs``, and the driver has no data to check them against: a
    predictor shared by ``n`` series without a size-``n`` plate at ``dim=-1``
    draws one column. `forecast()` and `~~numpyro_forecast.convert.to_datatree()`
    get ``data`` and raise ``ValueError`` in that case.

    Parameters
    ----------
    rng_key
        PRNG key.
    model
        The forecasting model callable (the same one that produced
        ``posterior``, with the fitted values of its ``numpyro.param`` sites:
        see `forecast()`).
    posterior
        Posterior samples of the latent sites of the training run, sample axis
        leading (``mcmc.get_samples()`` of the fit, or `draw_posterior()`). The
        output of a ``device="host"`` stage (CPU-committed jax leaves or NumPy
        leaves) is accepted directly. Forecast-horizon keys follow the rule of
        `forecast()`: one with values raises ``ValueError``, because it marks
        the output of a ``numpyro.infer.Predictive`` call over a horizon, and
        one with an empty leaf is dropped. An ``"obs"`` key is dropped too, so
        the draws come from the latent sites: ``Predictive`` substitutes every
        posterior sample site by name, and an ``"obs"`` key (the output of a
        ``Predictive`` call with ``data``, or of a prior predictive call) would
        make every draw equal to it. Only ``"obs"`` is dropped: keep the other
        sites that the model observes when it gets ``data`` (a second
        likelihood) out of ``posterior``, or they are substituted.
    covariates
        Covariates with time at axis ``-2`` spanning the observed window. Its time
        length must match the data the ``posterior`` was fit on, since the in-sample
        latent sites are sized to that window. An
        `~~numpyro_forecast.models.innovations()` site of another length raises
        ``ValueError`` however the model slices its ``"obs"`` site. For other
        latents the driver checks only that the ``"obs"`` draws have one step
        per row, and a `~~numpyro_forecast.models.markov_series()` latent
        replays a shorter posterior as a prefix and draws the remaining steps
        from the prior (a longer one raises NumPyro's ``RuntimeError``).
    batch_size
        Optional chunk size for sampling (caps peak memory).
    parallel
        Whether ``Predictive`` vectorizes over the sample axis with ``vmap``
        (``True``, faster, higher peak memory) or maps it serially with
        ``lax.map`` (``False``). See `forecast()` for how this interacts with
        ``batch_size``.
    device
        Where each chunk of draws is placed as soon as it is drawn and where
        the stitched result lives; the same placement contract as the
        ``device`` argument of `draw_posterior()` (``"host"`` for pageable
        host memory as a CPU-committed `jax.Array`, or a NumPy array
        when no CPU backend is initialized; ``"numpy"``; ``"pinned_host"``; a
        `jax.Device` or platform name; ``None`` for the default device),
        including its mixing rules for host-committed results. With
        ``batch_size`` set on an accelerator, any host target bounds
        accelerator memory by a single chunk instead of the full
        ``(sample, time, obs)`` array; the draw values are unchanged, only where
        the result lives. The bound requires ``batch_size`` strictly below the
        sample count: at or above it, the single-shot path runs and the full
        array is materialized on the default device before the one transfer.
        The result feeds straight into `~~numpyro_forecast.convert.to_datatree()`
        and the ``batch_size``-chunked evaluation metrics in
        `~~numpyro_forecast.evaluate`, which accept host-resident draws.
    strict
        Whether a latent site of the model that ``posterior`` holds no key for
        raises ``ValueError`` instead of warning; the rule of `forecast()`.
        The model gets no data here, so a second likelihood site other than
        ``"obs"`` that takes its observations from ``data`` is unobserved and
        is reported too, although its draw is a normal predictive draw. Such a
        model cannot use ``strict=True`` here: keep the default ``False`` and
        silence `~~numpyro_forecast.exceptions.MissingPosteriorSiteWarning`.
        A second likelihood that takes its observations from ``covariates``
        stays observed and is not reported.

    Returns
    -------
    Num[Array, " sample *batch time obs"]
        In-sample posterior-predictive draws of the ``obs`` site (with
        ``device="host"`` committed to the CPU device, or a NumPy array when no
        CPU backend is initialized).

    Raises
    ------
    ValueError
        If ``posterior`` is empty, a ``posterior`` leaf has no sample axis, the
        shared sample axis has no draws, or the leaves disagree on the
        sample-axis length, if a forecast-horizon key of ``posterior`` (one
        that ends in ``"_future"`` or contains ``"_future_"``, or
        ``"forecast"``) has a non-empty leaf, if ``"obs"``
        is the only key of ``posterior``, if
        ``covariates`` has fewer than two axes (time must be at axis ``-2``)
        or no time steps, if a ``posterior`` value of an
        `~~numpyro_forecast.models.innovations()` site does not have one step
        per ``covariates`` row (a posterior drawn for a different
        training length), or if the ``"obs"`` draws do not have time at axis
        ``-2`` with one step per ``covariates`` row, or, with ``strict=True``,
        if a latent ``sample`` site of the model has no ``posterior`` key or a
        ``numpyro.param`` site keeps its initial value (the text of the
        ``UserWarning`` below).
    HostMemoryKindError
        If ``device="pinned_host"`` is requested on a device that exposes no
        host memory kind (see
        `~~numpyro_forecast.offload._host_memory_kind()`).
    DevicePlatformError
        If ``device`` names a platform whose backend is not initialized (see
        `~~numpyro_forecast.offload.resolve_device()`).

    Warns
    -----
    UserWarning
        If ``device="cpu"`` is requested and the JAX CPU backend is not
        initialized, so the draws take the NumPy path of ``"host"`` instead.
    MissingPosteriorSiteWarning
        If a latent ``sample`` site of the model has no ``posterior`` key
        (``strict=True`` raises ``ValueError`` with the same text instead), so
        the site is drawn from its prior instead of from the fit. Also if a
        ``numpyro.param`` site of the model keeps its initial value. A partial
        posterior warns on purpose: a call with only the global sites draws
        the latent path from the prior, and a filter on this category
        silences the warning (see `forecast()`). A hand-written horizon sample
        site stays out of the check only when its name carries the
        ``"_future"`` suffix, and a second likelihood site other than
        ``"obs"`` that takes its observations from ``data`` is reported
        because the model gets no data here.

    Notes
    -----
    Like `forecast()`, each call compiles the predictive once (shared by every
    ``batch_size`` chunk) and keeps no compiled program afterwards, so the draws
    reflect the model as it is at call time and ``model`` need not be hashable.
    """
    require_time_axis("covariates", covariates)
    posterior = drop_obs_site(drop_empty_horizon_sites(posterior))
    sites = trace_model_sites(rng_key, model, posterior, covariates)
    report_missing_posterior_sites(sites, posterior, strict=strict)
    steps = covariates.shape[-2]
    # No data argument: the model must see ``data=None`` to sample ``obs``.
    predictive = _compiled_predictive(model, Site.OBS, parallel=parallel)

    @no_type_check
    def predict_fn(key: Array, post: Mapping[str, Array | np.ndarray]) -> Array:
        _require_time_steps(
            jax.eval_shape(predictive, key, post, covariates).shape,
            driver=predict_in_sample.__name__,
            site=Site.OBS,
            steps=steps,
            rule="one per row of the in-sample covariates",
            train_rows=steps,
        )
        return predictive(key, post, covariates)

    return _chunked_draws(rng_key, predict_fn, posterior, batch_size, resolve_device(device))


def forecast_log_density(
    rng_key: Array,
    model: ForecastModel,
    posterior: Mapping[str, ArrayLike],
    data: Array,
    covariates: Array,
    truth: Shaped[Array, " *batch future obs"],
    *,
    batch_size: int | None = None,
    device: jax.Device | str | None = None,
    strict: bool = False,
) -> Float[Array | np.ndarray, " sample *batch future obs"]:
    """Return the log density of ``truth`` under the forecast distribution of each draw.

    For each posterior draw the model runs once with the full-horizon
    ``covariates`` and the in-sample ``data``, as in `forecast()`: the sample
    sites of ``posterior`` are substituted, and the ``_future`` latents and the
    auxiliary sites of a reparameterization are drawn from the prior. The
    distribution of the ``"obs_future"`` site of that run is the forecast
    distribution given the sampled path, and the result is the log density of
    each cell of ``truth`` under it (see
    `~~numpyro_forecast.surgery.cell_log_prob()`). The model is not conditioned
    on ``truth``, and the function returns no forecast draws.

    **Reductions.** The result has one value per draw and cell. The mean of the
    densities over the draws estimates the forecast density of a cell, and the
    effective sample size of that mean tells how many draws carry it.
    `log_predictive_density()` returns both:

    ```python
    ld = forecast_log_density(rng_key, model, posterior, data, covariates, truth)
    log_density, ess = log_predictive_density(ld)
    ```

    **Limit of the estimate.** The estimate averages the density of the
    observation noise over the sampled paths. It is low on average, and it is
    much too low at a cell where few paths come near the realized value. That
    happens when the observation noise is small against the spread of the
    future latent path, more so at late steps. A model without future latents
    has no such error, so a comparison of the two kinds of model is tilted
    against the model with future latents. More paths fix it: ``posterior`` may
    repeat each draw, because each row gets its own future path. A low
    effective sample size is a reason to add paths. Never use it as a mask: the
    cells with a low value are the cells where the model scores badly, so the
    score of the model goes up when they are left out.

    **No sum over the horizon.** Do not sum the cells of one draw over the
    horizon to get a joint density of the block: for an
    `~~numpyro_forecast.models.ssoe()` model each cell is conditioned on
    simulated predecessors, not on the realized values.

    **Contract.** A model can be scored when a call with a horizon has:

    1. a sample site ``"obs_future"`` whose distribution is the forecast
       distribution over the horizon given the sampled path, with shape
       ``(*batch, future, obs)``;
    2. a ``"forecast"`` site that is registered with the value of that site
       (the same array, not a function of it).

    A `~~numpyro_forecast.models.predict()` model has both. An additive
    `ssoe()` model adds one line, the mirror of its ``"obs"`` line:

    ```python
    numpyro.sample("obs", dist.Normal(r.mu, sigma), obs=h.data)
    if h.future > 0:
        numpyro.sample("obs_future", dist.Normal(r.mu_future, sigma), obs=r.y_future)
        numpyro.deterministic("forecast", r.y_future)
    ```

    The site is observed at the simulated path, so it uses no randomness and
    `forecast()` returns the same draws with and without the line. The function
    checks rule 2 and the shape of the site. It cannot check rule 1: a
    hand-written line with a wrong distribution (for example a wrong scale)
    gives wrong densities and no error. Test such a line with known parameters
    against the closed-form density at each step.

    **Which models can be scored.**

    - `predict()` with an elementwise family or a link, also truncated, masked
      or expanded: yes, with no change.
    - `predict()` with normal noise correlated over time: yes, with the normal
      marginal of each cell.
    - An additive `ssoe()` model (ARMA, exponential smoothing, local level,
      VAR): yes, with the ``"obs_future"`` line.
    - An `ssoe()` model with a transformed forecast (for example a clip):
      ``ValueError``. Register the distribution of the transformed forecast at
      ``"obs_future"``, or stack from the forecast draws.
    - Croston, TSB and availability TSB models: no. Their ``"forecast"`` site
      holds a rate and not a demand draw; stack from the forecast draws.
    - `~~numpyro_forecast.contrib.dynestyx.state_space()`: no, it has no
      ``"obs_future"`` site; stack from the forecast draws.

    Parameters
    ----------
    rng_key
        PRNG key of the future paths.
    model
        The forecasting model callable (the same one that produced
        ``posterior``, with the fitted values of its ``numpyro.param`` sites:
        see `forecast()`).
    posterior
        Posterior samples of the latent sites of the training run, sample axis
        leading (``mcmc.get_samples()`` of the fit, or `draw_posterior()`),
        with the rules of `forecast()` for host-resident leaves and for
        forecast-horizon keys. Only sample sites are substituted, the rule of
        ``numpyro.infer.Predictive``, so the deterministic sites of
        ``mcmc.get_samples()`` do no harm. It may hold more draws than the
        forecast that is scored next to it.
    data
        Observed data with time at axis ``-2`` and length ``t``, as in
        `forecast()`.
    covariates
        Covariates with time at axis ``-2`` and length ``duration > t``.
    truth
        The realized values over the horizon, shape
        ``(*batch, duration - t, obs)`` with the batch and observation axes of
        ``data``, and with the dtype of ``data``.
    batch_size
        Optional chunk size over the draws (caps peak memory), as in
        `forecast()`.
    device
        Where each chunk is placed as soon as it is computed and where the
        stitched result lives; the same placement contract as the ``device``
        argument of `draw_posterior()`.
    strict
        Whether a latent site of the model that ``posterior`` holds no key for
        raises ``ValueError`` instead of warning; the rule of `forecast()`.
        Such a site is drawn from its prior, so the density would be the
        density of another model than the fit.

    Returns
    -------
    Float[Array, " sample *batch future obs"]
        The log density of each cell of ``truth`` for each posterior draw.
        Higher is better, a cell outside the support of the observation
        family is ``-inf``, and a cell with a missing (NaN) realized value is
        NaN. With a host ``device`` the result follows the contract of
        `draw_posterior()`.

    Raises
    ------
    ValueError
        If ``data`` or ``covariates`` has fewer than two axes, if
        ``covariates`` does not extend beyond ``data`` along the time axis, if
        ``truth`` does not have the shape ``(*batch, duration - t, obs)`` or the
        dtype of ``data``, if ``posterior`` fails a check of `forecast()` (it
        is empty, a leaf has no sample axis, the leaves disagree on it, or a
        forecast-horizon key has values), if the model has no ``"obs_future"``
        sample site, if its ``"forecast"`` site is not registered with the
        value of that site, if that value does not have the shape of ``truth``
        (a predictor shared by the ``n`` series of ``data`` needs a size-``n``
        plate at ``dim=-1`` or shape ``(duration, n)``), with ``strict=True``
        if a latent ``sample`` site of the model has no ``posterior`` key or a
        ``numpyro.param`` site keeps its initial value (the
        text of the warning below), or if the observation family has an event
        and is not a normal family (``MultivariateNormal`` or
        ``LowRankMultivariateNormal``).

    Warns
    -----
    MissingPosteriorSiteWarning
        If a latent ``sample`` site of the model has no ``posterior`` key
        (``strict=True`` raises ``ValueError`` with the same text instead), for
        example when ``posterior`` holds the SVI ``params`` and not the
        posterior draws. Also if a ``numpyro.param`` site of the model keeps
        its initial value. The check is the one of `forecast()`, with its rules
        for horizon sites and for sites that a handler sets.

    Notes
    -----
    As in `forecast()`, each call traces and compiles the model once, shares
    the program between the ``batch_size`` chunks and keeps nothing afterwards,
    and the values are reproducible per ``(rng_key, batch_size)``. The call
    also runs inside an outer ``jax.jit`` or ``jax.vmap`` (one compilation for
    many windows) when ``batch_size`` and ``device`` keep their defaults.
    """
    require_covariates_extend_data(data, covariates)
    posterior = drop_empty_horizon_sites(posterior)
    cells = (*data.shape[:-2], covariates.shape[-2] - data.shape[-2], data.shape[-1])
    if truth.shape != cells:
        msg = (
            f"truth must have shape {cells}: the batch axes of data, covariates.shape[-2] - "
            f"data.shape[-2] time steps and the observation axis of data; got {truth.shape}"
        )
        raise ValueError(msg)
    if truth.dtype != data.dtype:
        msg = (
            f"truth has dtype {truth.dtype} and data has dtype {data.dtype}. The model scores "
            "truth with the observation family that it checked data against, so cast the "
            "truth like the data, for example truth.astype(data.dtype)"
        )
        raise ValueError(msg)
    sites = trace_model_sites(rng_key, model, posterior, covariates, data)
    report_missing_posterior_sites(sites, posterior, strict=strict)
    # Built per call with the model closed over, for the reasons of `_compiled_predictive()`.
    jitted = jax.jit(
        lambda key, post, covariates, data, truth: _draws_log_density(
            key, model, post, covariates, data, truth
        )
    )
    return _chunked_draws(
        rng_key,
        lambda key, post: jitted(key, post, covariates, data, truth),
        posterior,
        batch_size,
        resolve_device(device),
    )


def _posterior_site_value(draw: Mapping[str, Array], msg: Mapping[str, Any]) -> Array | None:
    """Return the posterior value of the site of a NumPyro message, or ``None``.

    The substitute rule of ``numpyro.infer.Predictive``: every site that the
    draw holds gets its value, but a deterministic site is computed again.
    """
    return draw.get(msg["name"]) if msg["type"] != "deterministic" else None


def _draw_log_density(
    rng_key: Array,
    model: ForecastModel,
    draw: Mapping[str, Array],
    covariates: Array,
    data: Array,
    truth: Shaped[Array, " *batch future obs"],
) -> Float[Array, " *batch future obs"]:
    """Return the log density of ``truth`` under the forecast distribution of one draw.

    One pass of `forecast_log_density()`. A cell with a missing (NaN) realized
    value is NaN: NumPyro scores a NaN as outside the support, but a missing
    value has no density.
    """
    substituted = substitute(model, substitute_fn=partial(_posterior_site_value, draw))
    model_trace = trace(seed(substituted, rng_key)).get_trace(covariates, data)
    require_density_site(model_trace, truth.shape)
    log_prob = cell_log_prob(model_trace[future_site(Site.OBS)]["fn"], truth)
    return jnp.where(jnp.isnan(truth), jnp.nan, log_prob)


def _draws_log_density(
    rng_key: Array,
    model: ForecastModel,
    posterior: Mapping[str, Array | np.ndarray],
    covariates: Array,
    data: Array,
    truth: Shaped[Array, " *batch future obs"],
) -> Float[Array, " sample *batch future obs"]:
    """Return the log density of ``truth`` under the forecast distribution of each draw.

    The pass of `forecast_log_density()` over one chunk of posterior draws:
    one key per draw, then one pass per draw under ``jax.vmap``.
    """
    keys = random.split(rng_key, next(iter(posterior.values())).shape[0])
    return jax.vmap(
        lambda key, draw: _draw_log_density(key, model, draw, covariates, data, truth)
    )(keys, posterior)


def log_predictive_density(
    log_density: Float[ArrayLike, " sample *cells"],
) -> LogPredictiveDensity:
    r"""Reduce the per-draw log densities of `forecast_log_density()` over the draws.

    With $L_s$ the log density of a cell under draw $s$ of $S$, the estimate of
    the log predictive density of the cell and its effective sample size are

    $$
    \log \frac{1}{S} \sum_s \exp L_s, \qquad
    \frac{\left( \sum_s \exp L_s \right)^2}{\sum_s \exp 2 L_s} ,
    $$

    both computed in log space. The effective sample size is the number of
    draws that carry the mean: near $S$ when every draw counts, near one when
    one draw dominates. It is clipped at $S$, which rounding would otherwise
    pass when the draws are almost equal.

    For $S$ independent draws, the first-order (delta method) estimate of the
    squared Monte Carlo standard error of the log density of a cell is
    $1 / \text{ESS} - 1 / S$, with $\text{ESS}$ the effective sample size that
    this function returns. The estimate of the bias of the log density is
    minus half of that value, so the log density is low on average (equations
    3 and 5 of Vehtari and Bockting 2026). The estimate of the squared
    standard error understates the error when few draws carry a cell (it is
    always below 1), and the paper uses a tail model there.

    Parameters
    ----------
    log_density
        Log densities with the sample axis first, the result of
        `forecast_log_density()`. A host-resident result is moved to the
        default device.

    Returns
    -------
    LogPredictiveDensity
        The estimate per cell and its effective sample size. The effective
        sample size is zero where the estimate is ``-inf`` (the expression is
        NaN there). A cell with a missing (NaN) realized value has NaN
        densities, and both results are NaN for it. The function works under
        ``jax.jit`` and ``jax.vmap``.

    References
    ----------
    Aki Vehtari, Florence Bockting (2026). "When can we trust Bayesian
    cross-validation computation? Diagnostics and new methods".
    arXiv:2611.41286.
    """
    log_p = float_view(log_density)
    total = logsumexp(log_p, axis=0)
    ess = jnp.exp(2 * total - logsumexp(2 * log_p, axis=0))
    num_draws = log_p.shape[0]
    return LogPredictiveDensity(
        total - jnp.log(num_draws),
        jnp.where(jnp.isneginf(total), 0.0, jnp.minimum(ess, num_draws)),
    )
