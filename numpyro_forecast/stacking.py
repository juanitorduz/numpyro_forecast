r"""Model stacking: weights for a mixture of forecast distributions.

Stacking combines the forecasts of $K$ models into one forecast distribution
$\sum_k w_k p_k$, with weights $w$ on the simplex that are learned from the
cells of a backtest. A cell is one realized value: one window, one series, one
horizon step and one column of the data.

`stacking_cells()` stacks the results of several backtests into one
``xarray.Dataset``: the truth, the forecast draws and the log densities of
every cell, with named dimensions. It is the only function of this module that
knows the result classes of `~~numpyro_forecast.evaluate`.

**Two routes to the weights.**

- From forecast draws: `mixture_crps_terms()` reduces the draws and the realized
  values to the two terms of the CRPS of a mixture, `crps_stacking_weights()`
  minimizes that CRPS, and `mixture_crps()` scores any weights on held-out cells.
  This route works for every model that returns forecast draws.
- From log densities of the realized values: `stacking_weights()` maximizes the
  log score of the mixture, and `log_score()` scores any weights on held-out
  cells.

`stack_forecasts()` then draws sample paths from the mixture.

**Labeled inputs.** These six functions take ``xarray.DataArray`` inputs and
then return xarray objects with the same dimension names and coordinates. The
dimensions are found by name: ``sample``, ``model`` and, in the second term of
the CRPS, ``model_other``; every other dimension is a cell dimension. The
weights of the first route, from the cells of a backtest:

```python
from jax import random

from numpyro_forecast.stacking import (
    crps_stacking_weights,
    mixture_crps,
    mixture_crps_terms,
    stack_forecasts,
    stacking_cells,
)

cells = stacking_cells(results)  # window, step, obs_dim, model (and sample)
terms = mixture_crps_terms(cells["draws"], cells["truth"])  # Dataset: a, b
fit, held_out = terms.isel(window=slice(0, 10)), terms.isel(window=slice(10, None))
mean = fit.mean(["window", "step", "obs_dim"])
weights = crps_stacking_weights(mean["a"], mean["b"])["weights"]
score = mixture_crps(held_out["a"], held_out["b"], weights).mean()
paths = stack_forecasts(random.PRNGKey(0), cells["draws"], weights)
```

Arrays that differ on the coordinates of a shared dimension raise, so the
terms of some windows do not combine with the weights of other windows. To
keep some models, select them along ``model`` (``terms.sel(model=names)``):
`mixture_crps()` and `crps_stacking_weights()` put ``model_other`` in the
order of ``model``. Weights may have dimensions that the cells do not have,
such as the ``chain`` and ``draw`` of a posterior of the weights:
`mixture_crps()` and `log_score()` then return one score per entry and
compute one entry at a time.

A labeled result is a NumPy array in host memory. The two functions that read
the draws, `mixture_crps_terms()` and `stack_forecasts()`, move the draws to
the default device in chunks of windows of at most ``2**24`` values, so an
accelerator holds the draws of one chunk and not of the whole backtest.

**Array inputs.** The same six functions take plain arrays and then return
jax arrays. They work under ``jax.jit`` and ``jax.vmap``, and a NumPyro model
can call them with sampled weights. The sample axis is first, the model axis is
last, and the cell axes are between them: draws have shape
``(sample, *cells, models)``, and a per-cell quantity has shape
``(*cells, models)``. Weights have shape ``(models,)`` or any shape that
broadcasts to ``(*cells, models)`` without making it larger. A weight array
that would enlarge the cells raises ``ValueError``. The check cannot see a
misplaced axis of the same length, so write weights that change by horizon
step with every axis to their right: ``(future, 1, models)`` for cells
``(window, future, obs)``. Labeled weights have no such rule: their dimension
is ``step``.

Learn the weights on some windows and score them on other windows, and report
the score of equal weights next to the result.

References
----------
Yuling Yao, Aki Vehtari, Daniel Simpson, Andrew Gelman (2018). "Using Stacking
to Average Bayesian Predictive Distributions". *Bayesian Analysis*.
"""

from collections.abc import Mapping, Sequence
from functools import partial
from typing import NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jax import lax, random
from jax.scipy.special import logsumexp
from jax.typing import ArrayLike
from jaxtyping import Bool, Float, Int, Num, Real

from numpyro_forecast.evaluate import BacktestResult, VectorizedBacktestResult
from numpyro_forecast.labeled import apply_labeled, cell_dims, map_dim, to_host
from numpyro_forecast.metrics import crps_empirical
from numpyro_forecast.names import Dim, Stacking
from numpyro_forecast.offload import float_view, host_array
from numpyro_forecast.typing import Array, MixtureCrpsTerms
from numpyro_forecast.validation import (
    require_all_or_none,
    require_mixture_weights,
    require_simplex_weights,
    require_stackable_blocks,
)


class StackingSolution(NamedTuple):
    """Weights of a stacking solver and the number that says how far it is from done.

    The result of `crps_stacking_weights()` and `stacking_weights()` for array
    inputs. With labeled inputs they return an ``xarray.Dataset`` with the
    variables ``weights`` and ``gap``.

    Attributes
    ----------
    weights
        Model weights with shape ``(models,)``: not negative, with sum one. They
        are NaN when the input of the solver has a NaN.
    gap
        The stopping quantity of the solver at ``weights``, a 0-d array. The
        solver stopped because ``gap <= tol`` or because it reached ``max_iter``.
        See `crps_stacking_weights()` and `stacking_weights()` for its meaning.
    """

    weights: Float[Array, " models"]
    gap: Float[Array, ""]


class _PairStepState(NamedTuple):
    """State of the solver of `crps_stacking_weights()`."""

    weights: Float[Array, " models"]
    gradient: Float[Array, " models"]
    gap: Float[Array, ""]
    iteration: Int[Array, ""]


class _ScoreGradient(NamedTuple):
    """The weighted mean log score of a mixture and its gradient in the weights."""

    score: Float[Array, ""]
    gradient: Float[Array, " models"]


class _SquaremState(NamedTuple):
    """State of the solver of `stacking_weights()`."""

    weights: Float[Array, " models"]
    score: Float[Array, ""]
    gradient: Float[Array, " models"]
    gap: Float[Array, ""]
    iteration: Int[Array, ""]


def _half_mean_difference(z: Float[Array, " sample *batch"]) -> Float[Array, " *batch"]:
    """Return half the mean of ``|z[i] - z[j]|`` over all pairs of draws, from one sort.

    The reference point of the CRPS is the sample mean, so the two terms that
    cancel are small and float32 keeps the result.
    """
    center = z.mean(axis=0)
    return jnp.abs(z - center).mean(axis=0) - crps_empirical(z, center)


def _cross_mean_distance(
    first: Float[Array, " models half *cells"], second: Float[Array, " models half *cells"]
) -> Float[Array, " models models *cells"]:
    r"""Return the mean of ``|first[k, i] - second[l, j]|`` over all pairs of draws.

    With $m$ the half mean difference of a set of draws and $u \cup v$ two
    sets pooled, $\text{cross}(u, v) = 4 \, m(u \cup v) - m(u) - m(v)$. The
    pairs run one at a time, because the grid of all pairs is over 20 times
    the size of the draws.
    """
    num = first.shape[0]
    pairs = jnp.indices((num, num)).reshape(2, -1).T
    pooled = lax.map(
        lambda pair: _half_mean_difference(
            jnp.concatenate(
                [jnp.take(first, pair[0], axis=0), jnp.take(second, pair[1], axis=0)], axis=0
            )
        ),
        pairs,
    ).reshape(num, num, *first.shape[2:])
    spread_first = lax.map(_half_mean_difference, first)
    spread_second = lax.map(_half_mean_difference, second)
    return 4.0 * pooled - spread_first[:, None] - spread_second[None, :]


@jax.jit
def _absolute_error_term(
    draws: Float[Array, " sample *cells models"], truth: Float[Array, " *cells"]
) -> Float[Array, " *cells models"]:
    r"""Return the first term of the CRPS of a mixture, $a_k = \mathbb{E}|X_k - y|$."""
    return jnp.abs(draws - truth[..., None]).mean(axis=0)


@jax.jit
def _model_distance_term(
    draws: Float[Array, " sample *cells models"],
) -> Float[Array, " *cells models models"]:
    r"""Return the second term of the CRPS of a mixture, $B_{kl} = \mathbb{E}|X_k - X_l|$.

    `mixture_crps_terms()` explains why the two halves of the sample axis are
    paired.
    """
    half = draws.shape[0] // 2
    # model axis first, for the map over pairs of models
    first = jnp.moveaxis(draws[:half], -1, 0)
    second = jnp.moveaxis(draws[half : 2 * half], -1, 0)
    cross = jnp.moveaxis(_cross_mean_distance(first, second), (0, 1), (-2, -1))
    return 0.5 * (cross + jnp.swapaxes(cross, -1, -2))


@overload
def mixture_crps_terms(draws: xr.DataArray, truth: xr.DataArray) -> xr.Dataset: ...
@overload
def mixture_crps_terms(
    draws: Real[ArrayLike, " sample *cells models"], truth: Real[ArrayLike, " *cells"]
) -> MixtureCrpsTerms: ...
def mixture_crps_terms(
    draws: Real[ArrayLike, " sample *cells models"] | xr.DataArray,
    truth: Real[ArrayLike, " *cells"] | xr.DataArray,
) -> MixtureCrpsTerms | xr.Dataset:
    r"""Reduce forecast draws to the two terms of the CRPS of a mixture.

    For draws $X_k$ of model $k$ and the realized value $y$ of one cell, the CRPS
    of the mixture $F_w = \sum_k w_k F_k$ is

    $$
    \text{CRPS}(F_w, y) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k,l} w_k w_l B_{kl},
    \qquad a_k = \mathbb{E}|X_k - y|, \quad B_{kl} = \mathbb{E}|X_k - X_l| ,
    $$

    with $X_k$ and $X_l$ independent, also for $k = l$. The diagonal $B_{kk}$ is
    the spread of model $k$ and is not zero.

    $a_k$ is the mean of $|x_k[i] - y|$ over all draws. $B$ pairs draws from
    the two halves of the sample axis. With $h = \lfloor S / 2 \rfloor$, $u_k$
    the first $h$ draws of model $k$ and $v_k$ the next $h$,

    $$
    B_{kl} = \tfrac{1}{2} \left( \text{cross}(u_k, v_l) + \text{cross}(u_l, v_k) \right) ,
    $$

    where $\text{cross}(u, v)$ is the mean of $|u[i] - v[j]|$ over all $h^2$
    pairs. So a draw is never paired with itself, never with the draw of another
    model at the same index (backtests that share one key give draws that are
    correlated across models at the same index), and almost never with a draw
    that is close along the sample axis (the draws of an MCMC chain are
    correlated there). With all $S^2$ pairs the objective favors mixtures by a
    term of order $1 / S$.

    The cost is $K^2$ sorts of $2h$ draws per cell, one pair of models at a
    time. The working memory is about 3.5 times the size of ``draws`` (measured
    on a CPU for 400 draws, 3 models and 20,000 cells in float32: 325 MiB and
    0.5 s). Labeled draws with a dimension ``window`` go to the device in
    chunks of windows of at most ``2**24`` values (one window when a window is
    larger), so the working memory is about 3.5 times the size of one chunk.
    For a panel as a plain array, map over the window axis with
    ``jax.lax.map(..., batch_size=n)``.

    The draws of one MCMC chain still bias the terms toward mixtures, because
    the two halves of one chain are correlated. This bias falls with the square
    of the number of draws: more draws remove it and thinning does not. An even
    number of chains of equal length, one after the other along the sample
    axis, has no such bias, because the two halves are then independent.

    Parameters
    ----------
    draws
        Forecast draws with shape ``(sample, *cells, models)``, at least 4 along
        the sample axis. Integer draws (a count model) are cast to the default
        float dtype (`~~numpyro_forecast.offload.float_view()`). An odd number
        of draws drops the last draw from ``b`` only. Or an
        ``xarray.DataArray`` with the dimensions ``sample`` and ``model``, such
        as the variable ``draws`` of `stacking_cells()`.
    truth
        Realized values with shape ``(*cells)``, on the scale of ``draws``. With
        labeled ``draws``, an ``xarray.DataArray`` with the cell dimensions of
        ``draws``.

    Returns
    -------
    MixtureCrpsTerms or xarray.Dataset
        The terms ``(a, b)`` per cell. ``b`` is exactly symmetric. The
        objective is linear in both, so their mean over cells is all that
        `crps_stacking_weights()` needs. A cell whose realized value is NaN is
        NaN in ``a`` and in ``b``, so ``jax.numpy.nanmean`` and the ``mean`` of
        xarray leave it out of both terms. For labeled inputs the result is a
        Dataset with the variables ``a`` and ``b`` in host memory; ``b`` has
        the second model dimension ``model_other``. Draws without a
        coordinate ``model`` get the positions ``0, 1, ...`` as the coordinate
        of both model dimensions, so a selection along ``model`` keeps the
        two in one order.

    Raises
    ------
    ValueError
        If ``draws`` has fewer than 4 draws: each half needs 2. With labeled
        inputs, if ``draws`` lacks the dimension ``sample`` or ``model``, or if
        ``truth`` does not have the cell dimensions and coordinates of
        ``draws``.
    TypeError
        If one of ``draws`` and ``truth`` is labeled and the other is not.
    """
    if isinstance(draws, xr.DataArray) or isinstance(truth, xr.DataArray):
        return _labeled_crps_terms(draws, truth)
    draws_arr, truth_arr = float_view(draws), float_view(truth)
    if draws_arr.shape[0] < 4:
        msg = f"mixture_crps_terms needs at least 4 draws, got {draws_arr.shape[0]}"
        raise ValueError(msg)
    b = _model_distance_term(draws_arr)
    return MixtureCrpsTerms(
        _absolute_error_term(draws_arr, truth_arr),
        jnp.where(jnp.isnan(truth_arr)[..., None, None], jnp.nan, b),
    )


def _labeled_crps_terms(draws: object, truth: object) -> xr.Dataset:
    """Reduce labeled forecast draws to the terms of the CRPS, one chunk of windows at a time.

    The labeled mode of `mixture_crps_terms()`. The result has the dimension
    ``window`` first.
    """
    if not isinstance(draws, xr.DataArray) or not isinstance(truth, xr.DataArray):
        msg = (
            "labeled draws and a labeled truth go together: both must be an xarray.DataArray, "
            f"got {type(draws).__name__} and {type(truth).__name__}"
        )
        raise TypeError(msg)
    cells = cell_dims(draws, Stacking.SAMPLE, Stacking.MODEL, first=Stacking.WINDOW)
    draws, truth = (
        draws.transpose(Stacking.SAMPLE, *cells, Stacking.MODEL),
        truth.transpose(*cells),
    )
    xr.align(draws, truth, join="exact")
    # np.concatenate copies the chunks: without a window, the one part is copied to be writable
    one = Stacking.WINDOW not in cells
    parts = map_dim(
        lambda d, t: to_host(mixture_crps_terms(d, t), copy=one), Stacking.WINDOW, draws, truth
    )
    a, b = (parts[0][i] if one else np.concatenate([part[i] for part in parts]) for i in (0, 1))
    template = draws.isel({Stacking.SAMPLE: 0}, drop=True)
    if Stacking.MODEL not in template.coords:
        # positions as labels: a later selection along model must reach model_other too
        positions = np.arange(template.sizes[Stacking.MODEL])
        template = template.assign_coords({Stacking.MODEL: positions})
    coords = dict(template.coords)
    coords[Stacking.MODEL_OTHER] = (Stacking.MODEL_OTHER, template[Stacking.MODEL].values)
    return xr.Dataset(
        {
            Stacking.A: template.copy(data=a),
            Stacking.B: xr.DataArray(
                b, dims=(*template.dims, Stacking.MODEL_OTHER), coords=coords
            ),
        }
    )


def _follow_model(b: object) -> object:
    """Order the dimension ``model_other`` of a labeled ``b`` as its dimension ``model``.

    ``terms.sel(model=names)`` selects along ``model`` only. The two
    dimensions name the same models, so the second one follows the first.
    Terms built by hand without labels on both are matched by position. Labels
    on one of them only, or a model that ``model_other`` does not have (a
    rename of ``model`` alone), raise ``ValueError``.
    """
    if not isinstance(b, xr.DataArray) or not {Stacking.MODEL, Stacking.MODEL_OTHER} <= set(
        b.dims
    ):
        return b
    labels = [
        b[dim].values.tolist() if dim in b.coords else None
        for dim in (Stacking.MODEL, Stacking.MODEL_OTHER)
    ]
    if labels[0] is None and labels[1] is None:
        return b
    if labels[0] is None or labels[1] is None or not set(labels[0]) <= set(labels[1]):
        msg = (
            f"the dimensions {Stacking.MODEL!r} and {Stacking.MODEL_OTHER!r} of b must name the "
            f"same models, but {Stacking.MODEL!r} has the labels {labels[0]} and "
            f"{Stacking.MODEL_OTHER!r} has {labels[1]}: select models along {Stacking.MODEL!r} "
            "only, and rename the two dimensions together"
        )
        raise ValueError(msg)
    return b.sel({Stacking.MODEL_OTHER: labels[0]})


def _require_labeled_simplex(weights: object) -> None:
    """Check labeled weights on the host: the array function may get them traced."""
    if isinstance(weights, xr.DataArray) and Stacking.MODEL in weights.dims:
        require_simplex_weights(weights.transpose(..., Stacking.MODEL).values)


@overload
def mixture_crps(a: xr.DataArray, b: xr.DataArray, weights: xr.DataArray) -> xr.DataArray: ...
@overload
def mixture_crps(
    a: Float[ArrayLike, " *cells models"],
    b: Float[ArrayLike, " *cells models models"],
    weights: Float[ArrayLike, " *weight_axes models"],
) -> Float[Array, " *cells"]: ...
def mixture_crps(
    a: Float[ArrayLike, " *cells models"] | xr.DataArray,
    b: Float[ArrayLike, " *cells models models"] | xr.DataArray,
    weights: Float[ArrayLike, " *weight_axes models"] | xr.DataArray,
) -> Float[Array, " *cells"] | xr.DataArray:
    r"""Evaluate the CRPS of a mixture of forecasts per cell.

    With the terms of `mixture_crps_terms()`, the score of the weights $w$ is

    $$
    \text{CRPS}(F_w, y) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k,l} w_k w_l B_{kl} .
    $$

    One-hot weights give the CRPS of one model, $a_k - B_{kk} / 2$. This is the
    score to compare candidates with, single models included: it is the
    held-out score of a weight vector and it does not depend on the number of
    draws. The CRPS in the ``metrics`` of
    `~~numpyro_forecast.evaluate.BacktestResult` comes from
    `~~numpyro_forecast.metrics.crps_empirical()`, which counts all pairs of
    draws and is higher by a term of order $1 / S$ that depends on the spread of
    the model. Do not subtract a number of one from a number of the other.

    Parameters
    ----------
    a
        First term with shape ``(*cells, models)``, or an ``xarray.DataArray``
        with the dimension ``model``.
    b
        Second term with shape ``(*cells, models, models)``, or an
        ``xarray.DataArray`` with the dimensions ``model`` and ``model_other``.
    weights
        Model weights with shape ``(models,)`` or any shape that broadcasts to
        ``(*cells, models)`` without making it larger. Write weights per
        horizon step as ``(future, 1, models)`` for cells
        ``(window, future, obs)``, because ``(future, models)`` is read along
        the last cell axis. Concrete weights must be finite, not negative, and
        sum to one along the model axis
        (`~~numpyro_forecast.validation.require_simplex_weights()` gives the
        tolerance). Traced weights (under ``jax.jit`` or ``jax.vmap``) are not
        checked. Labeled weights are an ``xarray.DataArray`` with the dimension
        ``model``. Their other dimensions are matched by name: a cell
        dimension applies the weights per cell, and a new dimension, such as
        the draws of a posterior of the weights, becomes a dimension of the
        result.

    Returns
    -------
    Float[Array, "*cells"] or xarray.DataArray
        The CRPS of the mixture per cell. Lower is better. For labeled inputs,
        a NumPy-backed array in host memory.

    Raises
    ------
    ValueError
        If ``weights`` would enlarge the cells, or if concrete weights are not
        on the simplex. With labeled inputs, if ``a`` or ``weights`` lacks the
        dimension ``model``, if ``b`` lacks ``model`` or ``model_other``, or
        if two arguments differ on the coordinates of a shared dimension.
    TypeError
        If one argument is labeled and another is not.
    """
    if (
        isinstance(a, xr.DataArray)
        or isinstance(b, xr.DataArray)
        or isinstance(weights, xr.DataArray)
    ):
        _require_labeled_simplex(weights)
        return apply_labeled(
            mixture_crps,
            (a, _follow_model(b), weights),
            ((Stacking.MODEL,), (Stacking.MODEL, Stacking.MODEL_OTHER), (Stacking.MODEL,)),
            map_last=True,
        )
    a_arr, b_arr, w = float_view(a), float_view(b), float_view(weights)
    require_mixture_weights(weights, a_arr.shape)
    return (a_arr * w).sum(axis=-1) - 0.5 * jnp.einsum("...k,...kl,...l->...", w, b_arr, w)


def _pair_step_state(
    a: Float[Array, " models"],
    b: Float[Array, " models models"],
    weights: Float[Array, " models"],
    iteration: Int[ArrayLike, ""],
) -> _PairStepState:
    """Return the state of the CRPS solver at ``weights``: the gradient and the stopping gap."""
    gradient = a - b @ weights
    return _PairStepState(
        weights, gradient, gradient @ weights - gradient.min(), jnp.asarray(iteration)
    )


def _crps_pair_step(
    b: Float[Array, " models models"],
    weights: Float[Array, " models"],
    gradient: Float[Array, " models"],
) -> Float[Array, " models"]:
    """Move weight between one pair of models by the exact minimizer along that direction.

    The weight goes from the model ``o`` with the largest gradient among the
    models that have weight to the model ``j`` with the smallest gradient.
    """
    j = gradient.argmin()
    o = jnp.where(weights > 0, gradient, -jnp.inf).argmax()
    curvature = 2.0 * b[o, j] - b[o, o] - b[j, j]
    convex = curvature > 0
    amount = (gradient[o] - gradient[j]) / jnp.where(convex, curvature, 1.0)
    amount = jnp.where(convex, jnp.minimum(amount, weights[o]), weights[o])
    return weights.at[j].add(amount).at[o].add(-amount)


@jax.jit
def _solve_crps_weights(
    a: Float[Array, " models"],
    b: Float[Array, " models models"],
    tol: Float[ArrayLike, ""],
    max_iter: Int[ArrayLike, ""],
) -> StackingSolution:
    """Run the loop of `crps_stacking_weights()`.

    It compiles once per number of models and dtype.
    """
    scale = (a - 0.5 * jnp.diagonal(b)).min()
    # near-exact forecasts give a scale that rounds to zero or below it: keep the unit then
    scale = jnp.where(scale > jnp.finfo(a.dtype).eps * a.min(), scale, 1.0)
    a, b = a / scale, b / scale
    equal = jnp.full(a.shape, 1.0 / a.shape[0], a.dtype)
    state = lax.while_loop(
        lambda state: (state.gap > tol) & (state.iteration < max_iter),
        lambda state: _pair_step_state(
            a, b, _crps_pair_step(b, state.weights, state.gradient), state.iteration + 1
        ),
        _pair_step_state(a, b, equal, 0),
    )
    weights = state.weights / state.weights.sum()
    return StackingSolution(jnp.where(jnp.isfinite(state.gap), weights, jnp.nan), state.gap)


@overload
def crps_stacking_weights(
    a: xr.DataArray, b: xr.DataArray, *, tol: float = 1e-6, max_iter: int = 10_000
) -> xr.Dataset: ...
@overload
def crps_stacking_weights(
    a: Float[ArrayLike, " models"],
    b: Float[ArrayLike, " models models"],
    *,
    tol: float = 1e-6,
    max_iter: int = 10_000,
) -> StackingSolution: ...
def crps_stacking_weights(
    a: Float[ArrayLike, " models"] | xr.DataArray,
    b: Float[ArrayLike, " models models"] | xr.DataArray,
    *,
    tol: float = 1e-6,
    max_iter: int = 10_000,
) -> StackingSolution | xr.Dataset:
    r"""Find the weights that minimize the CRPS of a mixture of forecasts.

    The function minimizes, over the weights $w$ on the simplex,

    $$
    f(w) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k,l} w_k w_l B_{kl} ,
    $$

    with exact steps along pairs of models. The objective is linear in the terms,
    so the solver takes their mean over the cells, and the caller chooses the mean:
    the plain mean for equal cell weights, a weighted mean over the window axis
    for recency weights, ``jax.numpy.nanmean`` to leave out a cell with a missing
    realized value. For a window bootstrap, take the per-window means once and
    map the solver over the resampled means with ``jax.vmap``.

    The terms are divided by the CRPS of the best single model, so ``tol`` is a
    fraction of that CRPS and does not depend on the unit of the data. A step
    moves weight from the model $o$ with the largest gradient among the models
    that have weight to the model $j$ with the smallest gradient. A step
    between two models does not depend on the scale of a third model, so one
    candidate with a very large CRPS does not slow the solver down. The loop
    stops when

    $$
    \text{gap}(w) = \nabla f(w)^\top w - \min_k \nabla f(w)_k
    $$

    is at most ``tol``. A small gap says that the point is stationary. It bounds
    $f(w) - \min f$ only when the estimated objective is convex. The exact
    objective is convex, but the estimate can lose convexity along a direction
    where two candidates are statistically the same, more often with few draws:
    use 50 draws or more.

    The weights are not regularized. With few windows they can be worse than
    equal weights on held-out windows, so always report equal weights next to
    the result.

    Parameters
    ----------
    a
        First term of `mixture_crps_terms()`, averaged over the cells, with shape
        ``(models,)``, or an ``xarray.DataArray`` with the one dimension
        ``model``.
    b
        Second term, averaged over the cells, with shape ``(models, models)``,
        or an ``xarray.DataArray`` with the dimensions ``model`` and
        ``model_other``.
    tol
        Largest gap at which the loop stops, as a fraction of the CRPS of the
        best single model.
    max_iter
        Largest number of steps.

    Returns
    -------
    StackingSolution or xarray.Dataset
        The weights and the gap that the loop tested. A NaN in the terms gives
        NaN weights. The function works under ``jax.jit`` and ``jax.vmap``.
        For labeled inputs, a Dataset with the variables ``weights`` (with the
        dimension ``model``) and ``gap`` in host memory.

    Raises
    ------
    ValueError
        With labeled inputs, if ``a`` has another dimension than ``model`` or
        ``b`` another dimension than ``model`` and ``model_other``: take the
        mean of the terms over the cell dimensions first.
    TypeError
        If one of ``a`` and ``b`` is labeled and the other is not.
    """
    if isinstance(a, xr.DataArray) or isinstance(b, xr.DataArray):
        return _labeled_crps_weights(a, b, tol=tol, max_iter=max_iter)
    a_arr = float_view(a)
    return _solve_crps_weights(a_arr, float_view(b), jnp.asarray(tol, a_arr.dtype), max_iter)


def _labeled_crps_weights(a: object, b: object, *, tol: float, max_iter: int) -> xr.Dataset:
    """Find the CRPS stacking weights of labeled terms.

    The labeled mode of `crps_stacking_weights()`.
    """
    dims = [list(getattr(term, "dims", ())) for term in (a, b)]
    if (
        isinstance(a, xr.DataArray)
        and isinstance(b, xr.DataArray)
        and (dims[0] != [Stacking.MODEL] or set(dims[1]) != {Stacking.MODEL, Stacking.MODEL_OTHER})
    ):
        msg = (
            f"a must have the one dimension {Stacking.MODEL!r} and b the dimensions "
            f"{Stacking.MODEL!r} and {Stacking.MODEL_OTHER!r}, but a has {dims[0]} and b has "
            f"{dims[1]}: take the mean of the terms over the cell dimensions first, for example "
            'terms.mean(["window", "step", "obs_dim"])'
        )
        raise ValueError(msg)
    weights, gap = apply_labeled(
        partial(crps_stacking_weights, tol=tol, max_iter=max_iter),
        (a, _follow_model(b)),
        ((Stacking.MODEL,), (Stacking.MODEL, Stacking.MODEL_OTHER)),
        ((Stacking.MODEL,), ()),
    )
    return xr.Dataset({Stacking.WEIGHTS: weights, Stacking.GAP: gap})


@overload
def stack_forecasts(
    rng_key: Array, draws: xr.DataArray, weights: xr.DataArray
) -> xr.DataArray: ...
@overload
def stack_forecasts(
    rng_key: Array,
    draws: Num[ArrayLike, " sample *cells models"],
    weights: Float[ArrayLike, " *weight_axes models"],
) -> Num[Array, " sample *cells"]: ...
def stack_forecasts(
    rng_key: Array,
    draws: Num[ArrayLike, " sample *cells models"] | xr.DataArray,
    weights: Float[ArrayLike, " *weight_axes models"] | xr.DataArray,
) -> Num[Array, " sample *cells"] | xr.DataArray:
    r"""Draw sample paths from a mixture of forecasts.

    Every sample path gets one number $u$ in $[0, 1)$ and takes, at each cell,
    the draw of the first model whose cumulative weight is above $u$. The
    numbers are stratified: one in each interval of length $1 / S$, in random
    order. So:

    - Every cell has the exact mixture marginal, and the cumulative share of the
      models among the $S$ paths is within $1 / S$ of the cumulative weight.
    - With one weight vector, every sample path comes from one model, also
      across the series of a panel.
    - With weights that change by cell, a path changes model only where the
      cumulative weights cross its $u$, and it has a jump there. With three or
      more models the number of changes depends on the order of the model axis.
    - One $u$ couples every cell of a path, also across series. For an
      independent choice per series, call the function per series with split
      keys.

    A mixture of calibrated forecasts is overdispersed: its coverage is above
    nominal (Gneiting and Ranjan 2013).

    Parameters
    ----------
    rng_key
        PRNG key.
    draws
        Forecast draws with shape ``(sample, *cells, models)``. Integer draws
        stay integer. Or an ``xarray.DataArray`` with the dimensions
        ``sample`` and ``model``, such as the variable ``draws`` of
        `stacking_cells()`.
    weights
        Model weights with shape ``(models,)`` or any shape that broadcasts to
        ``(*cells, models)`` without making it larger. Write weights per
        horizon step as ``(future, 1, models)`` for cells
        ``(window, future, obs)``, because ``(future, models)`` is read along
        the last cell axis. Concrete weights must be finite, not negative, and
        sum to one along the model axis
        (`~~numpyro_forecast.validation.require_simplex_weights()` gives the
        tolerance). Traced weights (under ``jax.jit`` or ``jax.vmap``) are not
        checked. With labeled ``draws``, an ``xarray.DataArray`` with the
        dimension ``model`` and any of the cell dimensions of ``draws``.

    Returns
    -------
    Num[Array, "sample *cells"] or xarray.DataArray
        One draw of the mixture per sample path and cell, with the dtype of
        ``draws``. For labeled inputs, a NumPy-backed array in host memory
        with the dimension ``window`` right after ``sample``; the draws go to
        the default device in chunks of windows of at most ``2**24`` values,
        and every chunk uses the same numbers $u$, so the result is the one of
        the array mode.

    Raises
    ------
    ValueError
        If ``weights`` would enlarge the cells, or if concrete weights are not
        on the simplex. With labeled inputs, if ``draws`` lacks the dimension
        ``sample`` or ``model``, if ``weights`` has a dimension that ``draws``
        does not have, or if the two arguments differ on the coordinates of a
        shared dimension.
    TypeError
        If one of ``draws`` and ``weights`` is labeled and the other is not.

    References
    ----------
    Tilmann Gneiting, Roopesh Ranjan (2013). "Combining predictive distributions".
    *Electronic Journal of Statistics*.
    """
    if isinstance(draws, xr.DataArray) or isinstance(weights, xr.DataArray):
        return _labeled_stack_forecasts(rng_key, draws, weights)
    draws_arr = jnp.asarray(draws)
    require_mixture_weights(weights, draws_arr.shape[1:])
    key_order, key_u = random.split(rng_key)
    num = draws_arr.shape[0]
    u = (random.permutation(key_order, num) + random.uniform(key_u, (num,))) / num
    u = u.reshape((num,) + (1,) * (draws_arr.ndim - 1))
    cumulative = jnp.cumsum(float_view(weights), axis=-1)
    # the second condition skips a model only while weight is left to its right, so a u
    # that float32 rounds to 1.0 never selects a last model of weight zero
    index = ((u >= cumulative[..., :-1]) & (cumulative[..., :-1] < cumulative[..., -1:])).sum(
        axis=-1, keepdims=True
    )
    index = jnp.broadcast_to(index, (*draws_arr.shape[:-1], 1))
    return jnp.take_along_axis(draws_arr, index, axis=-1)[..., 0]


def _labeled_stack_forecasts(rng_key: Array, draws: object, weights: object) -> xr.DataArray:
    """Draw sample paths from a mixture of labeled forecasts, one chunk of windows at a time.

    The labeled mode of `stack_forecasts()`. Every chunk uses ``rng_key``
    unsplit, so a path has the same number $u$ in every window.
    """
    if not isinstance(draws, xr.DataArray) or not isinstance(weights, xr.DataArray):
        msg = (
            "labeled draws and labeled weights go together: both must be an xarray.DataArray, "
            f"got {type(draws).__name__} and {type(weights).__name__}"
        )
        raise TypeError(msg)
    cells = cell_dims(draws, Stacking.SAMPLE, Stacking.MODEL, first=Stacking.WINDOW)
    draws = draws.transpose(Stacking.SAMPLE, *cells, Stacking.MODEL)
    template = draws.isel({Stacking.SAMPLE: 0}, drop=True)
    extra = [str(dim) for dim in weights.dims if dim not in template.dims]
    if extra:
        msg = (
            f"the weights have the dimensions {extra}, which the draws do not have: labeled "
            f"weights take the dimensions {list(template.dims)} of the draws"
        )
        raise ValueError(msg)
    xr.align(template, weights, join="exact")
    # full size on the cells, so the weights of some windows are the slice of those windows
    weights = weights.broadcast_like(template).transpose(*cells, Stacking.MODEL)
    # np.concatenate copies the chunks: without a window, the one part is copied to be writable
    one = Stacking.WINDOW not in cells
    parts = map_dim(
        lambda d, w: to_host(stack_forecasts(rng_key, d, w), copy=one),
        Stacking.WINDOW,
        draws,
        weights,
    )
    paths = parts[0] if one else np.concatenate(parts, axis=1)
    return draws.isel({Stacking.MODEL: 0}, drop=True).copy(data=paths)


@overload
def log_score(log_density: xr.DataArray, weights: xr.DataArray) -> xr.DataArray: ...
@overload
def log_score(
    log_density: Float[ArrayLike, " *cells models"],
    weights: Float[ArrayLike, " *weight_axes models"],
) -> Float[Array, " *cells"]: ...
def log_score(
    log_density: Float[ArrayLike, " *cells models"] | xr.DataArray,
    weights: Float[ArrayLike, " *weight_axes models"] | xr.DataArray,
) -> Float[Array, " *cells"] | xr.DataArray:
    r"""Evaluate the log density of a mixture of forecasts per cell.

    With $L_{ck}$ the log density of the realized value of cell $c$ under model
    $k$, the result is

    $$
    \log \sum_k w_k \exp L_{ck} ,
    $$

    computed in log space. Its mean over the cells is the objective of
    `stacking_weights()`, so it is the held-out score of a weight vector.

    Parameters
    ----------
    log_density
        Log densities with shape ``(*cells, models)``, or an
        ``xarray.DataArray`` with the dimension ``model``, such as the
        variable ``log_density`` of `stacking_cells()`.
    weights
        Model weights with shape ``(models,)`` or any shape that broadcasts to
        ``(*cells, models)`` without making it larger. Write weights per
        horizon step as ``(future, 1, models)`` for cells
        ``(window, future, obs)``, because ``(future, models)`` is read along
        the last cell axis. Concrete weights must be finite, not negative, and
        sum to one along the model axis
        (`~~numpyro_forecast.validation.require_simplex_weights()` gives the
        tolerance). Traced weights (under ``jax.jit`` or ``jax.vmap``) are not
        checked. Labeled weights are an ``xarray.DataArray`` with the dimension
        ``model``. Their other dimensions are matched by name: a cell
        dimension applies the weights per cell, and a new dimension, such as
        the draws of a posterior of the weights, becomes a dimension of the
        result.

    Returns
    -------
    Float[Array, "*cells"] or xarray.DataArray
        The log score of the mixture per cell, in nats. Higher is better. For
        labeled inputs, a NumPy-backed array in host memory.

    Raises
    ------
    ValueError
        If ``weights`` would enlarge the cells, or if concrete weights are not
        on the simplex. With labeled inputs, if an argument lacks the
        dimension ``model``, or if the two arguments differ on the coordinates
        of a shared dimension.
    TypeError
        If one of ``log_density`` and ``weights`` is labeled and the other is not.
    """
    if isinstance(log_density, xr.DataArray) or isinstance(weights, xr.DataArray):
        _require_labeled_simplex(weights)
        return apply_labeled(
            log_score,
            (log_density, weights),
            ((Stacking.MODEL,), (Stacking.MODEL,)),
            map_last=True,
        )
    log_p, w = float_view(log_density), float_view(weights)
    require_mixture_weights(weights, log_p.shape)
    return logsumexp(log_p, b=w, axis=-1)


def _log_score_and_gradient(
    log_density: Float[Array, " *cells models"],
    cell_weights: Float[Array, " *cells"],
    weights: Float[Array, " models"],
) -> _ScoreGradient:
    """Return the mean log score of a mixture and its gradient in the weights.

    The cell weights must sum to one.
    """
    pi = cell_weights[..., None]
    mixture = logsumexp(log_density, b=weights, axis=-1, keepdims=True)
    # pi sums to one, so one plus a sum of small terms keeps the float32 gradient near one
    gradient = 1.0 + (pi * jnp.expm1(log_density - mixture)).sum(
        axis=tuple(range(log_density.ndim - 1))
    )
    return _ScoreGradient((pi * mixture).sum(), gradient)


def _squarem_jump(
    weights: Float[Array, " models"], once: Float[Array, " models"], twice: Float[Array, " models"]
) -> Float[Array, " models"]:
    """Extrapolate from two fixed-point updates with SQUAREM (Varadhan and Roland 2008).

    The result can have negative entries, and it is NaN when the two updates
    do not move: the caller tests it before use.
    """
    r = once - weights
    v = (twice - once) - r
    alpha = jnp.minimum(-jnp.sqrt((r @ r) / (v @ v)), -1.0)
    jump = weights - 2.0 * alpha * r + alpha**2 * v
    # the sum of the jump is off one by the rounding of w times (1 - alpha) ** 2
    return jump / jump.sum()


def _squarem_step(
    state: _SquaremState,
    log_density: Float[Array, " *cells models"],
    cell_weights: Float[Array, " *cells"],
) -> _SquaremState:
    """Take one iteration of the solver of `stacking_weights()`.

    The last resort is the first fixed-point update, which never lowers the score.
    """
    weights = state.weights
    once = weights * state.gradient
    once_score, once_gradient = _log_score_and_gradient(log_density, cell_weights, once)
    twice = once * once_gradient
    jump = _squarem_jump(weights, once, twice)
    # on the simplex: finite, no negative weight, and no weight of zero that comes back
    on_simplex = jnp.isfinite(jump).all() & ((jump > 0) | ((jump == 0) & (weights == 0))).all()
    candidate = jnp.where(on_simplex, jump, twice)
    candidate_score, candidate_gradient = _log_score_and_gradient(
        log_density, cell_weights, candidate
    )
    accept = candidate_score >= state.score
    gradient = jnp.where(accept, candidate_gradient, once_gradient)
    return _SquaremState(
        jnp.where(accept, candidate, once),
        jnp.where(accept, candidate_score, once_score),
        gradient,
        gradient.max() - 1.0,
        state.iteration + 1,
    )


@jax.jit
def _solve_log_score_weights(
    log_density: Float[Array, " *cells models"],
    cell_weights: Float[Array, " *cells"],
    tol: Float[ArrayLike, ""],
    max_iter: Int[ArrayLike, ""],
) -> StackingSolution:
    """Run the loop of `stacking_weights()`.

    It compiles once per shape and dtype.
    """
    pi = jnp.where(cell_weights >= 0, cell_weights, jnp.nan)[..., None]
    log_p = jnp.where(pi > 0, log_density - log_density.max(axis=-1, keepdims=True), 0.0)
    pi = (pi / pi.sum())[..., 0]
    num = log_p.shape[-1]
    equal = jnp.full((num,), 1.0 / num, log_p.dtype)
    score, gradient = _log_score_and_gradient(log_p, pi, equal)
    state = lax.while_loop(
        lambda state: (state.gap > tol) & (state.iteration < max_iter),
        lambda state: _squarem_step(state, log_p, pi),
        _SquaremState(equal, score, gradient, gradient.max() - 1.0, jnp.asarray(0)),
    )
    weights = state.weights / state.weights.sum()
    return StackingSolution(jnp.where(jnp.isfinite(state.gap), weights, jnp.nan), state.gap)


@overload
def stacking_weights(
    log_density: xr.DataArray,
    *,
    cell_weights: xr.DataArray | None = None,
    tol: float = 1e-6,
    max_iter: int = 10_000,
) -> xr.Dataset: ...
@overload
def stacking_weights(
    log_density: Float[ArrayLike, " *cells models"],
    *,
    cell_weights: Real[ArrayLike, " *#cells"] | Bool[ArrayLike, " *#cells"] | None = None,
    tol: float = 1e-6,
    max_iter: int = 10_000,
) -> StackingSolution: ...
def stacking_weights(
    log_density: Float[ArrayLike, " *cells models"] | xr.DataArray,
    *,
    cell_weights: Real[ArrayLike, " *#cells"]
    | Bool[ArrayLike, " *#cells"]
    | xr.DataArray
    | None = None,
    tol: float = 1e-6,
    max_iter: int = 10_000,
) -> StackingSolution | xr.Dataset:
    r"""Find the weights that maximize the log score of a mixture of forecasts.

    With $L_{ck}$ the log density of the realized value of cell $c$ under model
    $k$, $p_{ck} = \exp L_{ck}$ and cell weights $\pi_c$, the function maximizes,
    over the weights $w$ on the simplex,

    $$
    f(w) = \frac{\sum_c \pi_c \log \sum_k w_k p_{ck}}{\sum_c \pi_c} .
    $$

    This is complete-pooling stacking: one weight vector for all cells (Yao et
    al. 2018). The solver starts from the fixed-point update for mixture
    weights (Cover 1984), which is also the EM step for mixture proportions
    with known components:

    $$
    g_k(w) = \frac{1}{\sum_c \pi_c} \sum_c \pi_c \frac{p_{ck}}{\sum_l w_l p_{cl}},
    \qquad w_k \leftarrow w_k g_k(w) .
    $$

    This update keeps the weights on the simplex and never lowers the score,
    but it needs thousands of steps when one model takes almost all the weight.
    So each iteration extrapolates from two updates with the squared iterative
    method SQUAREM (Varadhan and Roland 2008). The loop keeps the extrapolated
    point only when it is on the simplex and its score is not below the score
    of the current point, and takes plain updates otherwise. The weights stay
    on the simplex and the score never decreases. $g$ is the gradient of $f$
    and $f$ is concave, so

    $$
    \max_w f - f(w) \le \text{gap}(w) = \max_k g_k(w) - 1 ,
    $$

    and the loop stops when the gap is at most ``tol``. With ``max_iter``
    reached, the weights are still a valid point and the gap is its bound. In
    float32 the gap moves in steps of about $10^{-7}$, so the bound holds to
    about ``2 * tol`` at the default ``tol``.

    Each cell is first shifted by its largest log density, so very low
    densities do not underflow, and a cell with weight zero is replaced by
    zeros. So ``cell_weights`` of zero leave out a cell with a missing realized
    value or with no finite density.

    The cost is two passes over the cells per iteration. With the true
    distribution among three models on 20,000 cells in float64, the loop needs
    49 passes, where the plain update needs 2,687. Models that are almost the
    same get no such gain, because the extrapolated point leaves the simplex: 8
    models with means $10^{-3}$ apart on 300 cells are at a gap of
    $3 \cdot 10^{-5}$ after 10,000 iterations.

    Stacking weights are not posterior model probabilities, and a model with
    weight zero is not thereby wrong: the other models already cover what it
    predicts. The weights are not regularized. With few windows they can be
    worse than equal weights on held-out windows. Shrink them by hand,
    ``(1 - lam) * w + lam / K`` with ``lam`` chosen on held-out windows, and
    always report equal weights next to the result.

    Parameters
    ----------
    log_density
        Log densities with shape ``(*cells, models)``, or an
        ``xarray.DataArray`` with the dimension ``model``, such as the
        variable ``log_density`` of `stacking_cells()`. Every other dimension
        is a cell dimension.
    cell_weights
        Weights of the cells, not negative, with any shape that broadcasts to
        ``(*cells)`` without making it larger: one weight per window has shape
        ``(window, 1, 1)`` for cells ``(window, future, obs)``. All one by
        default. A boolean or integer mask is cast to the float dtype. Use them
        for recency weights along the window axis or for a window bootstrap.
        With a labeled ``log_density``, an ``xarray.DataArray`` with any of
        its cell dimensions: one weight per window has the one dimension
        ``window``.
    tol
        Largest gap at which the loop stops, in nats per cell.
    max_iter
        Largest number of iterations, with two passes over the cells each.

    Returns
    -------
    StackingSolution or xarray.Dataset
        The weights and the gap that the loop tested. The weights are NaN when
        a cell with positive weight has a NaN or has a density of zero under
        every model, when a cell weight is negative or NaN, and when the cell
        weights are all zero. The function works under ``jax.jit`` and
        ``jax.vmap``. For a labeled ``log_density``, a Dataset with the
        variables ``weights`` (with the dimension ``model``) and ``gap`` in
        host memory.

    Raises
    ------
    ValueError
        With labeled inputs, if ``log_density`` lacks the dimension ``model``,
        if ``cell_weights`` has a dimension that ``log_density`` does not
        have, or if the two differ on the coordinates of a shared dimension.
    TypeError
        If ``log_density`` is labeled and ``cell_weights`` is an array.

    References
    ----------
    Thomas M. Cover (1984). "An algorithm for maximizing expected log investment
    return". *IEEE Transactions on Information Theory*.

    Ravi Varadhan, Christophe Roland (2008). "Simple and Globally Convergent
    Methods for Accelerating the Convergence of Any EM Algorithm". *Scandinavian
    Journal of Statistics*.

    Yuling Yao, Aki Vehtari, Daniel Simpson, Andrew Gelman (2018). "Using Stacking
    to Average Bayesian Predictive Distributions". *Bayesian Analysis*.
    """
    if isinstance(log_density, xr.DataArray) or isinstance(cell_weights, xr.DataArray):
        return _labeled_stacking_weights(log_density, cell_weights, tol=tol, max_iter=max_iter)
    log_p = float_view(log_density)
    pi = jnp.broadcast_to(
        jnp.asarray(1.0 if cell_weights is None else cell_weights, log_p.dtype), log_p.shape[:-1]
    )
    return _solve_log_score_weights(log_p, pi, jnp.asarray(tol, log_p.dtype), max_iter)


def _labeled_stacking_weights(
    log_density: object, cell_weights: object, *, tol: float, max_iter: int
) -> xr.Dataset:
    """Find the log-score stacking weights of labeled log densities.

    The labeled mode of `stacking_weights()`.
    """
    if not isinstance(log_density, xr.DataArray) or not isinstance(
        cell_weights, xr.DataArray | None
    ):
        msg = (
            "a labeled log_density and labeled cell_weights go together: both must be an "
            f"xarray.DataArray, got {type(log_density).__name__} and "
            f"{type(cell_weights).__name__}"
        )
        raise TypeError(msg)
    cells = cell_dims(log_density, Stacking.MODEL, first=Stacking.WINDOW)
    log_density = log_density.transpose(*cells, Stacking.MODEL)
    template = log_density.isel({Stacking.MODEL: 0}, drop=True)
    pi = None
    if cell_weights is not None:
        xr.align(template, cell_weights, join="exact")
        pi = cell_weights.broadcast_like(template).transpose(*cells).values
    weights, gap = to_host(
        stacking_weights(log_density.values, cell_weights=pi, tol=tol, max_iter=max_iter),
        copy=True,
    )
    coords = (
        {Stacking.MODEL: log_density[Stacking.MODEL].values}
        if Stacking.MODEL in log_density.coords
        else {}
    )
    return xr.Dataset(
        {
            Stacking.WEIGHTS: xr.DataArray(weights, dims=Stacking.MODEL, coords=coords),
            Stacking.GAP: xr.DataArray(gap),
        }
    )


def _unstack_windows(result: VectorizedBacktestResult, thin: int = 1) -> list[BacktestResult]:
    """List every ``thin``-th window of a vectorized backtest as a `BacktestResult`.

    A window is a view of the one host copy of its field, so the host holds
    the kept predictions twice while the cells are stacked.
    """
    times = [np.asarray(value)[::thin].tolist() for value in (result.t0, result.t1, result.t2)]
    # The window axis is first, so each item of a field is one window.
    # shortcut: a field is copied to the host whole before it is stacked; read it window by
    # window when the predictions of a vectorized backtest no longer fit the host twice.
    columns = [
        [None] * len(times[0])
        if value is None
        else host_array(value if thin == 1 else value[::thin])
        for value in (result.predictions, result.truth, result.log_density, result.log_density_ess)
    ]
    rows = zip(*times, *columns, strict=True)
    return [
        BacktestResult(
            t0=t0,
            t1=t1,
            t2=t2,
            num_samples=result.num_samples,
            walltime=float("nan"),
            metrics={},
            prediction=prediction,
            truth=truth,
            log_density=log_density,
            log_density_ess=log_density_ess,
        )
        for t0, t1, t2, prediction, truth, log_density, log_density_ess in rows
    ]


def _window_results(
    result: Sequence[BacktestResult] | VectorizedBacktestResult, thin: int
) -> list[BacktestResult]:
    """List every ``thin``-th window of a backtest as a `BacktestResult`."""
    if isinstance(result, VectorizedBacktestResult):
        return _unstack_windows(result, thin)
    return list(result[::thin])


def _describe_window(name: str, window: int, result: BacktestResult) -> str:
    """Name one window of one model in an error message."""
    return f"model {name!r}, window {window} (t1={result.t1}, t2={result.t2})"


def _require_complete_fields(windows: Mapping[str, Sequence[BacktestResult]]) -> None:
    """Raise ``ValueError`` when some models hold the draws or the densities and others do not."""
    no_draws = [name for name, rows in windows.items() if any(r.prediction is None for r in rows)]
    no_density = [
        name
        for name, rows in windows.items()
        if any(r.log_density is None or r.log_density_ess is None for r in rows)
    ]
    require_all_or_none(no_draws, len(windows), "forecast draws", "keep_predictions=True")
    require_all_or_none(no_density, len(windows), "forecast log densities", "log_density=True")


def _window_truths(windows: Mapping[str, Sequence[BacktestResult]]) -> dict[str, list[np.ndarray]]:
    """Return the truth of every window of every model as NumPy arrays, or raise without one."""
    truths: dict[str, list[np.ndarray]] = {}
    for name, rows in windows.items():
        truths[name] = []
        for window, result in enumerate(rows):
            if result.truth is None:
                msg = (
                    f"{_describe_window(name, window, result)} has no truth: run the backtest "
                    "with keep_predictions=True or log_density=True"
                )
                raise ValueError(msg)
            truths[name].append(host_array(result.truth))
    return truths


def _require_cell_shapes(
    windows: Mapping[str, Sequence[BacktestResult]], truths: Mapping[str, Sequence[np.ndarray]]
) -> None:
    """Raise ``ValueError`` unless the truth and the draws of every window have one shape.

    The reference is window 0 of the first model.
    """
    first_name, first = next(iter(windows.items()))
    shape = truths[first_name][0].shape
    first_draws = first[0].prediction
    num_draws = None if first_draws is None else first_draws.shape[0]
    for name, rows in windows.items():
        for window, result in enumerate(rows):
            truth_shape, draws = truths[name][window].shape, result.prediction
            if truth_shape != shape:
                msg = (
                    f"{_describe_window(name, window, result)}: the truth has shape "
                    f"{truth_shape}, but window 0 of model {first_name!r} has shape {shape}"
                )
                raise ValueError(msg)
            if draws is not None and draws.shape != (num_draws, *shape):
                msg = (
                    f"{_describe_window(name, window, result)}: the draws have shape "
                    f"{draws.shape}, but the cells need {(num_draws, *shape)}: the sample count "
                    f"of window 0 of model {first_name!r}, then the shape of the truth"
                )
                raise ValueError(msg)


def _require_same_truth(
    windows: Mapping[str, Sequence[BacktestResult]], truths: Mapping[str, Sequence[np.ndarray]]
) -> None:
    """Raise ``ValueError`` unless every model was scored on the truth of the first model.

    Missing values (NaN) at the same cells compare equal.
    """
    first_name = next(iter(windows))
    for name, rows in windows.items():
        for window, result in enumerate(rows):
            if not np.array_equal(
                truths[name][window], truths[first_name][window], equal_nan=True
            ):
                msg = (
                    f"{_describe_window(name, window, result)}: the truth is not the truth of "
                    f"model {first_name!r}, so the two models were scored on different values "
                    "(for example with different transform functions)"
                )
                raise ValueError(msg)


def _stack_windows(
    values: Sequence[Sequence[Array | np.ndarray | None]], *, window_axis: int
) -> np.ndarray | None:
    """Stack the arrays ``values[model][window]`` along a window axis and a last model axis.

    The result is filled one window at a time, so an array on an accelerator
    is copied once and the transient is one window. ``window_axis`` is 0 for a
    field without a sample axis and 1 for the draws.
    """
    arrays = [[value for value in windows if value is not None] for windows in values]
    if any(len(kept) < len(windows) for kept, windows in zip(arrays, values, strict=True)):
        return None  # a window lacks the field: after the check of the fields, no model holds it
    first = arrays[0][0]
    shape = (*first.shape[:window_axis], len(arrays[0]), *first.shape[window_axis:], len(arrays))
    dtype = jnp.result_type(*{value.dtype for windows in arrays for value in windows})
    stacked = np.empty(shape, dtype)
    for model, windows in enumerate(arrays):
        for window, value in enumerate(windows):
            stacked[(slice(None),) * window_axis + (window, ..., model)] = host_array(value)
    return stacked


def _stack_densities(
    models: Sequence[Sequence[BacktestResult]], cell_shape: tuple[int, ...]
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Stack the log densities and their effective sample sizes, or return ``(None, None)``.

    Both are kept only when every window of every model holds them with the
    cell shape of the truth.
    """
    density = [[r.log_density for r in rows] for rows in models]
    ess = [[r.log_density_ess for r in rows] for rows in models]
    # a transform that changes the shape of the truth leaves the densities without a truth
    if any(
        value is None or value.shape != cell_shape
        for windows in (*density, *ess)
        for value in windows
    ):
        return None, None
    return _stack_windows(density, window_axis=0), _stack_windows(ess, window_axis=0)


def _cells_dataset(
    models: Sequence[str],
    t1: Sequence[int],
    t2: Sequence[int],
    truth: np.ndarray,
    *,
    draws: np.ndarray | None = None,
    log_density: np.ndarray | None = None,
    log_density_ess: np.ndarray | None = None,
) -> xr.Dataset:
    """Name the dimensions of the stacked cells of several backtests.

    The last step of `stacking_cells()`, which documents the names. The truth
    has the window axis first, the draws have shape
    ``(sample, *truth.shape, models)`` and the two density fields
    ``(*truth.shape, models)``.
    """
    inner = (Stacking.STEP, Dim.OBS_DIM)[: truth.ndim - 1]
    batch = [f"{Stacking.BATCH_PREFIX}{i}" for i in range(truth.ndim - 1 - len(inner))]
    cells = (Stacking.WINDOW, *batch, *inner)
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {Stacking.TRUTH: (cells, truth)}
    if draws is not None:
        data_vars[Stacking.DRAWS] = ((Stacking.SAMPLE, *cells, Stacking.MODEL), draws)
    if log_density is not None and log_density_ess is not None:
        data_vars[Stacking.LOG_DENSITY] = ((*cells, Stacking.MODEL), log_density)
        data_vars[Stacking.LOG_DENSITY_ESS] = ((*cells, Stacking.MODEL), log_density_ess)
    coords = {
        **{dim: np.arange(size) for dim, size in zip(cells, truth.shape, strict=True)},
        Stacking.MODEL: list(models),
        Stacking.T1: (Stacking.WINDOW, np.asarray(t1)),
        Stacking.T2: (Stacking.WINDOW, np.asarray(t2)),
    }
    return xr.Dataset(data_vars, coords=coords)


def stacking_cells(
    results: Mapping[str, Sequence[BacktestResult] | VectorizedBacktestResult],
    *,
    thin: int = 1,
) -> xr.Dataset:
    """Stack the results of several backtests into one labeled Dataset.

    A cell is one value of the truth: one test window, one forecast step and
    one observation column (and one index of every batch axis). The models
    must have scored the same test blocks, and the blocks must not overlap, so
    that each cell counts once. The truth comes from the results
    (``BacktestResult.truth``, ``VectorizedBacktestResult.truth``) and not
    from the data, so the draws and the truth of a cell are on the same scale
    when a backtest ran with a ``transform``. The training start ``t0`` is not
    compared: a rolling and an expanding backtest with the same test blocks
    stack. The results of `~~numpyro_forecast.evaluate.backtest()` and of
    `~~numpyro_forecast.evaluate.backtest_vectorized()` can be mixed. The next
    step is `mixture_crps_terms()` for the draws and `stacking_weights()` for
    the densities. One backtest per candidate model gives the cells:

    ```python
    results = {
        name: backtest(
            rng_key,
            model_fn,
            data,
            covariates,
            fit_fn=fit_fn,
            min_train_window=140,
            test_window=14,
            stride=14,
            num_samples=400,
            keep_predictions=True,
        )
        for name, model_fn in candidates.items()
    }
    cells = stacking_cells(results)
    cells["draws"].dims  # ("sample", "window", "step", "obs_dim", "model")
    ```

    **Memory.** The Dataset holds NumPy arrays in host memory. Each variable
    is allocated once and filled one window at a time, so an array on an
    accelerator is copied to the host once, with one window in transit. A
    vectorized result is moved one field at a time. The results keep their own
    arrays: for a large panel, keep the draws of the backtest on the host in
    the first place (the default forecast of
    `~~numpyro_forecast.evaluate.backtest()` does so with
    ``keep_predictions=True``, and a ``forecast_fn`` of your own can pass
    ``device="host"`` to `~~numpyro_forecast.predictive.forecast()`).

    Parameters
    ----------
    results
        Mapping of model name to the result of its backtest: the list that
        `backtest()` returns or the `VectorizedBacktestResult` of
        `backtest_vectorized()`, run with ``keep_predictions=True`` for the
        draws and with ``log_density=True`` for the densities. The key order
        is the order of the dimension ``model``.
    thin
        Keep every ``thin``-th window of every result (``[::thin]``), before
        any check. A backtest that ran with ``stride=1`` and
        ``test_window=h`` is usable with ``thin=h`` without a new run.

    Returns
    -------
    xarray.Dataset
        The cells:

        - ``truth`` with the dimensions ``(window, *batch, step, obs_dim)``.
          An axis of the truth between ``window`` and ``step`` is named
          ``batch_0``, ``batch_1``, ... (rename it with ``Dataset.rename``),
          and a truth with fewer than three axes drops names from the right.
        - ``draws`` with ``(sample, window, *batch, step, obs_dim, model)``,
          when every result kept its predictions. The draws of all models
          have their joint dtype under the promotion rules of JAX: integer
          draws of a count model next to a float model become float.
        - ``log_density`` and ``log_density_ess`` with
          ``(window, *batch, step, obs_dim, model)``, when every result holds
          them with the shape of its truth (a ``transform`` that changes the
          shape of the truth leaves the densities, which are on the scale of
          the data, without a matching truth).

        The coordinate ``model`` holds the keys of ``results``, and ``t1``
        and ``t2`` hold the test block of each window. ``step`` counts the
        forecast steps of a window from zero, so the time index of a cell is
        ``t1 + step`` when no ``transform`` changed the time axis. Every cell
        dimension has the positions ``0, 1, ...`` as its coordinate, so two
        arrays that were sliced in different ways do not combine: the labeled
        functions raise.

    Raises
    ------
    ValueError
        If ``thin`` is below 1, if ``results`` is empty or a model has no
        window, or, with the model and the window in the message: if the
        models did not score the same ``(t1, t2)`` test blocks, if the blocks
        have different lengths (pass ``test_window`` to the backtest), if two
        blocks overlap (use ``stride >= test_window`` or ``thin``), if a
        result has no ``truth`` (run the backtest with
        ``keep_predictions=True`` or ``log_density=True``), if the shapes of
        the truth or the shapes
        or sample counts of the draws differ, or if the truth of a model is
        not the truth of the first model (for example after different
        ``transform`` functions). Also if some models hold the draws or the
        densities and another model does not: the message names that model
        and the flag to set (``keep_predictions=True``, ``log_density=True``).
    """
    if thin < 1:
        msg = f"thin must be 1 or more, got {thin}"
        raise ValueError(msg)
    windows = {name: _window_results(result, thin) for name, result in results.items()}
    require_stackable_blocks(
        {name: [(r.t1, r.t2) for r in rows] for name, rows in windows.items()}
    )
    _require_complete_fields(windows)  # draws and densities: every model or no model
    truths = _window_truths(windows)
    _require_cell_shapes(windows, truths)
    _require_same_truth(windows, truths)
    truth = np.stack(next(iter(truths.values())))  # (window, *cells)
    models = list(windows.values())
    density, ess = _stack_densities(models, truth.shape[1:])
    return _cells_dataset(
        list(windows),
        [r.t1 for r in models[0]],
        [r.t2 for r in models[0]],
        truth,
        draws=_stack_windows([[r.prediction for r in rows] for rows in models], window_axis=1),
        log_density=density,
        log_density_ess=ess,
    )
