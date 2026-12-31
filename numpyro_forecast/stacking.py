r"""Model stacking: weights for a mixture of forecast distributions.

Stacking combines the forecasts of $K$ models into one forecast distribution
$\sum_k w_k p_k$, with weights $w$ on the simplex that are learned from the
cells of a backtest. A cell is one realized value: one window, one series, one
horizon step and one column of the data.

**Array layout.** Every function of this module but `stacking_cells()` takes
plain arrays. The sample axis is first, the model axis is last, and the cell
axes are between them: draws have shape ``(sample, *cells, models)``, and a
per-cell quantity has shape ``(*cells, models)``. Weights have shape
``(models,)`` or any shape that broadcasts to ``(*cells, models)`` without
making it larger. A weight array that would enlarge the cells raises
``ValueError``. The check cannot see a misplaced axis of the same length, so
write weights that change by horizon step with every axis to their right:
``(future, 1, models)`` for cells ``(window, future, obs)``.

`stacking_cells()` stacks the results of several backtests into the arrays that
the other functions take. It is the only function of this module that knows the
result classes of `~~numpyro_forecast.evaluate`.

**Two routes to the weights.**

- From forecast draws: `mixture_crps_terms()` reduces the draws and the realized
  values to the two terms of the CRPS of a mixture, `crps_stacking_weights()`
  minimizes that CRPS, and `mixture_crps()` scores any weights on held-out cells.
  This route works for every model that returns forecast draws.
- From log densities of the realized values: `stacking_weights()` maximizes the
  log score of the mixture, and `log_score()` scores any weights on held-out
  cells.

`stack_forecasts()` then draws sample paths from the mixture.

The weights of the first route, from draws of shape
``(sample, window, future, obs, models)``:

```python
from jax import random

from numpyro_forecast.stacking import (
    crps_stacking_weights,
    mixture_crps,
    mixture_crps_terms,
    stack_forecasts,
)

a, b = mixture_crps_terms(draws, truth)
solution = crps_stacking_weights(a.mean(axis=(0, 1, 2)), b.mean(axis=(0, 1, 2)))
score = mixture_crps(a_test, b_test, solution.weights).mean()
paths = stack_forecasts(random.PRNGKey(0), draws_test, solution.weights)
```

Learn the weights on some windows and score them on other windows, and report
the score of equal weights next to the result.

References
----------
Yuling Yao, Aki Vehtari, Daniel Simpson, Andrew Gelman (2018). "Using Stacking
to Average Bayesian Predictive Distributions". *Bayesian Analysis*.
"""

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any, NamedTuple, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from jax.core import Tracer
from jax.scipy.special import logsumexp
from jax.typing import ArrayLike
from jaxtyping import Bool, Float, Num, Real

from numpyro_forecast.evaluate import BacktestResult, VectorizedBacktestResult
from numpyro_forecast.metrics import crps_empirical
from numpyro_forecast.offload import float_view
from numpyro_forecast.typing import Array


class StackingSolution(NamedTuple):
    """Weights of a stacking solver and the number that says how far it is from done.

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


def _require_weights_fit(weights: ArrayLike, cells_shape: tuple[int, ...]) -> None:
    """Raise when ``weights`` enlarge ``cells_shape`` or are concrete and off the simplex.

    ``cells_shape`` is ``(*cells, models)``. The shape check also runs under
    ``jax.jit`` and ``jax.vmap``. The simplex check reads values, so it skips
    traced weights.
    """
    weights_shape = jnp.shape(weights)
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
    if not isinstance(weights, Tracer):
        # NumPy, because a jax operation on a constant is traced inside jax.jit
        host = np.asarray(weights)
        on_simplex = (
            np.isfinite(host).all()
            and (host >= 0).all()
            and (np.abs(host.sum(axis=-1) - 1.0) <= 1e-5).all()
        )
        if not on_simplex:
            msg = (
                "weights must be finite, not negative, and sum to one along the model axis "
                "within 1e-5"
            )
            raise ValueError(msg)


def _half_mean_difference(z: Float[Array, " sample *batch"]) -> Float[Array, " *batch"]:
    """Return half the mean of ``|z[i] - z[j]|`` over all pairs, from one sort.

    The reference point of the CRPS is the sample mean, so the two terms that
    cancel are small and float32 keeps the result.
    """
    center = z.mean(axis=0)
    return jnp.abs(z - center).mean(axis=0) - crps_empirical(z, center)


@jax.jit
def _mixture_crps_terms(
    draws: Float[Array, " sample *cells models"], truth: Float[Array, " *cells"]
) -> tuple[Float[Array, " *cells models"], Float[Array, " *cells models models"]]:
    """Jitted core of `mixture_crps_terms()`, which places the operands and checks the count."""
    half, num = draws.shape[0] // 2, draws.shape[-1]
    a = jnp.abs(draws - truth[..., None]).mean(axis=0)
    # model axis first: lax.map takes one model or one pair of models at a time, because the
    # grid of all pairs is over 20 times the size of the draws
    u, v = jnp.moveaxis(draws[:half], -1, 0), jnp.moveaxis(draws[half : 2 * half], -1, 0)

    @no_type_check
    def pooled_term(pair: Array) -> Array:
        """Pool the first half of model ``pair[0]`` with the second half of model ``pair[1]``."""
        first, second = jnp.take(u, pair[0], axis=0), jnp.take(v, pair[1], axis=0)
        return _half_mean_difference(jnp.concatenate([first, second], axis=0))

    pairs = jnp.indices((num, num)).reshape(2, -1).T
    pooled = lax.map(pooled_term, pairs).reshape(num, num, *truth.shape)
    spread_u, spread_v = lax.map(_half_mean_difference, u), lax.map(_half_mean_difference, v)
    cross = jnp.moveaxis(4.0 * pooled - spread_u[:, None] - spread_v[None, :], (0, 1), (-2, -1))
    b = 0.5 * (cross + jnp.swapaxes(cross, -1, -2))
    return a, jnp.where(jnp.isnan(truth)[..., None, None], jnp.nan, b)


def mixture_crps_terms(
    draws: Real[ArrayLike, " sample *cells models"], truth: Real[ArrayLike, " *cells"]
) -> tuple[Float[Array, " *cells models"], Float[Array, " *cells models models"]]:
    r"""Reduce forecast draws to the two terms of the CRPS of a mixture.

    For draws $X_k$ of model $k$ and the realized value $y$ of one cell, the CRPS
    of the mixture $F_w = \sum_k w_k F_k$ is

    $$
    \text{CRPS}(F_w, y) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k,l} w_k w_l B_{kl},
    \qquad a_k = \mathbb{E}|X_k - y|, \quad B_{kl} = \mathbb{E}|X_k - X_l| ,
    $$

    with $X_k$ and $X_l$ independent, also for $k = l$. The diagonal $B_{kk}$ is
    the spread of model $k$ and is not zero.

    $a_k$ is the mean of $|x_k[i] - y|$ over all draws. $B$ pairs draws from the
    two halves of the sample axis. With $h = \lfloor S / 2 \rfloor$, $u_k$ the
    first $h$ draws of model $k$ and $v_k$ the next $h$,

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
    0.5 s). For a panel, map over the window axis with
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
        of draws drops the last draw from ``b`` only.
    truth
        Realized values with shape ``(*cells)``, on the scale of ``draws``.

    Returns
    -------
    tuple[Float[Array, "*cells models"], Float[Array, "*cells models models"]]
        The terms ``(a, b)`` per cell. ``b`` is exactly symmetric. The
        objective is linear in both, so their mean over cells is all that
        `crps_stacking_weights()` needs. A cell whose realized value is NaN is
        NaN in ``a`` and in ``b``, so ``jax.numpy.nanmean`` leaves it out of
        both terms.

    Raises
    ------
    ValueError
        If ``draws`` has fewer than 4 draws: each half needs 2.
    """
    draws_arr = float_view(draws)
    if draws_arr.shape[0] < 4:
        msg = f"mixture_crps_terms needs at least 4 draws, got {draws_arr.shape[0]}"
        raise ValueError(msg)
    return _mixture_crps_terms(draws_arr, float_view(truth))


def mixture_crps(
    a: Float[ArrayLike, " *cells models"],
    b: Float[ArrayLike, " *cells models models"],
    weights: Float[ArrayLike, " *weight_axes models"],
) -> Float[Array, " *cells"]:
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
        First term with shape ``(*cells, models)``.
    b
        Second term with shape ``(*cells, models, models)``.
    weights
        Model weights with shape ``(models,)`` or any shape that broadcasts to
        ``(*cells, models)`` without making it larger. Write weights per
        horizon step as ``(future, 1, models)`` for cells
        ``(window, future, obs)``, because ``(future, models)`` is read along
        the last cell axis. Concrete weights must be finite, not negative, and
        sum to one within $10^{-5}$ along the model axis. Traced weights (under
        ``jax.jit`` or ``jax.vmap``) are not checked.

    Returns
    -------
    Float[Array, "*cells"]
        The CRPS of the mixture per cell. Lower is better.

    Raises
    ------
    ValueError
        If ``weights`` would enlarge the cells, or if concrete weights are not
        on the simplex.
    """
    a_arr, b_arr, w = float_view(a), float_view(b), float_view(weights)
    _require_weights_fit(weights, a_arr.shape)
    return (a_arr * w).sum(axis=-1) - 0.5 * jnp.einsum("...k,...kl,...l->...", w, b_arr, w)


def crps_stacking_weights(
    a: Float[ArrayLike, " models"],
    b: Float[ArrayLike, " models models"],
    *,
    tol: float = 1e-6,
    max_iter: int = 10_000,
) -> StackingSolution:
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
    that have weight to the model $j$ with the smallest gradient. The amount is
    the minimizer of $f$ along that direction,

    $$
    \frac{\nabla f(w)_o - \nabla f(w)_j}{2 B_{oj} - B_{oo} - B_{jj}} ,
    $$

    and at most $w_o$ (all of $w_o$ when the denominator is not positive). A step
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
        ``(models,)``.
    b
        Second term, averaged over the cells, with shape ``(models, models)``.
    tol
        Largest gap at which the loop stops, as a fraction of the CRPS of the
        best single model.
    max_iter
        Largest number of steps.

    Returns
    -------
    StackingSolution
        The weights and the gap that the loop tested. A NaN in the terms gives
        NaN weights. The function works under ``jax.jit`` and ``jax.vmap``.
    """
    a_arr, b_arr = float_view(a), float_view(b)
    num = a_arr.shape[0]
    scale = (a_arr - 0.5 * jnp.diagonal(b_arr)).min()
    # near-exact forecasts give a scale that rounds to zero or below it: keep the unit then
    scale = jnp.where(scale > jnp.finfo(a_arr.dtype).eps * a_arr.min(), scale, 1.0)
    a_arr, b_arr = a_arr / scale, b_arr / scale

    @no_type_check
    def gradient_and_gap(w: Array) -> tuple[Array, Array]:
        grad = a_arr - b_arr @ w
        return grad, grad @ w - grad.min()

    @no_type_check
    def body(
        state: tuple[Array, Array, Array, Array | int],
    ) -> tuple[Array, Array, Array, Array | int]:
        w, grad, _, i = state
        j = grad.argmin()
        o = jnp.where(w > 0, grad, -jnp.inf).argmax()
        curvature = 2.0 * b_arr[o, j] - b_arr[o, o] - b_arr[j, j]
        convex = curvature > 0
        amount = (grad[o] - grad[j]) / jnp.where(convex, curvature, 1.0)
        amount = jnp.where(convex, jnp.minimum(amount, w[o]), w[o])
        w = w.at[j].add(amount).at[o].add(-amount)
        return (w, *gradient_and_gap(w), i + 1)

    equal = jnp.full((num,), 1.0 / num, a_arr.dtype)
    weights, _, gap, _ = lax.while_loop(
        lambda state: (state[2] > tol) & (state[3] < max_iter),
        body,
        (equal, *gradient_and_gap(equal), 0),
    )
    weights = weights / weights.sum()
    return StackingSolution(jnp.where(jnp.isfinite(gap), weights, jnp.nan), gap)


def stack_forecasts(
    rng_key: Array,
    draws: Num[ArrayLike, " sample *cells models"],
    weights: Float[ArrayLike, " *weight_axes models"],
) -> Num[Array, " sample *cells"]:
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
        stay integer.
    weights
        Model weights with shape ``(models,)`` or any shape that broadcasts to
        ``(*cells, models)`` without making it larger. Write weights per
        horizon step as ``(future, 1, models)`` for cells
        ``(window, future, obs)``, because ``(future, models)`` is read along
        the last cell axis. Concrete weights must be finite, not negative, and
        sum to one within $10^{-5}$ along the model axis. Traced weights (under
        ``jax.jit`` or ``jax.vmap``) are not checked.

    Returns
    -------
    Num[Array, "sample *cells"]
        One draw of the mixture per sample path and cell, with the dtype of
        ``draws``.

    Raises
    ------
    ValueError
        If ``weights`` would enlarge the cells, or if concrete weights are not
        on the simplex.

    References
    ----------
    Tilmann Gneiting, Roopesh Ranjan (2013). "Combining predictive distributions".
    *Electronic Journal of Statistics*.
    """
    draws_arr = jnp.asarray(draws)
    _require_weights_fit(weights, draws_arr.shape[1:])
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


def log_score(
    log_density: Float[ArrayLike, " *cells models"],
    weights: Float[ArrayLike, " *weight_axes models"],
) -> Float[Array, " *cells"]:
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
        Log densities with shape ``(*cells, models)``.
    weights
        Model weights with shape ``(models,)`` or any shape that broadcasts to
        ``(*cells, models)`` without making it larger. Write weights per
        horizon step as ``(future, 1, models)`` for cells
        ``(window, future, obs)``, because ``(future, models)`` is read along
        the last cell axis. Concrete weights must be finite, not negative, and
        sum to one within $10^{-5}$ along the model axis. Traced weights (under
        ``jax.jit`` or ``jax.vmap``) are not checked.

    Returns
    -------
    Float[Array, "*cells"]
        The log score of the mixture per cell, in nats. Higher is better.

    Raises
    ------
    ValueError
        If ``weights`` would enlarge the cells, or if concrete weights are not
        on the simplex.
    """
    log_p, w = float_view(log_density), float_view(weights)
    _require_weights_fit(weights, log_p.shape)
    return logsumexp(log_p, b=w, axis=-1)


def stacking_weights(
    log_density: Float[ArrayLike, " *cells models"],
    *,
    cell_weights: Real[ArrayLike, " *#cells"] | Bool[ArrayLike, " *#cells"] | None = None,
    tol: float = 1e-6,
    max_iter: int = 10_000,
) -> StackingSolution:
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
        Log densities with shape ``(*cells, models)``.
    cell_weights
        Weights of the cells, not negative, with any shape that broadcasts to
        ``(*cells)`` without making it larger: one weight per window has shape
        ``(window, 1, 1)`` for cells ``(window, future, obs)``. All one by
        default. A boolean or integer mask is cast to the float dtype. Use them
        for recency weights along the window axis or for a window bootstrap.
    tol
        Largest gap at which the loop stops, in nats per cell.
    max_iter
        Largest number of iterations, with two passes over the cells each.

    Returns
    -------
    StackingSolution
        The weights and the gap that the loop tested. The weights are NaN when
        a cell with positive weight has a NaN or has a density of zero under
        every model, when a cell weight is negative or NaN, and when the cell
        weights are all zero. The function works under ``jax.jit`` and
        ``jax.vmap``.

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
    log_p = float_view(log_density)
    cell_shape, num = log_p.shape[:-1], log_p.shape[-1]
    pi = jnp.broadcast_to(
        jnp.asarray(1.0 if cell_weights is None else cell_weights, log_p.dtype), cell_shape
    )[..., None]
    pi = jnp.where(pi >= 0, pi, jnp.nan)
    log_p = jnp.where(pi > 0, log_p - log_p.max(axis=-1, keepdims=True), 0.0)
    pi = pi / pi.sum()
    cell_axes = tuple(range(len(cell_shape)))

    @no_type_check
    def score_and_gradient(w: Array) -> tuple[Array, Array]:
        mixture = logsumexp(log_p, b=w, axis=-1, keepdims=True)
        # pi sums to one, so one plus a sum of small terms keeps the float32 gradient near one
        grad = 1.0 + (pi * jnp.expm1(log_p - mixture)).sum(axis=cell_axes)
        return (pi * mixture).sum(), grad

    @no_type_check
    def body(
        state: tuple[Array, Array, Array, Array, Array | int],
    ) -> tuple[Array, Array, Array, Array, Array | int]:
        w, score, grad, _, i = state
        plain = w * grad
        plain_score, plain_grad = score_and_gradient(plain)
        twice = plain * plain_grad
        r = plain - w
        v = (twice - plain) - r
        alpha = jnp.minimum(-jnp.sqrt((r @ r) / (v @ v)), -1.0)
        jump = w - 2.0 * alpha * r + alpha**2 * v
        # the sum of the jump is off one by the rounding of w times (1 - alpha) ** 2
        jump = jump / jump.sum()
        on_simplex = jnp.isfinite(alpha) & ((jump > 0) | ((jump == 0) & (w == 0))).all()
        candidate = jnp.where(on_simplex, jump, twice)
        candidate_score, candidate_grad = score_and_gradient(candidate)
        accept = candidate_score >= score
        grad = jnp.where(accept, candidate_grad, plain_grad)
        return (
            jnp.where(accept, candidate, plain),
            jnp.where(accept, candidate_score, plain_score),
            grad,
            grad.max() - 1.0,
            i + 1,
        )

    equal = jnp.full((num,), 1.0 / num, log_p.dtype)
    score, grad = score_and_gradient(equal)
    weights, _, _, gap, _ = lax.while_loop(
        lambda state: (state[3] > tol) & (state[4] < max_iter),
        body,
        (equal, score, grad, grad.max() - 1.0, 0),
    )
    weights = weights / weights.sum()
    return StackingSolution(jnp.where(jnp.isfinite(gap), weights, jnp.nan), gap)


class StackingCells(NamedTuple):
    """Cells of several backtests, stacked along a last model axis.

    The result of `stacking_cells()`. A cell is one value of the truth: one
    test window, one forecast step and one observation column (and one index
    of every batch axis). The model axis follows the key order of the
    ``results`` mapping.

    Attributes
    ----------
    truth
        Truth of every cell, with shape ``(window, *batch, future, obs)``.
    draws
        Forecast draws of every model, with shape
        ``(sample, window, *batch, future, obs, models)``, or ``None`` when
        no result kept its predictions.
    log_density
        Forecast log density of every model at the truth, with shape
        ``(window, *batch, future, obs, models)``, or ``None`` when no result
        holds it.
    log_density_ess
        Effective sample size of every ``log_density`` cell, with the same
        shape, or ``None`` when no result holds it.
    """

    truth: Num[np.ndarray, " window *batch future obs"]
    draws: Num[np.ndarray, " sample window *batch future obs models"] | None
    log_density: Float[np.ndarray, " window *batch future obs models"] | None
    log_density_ess: Float[np.ndarray, " window *batch future obs models"] | None


def _require_test_blocks(blocks: Mapping[str, Sequence[tuple[int, int]]]) -> None:
    """Check that the models scored the same ``(t1, t2)`` test blocks and that these can stack.

    ``blocks`` maps each model to the test blocks of its windows, in window
    order. Every model must have the blocks of the first one, and those blocks
    must have one length and must not overlap. The training start ``t0`` is
    not part of a block, so a rolling and an expanding backtest pass.
    """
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
    length = first[0][1] - first[0][0]
    for window, (t1, t2) in enumerate(first):
        if t2 - t1 != length:
            msg = (
                f"model {first_name!r}, window {window}: the test block (t1, t2) = ({t1}, {t2}) "
                f"has {t2 - t1} steps, but window 0 has {length}; pass test_window to the "
                "backtest so that every block has the same length"
            )
            raise ValueError(msg)
    order = sorted(range(len(first)), key=first.__getitem__)
    for before, after in pairwise(order):
        if first[after][0] < first[before][1]:
            msg = (
                f"model {first_name!r}: the test blocks of windows {before} and {after} "
                f"overlap, (t1, t2) = {first[before]} and {first[after]}; run the backtest "
                "with stride >= test_window, or keep every thin-th window with thin"
            )
            raise ValueError(msg)


def _windows(
    result: Sequence[BacktestResult] | VectorizedBacktestResult, thin: int
) -> list[BacktestResult]:
    """List every ``thin``-th window of a backtest as a `BacktestResult`.

    A window of a `VectorizedBacktestResult` gets NumPy arrays, a NaN
    ``walltime`` and no metrics.
    """
    if not isinstance(result, VectorizedBacktestResult):
        return list(result[::thin])
    num_windows = result.t1.shape[0]
    # The window axis is first, so each item of a field is one window.
    columns = [
        [None] * num_windows if value is None else np.asarray(value)
        for value in (result.predictions, result.truth, result.log_density, result.log_density_ess)
    ]
    rows = zip(result.t0.tolist(), result.t1.tolist(), result.t2.tolist(), *columns, strict=True)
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
        for t0, t1, t2, prediction, truth, log_density, log_density_ess in list(rows)[::thin]
    ]


def _stack_models(values: Sequence[Sequence[Any]], *, window_axis: int) -> np.ndarray:
    """Stack the arrays ``values[model][window]`` along a window axis and a last model axis.

    The dtype is the joint dtype of the models under the promotion rules of JAX.
    """
    models = [np.stack(model_values, axis=window_axis) for model_values in values]
    return np.stack(models, axis=-1, dtype=jnp.result_type(*(model.dtype for model in models)))


def stacking_cells(
    results: Mapping[str, Sequence[BacktestResult] | VectorizedBacktestResult],
    *,
    thin: int = 1,
) -> StackingCells:
    """Stack the results of several backtests along a new last model axis.

    The models must have scored the same test blocks, and the blocks must not
    overlap, so that each cell counts once. The truth comes from the results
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
            forecast_fn=forecast_fn,
            min_train_window=140,
            test_window=14,
            stride=14,
            keep_predictions=True,
        )
        for name, model_fn in candidates.items()
    }
    cells = stacking_cells(results)
    cells.draws.shape  # (sample, window, future, obs, models)
    ```

    Parameters
    ----------
    results
        Mapping of model name to the result of its backtest: the list that
        `backtest()` returns or the `VectorizedBacktestResult` of
        `backtest_vectorized()`, run with ``keep_predictions=True`` for the
        draws and with ``log_density=True`` for the densities. The key order
        is the order of the model axis.
    thin
        Keep every ``thin``-th window of every result (``[::thin]``), before
        any check. A backtest that ran with ``stride=1`` and
        ``test_window=h`` is usable with ``thin=h`` without a new run.

    Returns
    -------
    StackingCells
        The truth and the stacked draws and densities as NumPy arrays.
        ``draws`` is ``None`` when no result kept its predictions.
        ``log_density`` and ``log_density_ess`` are ``None`` when no result
        holds them, and when a result holds them with another shape than its
        truth (a ``transform`` that changes the shape of the truth leaves the
        densities, which are on the scale of the data, without a matching
        truth).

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
    windows = {name: _windows(result, thin) for name, result in results.items()}
    _require_test_blocks({name: [(r.t1, r.t2) for r in rows] for name, rows in windows.items()})
    first_name, first = next(iter(windows.items()))
    no_draws = [name for name, rows in windows.items() if any(r.prediction is None for r in rows)]
    no_density = [
        name
        for name, rows in windows.items()
        if any(r.log_density is None or r.log_density_ess is None for r in rows)
    ]
    for without, field_name, flag in (
        (no_draws, "forecast draws", "keep_predictions=True"),
        (no_density, "forecast log densities", "log_density=True"),
    ):
        if without and len(without) < len(windows):
            msg = (
                f"model {without[0]!r} holds no {field_name}, but another model does: run "
                f"its backtest with {flag}"
            )
            raise ValueError(msg)
    keep_draws, keep_density = not no_draws, not no_density
    first_draws = first[0].prediction
    num_draws = None if first_draws is None else first_draws.shape[0]
    truths: list[Array | np.ndarray] = []
    for name, rows in windows.items():
        for window, r in enumerate(rows):
            where = f"model {name!r}, window {window} (t1={r.t1}, t2={r.t2})"
            truth, draws = r.truth, r.prediction
            if truth is None:
                msg = (
                    f"{where} has no truth: run the backtest with keep_predictions=True "
                    "or log_density=True"
                )
                raise ValueError(msg)
            if rows is first:
                truths.append(truth)
            shape = truths[0].shape
            if truth.shape != shape:
                msg = (
                    f"{where}: the truth has shape {truth.shape}, but window 0 of model "
                    f"{first_name!r} has shape {shape}"
                )
                raise ValueError(msg)
            if draws is not None and draws.shape != (num_draws, *shape):
                msg = (
                    f"{where}: the draws have shape {draws.shape}, but the cells need "
                    f"{(num_draws, *shape)}: the sample count of window 0 of model "
                    f"{first_name!r}, then the shape of the truth"
                )
                raise ValueError(msg)
            for value in (r.log_density, r.log_density_ess):
                keep_density = keep_density and value is not None and value.shape == shape
            if rows is not first and not np.array_equal(truth, truths[window], equal_nan=True):
                msg = (
                    f"{where}: the truth is not the truth of model {first_name!r}, so the two "
                    "models were scored on different values (for example with different "
                    "transform functions)"
                )
                raise ValueError(msg)
    models = list(windows.values())
    draws = log_density = log_density_ess = None
    if keep_draws:
        draws = _stack_models([[r.prediction for r in rows] for rows in models], window_axis=1)
    if keep_density:
        log_density = _stack_models(
            [[r.log_density for r in rows] for rows in models], window_axis=0
        )
        log_density_ess = _stack_models(
            [[r.log_density_ess for r in rows] for rows in models], window_axis=0
        )
    return StackingCells(
        truth=np.stack([np.asarray(truth) for truth in truths]),
        draws=draws,
        log_density=log_density,
        log_density_ess=log_density_ess,
    )
