# stacking.stacking_weights()

Find the weights that maximize the log score of a mixture of forecasts.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1292-L1418)

``` python
stacking.stacking_weights(
    log_density: xr.DataArray,
    cell_weights: xr.DataArray | None = None,
    tol: float = 1e-06,
    max_iter: int = 10000,
) -> xr.Dataset
stacking.stacking_weights(
    log_density: Float[ArrayLike, " *cells models"],
    cell_weights: Real[ArrayLike, " *#cells"] | Bool[ArrayLike, " *#cells"] | None = None,
    tol: float = 1e-06,
    max_iter: int = 10000,
) -> StackingSolution
```

With $`L_{ck}`$ the log density of the realized value of cell $`c`$ under model $`k`$, $`p_{ck} = \exp L_{ck}`$ and cell weights $`\pi_c`$, the function maximizes, over the weights $`w`$ on the simplex,

``` math
f(w) = \frac{\sum_c \pi_c \log \sum_k w_k p_{ck}}{\sum_c \pi_c} .
```

This is complete-pooling stacking: one weight vector for all cells (Yao et al. 2018). The solver starts from the fixed-point update for mixture weights (Cover 1984), which is also the EM step for mixture proportions with known components:

``` math
g_k(w) = \frac{1}{\sum_c \pi_c} \sum_c \pi_c \frac{p_{ck}}{\sum_l w_l p_{cl}},
\qquad w_k \leftarrow w_k g_k(w) .
```

This update keeps the weights on the simplex and never lowers the score, but it needs thousands of steps when one model takes almost all the weight. So each iteration ([squarem_step()](../reference/stacking.squarem_step.md#numpyro_forecast.stacking.squarem_step)) extrapolates from two updates with the squared iterative method SQUAREM (Varadhan and Roland 2008). The loop keeps the extrapolated point only when it is on the simplex and its score is not below the score of the current point, and takes plain updates otherwise. The weights stay on the simplex and the score never decreases. $`g`$ is the gradient of $`f`$ ([log_score_and_gradient()](../reference/stacking.log_score_and_gradient.md#numpyro_forecast.stacking.log_score_and_gradient)) and $`f`$ is concave, so

``` math
\max_w f - f(w) \le \text{gap}(w) = \max_k g_k(w) - 1 ,
```

and the loop stops when the gap is at most `tol`. With `max_iter` reached, the weights are still a valid point and the gap is its bound. In float32 the gap moves in steps of about $`10^{-7}`$, so the bound holds to about `2 * tol` at the default `tol`.

Each cell is first shifted by its largest log density, so very low densities do not underflow, and a cell with weight zero is replaced by zeros. So `cell_weights` of zero leave out a cell with a missing realized value or with no finite density.

The cost is two passes over the cells per iteration. With the true distribution among three models on 20,000 cells in float64, the loop needs 49 passes, where the plain update needs 2,687. Models that are almost the same get no such gain, because the extrapolated point leaves the simplex: 8 models with means $`10^{-3}`$ apart on 300 cells are at a gap of $`3 \cdot 10^{-5}`$ after 10,000 iterations.

Stacking weights are not posterior model probabilities, and a model with weight zero is not thereby wrong: the other models already cover what it predicts. The weights are not regularized. With few windows they can be worse than equal weights on held-out windows. Shrink them by hand, `(1 - lam) * w + lam / K` with `lam` chosen on held-out windows, and always report equal weights next to the result.

## Parameters

`log_density: Float[ArrayLike, " *cells models"] | xr.DataArray`  
Log densities with shape `(*cells, models)`, or an `xarray.DataArray` with the dimension `model`, such as the variable `log_density` of [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells). Every other dimension is a cell dimension.

`cell_weights: Real[ArrayLike, " *#cells"] | Bool[ArrayLike, " *#cells"] | xr.DataArray | None = None`  
Weights of the cells, not negative, with any shape that broadcasts to `(*cells)` without making it larger: one weight per window has shape `(window, 1, 1)` for cells `(window, future, obs)`. All one by default. A boolean or integer mask is cast to the float dtype. Use them for recency weights along the window axis or for a window bootstrap. With a labeled `log_density`, an `xarray.DataArray` with any of its cell dimensions: one weight per window has the one dimension `window`.

`tol: float = 1e-06`  
Largest gap at which the loop stops, in nats per cell.

`max_iter: int = 10000`  
Largest number of iterations, with two passes over the cells each.

## Returns

`StackingSolution or xarray.Dataset`  
The weights and the gap that the loop tested. The weights are NaN when a cell with positive weight has a NaN or has a density of zero under every model, when a cell weight is negative or NaN, and when the cell weights are all zero. The function works under `jax.jit` and `jax.vmap`. For a labeled `log_density`, a Dataset with the variables `weights` (with the dimension `model`) and `gap` in host memory.

## Raises

`ValueError`  
With labeled inputs, if `log_density` lacks the dimension `model`, if `cell_weights` has a dimension that `log_density` does not have, or if the two differ on the coordinates of a shared dimension.

`TypeError`  
If `log_density` is labeled and `cell_weights` is an array.

## References

Thomas M. Cover (1984). "An algorithm for maximizing expected log investment return". *IEEE Transactions on Information Theory*.

Ravi Varadhan, Christophe Roland (2008). "Simple and Globally Convergent Methods for Accelerating the Convergence of Any EM Algorithm". *Scandinavian Journal of Statistics*.

Yuling Yao, Aki Vehtari, Daniel Simpson, Andrew Gelman (2018). "Using Stacking to Average Bayesian Predictive Distributions". *Bayesian Analysis*.
