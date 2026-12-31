# stacking.crps_stacking_weights()

Find the weights that minimize the CRPS of a mixture of forecasts.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L293-L396)

``` python
stacking.crps_stacking_weights(
    a,
    b,
    *,
    tol=1e-06,
    max_iter=10000,
)
```

The function minimizes, over the weights $`w`$ on the simplex,

``` math
f(w) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k,l} w_k w_l B_{kl} ,
```

with exact steps along pairs of models. The objective is linear in the terms, so the solver takes their mean over the cells, and the caller chooses the mean: the plain mean for equal cell weights, a weighted mean over the window axis for recency weights, `jax.numpy.nanmean` to leave out a cell with a missing realized value. For a window bootstrap, take the per-window means once and map the solver over the resampled means with `jax.vmap`.

The terms are divided by the CRPS of the best single model, so `tol` is a fraction of that CRPS and does not depend on the unit of the data. A step moves weight from the model $`o`$ with the largest gradient among the models that have weight to the model $`j`$ with the smallest gradient. The amount is the minimizer of $`f`$ along that direction,

``` math
\frac{\nabla f(w)_o - \nabla f(w)_j}{2 B_{oj} - B_{oo} - B_{jj}} ,
```

and at most $`w_o`$ (all of $`w_o`$ when the denominator is not positive). A step between two models does not depend on the scale of a third model, so one candidate with a very large CRPS does not slow the solver down. The loop stops when

``` math
\text{gap}(w) = \nabla f(w)^\top w - \min_k \nabla f(w)_k
```

is at most `tol`. A small gap says that the point is stationary. It bounds $`f(w) - \min f`$ only when the estimated objective is convex. The exact objective is convex, but the estimate can lose convexity along a direction where two candidates are statistically the same, more often with few draws: use 50 draws or more.

The weights are not regularized. With few windows they can be worse than equal weights on held-out windows, so always report equal weights next to the result.

## Parameters

`a: Float[ArrayLike, " models"]`  
First term of [mixture_crps_terms()](../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms), averaged over the cells, with shape `(models,)`.

`b: Float[ArrayLike, " models models"]`  
Second term, averaged over the cells, with shape `(models, models)`.

`tol: float = 1e-06`  
Largest gap at which the loop stops, as a fraction of the CRPS of the best single model.

`max_iter: int = 10000`  
Largest number of steps.

## Returns

`StackingSolution`  
The weights and the gap that the loop tested. A NaN in the terms gives NaN weights. The function works under `jax.jit` and `jax.vmap`.
