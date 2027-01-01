# stacking.mixture_crps()

Evaluate the CRPS of a mixture of forecasts per cell.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/stacking.py#L425-L500)

``` python
stacking.mixture_crps(
    a: xr.DataArray,
    b: xr.DataArray,
    weights: xr.DataArray,
) -> xr.DataArray
stacking.mixture_crps(
    a: Float[ArrayLike, " *cells models"],
    b: Float[ArrayLike, " *cells models models"],
    weights: Float[ArrayLike, " *weight_axes models"],
) -> Float[Array, " *cells"]
```

With the terms of [mixture_crps_terms()](../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms), the score of the weights $`w`$ is

``` math
\text{CRPS}(F_w, y) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k,l} w_k w_l B_{kl} .
```

One-hot weights give the CRPS of one model, $`a_k - B_{kk} / 2`$. This is the score to compare candidates with, single models included: it is the held-out score of a weight vector and it does not depend on the number of draws. The CRPS in the `metrics` of [BacktestResult](../reference/evaluate.BacktestResult.md#numpyro_forecast.evaluate.BacktestResult) comes from [crps_empirical()](../reference/metrics.crps_empirical.md#numpyro_forecast.metrics.crps_empirical), which counts all pairs of draws and is higher by a term of order $`1 / S`$ that depends on the spread of the model. Do not subtract a number of one from a number of the other.

## Parameters

`a: Float[ArrayLike, " *cells models"] | xr.DataArray`  
First term with shape `(*cells, models)`, or an `xarray.DataArray` with the dimension `model`.

`b: Float[ArrayLike, " *cells models models"] | xr.DataArray`  
Second term with shape `(*cells, models, models)`, or an `xarray.DataArray` with the dimensions `model` and `model_other`.

`weights: Float[ArrayLike, " *weight_axes models"] | xr.DataArray`  
Model weights with shape `(models,)` or any shape that broadcasts to `(*cells, models)` without making it larger. Write weights per horizon step as `(future, 1, models)` for cells `(window, future, obs)`, because `(future, models)` is read along the last cell axis. Concrete weights must be finite, not negative, and sum to one along the model axis (`require_simplex_weights()` gives the tolerance). Traced weights (under `jax.jit` or `jax.vmap`) are not checked. Labeled weights are an `xarray.DataArray` with the dimension `model`. Their other dimensions are matched by name: a cell dimension applies the weights per cell, and a new dimension, such as the draws of a posterior of the weights, becomes a dimension of the result.

## Returns

`Float[Array, "*cells"] or xarray.DataArray`  
The CRPS of the mixture per cell. Lower is better. For labeled inputs, a NumPy-backed array in host memory.

## Raises

`ValueError`  
If `weights` would enlarge the cells, or if concrete weights are not on the simplex. With labeled inputs, if `a` or `weights` lacks the dimension `model`, if `b` lacks `model` or `model_other`, or if two arguments differ on the coordinates of a shared dimension.

`TypeError`  
If one argument is labeled and another is not.
