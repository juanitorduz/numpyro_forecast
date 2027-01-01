# stacking.log_score()

Evaluate the log density of a mixture of forecasts per cell.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L816-L879)

``` python
stacking.log_score(
    log_density: xr.DataArray,
    weights: xr.DataArray,
) -> xr.DataArray
stacking.log_score(
    log_density: Float[ArrayLike, " *cells models"],
    weights: Float[ArrayLike, " *weight_axes models"],
) -> Float[Array, " *cells"]
```

With $`L_{ck}`$ the log density of the realized value of cell $`c`$ under model $`k`$, the result is

``` math
\log \sum_k w_k \exp L_{ck} ,
```

computed in log space. Its mean over the cells is the objective of [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights), so it is the held-out score of a weight vector.

## Parameters

`log_density: Float[ArrayLike, " *cells models"] | xr.DataArray`  
Log densities with shape `(*cells, models)`, or an `xarray.DataArray` with the dimension `model`, such as the variable `log_density` of [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells).

`weights: Float[ArrayLike, " *weight_axes models"] | xr.DataArray`  
Model weights with shape `(models,)` or any shape that broadcasts to `(*cells, models)` without making it larger. Write weights per horizon step as `(future, 1, models)` for cells `(window, future, obs)`, because `(future, models)` is read along the last cell axis. Concrete weights must be finite, not negative, and sum to one along the model axis (`require_simplex_weights()` gives the tolerance). Traced weights (under `jax.jit` or `jax.vmap`) are not checked. Labeled weights are an `xarray.DataArray` with the dimension `model`. Their other dimensions are matched by name: a cell dimension applies the weights per cell, and a new dimension, such as the draws of a posterior of the weights, becomes a dimension of the result.

## Returns

`Float[Array, "*cells"] or xarray.DataArray`  
The log score of the mixture per cell, in nats. Higher is better. For labeled inputs, a NumPy-backed array in host memory.

## Raises

`ValueError`  
If `weights` would enlarge the cells, or if concrete weights are not on the simplex. With labeled inputs, if an argument lacks the dimension `model`, or if the two arguments differ on the coordinates of a shared dimension.

`TypeError`  
If one of `log_density` and `weights` is labeled and the other is not.
