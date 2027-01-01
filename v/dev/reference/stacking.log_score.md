# stacking.log_score()

Evaluate the log density of a mixture of forecasts per cell.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/stacking.py#L818-L873)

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
Model weights, with the array layout, the simplex check and the labeled form of the `weights` of [mixture_crps()](../reference/stacking.mixture_crps.md#numpyro_forecast.stacking.mixture_crps).

## Returns

`Float[Array, "*cells"] or xarray.DataArray`  
The log score of the mixture per cell, in nats. Higher is better. For labeled inputs, a NumPy-backed array in host memory. The gradient of the result with respect to a weight that is exactly zero is zero (`jax.scipy.special.logsumexp` leaves such an entry out), so start a gradient method inside the simplex.

## Raises

`ValueError`  
If `weights` would enlarge the cells, or if concrete weights are not on the simplex. With labeled inputs, if an argument lacks the dimension `model`, or if the two arguments differ on the coordinates of a shared dimension.

`TypeError`  
If one of `log_density` and `weights` is labeled and the other is not.
