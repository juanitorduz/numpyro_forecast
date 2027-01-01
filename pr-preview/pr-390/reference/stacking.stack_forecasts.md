# stacking.stack_forecasts()

Draw sample paths from a mixture of forecasts.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L681-L769)

``` python
stacking.stack_forecasts(
    rng_key: Array,
    draws: xr.DataArray,
    weights: xr.DataArray,
) -> xr.DataArray
stacking.stack_forecasts(
    rng_key: Array,
    draws: Num[ArrayLike, " sample *cells models"],
    weights: Float[ArrayLike, " *weight_axes models"],
) -> Num[Array, " sample *cells"]
```

Every sample path gets one number $`u`$ in $`[0, 1)`$ and takes, at each cell, the draw of the first model whose cumulative weight is above $`u`$. The numbers are stratified: one in each interval of length $`1 / S`$, in random order. So:

- Every cell has the exact mixture marginal, and the cumulative share of the models among the $`S`$ paths is within $`1 / S`$ of the cumulative weight.
- With one weight vector, every sample path comes from one model, also across the series of a panel.
- With weights that change by cell, a path changes model only where the cumulative weights cross its $`u`$, and it has a jump there. With three or more models the number of changes depends on the order of the model axis.
- One $`u`$ couples every cell of a path, also across series. For an independent choice per series, call the function per series with split keys.

A mixture of calibrated forecasts is overdispersed: its coverage is above nominal (Gneiting and Ranjan 2013).

## Parameters

`rng_key: Array`  
PRNG key.

`draws: Num[ArrayLike, " sample *cells models"] | xr.DataArray`  
Forecast draws with shape `(sample, *cells, models)`. Integer draws stay integer. Or an `xarray.DataArray` with the dimensions `sample` and `model`, such as the variable `draws` of [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells).

`weights: Float[ArrayLike, " *weight_axes models"] | xr.DataArray`  
Model weights with shape `(models,)` or any shape that broadcasts to `(*cells, models)` without making it larger. Write weights per horizon step as `(future, 1, models)` for cells `(window, future, obs)`, because `(future, models)` is read along the last cell axis. Concrete weights must be finite, not negative, and sum to one along the model axis (`require_simplex_weights()` gives the tolerance). Traced weights (under `jax.jit` or `jax.vmap`) are not checked. With labeled `draws`, an `xarray.DataArray` with the dimension `model` and any of the cell dimensions of `draws`.

## Returns

`Num[Array, sample * cells] or xarray.DataArray`  
One draw of the mixture per sample path and cell, with the dtype of `draws`. For labeled inputs, a NumPy-backed array in host memory with the dimension `window` right after `sample`; the draws go to the default device in chunks of windows of at most `2**24` values, and every chunk uses the same numbers $`u`$, so the result is the one of the array mode.

## Raises

`ValueError`  
If `weights` would enlarge the cells, or if concrete weights are not on the simplex. With labeled inputs, if `draws` lacks the dimension `sample` or `model`, if `weights` has a dimension that `draws` does not have, or if the two arguments differ on the coordinates of a shared dimension.

`TypeError`  
If one of `draws` and `weights` is labeled and the other is not.

## References

Tilmann Gneiting, Roopesh Ranjan (2013). "Combining predictive distributions". *Electronic Journal of Statistics*.
