# stacking.stack_forecasts()

Draw sample paths from a mixture of forecasts.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L403-L475)

``` python
stacking.stack_forecasts(
    rng_key,
    draws,
    weights,
)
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

`draws: Num[ArrayLike, " sample *cells models"]`  
Forecast draws with shape `(sample, *cells, models)`. Integer draws stay integer.

`weights: Float[ArrayLike, " *weight_axes models"]`  
Model weights with shape `(models,)` or any shape that broadcasts to `(*cells, models)` without making it larger. Write weights per horizon step as `(future, 1, models)` for cells `(window, future, obs)`, because `(future, models)` is read along the last cell axis. Concrete weights must be finite, not negative, and sum to one within $`10^{-5}`$ along the model axis. Traced weights (under `jax.jit` or `jax.vmap`) are not checked.

## Returns

`Num[Array, sample * cells]`  
One draw of the mixture per sample path and cell, with the dtype of `draws`.

## Raises

`ValueError`  
If `weights` would enlarge the cells, or if concrete weights are not on the simplex.

## References

Tilmann Gneiting, Roopesh Ranjan (2013). "Combining predictive distributions". *Electronic Journal of Statistics*.
