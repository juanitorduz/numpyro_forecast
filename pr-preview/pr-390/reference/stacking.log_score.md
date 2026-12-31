# stacking.log_score()

Evaluate the log density of a mixture of forecasts per cell.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L478-L520)

``` python
stacking.log_score(
    log_density,
    weights,
)
```

With $`L_{ck}`$ the log density of the realized value of cell $`c`$ under model $`k`$, the result is

``` math
\log \sum_k w_k \exp L_{ck} ,
```

computed in log space. Its mean over the cells is the objective of [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights), so it is the held-out score of a weight vector.

## Parameters

`log_density: Float[ArrayLike, " *cells models"]`  
Log densities with shape `(*cells, models)`.

`weights: Float[ArrayLike, " *weight_axes models"]`  
Model weights with shape `(models,)` or any shape that broadcasts to `(*cells, models)` without making it larger. Write weights per horizon step as `(future, 1, models)` for cells `(window, future, obs)`, because `(future, models)` is read along the last cell axis. Concrete weights must be finite, not negative, and sum to one within $`10^{-5}`$ along the model axis. Traced weights (under `jax.jit` or `jax.vmap`) are not checked.

## Returns

`Float[Array, "*cells"]`  
The log score of the mixture per cell, in nats. Higher is better.

## Raises

`ValueError`  
If `weights` would enlarge the cells, or if concrete weights are not on the simplex.
