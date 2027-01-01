# stacking.squarem_step()

Take one iteration of the solver of [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights).

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1180-L1227)

``` python
stacking.squarem_step(
    state,
    log_density,
    cell_weights,
)
```

The iteration takes two fixed-point updates and extrapolates from them with [squarem_jump()](../reference/stacking.squarem_jump.md#numpyro_forecast.stacking.squarem_jump). It keeps the extrapolated point only when that point is on the simplex and its score is not below the score of the current point. Otherwise it keeps the second update, and when that one has a lower score too, the first update, which never lowers the score.

## Parameters

`state: SquaremState`  
The current state.

`log_density: Float[Array, " *cells models"]`  
Log densities with shape `(*cells, models)`.

`cell_weights: Float[Array, " *cells"]`  
Weights of the cells with shape `(*cells)`. They must sum to one.

## Returns

`SquaremState`  
The next state. Its weights are on the simplex and its score is not below the score of `state`.
