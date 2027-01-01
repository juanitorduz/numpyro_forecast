# stacking.solve_log_score_weights()

Run the solver of [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) on device arrays.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1230-L1273)

``` python
stacking.solve_log_score_weights(
    log_density,
    cell_weights,
    tol,
    max_iter,
)
```

The compiled loop: it shifts each cell by its largest log density, replaces a cell of weight zero by zeros, divides the cell weights by their sum, starts from equal weights, and takes a [squarem_step()](../reference/stacking.squarem_step.md#numpyro_forecast.stacking.squarem_step) until the gap is at most `tol` or `max_iter` iterations are done. It compiles once per shape and dtype.

## Parameters

`log_density: Float[Array, " *cells models"]`  
Log densities with shape `(*cells, models)`.

`cell_weights: Float[Array, " *cells"]`  
Weights of the cells with shape `(*cells)`, not negative.

`tol: Float[ArrayLike, ""]`  
Largest gap at which the loop stops, in nats per cell.

`max_iter: Int[ArrayLike, ""]`  
Largest number of iterations.

## Returns

`StackingSolution`  
The weights and the gap that the loop tested.
