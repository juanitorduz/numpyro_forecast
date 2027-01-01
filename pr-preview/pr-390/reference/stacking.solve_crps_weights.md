# stacking.solve_crps_weights()

Run the solver of [crps_stacking_weights()](../reference/stacking.crps_stacking_weights.md#numpyro_forecast.stacking.crps_stacking_weights) on device arrays.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L680-L723)

``` python
stacking.solve_crps_weights(
    a,
    b,
    tol,
    max_iter,
)
```

The compiled loop: it divides the terms by the CRPS of the best single model, starts from equal weights, and takes a [crps_pair_step()](../reference/stacking.crps_pair_step.md#numpyro_forecast.stacking.crps_pair_step) until the gap of [pair_step_state()](../reference/stacking.pair_step_state.md#numpyro_forecast.stacking.pair_step_state) is at most `tol` or `max_iter` steps are done. It compiles once per number of models and dtype.

## Parameters

`a: Float[Array, " models"]`  
First term, averaged over the cells.

`b: Float[Array, " models models"]`  
Second term, averaged over the cells.

`tol: Float[ArrayLike, ""]`  
Largest gap at which the loop stops.

`max_iter: Int[ArrayLike, ""]`  
Largest number of steps.

## Returns

`StackingSolution`  
The weights and the gap that the loop tested.
