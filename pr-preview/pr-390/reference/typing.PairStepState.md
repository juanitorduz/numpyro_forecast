# typing.PairStepState

State of the solver of [crps_stacking_weights()](../reference/stacking.crps_stacking_weights.md#numpyro_forecast.stacking.crps_stacking_weights).

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L411-L429)

``` python
typing.PairStepState()
```

## Attributes

`weights: Float[Array, " models"]`  
Current weights on the simplex, with shape `(models,)`.

`gradient: Float[Array, " models"]`  
Gradient of the mixture CRPS at `weights`.

`gap: Float[Array, ""]`  
Stopping quantity at `weights`, a 0-d array.

`iteration: Int[Array, ""]`  
Number of steps taken, a 0-d integer array.
