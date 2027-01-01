# typing.SquaremState

State of the solver of [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights).

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L432-L453)

``` python
typing.SquaremState()
```

## Attributes

`weights: Float[Array, " models"]`  
Current weights on the simplex, with shape `(models,)`.

`score: Float[Array, ""]`  
Mean log score of the mixture at `weights`, a 0-d array.

`gradient: Float[Array, " models"]`  
Gradient of the score at `weights`.

`gap: Float[Array, ""]`  
Stopping quantity at `weights`, a 0-d array.

`iteration: Int[Array, ""]`  
Number of iterations taken, a 0-d integer array.
