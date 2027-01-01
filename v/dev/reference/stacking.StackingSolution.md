# stacking.StackingSolution

Weights of a stacking solver and the number that says how far it is from done.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/stacking.py#L126-L145)

``` python
stacking.StackingSolution()
```

The result of [crps_stacking_weights()](../reference/stacking.crps_stacking_weights.md#numpyro_forecast.stacking.crps_stacking_weights) and [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) for array inputs. With labeled inputs they return an `xarray.Dataset` with the variables `weights` and `gap`.

## Attributes

`weights: Float[Array, " models"]`  
Model weights with shape `(models,)`: not negative, with sum one. They are NaN when the input of the solver has a NaN.

`gap: Float[Array, ""]`  
The stopping quantity of the solver at `weights`, a 0-d array. The solver stopped because `gap <= tol` or because it reached `max_iter`. See [crps_stacking_weights()](../reference/stacking.crps_stacking_weights.md#numpyro_forecast.stacking.crps_stacking_weights) and [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) for its meaning.
