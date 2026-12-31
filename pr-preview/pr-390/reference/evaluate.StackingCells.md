# evaluate.StackingCells

Cells of several backtests, stacked along a last model axis.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L2587-L2615)

``` python
evaluate.StackingCells()
```

The result of [stacking_cells()](../reference/evaluate.stacking_cells.md#numpyro_forecast.evaluate.stacking_cells). A cell is one value of the truth: one test window, one forecast step and one observation column (and one index of every batch axis). The model axis follows the key order of the `results` mapping.

## Attributes

`truth: Num[np.ndarray, " window *batch future obs"]`  
Truth of every cell, with shape `(window, *batch, future, obs)`.

`draws: Num[np.ndarray, " sample window *batch future obs models"] | None`  
Forecast draws of every model, with shape `(sample, window, *batch, future, obs, models)`, or `None` when no result kept its predictions.

`log_density: Float[np.ndarray, " window *batch future obs models"] | None`  
Forecast log density of every model at the truth, with shape `(window, *batch, future, obs, models)`, or `None` when no result holds it.

`log_density_ess: Float[np.ndarray, " window *batch future obs models"] | None`  
Effective sample size of every `log_density` cell, with the same shape, or `None` when no result holds it.
