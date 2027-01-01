# names.Stacking

Names of the labeled inputs and results of `numpyro_forecast.stacking`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/names.py#L167-L245)

``` python
names.Stacking()
```

[stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) writes the dimensions, the coordinates and the first four variables, and the labeled mode of the other functions of that module finds the dimensions by these names. One module creates and reads them, but the class is here because users type these names: they are the dimensions, coordinates and variables of the stacking Datasets.

## Attributes

`SAMPLE: Final`  
`"sample"`, the dimension of the forecast draws. [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) writes it, and [stack_forecasts()](../reference/stacking.stack_forecasts.md#numpyro_forecast.stacking.stack_forecasts) keeps it.

`WINDOW: Final`  
`"window"`, the dimension of the test windows of a backtest, written by [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells).

`STEP: Final`  
`"step"`, the dimension of the forecast steps of a test window, from zero, written by [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells).

`MODEL: Final`  
`"model"`, the dimension of the models, with their names as coordinate, written by [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells).

`MODEL_OTHER: Final`  
`"model_other"`, the second model dimension of the variable `b` that [mixture_crps_terms()](../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms) writes.

`BATCH_PREFIX: Final`  
`"batch_"`, the prefix of the batch dimensions of the cells (`batch_0`, `batch_1`, …), written by [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells).

`T1: Final`  
`"t1"`, the coordinate with the first time index of each test window, written by [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells).

`T2: Final`  
`"t2"`, the coordinate with the time index after the end of each test window, written by [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells).

`TRUTH: Final`  
`"truth"`, the variable of [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) with the realized values.

`DRAWS: Final`  
`"draws"`, the variable of [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) with the forecast draws.

`LOG_DENSITY: Final`  
`"log_density"`, the variable of [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) with the forecast log densities.

`LOG_DENSITY_ESS: Final`  
`"log_density_ess"`, the variable of [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells) with the effective sample size of the log densities.

`A: Final`  
`"a"`, the variable of the labeled [mixture_crps_terms()](../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms) with the first term.

`B: Final`  
`"b"`, the variable of the labeled [mixture_crps_terms()](../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms) with the second term.

`WEIGHTS: Final`  
`"weights"`, the variable with the weights that the labeled [crps_stacking_weights()](../reference/stacking.crps_stacking_weights.md#numpyro_forecast.stacking.crps_stacking_weights) and [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) write.

`GAP: Final`  
`"gap"`, the variable with the stopping quantity that the same two solvers write.
