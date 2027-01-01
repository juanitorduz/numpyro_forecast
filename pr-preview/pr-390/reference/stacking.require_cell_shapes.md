# stacking.require_cell_shapes()

Raise `ValueError` unless the truth and the draws of every window have one shape.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1610-L1651)

``` python
stacking.require_cell_shapes(
    windows,
    truths,
)
```

The reference is window 0 of the first model: every truth must have its shape, and every kept array of draws must have its sample count followed by that shape.

## Parameters

`windows: Mapping[str, Sequence[BacktestResult]]`  
Model name to the results of its windows.

`truths: Mapping[str, Sequence[np.ndarray]]`  
Model name to the truth of each window ([window_truths()](../reference/stacking.window_truths.md#numpyro_forecast.stacking.window_truths)).

## Raises

`ValueError`  
If a truth or an array of draws has another shape. The message names the model and the window.
