# stacking.require_same_truth()

Raise `ValueError` unless every model was scored on the truth of the first model.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1654-L1686)

``` python
stacking.require_same_truth(
    windows,
    truths,
)
```

Missing values (NaN) at the same cells compare equal.

## Parameters

`windows: Mapping[str, Sequence[BacktestResult]]`  
Model name to the results of its windows.

`truths: Mapping[str, Sequence[np.ndarray]]`  
Model name to the truth of each window ([window_truths()](../reference/stacking.window_truths.md#numpyro_forecast.stacking.window_truths)).

## Raises

`ValueError`  
If the truth of a window differs from the truth of the first model, for example after different `transform` functions. The message names the model and the window.
