# stacking.window_truths()

Return the truth of every window of every model as NumPy arrays.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1577-L1607)

``` python
stacking.window_truths(windows)
```

## Parameters

`windows: Mapping[str, Sequence[BacktestResult]]`  
Model name to the results of its windows.

## Returns

`dict[str, list[np.ndarray]]`  
Model name to the truth of each window, in host memory.

## Raises

`ValueError`  
If a result has no `truth`. The message names the model, the window and the [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) flags that store it.
