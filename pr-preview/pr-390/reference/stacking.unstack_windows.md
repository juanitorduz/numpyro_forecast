# stacking.unstack_windows()

List every `thin`-th window of a vectorized backtest as a [BacktestResult](../reference/evaluate.BacktestResult.md#numpyro_forecast.evaluate.BacktestResult).

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1482-L1530)

``` python
stacking.unstack_windows(
    result,
    thin=1,
)
```

The kept windows of each stacked field (the predictions, the truth and the two density fields) are moved to host memory in one copy (`host_array()`), and a window is a view of that copy. So the host holds the kept predictions twice while [stack_windows()](../reference/stacking.stack_windows.md#numpyro_forecast.stacking.stack_windows) runs, and an accelerator holds nothing new with `thin=1`.

## Parameters

`result: VectorizedBacktestResult`  
The result of [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized).

`thin: int = 1`  
Keep every `thin`-th window, from the first one.

## Returns

`list[BacktestResult]`  
One entry per kept window, in window order, with NumPy arrays, a NaN `walltime` and no metrics.
