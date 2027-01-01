# stacking.window_results()

List every `thin`-th window of a backtest as a [BacktestResult](../reference/evaluate.BacktestResult.md#numpyro_forecast.evaluate.BacktestResult).

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1533-L1554)

``` python
stacking.window_results(
    result,
    thin,
)
```

## Parameters

`result: Sequence[BacktestResult] | VectorizedBacktestResult`  
The list that [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) returns, or the result of [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) ([unstack_windows()](../reference/stacking.unstack_windows.md#numpyro_forecast.stacking.unstack_windows)).

`thin: int`  
Keep every `thin`-th window, from the first one.

## Returns

`list[BacktestResult]`  
The kept windows, in window order.
