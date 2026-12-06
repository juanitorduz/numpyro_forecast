## exceptions.BacktestWindowError


A backtest window configuration is invalid.


Usage

``` python
exceptions.BacktestWindowError(message=None)
```


Raised by [backtest()](evaluate.backtest.md#numpyro_forecast.evaluate.backtest) and [backtest_vectorized()](evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) when a window size or stride is below 1, or when the series has no room for a single window. [backtest()](evaluate.backtest.md#numpyro_forecast.evaluate.backtest) also raises it when `window_type` and `train_window` disagree (`"rolling"` without a `train_window`, or `"expanding"` with one).
