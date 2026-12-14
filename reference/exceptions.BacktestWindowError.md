# exceptions.BacktestWindowError

A backtest window configuration is invalid.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/exceptions.py#L25-L34)

``` python
exceptions.BacktestWindowError(message=None)
```

Raised by [backtest()](../reference/evaluate.backtest.md) and [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md) when a window size or stride is below 1, or when the series has no room for a single window. [backtest()](../reference/evaluate.backtest.md) also raises it when `window_type` and `train_window` disagree (`"rolling"` without a `train_window`, or `"expanding"` with one).
