# evaluate.BacktestResult

Per-window result of a [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) run.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/evaluate.py#L547-L597)

``` python
evaluate.BacktestResult(
    t0,
    t1,
    t2,
    num_samples,
    walltime,
    metrics,
    train_metrics=dict(),
    prediction=None,
)
```

## Attributes

`t0, t1, t2`  
Train-begin, train/test split, and test-end time indices.

`num_samples: int`  
Number of forecast samples drawn.

`walltime: float`  
Wall-clock seconds for the window's timed `forecast_fn` call. When [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) receives `fit_fn`, this includes both `fit_fn` and `forecast_fn`. It never includes `in_sample_fn`, transforms, or metric scoring.

`metrics: dict[str, float]`  
Mapping of metric name to value for the window.

`train_metrics: dict[str, float]`  
Mapping of metric name to in-sample value for the window. Empty unless [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) was called with `eval_train=True`.

`prediction: Array | np.ndarray | None`  
Out-of-sample forecast samples for the window (sample axis leading), or `None` unless [backtest](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) was called with `keep_predictions=True`.

## Methods

| Name | Description |
|----|----|
| [to_dict()](#numpyro_forecast.evaluate.BacktestResult.to_dict) | Return a flat dictionary view (Pyro-style access). |

### to_dict()

Return a flat dictionary view (Pyro-style access).

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/evaluate.py#L581-L597)

``` python
to_dict()
```

The view does not copy the arrays: `prediction` is the same object as `self.prediction`, so an in-place write to a NumPy `prediction` changes the result. The `metrics` and `train_metrics` mappings are shallow copies, so adding or replacing entries of the returned dictionary (or of those mappings) never changes the result. Use `copy.deepcopy(result.to_dict())` for an independent copy of the arrays.

#### Returns

`dict[str, Any]`  
All fields as a plain dictionary.
