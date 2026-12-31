# evaluate.stacking_cells()

Stack the results of several backtests along a new last model axis.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L2720-L2876)

``` python
evaluate.stacking_cells(
    results,
    *,
    thin=1,
)
```

The models must have scored the same test blocks, and the blocks must not overlap, so that each cell counts once. The truth comes from the results (`BacktestResult.truth`, `VectorizedBacktestResult.truth`) and not from the data, so the draws and the truth of a cell are on the same scale when a backtest ran with a `transform`. The training start `t0` is not compared: a rolling and an expanding backtest with the same test blocks stack. The results of [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) and of [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) can be mixed. The next step is [mixture_crps_terms()](../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms) for the draws and [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) for the densities. One backtest per candidate model gives the cells:

``` python
results = {
    name: backtest(
        rng_key,
        model_fn,
        data,
        covariates,
        forecast_fn=forecast_fn,
        min_train_window=140,
        test_window=14,
        stride=14,
        keep_predictions=True,
    )
    for name, model_fn in candidates.items()
}
cells = stacking_cells(results)
cells.draws.shape  # (sample, window, future, obs, models)
```

## Parameters

`results: Mapping[str, Sequence[BacktestResult] | VectorizedBacktestResult]`  
Mapping of model name to the result of its backtest: the list that [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) returns or the [VectorizedBacktestResult](../reference/evaluate.VectorizedBacktestResult.md#numpyro_forecast.evaluate.VectorizedBacktestResult) of [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized), run with `keep_predictions=True` for the draws and with `log_density=True` for the densities. The key order is the order of the model axis.

`thin: int = 1`  
Keep every `thin`-th window of every result (`[::thin]`), before any check. A backtest that ran with `stride=1` and `test_window=h` is usable with `thin=h` without a new run.

## Returns

`StackingCells`  
The truth and the stacked draws and densities as NumPy arrays. `draws` is `None` when no result kept its predictions. `log_density` and `log_density_ess` are `None` when no result holds them, and when a result holds them with another shape than its truth (a `transform` that changes the shape of the truth leaves the densities, which are on the scale of the data, without a matching truth).

## Raises

`ValueError`  
If `thin` is below 1, if `results` is empty or a model has no window, or, with the model and the window in the message: if the models did not score the same `(t1, t2)` test blocks, if the blocks have different lengths (pass `test_window` to the backtest), if two blocks overlap (use `stride >= test_window` or `thin`), if a result has no `truth` (run the backtest with `keep_predictions=True` or `log_density=True`), if the shapes of the truth or the shapes or sample counts of the draws differ, or if the truth of a model is not the truth of the first model (for example after different `transform` functions). Also if some models hold the draws or the densities and another model does not: the message names that model and the flag to set (`keep_predictions=True`, `log_density=True`).
