# stacking.stacking_cells()

Stack the results of several backtests into one labeled Dataset.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/stacking.py#L1366-L1495)

``` python
stacking.stacking_cells(
    results,
    *,
    thin=1,
)
```

A cell is one value of the truth: one test window, one forecast step and one observation column (and one index of every batch axis). The models must have scored the same test blocks, and the blocks must not overlap, so that each cell counts once. The truth comes from the results (`BacktestResult.truth`, `VectorizedBacktestResult.truth`) and not from the data, so the draws and the truth of a cell are on the same scale when a backtest ran with a `transform`. The training start `t0` is not compared: a rolling and an expanding backtest with the same test blocks stack. The results of [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) and of [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized) can be mixed. The next step is [mixture_crps_terms()](../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms) for the draws and [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights) for the densities. One backtest per candidate model gives the cells:

``` python
results = {
    name: backtest(
        rng_key,
        model_fn,
        data,
        covariates,
        fit_fn=fit_fn,
        min_train_window=140,
        test_window=14,
        stride=14,
        num_samples=400,
        keep_predictions=True,
    )
    for name, model_fn in candidates.items()
}
cells = stacking_cells(results)
cells["draws"].dims  # ("sample", "window", "step", "obs_dim", "model")
```

**Memory.** The Dataset holds NumPy arrays in host memory. Each variable is allocated once and filled one window at a time, so an array on an accelerator is copied to the host once, with one window in transit. A vectorized result is moved one field at a time. The results keep their own arrays: for a large panel, keep the draws of the backtest on the host in the first place (the default forecast of [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) does so with `keep_predictions=True`, and a `forecast_fn` of your own can pass `device="host"` to [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast)).

## Parameters

`results: Mapping[str, Sequence[BacktestResult] | VectorizedBacktestResult]`  
Mapping of model name to the result of its backtest: the list that [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) returns or the [VectorizedBacktestResult](../reference/evaluate.VectorizedBacktestResult.md#numpyro_forecast.evaluate.VectorizedBacktestResult) of [backtest_vectorized()](../reference/evaluate.backtest_vectorized.md#numpyro_forecast.evaluate.backtest_vectorized), run with `keep_predictions=True` for the draws and with `log_density=True` for the densities. The key order is the order of the dimension `model`.

`thin: int = 1`  
Keep every `thin`-th window of every result (`[::thin]`), before any check. A backtest that ran with `stride=1` and `test_window=h` is usable with `thin=h` without a new run.

## Returns

`xarray.Dataset`  
The cells:

- `truth` with the dimensions `(window, *batch, step, obs_dim)`. An axis of the truth between `window` and `step` is named `batch_0`, `batch_1`, … (rename it with `Dataset.rename`), and a truth with fewer than three axes drops names from the right.
- `draws` with `(sample, window, *batch, step, obs_dim, model)`, when every result kept its predictions. The draws of all models have their joint dtype under the promotion rules of JAX: integer draws of a count model next to a float model become float.
- `log_density` and `log_density_ess` with `(window, *batch, step, obs_dim, model)`, when every result holds them with the shape of its truth (a `transform` that changes the shape of the truth leaves the densities, which are on the scale of the data, without a matching truth).

The coordinate `model` holds the keys of `results`, and `t1` and `t2` hold the test block of each window. `step` counts the forecast steps of a window from zero, so the time index of a cell is `t1 + step` when no `transform` changed the time axis. Every cell dimension has the positions `0, 1, ...` as its coordinate, so two arrays that were sliced in different ways do not combine: the labeled functions raise.

## Raises

`ValueError`  
If `thin` is below 1, if `results` is empty or a model has no window, or, with the model and the window in the message: if the models did not score the same `(t1, t2)` test blocks, if the blocks have different lengths (pass `test_window` to the backtest), if two blocks overlap (use `stride >= test_window` or `thin`), if a result has no `truth` (run the backtest with `keep_predictions=True` or `log_density=True`), if the shapes of the truth or the shapes or sample counts of the draws differ, or if the truth of a model is not the truth of the first model (for example after different `transform` functions). Also if some models hold the draws or the densities and another model does not: the message names that model and the flag to set (`keep_predictions=True`, `log_density=True`).
