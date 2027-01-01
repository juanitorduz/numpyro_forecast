# stacking.cells_dataset()

Name the dimensions of the stacked cells of several backtests.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1722-L1784)

``` python
stacking.cells_dataset(
    models,
    t1,
    t2,
    truth,
    *,
    draws=None,
    log_density=None,
    log_density_ess=None,
)
```

The last step of [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells). The truth has the axes `(window, *batch, step, obs_dim)`: the first axis is `window`, the last two are `step` and `obs_dim`, and an axis between them is `batch_0`, `batch_1`, … (a truth with fewer than three axes drops names from the right). Rename a batch dimension with `Dataset.rename`.

## Parameters

`models: Sequence[str]`  
Names of the models, in the order of the model axis.

`t1: Sequence[int]`  
First time index of each test window.

`t2: Sequence[int]`  
Time index after the end of each test window.

`truth: np.ndarray`  
Truth of every cell, with the window axis first.

`draws: np.ndarray | None = None`  
Forecast draws with shape `(sample, *truth.shape, models)`, or `None`.

`log_density: np.ndarray | None = None`  
Forecast log densities with shape `(*truth.shape, models)`, or `None`.

`log_density_ess: np.ndarray | None = None`  
Effective sample size of the log densities, with the same shape, or `None`.

## Returns

`xarray.Dataset`  
The variable `truth` and one variable per array that is given, with the coordinates `model`, `t1` and `t2`. Every cell dimension has the positions `0, 1, ...` as its coordinate, so two arrays that were sliced in different ways do not combine: the labeled functions raise.
