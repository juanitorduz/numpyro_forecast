# stacking.stack_windows()

Stack the arrays `values[model][window]` along a window axis and a last model axis.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1689-L1719)

``` python
stacking.stack_windows(
    values,
    *,
    window_axis,
)
```

The result is allocated once in host memory and filled one window at a time (`host_array()`), so an array on an accelerator is copied once and the transient is one window.

## Parameters

`values: Sequence[Sequence[Array | np.ndarray]]`  
For each model, the array of each window. All have one shape.

`window_axis: int`  
Position of the new window axis: 0 for a field without a sample axis, 1 for the draws.

## Returns

`np.ndarray`  
The stacked array, with the joint dtype of all windows of all models under the promotion rules of JAX.
