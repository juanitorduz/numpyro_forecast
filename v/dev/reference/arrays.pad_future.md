# arrays.pad_future()

Append `future` rows filled with `value` along the time axis.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/arrays.py#L73-L108)

``` python
arrays.pad_future(
    x,
    future,
    *,
    value=0.0,
)
```

The frozen-gate recipe of [numpyro_forecast.models.ssoe()](../reference/models.ssoe.md#numpyro_forecast.models.ssoe): an update gate observed in-sample (`(*batch, t_obs, obs)`) becomes a full-horizon `xs` leaf whose forecast rows are `value` (`0.0` freezes the carry, `1.0` keeps an availability mask open). Zero `future` returns `x` unchanged in shape.

## Parameters

`x: Array`  
In-sample array with time at axis `-2`, shape `(*batch, t_obs, obs)`.

`future: IntScalar`  
Number of forecast rows to append, a non-negative Python or NumPy integer (for example `h.future` or `np.sum(mask)`).

`value: RealScalar = 0.0`  
Fill value of the appended rows, a Python or NumPy integer or float, cast to `x.dtype` by `jnp.full` (an integer fill stays exact).

## Returns

`Array`  
`x` followed by `future` constant rows, shape `(*batch, t_obs + future, obs)`.

## Raises

`ValueError`  
If `future` is negative.
