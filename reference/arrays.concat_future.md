# arrays.concat_future()

Concatenate in-sample and forecast-horizon arrays along the time axis.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/arrays.py#L40-L57)

``` python
arrays.concat_future(
    prefix,
    suffix,
    *,
    axis=-2,
)
```

## Parameters

`prefix: Array`  
In-sample array.

`suffix: Array`  
Forecast-horizon array (same shape as `prefix` except along `axis`).

`axis: int = -2`  
Time axis to concatenate along (defaults to `-2`).

## Returns

`Array`  
The concatenation of `prefix` and `suffix` along `axis`.
