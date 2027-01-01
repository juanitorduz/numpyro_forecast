# features.periodic_repeat()

Tile a seasonal pattern to cover `duration` time steps.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/features.py#L134-L170)

``` python
features.periodic_repeat(
    x,
    duration,
    *,
    axis=-1,
)
```

## Parameters

`x: ArrayLike`  
Seasonal pattern; the repeated axis has length equal to the period. Accepts any array-like (e.g. a raw `numpyro.sample` draw).

`duration: IntScalar`  
Target length along `axis`: a non-negative Python or NumPy integer (not a `float`).

`axis: int = -1`  
Axis to repeat along (defaults to `-1`).

## Returns

`Array`  
`x` periodically repeated to length `duration` along `axis`.

## Raises

`ValueError`  
If `duration` is negative, `axis` is out of range for `x` (`numpy.exceptions.AxisError`, a subclass of `ValueError`), or `x` is empty along `axis`.
