# predictive.posterior_site_value()

Return the posterior value of the site of a NumPyro message, or `None`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/predictive.py#L1095-L1116)

``` python
predictive.posterior_site_value(
    draw,
    msg,
)
```

The substitute rule of `numpyro.infer.Predictive`: every site that the draw holds gets its value, but a deterministic site is computed again. Bind the draw with `functools.partial` to get the `substitute_fn` of `numpyro.handlers.substitute`.

## Parameters

`draw: Mapping[str, Array]`  
One posterior draw: site name to value, without a sample axis.

`msg: Mapping[str, Any]`  
The message of a site.

## Returns

`Array or None`  
The value of the site in `draw`, or `None` when the site is deterministic or the draw does not hold it.
