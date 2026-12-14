# names.future_site()

Return the name of the forecast-horizon site of the in-sample site `name`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/names.py#L170-L196)

``` python
names.future_site(name)
```

[innovations()](../reference/models.innovations.md), [markov_series()](../reference/models.markov_series.md) and [ssoe()](../reference/models.ssoe.md) sample the horizon steps of `name` at this site, and [predict()](../reference/models.predict.md) samples the forecast suffix at `future_site(Site.OBS)`. The drivers reject a posterior key with values that ends in [FUTURE_SUFFIX](../reference/names.FUTURE_SUFFIX.md) (issue \#161).

## Parameters

`name: str`  
Name of the in-sample site.

## Returns

`str`  
`name` followed by [FUTURE_SUFFIX](../reference/names.FUTURE_SUFFIX.md).

## Examples

``` python
>>> from numpyro_forecast.names import future_site
>>> future_site("drift")
'drift_future'
```
