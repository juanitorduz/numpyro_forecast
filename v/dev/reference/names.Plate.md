# names.Plate

Names of the plates the building blocks open.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/names.py#L53-L69)

``` python
names.Plate()
```

## Attributes

`TIME: Final`  
`"time"`, the in-sample plate of [innovations()](../reference/models.innovations.md#numpyro_forecast.models.innovations); [time_reparam()](../reference/reparam.time_reparam.md#numpyro_forecast.reparam.time_reparam) targets the sites under it by this name.

`TIME_FUTURE: Final`  
`"time_future"`, the forecast-horizon plate of [innovations()](../reference/models.innovations.md#numpyro_forecast.models.innovations) and [ssoe()](../reference/models.ssoe.md#numpyro_forecast.models.ssoe).
