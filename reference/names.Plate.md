# names.Plate

Names of the plates the building blocks open.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/names.py#L68-L84)

``` python
names.Plate()
```

## Attributes

`TIME: Final`  
`"time"`, the in-sample plate of [innovations()](../reference/models.innovations.md); [time_reparam()](../reference/reparam.time_reparam.md) targets the sites under it by this name.

`TIME_FUTURE: Final`  
`"time_future"`, the forecast-horizon plate of [innovations()](../reference/models.innovations.md) and [ssoe()](../reference/models.ssoe.md).
