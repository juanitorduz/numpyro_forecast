# exceptions.MVNLayoutError

A `MultivariateNormal` layout is unsupported for time-axis surgery.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/exceptions.py#L86-L108)

``` python
exceptions.MVNLayoutError(message=None)
```

Raised by [shift_loc()](../reference/surgery.shift_loc.md), [slice_time()](../reference/surgery.slice_time.md), and [prefix_condition()](../reference/surgery.prefix_condition.md) on MVN noise whose `loc`/`covariance_matrix` shapes do not match the supported time-leading layout, by [shift_loc()](../reference/surgery.shift_loc.md) on a predictor that is neither `(*batch, time, 1)` (time may be `1`) nor `(*batch, time)` with no more axes than the noise location, and by [predict()](../reference/models.predict.md) when it forecasts a `MultivariateNormal` across the series (its event is the observation axis).
