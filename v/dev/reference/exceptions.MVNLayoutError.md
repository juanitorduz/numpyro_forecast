# exceptions.MVNLayoutError

A `MultivariateNormal` layout is unsupported for time-axis surgery.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/exceptions.py#L86-L108)

``` python
exceptions.MVNLayoutError(message=None)
```

Raised by [shift_loc()](../reference/surgery.shift_loc.md#numpyro_forecast.surgery.shift_loc), [slice_time()](../reference/surgery.slice_time.md#numpyro_forecast.surgery.slice_time), and [prefix_condition()](../reference/surgery.prefix_condition.md#numpyro_forecast.surgery.prefix_condition) on MVN noise whose `loc`/`covariance_matrix` shapes do not match the supported time-leading layout, by [shift_loc()](../reference/surgery.shift_loc.md#numpyro_forecast.surgery.shift_loc) on a predictor that is neither `(*batch, time, 1)` (time may be `1`) nor `(*batch, time)` with no more axes than the noise location, and by [predict()](../reference/models.predict.md#numpyro_forecast.models.predict) when it forecasts a `MultivariateNormal` across the series (its event is the observation axis).
