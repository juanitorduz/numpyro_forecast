# exceptions.CovariateDimsError

Covariate dimension names are inconsistent or malformed.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/exceptions.py#L59-L68)

``` python
exceptions.CovariateDimsError(message=None)
```

Raised by [to_datatree()](../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) and [add_forecast_groups()](../reference/convert.add_forecast_groups.md#numpyro_forecast.convert.add_forecast_groups) when `covariate_dims` does not name every covariates axis, or when the names passed to (or inherited by) [add_forecast_groups()](../reference/convert.add_forecast_groups.md#numpyro_forecast.convert.add_forecast_groups) disagree with the dimension names already stored on the tree's `constant_data` covariates.
