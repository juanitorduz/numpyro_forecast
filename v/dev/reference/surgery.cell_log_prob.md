# surgery.cell_log_prob()

Return the log density of each cell of `value` under the family of `fn`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/surgery.py#L714-L783)

``` python
surgery.cell_log_prob(
    fn,
    value,
)
```

The per-cell reader of [forecast_log_density()](../reference/predictive.forecast_log_density.md#numpyro_forecast.predictive.forecast_log_density): `fn` is the distribution of the `"obs_future"` site of one model call and `value` the realized values. `dist.Independent`, `dist.ExpandedDistribution` and `dist.MaskedDistribution` wrappers are removed first, so `Normal(...).to_event(1)`, a site inside a plate and a masked site give the values of the family they wrap. A mask is a wrapper like the others: the forecast is a draw of the unmasked family, so the density of a realized value does not depend on the mask.

- A family with an empty event shape returns its `log_prob(value)`.
- A `MultivariateNormal` or `LowRankMultivariateNormal` (an event over the series) and the time-correlated normal of [predict()](../reference/models.predict.md#numpyro_forecast.models.predict) (an event over time) return the log density of the normal marginal of each cell, a normal with the mean and the variance of the cell. The correlation between the cells is not scored.
- Any other family with an event raises, because it has no per-cell density that this function knows.

Models with different observation families therefore return the same shape. A value outside the support of the family gives `-inf`, also after `numpyro.enable_validation(False)`, where `log_prob` alone returns a finite value or NaN there.

## Parameters

`fn: dist.Distribution`  
The distribution of a site with shape `(*batch, future, obs)`.

`value: Array`  
The values to score, shape `(*batch, future, obs)`, with the dtype that the family expects (integers for a count family).

## Returns

`Array`  
The log density of each cell, with the shape of `value`.

## Raises

`ValueError`  
If the family of `fn` has an event and is not a normal family (`MultivariateNormal` or `LowRankMultivariateNormal`).
