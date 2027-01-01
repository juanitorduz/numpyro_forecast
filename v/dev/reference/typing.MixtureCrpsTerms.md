# typing.MixtureCrpsTerms

The two terms of the CRPS of a mixture of forecasts, per cell.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/typing.py#L345-L361)

``` python
typing.MixtureCrpsTerms()
```

The result of [mixture_crps_terms()](../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms) for array inputs. It unpacks as `a, b`.

## Attributes

`a: Float[Array, " *cells models"]`  
$`a_k = \mathbb{E}|X_k - y|`$ with shape `(*cells, models)`.

`b: Float[Array, " *cells models models"]`  
$`B_{kl} = \mathbb{E}|X_k - X_l|`$ with shape `(*cells, models, models)`, exactly symmetric.
