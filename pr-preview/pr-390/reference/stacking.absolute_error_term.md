# stacking.absolute_error_term()

Return the first term of the CRPS of a mixture, $`a_k = \mathbb{E}|X_k - y|`$.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L267-L285)

``` python
stacking.absolute_error_term(
    draws,
    truth,
)
```

## Parameters

`draws: Float[Array, " sample *cells models"]`  
Forecast draws with shape `(sample, *cells, models)`.

`truth: Float[Array, " *cells"]`  
Realized values with shape `(*cells)`.

## Returns

`Float[Array, "*cells models"]`  
The mean of $`|x_k[i] - y|`$ over all draws, per cell and model.
