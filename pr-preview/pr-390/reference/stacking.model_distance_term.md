# stacking.model_distance_term()

Return the second term of the CRPS of a mixture, $`B_{kl} = \mathbb{E}|X_k - X_l|`$.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L288-L319)

``` python
stacking.model_distance_term(draws)
```

The draws are split in two halves along the sample axis, $`u`$ and $`v`$, and

``` math
B_{kl} = \tfrac{1}{2} \left( \text{cross}(u_k, v_l) + \text{cross}(u_l, v_k) \right) ,
```

with $`\text{cross}`$ from [cross_mean_distance()](../reference/stacking.cross_mean_distance.md#numpyro_forecast.stacking.cross_mean_distance). [mixture_crps_terms()](../reference/stacking.mixture_crps_terms.md#numpyro_forecast.stacking.mixture_crps_terms) explains why the two halves are paired.

## Parameters

`draws: Float[Array, " sample *cells models"]`  
Forecast draws with shape `(sample, *cells, models)`, at least 4 along the sample axis. An odd number of draws drops the last draw.

## Returns

`Float[Array, "*cells models models"]`  
The term per cell, exactly symmetric in its last two axes.
