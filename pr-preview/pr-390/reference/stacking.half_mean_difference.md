# stacking.half_mean_difference()

Return half the mean of `|z[i] - z[j]|` over all pairs of draws, from one sort.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L190-L216)

``` python
stacking.half_mean_difference(z)
```

For $`n`$ draws the result is

``` math
\frac{1}{2 n^2} \sum_{i, j} |z_i - z_j| ,
```

with the pairs $`i = j`$ in the count. It is the spread term of the CRPS ([crps_empirical()](../reference/metrics.crps_empirical.md#numpyro_forecast.metrics.crps_empirical)), so it costs one sort and not $`n^2`$ differences. The reference point of the CRPS is the sample mean, so the two terms that cancel are small and float32 keeps the result.

## Parameters

`z: Float[Array, " sample *batch"]`  
Draws with the sample axis first.

## Returns

`Float[Array, "*batch"]`  
Half the mean absolute difference of the draws, per entry of the other axes.
