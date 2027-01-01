# stacking.cross_mean_distance()

Return the mean of `|first[k, i] - second[l, j]|` over all pairs of draws.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L219-L264)

``` python
stacking.cross_mean_distance(
    first,
    second,
)
```

Entry `[k, l]` pairs every draw of model $`k`$ in `first` with every draw of model $`l`$ in `second`. With $`m(z)`$ the [half_mean_difference()](../reference/stacking.half_mean_difference.md#numpyro_forecast.stacking.half_mean_difference) of a set of draws and $`u \cup v`$ the two sets pooled, the mean over the $`h^2`$ pairs is

``` math
\text{cross}(u, v) = 4 \, m(u \cup v) - m(u) - m(v) ,
```

because the $`(2h)^2`$ pairs of the pooled set are the pairs inside $`u`$, the pairs inside $`v`$ and twice the pairs between them. So a pair of models costs one sort of $`2h`$ draws. The pairs of models run one at a time (`jax.lax.map`), because the grid of all pairs is over 20 times the size of the draws.

## Parameters

`first: Float[Array, " models half *cells"]`  
Draws with the model axis first and the sample axis second.

`second: Float[Array, " models half *cells"]`  
Draws of the same shape, independent of `first`.

## Returns

`Float[Array, "models models *cells"]`  
The mean absolute difference between the draws of each pair of models. It is not symmetric: entry `[k, l]` reads model $`k`$ from `first`.
