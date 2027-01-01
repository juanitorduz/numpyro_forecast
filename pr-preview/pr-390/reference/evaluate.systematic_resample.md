# evaluate.systematic_resample()

Draw the indices of a systematic resample of weighted draws.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L1851-L1876)

``` python
evaluate.systematic_resample(
    rng_key,
    weights,
)
```

One uniform number $`u`$ places the points $`(s + u) / S`$, $`s = 0, \dots,
S - 1`$, on the cumulative weights, and point $`s`$ takes the draw whose interval it falls in. A draw of weight $`w`$ is taken $`\lfloor S w \rfloor`$ or $`\lceil S w \rceil`$ times, and the indices are sorted, so the order of the draws (the chains, one after the other) is kept.

## Parameters

`rng_key: Array`  
PRNG key of the one uniform number.

`weights: Float[np.ndarray, " sample"]`  
Normalized weights of the draws.

## Returns

`Int[np.ndarray, sample]`  
One index into the draws per draw, in increasing order.
