# typing.PsisWeights

Pareto smoothed importance weights of posterior draws and their two diagnostics.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L456-L475)

``` python
typing.PsisWeights()
```

The result of [psis_weights()](../reference/evaluate.psis_weights.md#numpyro_forecast.evaluate.psis_weights).

## Attributes

`weights: Float[np.ndarray, " sample"]`  
Normalized weights of the draws, a float64 NumPy array with shape `(sample,)`. NaN when the smoothing has no answer.

`pareto_k: float`  
Estimate of the Pareto shape of the tail of the weights. NaN when the smoothing has no answer.

`ess: float`  
Effective sample size of the weights, `1 / sum(weights ** 2)`.
