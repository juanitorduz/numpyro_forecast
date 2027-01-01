# evaluate.psis_weights()

Turn the log importance ratios of posterior draws into Pareto smoothed weights.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L1816-L1848)

``` python
evaluate.psis_weights(log_ratio)
```

The weights come from `arviz_stats.base.array_stats.psislw`, which smooths the tail of the ratios and returns the Pareto shape estimate $`k`$. The effective sample size of the weights $`w_s`$ is $`1 / \sum_s w_s^2`$.

## Parameters

`log_ratio: Float[np.ndarray, " sample"]`  
Log of the importance ratio of each draw: the log joint density on the new training window minus the one on the window of the fit.

## Returns

`PsisWeights`  
The normalized weights, Pareto $`k`$ and the effective sample size. All are NaN when the smoothing has no answer (very wide log ratios, a constant ratio, fewer than 25 draws).
