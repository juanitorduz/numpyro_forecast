# stacking.log_score_and_gradient()

Return the weighted mean log score of a mixture and its gradient in the weights.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1097-L1136)

``` python
stacking.log_score_and_gradient(
    log_density,
    cell_weights,
    weights,
)
```

With cell weights $`\pi_c`$ that sum to one and $`p_{ck} = \exp L_{ck}`$,

``` math
f(w) = \sum_c \pi_c \log \sum_k w_k p_{ck}, \qquad
g_k(w) = \sum_c \pi_c \frac{p_{ck}}{\sum_l w_l p_{cl}} .
```

$`g`$ is the gradient of $`f`$, and $`w_k g_k(w)`$ is the fixed-point update of [stacking_weights()](../reference/stacking.stacking_weights.md#numpyro_forecast.stacking.stacking_weights). The function computes $`g_k = 1 + \sum_c \pi_c (p_{ck} / \sum_l w_l p_{cl} - 1)`$, a sum of small terms that keeps a float32 gradient near one.

## Parameters

`log_density: Float[Array, " *cells models"]`  
Log densities with shape `(*cells, models)`.

`cell_weights: Float[Array, " *cells"]`  
Weights of the cells with shape `(*cells)`. They must sum to one.

`weights: Float[Array, " models"]`  
Model weights on the simplex.

## Returns

`ScoreGradient`  
The score $`f(w)`$ and the gradient $`g(w)`$.
