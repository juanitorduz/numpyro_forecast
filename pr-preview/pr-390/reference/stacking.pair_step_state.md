# stacking.pair_step_state()

Return the state of the CRPS solver at `weights`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L598-L635)

``` python
stacking.pair_step_state(
    a,
    b,
    weights,
    iteration,
)
```

The state holds the gradient of the mixture CRPS, $`\nabla f(w) = a - B w`$, and the stopping quantity

``` math
\text{gap}(w) = \nabla f(w)^\top w - \min_k \nabla f(w)_k ,
```

which is zero when no model has a smaller gradient than the weighted mean of the gradients.

## Parameters

`a: Float[Array, " models"]`  
First term, averaged over the cells.

`b: Float[Array, " models models"]`  
Second term, averaged over the cells.

`weights: Float[Array, " models"]`  
Weights on the simplex.

`iteration: Int[ArrayLike, ""]`  
Number of steps taken so far.

## Returns

`PairStepState`  
The weights, the gradient, the gap and the iteration.
