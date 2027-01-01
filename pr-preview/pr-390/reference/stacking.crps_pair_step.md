# stacking.crps_pair_step()

Move weight between one pair of models by the exact minimizer along that direction.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L638-L677)

``` python
stacking.crps_pair_step(
    b,
    weights,
    gradient,
)
```

The step takes weight from the model $`o`$ with the largest gradient among the models that have weight and gives it to the model $`j`$ with the smallest gradient. The amount is the minimizer of the mixture CRPS along that direction,

``` math
\frac{\nabla f(w)_o - \nabla f(w)_j}{2 B_{oj} - B_{oo} - B_{jj}} ,
```

and at most $`w_o`$ (all of $`w_o`$ when the denominator is not positive). The step does not depend on the scale of a third model.

## Parameters

`b: Float[Array, " models models"]`  
Second term, averaged over the cells.

`weights: Float[Array, " models"]`  
Weights on the simplex.

`gradient: Float[Array, " models"]`  
Gradient of the mixture CRPS at `weights`.

## Returns

`Float[Array, models]`  
The new weights, on the simplex up to rounding.
