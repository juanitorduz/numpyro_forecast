# stacking.squarem_jump()

Extrapolate from two fixed-point updates with the squared iterative method.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/stacking.py#L1139-L1177)

``` python
stacking.squarem_jump(
    weights,
    once,
    twice,
)
```

With $`r = w_1 - w_0`$ and $`v = (w_2 - w_1) - r`$ for the points $`w_0`$, $`w_1`$, $`w_2`$ of two updates, SQUAREM (Varadhan and Roland 2008) jumps to

``` math
w_0 - 2 \alpha r + \alpha^2 v, \qquad
\alpha = \min \left( - \frac{\lVert r \rVert}{\lVert v \rVert}, \, -1 \right) .
```

$`\alpha = -1`$ gives $`w_2`$, and a more negative $`\alpha`$ goes further along the same curve. For an update with one contraction rate the jump lands on the fixed point.

## Parameters

`weights: Float[Array, " models"]`  
The starting point $`w_0`$.

`once: Float[Array, " models"]`  
The point $`w_1`$ after one update.

`twice: Float[Array, " models"]`  
The point $`w_2`$ after two updates.

## Returns

`Float[Array, models]`  
The extrapolated point, divided by its sum. It can have negative entries, and it is NaN when the two updates do not move (`v` is zero): the caller tests it before use.
