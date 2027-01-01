# stacking.mixture_crps_terms()

Reduce forecast draws to the two terms of the CRPS of a mixture.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/stacking.py#L240-L338)

``` python
stacking.mixture_crps_terms(
    draws: xr.DataArray,
    truth: xr.DataArray,
) -> xr.Dataset
stacking.mixture_crps_terms(
    draws: Real[ArrayLike, " sample *cells models"],
    truth: Real[ArrayLike, " *cells"],
) -> MixtureCrpsTerms
```

For draws $`X_k`$ of model $`k`$ and the realized value $`y`$ of one cell, the CRPS of the mixture $`F_w = \sum_k w_k F_k`$ is

``` math
\text{CRPS}(F_w, y) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k,l} w_k w_l B_{kl},
\qquad a_k = \mathbb{E}|X_k - y|, \quad B_{kl} = \mathbb{E}|X_k - X_l| ,
```

with $`X_k`$ and $`X_l`$ independent, also for $`k = l`$. The diagonal $`B_{kk}`$ is the spread of model $`k`$ and is not zero.

$`a_k`$ is the mean of $`|x_k[i] - y|`$ over all draws. $`B`$ pairs draws from the two halves of the sample axis. With $`h = \lfloor S / 2 \rfloor`$, $`u_k`$ the first $`h`$ draws of model $`k`$ and $`v_k`$ the next $`h`$,

``` math
B_{kl} = \tfrac{1}{2} \left( \text{cross}(u_k, v_l) + \text{cross}(u_l, v_k) \right) ,
```

where $`\text{cross}(u, v)`$ is the mean of $`|u[i] - v[j]|`$ over all $`h^2`$ pairs. So a draw is never paired with itself, never with the draw of another model at the same index (backtests that share one key give draws that are correlated across models at the same index), and almost never with a draw that is close along the sample axis (the draws of an MCMC chain are correlated there). With all $`S^2`$ pairs the objective favors mixtures by a term of order $`1 / S`$.

The cost is $`K^2`$ sorts of $`2h`$ draws per cell, one pair of models at a time. The working memory is about 3.5 times the size of `draws` (measured on a CPU for 400 draws, 3 models and 20,000 cells in float32: 325 MiB and 0.5 s). Labeled draws with a dimension `window` go to the device in chunks of windows, so the working memory is about 3.5 times the size of one chunk. For a panel as a plain array, map over the window axis with `jax.lax.map(..., batch_size=n)`.

The draws of one MCMC chain still bias the terms toward mixtures, because the two halves of one chain are correlated. This bias falls with the square of the number of draws: more draws remove it and thinning does not. An even number of chains of equal length, one after the other along the sample axis, has no such bias, because the two halves are then independent.

## Parameters

`draws: Real[ArrayLike, " sample *cells models"] | xr.DataArray`  
Forecast draws with shape `(sample, *cells, models)`, at least 4 along the sample axis. Integer draws (a count model) are cast to the default float dtype (`float_view()`). An odd number of draws drops the last draw from `b` only. Or an `xarray.DataArray` with the dimensions `sample` and `model`, such as the variable `draws` of [stacking_cells()](../reference/stacking.stacking_cells.md#numpyro_forecast.stacking.stacking_cells).

`truth: Real[ArrayLike, " *cells"] | xr.DataArray`  
Realized values with shape `(*cells)`, on the scale of `draws`. With labeled `draws`, an `xarray.DataArray` with the cell dimensions of `draws`.

## Returns

`MixtureCrpsTerms or xarray.Dataset`  
The terms `(a, b)` per cell. `b` is exactly symmetric. The objective is linear in both, so their mean over cells is all that [crps_stacking_weights()](../reference/stacking.crps_stacking_weights.md#numpyro_forecast.stacking.crps_stacking_weights) needs. A cell whose realized value is NaN, or where a draw of any model is NaN, is NaN in `a` and in `b` for every model, so `jax.numpy.nanmean` and the [mean](../reference/numpyro_forecast.typing.Array.mean.md) of xarray leave it out for all the models alike. For labeled inputs the result is a Dataset with the variables `a` and `b` in host memory; `b` has the second model dimension `model_other`. Draws without a coordinate `model` get the positions `0, 1, ...` as the coordinate of both model dimensions, so a selection along `model` keeps the two in one order.

## Raises

`ValueError`  
If `draws` has fewer than 4 draws: each half needs 2. With labeled inputs, if `draws` lacks the dimension `sample` or `model`, or if `truth` does not have the cell dimensions and coordinates of `draws`.

`TypeError`  
If one of `draws` and `truth` is labeled and the other is not.
