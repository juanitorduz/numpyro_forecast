# typing.ScoreGradient

The mean log score of a mixture and its gradient in the weights.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/typing.py#L394-L408)

``` python
typing.ScoreGradient()
```

The result of [log_score_and_gradient()](../reference/stacking.log_score_and_gradient.md#numpyro_forecast.stacking.log_score_and_gradient).

## Attributes

`score: Float[Array, ""]`  
Weighted mean log score over the cells, a 0-d array.

`gradient: Float[Array, " models"]`  
Gradient of the score in the weights, with shape `(models,)`.
