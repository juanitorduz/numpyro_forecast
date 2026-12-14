# contrib.blackjax.PathfinderFit

The result of fitting a forecasting model with BlackJAX Pathfinder.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/contrib/blackjax.py#L758-L785)

``` python
contrib.blackjax.PathfinderFit(
    state,
    model,
    covariates,
    data,
    elbo,
)
```

A plain-data (picklable) container: it holds the raw blackjax `PathfinderState`, the model and its data/covariates (needed to rebuild the unconstrained-to-constrained transform when drawing), and the fitted ELBO. Draws are produced lazily by [pathfinder_samples()](../reference/contrib.blackjax.pathfinder_samples.md#numpyro_forecast.contrib.blackjax.pathfinder_samples).

## Attributes

`state: Any`  
The blackjax `PathfinderState` (the variational approximation).

`model: ForecastModel`  
The forecasting model that was fit.

`covariates: Array`  
In-sample covariates used at fit time (time at axis `-2`).

`data: Array`  
In-sample data used at fit time (time at axis `-2`).

`elbo: float`  
The evidence lower bound of the fitted approximation.
