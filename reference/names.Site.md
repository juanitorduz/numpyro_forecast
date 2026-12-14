# names.Site

NumPyro site names the building blocks register and the drivers read.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/names.py#L30-L50)

``` python
names.Site()
```

## Attributes

`OBS: Final`  
`"obs"`, the observation site. [predict()](../reference/models.predict.md) and [state_space()](../reference/contrib.dynestyx.state_space.md) register it; [predict_in_sample()](../reference/predictive.predict_in_sample.md) and [to_datatree()](../reference/convert.to_datatree.md) read it and drop a posterior key with this name (issue \#260).

`FORECAST: Final`  
`"forecast"`, the forecast deterministic site over the horizon. [predict()](../reference/models.predict.md) and [state_space()](../reference/contrib.dynestyx.state_space.md) register it; [forecast()](../reference/predictive.forecast.md) and [backtest()](../reference/evaluate.backtest.md) read it, and a posterior key with this name and values is rejected (issue \#161).
