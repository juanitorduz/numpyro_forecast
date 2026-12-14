# names.Site

NumPyro site names the building blocks register and the drivers read.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/names.py#L30-L50)

``` python
names.Site()
```

## Attributes

`OBS: Final`  
`"obs"`, the observation site. [predict()](../reference/models.predict.md#numpyro_forecast.models.predict) and [state_space()](../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) register it; [predict_in_sample()](../reference/predictive.predict_in_sample.md#numpyro_forecast.predictive.predict_in_sample) and [to_datatree()](../reference/convert.to_datatree.md#numpyro_forecast.convert.to_datatree) read it and drop a posterior key with this name (issue \#260).

`FORECAST: Final`  
`"forecast"`, the forecast deterministic site over the horizon. [predict()](../reference/models.predict.md#numpyro_forecast.models.predict) and [state_space()](../reference/contrib.dynestyx.state_space.md#numpyro_forecast.contrib.dynestyx.state_space) register it; [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) and [backtest()](../reference/evaluate.backtest.md#numpyro_forecast.evaluate.backtest) read it, and a posterior key with this name and values is rejected (issue \#161).
