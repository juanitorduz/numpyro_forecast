# typing.PsisRecord

What [make_psis_fit()](../reference/evaluate.make_psis_fit.md#numpyro_forecast.evaluate.make_psis_fit) records for one window.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/typing.py#L383-L402)

``` python
typing.PsisRecord()
```

One entry of its `history` list. It unpacks as `pareto_k, ess, refit`.

## Attributes

`pareto_k: float`  
Pareto $`k`$ of the importance weights of the window, or NaN for a window with no weights.

`ess: float`  
Effective sample size of the weights, or NaN for a window with no weights.

`refit: bool`  
Whether the window was fitted again.
