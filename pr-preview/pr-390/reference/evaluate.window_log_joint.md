# evaluate.window_log_joint()

Return the log joint density of one training window for each draw.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/main/numpyro_forecast/evaluate.py#L1781-L1813)

``` python
evaluate.window_log_joint(
    log_joint_terms,
    draws,
    covariates,
    data,
)
```

The sum over the sites and over every axis but the sample axis runs in float64 on the host. The difference of two such sums is the log ratio of [make_psis_fit()](../reference/evaluate.make_psis_fit.md#numpyro_forecast.evaluate.make_psis_fit): summed in float32, the ratios of a window with about 100,000 cells or more take few distinct values, Pareto $`k`$ is then often not a number, and many windows are fitted again (from about 500,000 cells nearly all).

## Parameters

`log_joint_terms: LogJointTerms`  
The compiled pass of the model ([compile_log_joint_terms()](../reference/evaluate.compile_log_joint_terms.md#numpyro_forecast.evaluate.compile_log_joint_terms)).

`draws: PosteriorDraws`  
Posterior draws of the latent sample sites, with the sample axis first.

`covariates: Array`  
Covariates of the training window.

`data: Array`  
Data of the training window.

## Returns

`Float[np.ndarray, sample]`  
The log joint density per draw, in float64.
