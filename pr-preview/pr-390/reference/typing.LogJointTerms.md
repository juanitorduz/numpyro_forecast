# typing.LogJointTerms

A compiled pass of a model over posterior draws: `(draws, covariates, data)` to site terms.

`typing.LogJointTerms=Callable[[PosteriorDraws, Array, Array], dict[str, Array]]`

The result maps each sample site, latent and observed, to its log density times its `scale`, with the sample axis first. See [compile_log_joint_terms()](../reference/evaluate.compile_log_joint_terms.md#numpyro_forecast.evaluate.compile_log_joint_terms).
