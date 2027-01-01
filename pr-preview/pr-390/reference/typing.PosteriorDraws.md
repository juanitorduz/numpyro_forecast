# typing.PosteriorDraws

Posterior draws by site name, with the sample axis first.

`typing.PosteriorDraws=Mapping[str, Array | np.ndarray]`

The mapping that `mcmc.get_samples()` and [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) return. A leaf is a jax array or, after `device="host"`, a host-resident jax array or a NumPy array.
