# contrib.blackjax.multipathfinder_samples()

Draw `num_samples` posterior samples from a fitted multipath Pathfinder fit.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/contrib/blackjax.py#L1246-L1457)

``` python
contrib.blackjax.multipathfinder_samples(
    rng_key,
    fit,
    num_samples,
    *,
    resample="auto",
    batch_size=None,
    device=None,
)
```

Every call draws fresh unconstrained samples from each path's fitted normal approximation (`num_samples` per path, via `blackjax.vi.pathfinder.sample` vmapped over the paths) and then combines the paths into a single set of `num_samples` draws. Nothing is recycled from the small pool stored at fit time, so asking for more draws than that pool held costs nothing in duplication. The output contract is identical to [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) and [pathfinder_samples()](../reference/contrib.blackjax.pathfinder_samples.md#numpyro_forecast.contrib.blackjax.pathfinder_samples): [forecast()](../reference/predictive.forecast.md#numpyro_forecast.predictive.forecast) and NumPyro's `Predictive` consume it unchanged. Chunking and device offload follow the contract of `draw_chunked()`. Chunked PSIS uses two passes around its one global resampling step, so memory stays bounded by one chunk plus one float per pool draw (see `batch_size`).

## Resampling Strategies

`resample="psis"` Pool the fresh draws from every path, score them under the model (`logp`) and under their own path's approximation (`logq`), Pareto-smooth the importance ratios, and resample `num_samples` of them with replacement. This is the textbook multipath Pathfinder estimator and the most faithful one *when the importance weights behave*. Without chunking the pool has `num_paths * num_samples` draws. With chunking it has `num_paths * num_chunks * batch_size` draws, including the final chunk's overdraw. `resample="elbo"` Pick a whole path per draw, with probability `softmax(fit.elbos)` over the paths whose ELBO is finite (non-finite paths get zero weight, and an all-non-finite fit degrades to a uniform choice), then take one fresh draw from that path. With ELBO gaps of hundreds of nats this collapses onto the single best path, which is the right answer when the paths disagree strongly: no single draw is ever duplicated. `resample="auto"` (default) `"psis"` when `fit.pareto_k <= 0.7`, `"elbo"` otherwise.

The gate matters because importance sampling degenerates in high dimensions: on a posterior with hundreds of parameters the ratio `logp - logq` is dominated by a handful of draws, `pareto_k` climbs far above `0.7`, and PSIS resampling collapses the answer onto those few draws. ELBO-weighted path sampling never concentrates like that, because it reweights *paths* (a handful of well-separated numbers) rather than individual draws.

PRNG: within each chunk (the whole draw, when unchunked), the chunk key is split into a model-initialization stream (used only to rebuild the constraining transform), a per-path sampling stream, and a path/index-choice stream. The split is the same in every mode, so `resample="auto"` produces bitwise the same draws as the explicit mode it resolves to. Chunked PSIS uses the same chunk keys as `draw_chunked()` in both passes. Its one global index-choice key is `fold_in(rng_key, num_chunks)`, separate from every chunk key. The PSIS step is global for every `batch_size`. The chunk size changes the PRNG layout and, through the final chunk's overdraw, the pool size. The second pass gathers the selected rows chunk by chunk and returns them in the random order of the index draw, as without chunking, not grouped by pool row.

## Parameters

`rng_key: Array`  
PRNG key.

`fit: MultiPathfinderFit`  
A fit from [fit_multipathfinder()](../reference/contrib.blackjax.fit_multipathfinder.md#numpyro_forecast.contrib.blackjax.fit_multipathfinder).

`num_samples: int`  
Number of posterior draws.

`resample: Resample = "auto"`  
How to combine the per-path draws: `"auto"` (default), `"psis"`, or `"elbo"`; see "Resampling strategies" above.

`batch_size: int | None = None`  
Optional chunk size for the drawing itself; see [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior) (the same memory/reproducibility contract applies). Note that each chunk draws `num_paths * batch_size` samples internally. In PSIS mode the global pool includes the final chunk's overdraw. Peak memory holds one chunk of draws, one log-ratio float per pool draw (the PSIS smoothing and index draw run over that vector), and the selected rows, plus one more copy of one site while the rows are put back in the order of the index draw.

`device: jax.Device | str | None = None`  
Where each chunk of draws is moved as soon as it is drawn; see [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior), including for the NumPy path taken when the JAX CPU backend is not initialized and for the rules on mixing a host-committed result with other arrays.

## Returns

`dict[str, Array]`  
Posterior samples of the latent sites, sample axis leading (with `device="host"`: leaves committed to the CPU device, or NumPy arrays when no CPU backend is initialized).

## Raises

`ValueError`  
If `num_samples` or `batch_size` is not positive (an unknown `resample` is a type error under the package's runtime type checking, and a `ValueError` only when that checking is disabled).

`HostMemoryKindError`  
If `device="pinned_host"` is requested on a device that exposes no host memory kind (see `_host_memory_kind()`).

`DevicePlatformError`  
If `device` names a platform whose backend is not initialized (see `resolve_device()`).

## Warns

`UserWarning`  
In PSIS mode, once per call, if the `pareto_k` recomputed on this call's fresh draws exceeds `0.7`. This is a separate diagnostic from `fit.pareto_k`, which is computed once over the pool stored at fit time. Also if `device="cpu"` is requested and the JAX CPU backend is not initialized, so the draws take the NumPy path of `"host"` instead.
