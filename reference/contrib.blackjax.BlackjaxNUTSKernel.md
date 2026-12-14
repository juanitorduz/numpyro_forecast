# contrib.blackjax.BlackjaxNUTSKernel

BlackJAX NUTS with Stan-style window adaptation.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/contrib/blackjax.py#L380-L459)

``` python
contrib.blackjax.BlackjaxNUTSKernel(
    model=None,
    *,
    num_adaptation_steps=500,
    target_acceptance_rate=0.8,
)
```

Adaptation (step size and inverse mass matrix) runs once per chain in `_BlackjaxKernel.init()` via `blackjax.window_adaptation`; each MCMC step is then a single NUTS step with the tuned parameters of that chain.

## Run Configuration

Pass this kernel to `numpyro.infer.MCMC` with **`chain_method="sequential"` only**. With more than one chain, `chain_method="vectorized"` hands `_BlackjaxKernel.init()` a stacked `rng_key` of shape `(num_chains, 2)` rather than vmapping a per-chain call, and the `jax.random.split` inside `init` rejects a non-scalar key with a `ValueError` (pinned by the test suite). `chain_method="parallel"` is likewise unsupported: it is not exercised by this package and shares the same single-key assumption. Each chain of a sequential run without a carried state calls `_BlackjaxKernel.init()` and runs its own adaptation. The tuned parameters are part of the sampler state and `_BlackjaxKernel.sample()` builds the log density from the model arguments of the current run, so the chains are independent runs and a second `mcmc.run` on new data (also with `jit_model_args=True`) samples the new posterior. On a continuation from a carried state, the adaptation is skipped when the same kernel instance already ran `init()`, for example in an earlier run or warmup of the same MCMC. A continuation keeps the tuned parameters in the carried state. A new kernel instance given a carried state still runs adaptation once per chain, and NumPyro discards its result. The carried blackjax state holds the log density of the earlier data: on new data every proposal then loses against that stale value and the chain freezes on one point, with no warning. Leave `post_warmup_state` unset for a run on new data. Also pass **`num_warmup=0`**: adaptation runs once inside `_BlackjaxKernel.init()` (via `blackjax.window_adaptation`), so any NumPyro-driven warmup steps on top of that are simply discarded work, not additional tuning.

## Parameters

`model: ForecastModel | None = None`  
The NumPyro model to sample from.

`num_adaptation_steps: int = 500`  
Number of window-adaptation steps.

`target_acceptance_rate: float = 0.8`  
Target acceptance probability for dual-averaging step-size adaptation.
