# exceptions.KernelConfigError

A `contrib.blackjax` kernel is run unbound or misconfigured.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/exceptions.py#L71-L83)

``` python
exceptions.KernelConfigError(message=None)
```

Raised by `init()` when the kernel was constructed with no model bound (e.g. [BlackjaxNUTSKernel()](../reference/contrib.blackjax.BlackjaxNUTSKernel.md#numpyro_forecast.contrib.blackjax.BlackjaxNUTSKernel) instead of `BlackjaxNUTSKernel(model)`); the fix is to pass the model as the kernel's first argument at construction time, before handing the kernel to `numpyro.infer.MCMC`. BlackJAX kernels also require `chain_method="sequential"` and `num_warmup=0`; see the "Run configuration" section of [BlackjaxNUTSKernel](../reference/contrib.blackjax.BlackjaxNUTSKernel.md#numpyro_forecast.contrib.blackjax.BlackjaxNUTSKernel) and its sibling kernels for why, and how misconfiguring either surfaces.
