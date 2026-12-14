# exceptions.DevicePlatformError

A `device` platform name has no initialized JAX backend.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/exceptions.py#L144-L154)

``` python
exceptions.DevicePlatformError(message=None)
```

Raised by `resolve_device()` (reached from every function with a `device` parameter) when `device` names a platform, e.g. `"tpu"`, whose backend is not initialized in this process. The message lists the available platforms and how to initialize the missing one via `jax_platforms`. `"host"`, `"cpu"`, `"numpy"` and `"pinned_host"` never raise this: they degrade to the NumPy path when the CPU backend is missing (see [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)).
