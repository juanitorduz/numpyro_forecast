# typing.Array.copy_to_host_async()

Copies an [Array](../reference/typing.Array.md#numpyro_forecast.typing.Array) to the host asynchronously.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/.venv/lib/python3.14/site-packages/jax/_src/basearray.py#L249)

``` python
typing.Array.copy_to_host_async()
```

For arrays that live an an accelerator, such as a GPU or a TPU, JAX may cache the value of the array on the host. Normally this happens behind the scenes when the value of an on-device array is requested by the user, but waiting to initiate a device-to-host copy until the value is requested requires that JAX block the caller while waiting for the copy to complete.

[copy_to_host_async](../reference/numpyro_forecast.typing.Array.copy_to_host_async.md) requests that JAX populate its on-host cache of an array, but does not wait for the copy to complete. This may speed up a future on-host access to the array's contents.
