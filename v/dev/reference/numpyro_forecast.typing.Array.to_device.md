# typing.Array.to_device()

Return a copy of the array on the specified device

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/.venv/lib/python3.14/site-packages/jax/_src/numpy/array_methods.py#L462-L475)

``` python
typing.Array.to_device(
    device,
    *,
    stream=None,
)
```

Args: device: :class:`~jax.Device` or :class:`~jax.sharding.Sharding` to which the created array will be committed. stream: not implemented, passing a non-None value will lead to an error. Returns: copy of array placed on the specified device or devices.
