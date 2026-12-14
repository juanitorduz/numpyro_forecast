# typing.Array.byteswap()

Swap the bytes of the array elements.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/.venv/lib/python3.14/site-packages/jax/_src/numpy/array_methods.py#L127-L163)

``` python
typing.Array.byteswap()
```

This switches between a little-endian and big-endian data representation.

Returns: An array with the same dtype as `self`, with underlying bytes of each entry reversed.

Examples: `python   >>> import jax.numpy as jnp   >>> x = jnp.arange(5, dtype='int32')   >>> x   Array([0, 1, 2, 3, 4], dtype=int32)   >>> x.byteswap()   Array([       0, 16777216, 33554432, 50331648, 67108864], dtype=int32)`

When the resulting bytes are viewed as a big-endian dtype (possible in NumPy, but not in JAX) they represent the original values:

``` python
>>> import numpy as np
>>> np.array(x.byteswap()).view('>i4')  # view as big-endian
array([0, 1, 2, 3, 4], dtype='>i4')
```

Calling byteswap twice will return the original array:

``` python
>>> x.byteswap().byteswap()
Array([0, 1, 2, 3, 4], dtype=int32)
```
