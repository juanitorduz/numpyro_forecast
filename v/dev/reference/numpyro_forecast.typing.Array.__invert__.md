# typing.Array.\_\_invert\_\_()

Compute the bitwise inversion of an input.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.6.0/.venv/lib/python3.14/site-packages/jax/_src/numpy/ufuncs.py#L154-L199)

``` python
typing.Array.__invert__(
    x,
    /,
)
```

JAX implementation of :func:`numpy.invert`. This function provides the implementation of the `~` operator for JAX arrays.

Args: x: input array, must be boolean or integer typed.

Returns: An array of the same shape and dtype as \``x`, with the bits inverted.

See also: - :func:`jax.numpy.bitwise_invert`: Array API alias of this function. - :func:`jax.numpy.logical_not`: Invert after casting input to boolean.

Examples: `python   >>> x = jnp.arange(5, dtype='uint8')   >>> print(x)   [0 1 2 3 4]   >>> print(jnp.invert(x))   [255 254 253 252 251]`

This function implements the unary `~` operator for JAX arrays:

``` python
>>> print(~x)
[255 254 253 252 251]
```

:func:`invert` operates bitwise on the input, and so the meaning of its output may be more clear by showing the bitwise representation:

``` python
>>> with jnp.printoptions(formatter={'int': lambda x: format(x, '#010b')}):
...   print(f"{x  = }")
...   print(f"{~x = }")
x  = Array([0b00000000, 0b00000001, 0b00000010, 0b00000011, 0b00000100], dtype=uint8)
~x = Array([0b11111111, 0b11111110, 0b11111101, 0b11111100, 0b11111011], dtype=uint8)
```

For boolean inputs, :func:`invert` is equivalent to :func:`logical_not`:

``` python
>>> x = jnp.array([True, False, True, True, False])
>>> jnp.invert(x)
Array([False,  True, False, False,  True], dtype=bool)
```
