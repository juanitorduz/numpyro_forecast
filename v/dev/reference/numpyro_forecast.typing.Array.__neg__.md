# typing.Array.\_\_neg\_\_()

Return element-wise negative values of the input.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/.venv/lib/python3.14/site-packages/jax/_src/numpy/ufuncs.py#L202-L244)

``` python
typing.Array.__neg__(
    x,
    /,
)
```

JAX implementation of :obj:`numpy.negative`.

Args: x: input array or scalar.

Returns: An array with same shape and dtype as `x` containing `-x`.

See also: - :func:[jax.numpy.positive](../reference/numpyro_forecast.typing.Array.__pos__.md): Returns element-wise positive values of the input. - :func:`jax.numpy.sign`: Returns element-wise indication of sign of the input.

Note: `jnp.negative`, when applied over `unsigned integer`, produces the result of their two's complement negation, which typically results in unexpected large positive values due to integer underflow.

Examples: For real-valued inputs:

``` python
>>> x = jnp.array([0., -3., 7])
>>> jnp.negative(x)
Array([-0.,  3., -7.], dtype=float32)
```

For complex inputs:

``` python
>>> x1 = jnp.array([1-2j, -3+4j, 5-6j])
>>> jnp.negative(x1)
Array([-1.+2.j,  3.-4.j, -5.+6.j], dtype=complex64)
```

For unit32:

``` python
>>> x2 = jnp.array([5, 0, -7]).astype(jnp.uint32)
>>> x2
Array([         5,          0, 4294967289], dtype=uint32)
>>> jnp.negative(x2)
Array([4294967291,          0,          7], dtype=uint32)
```
