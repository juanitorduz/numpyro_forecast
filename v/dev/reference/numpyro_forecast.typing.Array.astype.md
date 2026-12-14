# typing.Array.astype()

Copy the array and cast to a specified dtype.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/.venv/lib/python3.14/site-packages/jax/_src/numpy/array_methods.py#L116-L125)

``` python
typing.Array.astype(
    dtype,
    copy=False,
    device=None,
)
```

This is implemented via :func:`jax.lax.convert_element_type`, which may have slightly different behavior than :meth:`numpy.ndarray.astype` in some cases. In particular, the details of float-to-int and int-to-float casts are implementation dependent.
