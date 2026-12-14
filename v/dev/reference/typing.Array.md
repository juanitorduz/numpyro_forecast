# typing.Array

A JAX array (alias of `jax.Array`).

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/typing.py#L44-L276)

``` python
typing.Array(
    shape,
    dtype=None,
    buffer=None,
    offset=0,
    strides=None,
    order=None,
)
```

## Functions

| Name | Description |
|----|----|
| [\_\_abs\_\_()](numpyro_forecast.typing.Array.__abs__.md) | Alias of :func:`jax.numpy.absolute`. |
| [\_\_array_namespace\_\_()](numpyro_forecast.typing.Array.__array_namespace__.md) | Return the `Python array API`\_ namespace for JAX. |
| [\_\_init\_\_()](numpyro_forecast.typing.Array.__init__.md) | Initialize self. See help(type(self)) for accurate signature. |
| [\_\_invert\_\_()](numpyro_forecast.typing.Array.__invert__.md) | Compute the bitwise inversion of an input. |
| [\_\_neg\_\_()](numpyro_forecast.typing.Array.__neg__.md) | Return element-wise negative values of the input. |
| [\_\_pos\_\_()](numpyro_forecast.typing.Array.__pos__.md) | Return element-wise positive values of the input. |
| [addressable_data()](numpyro_forecast.typing.Array.addressable_data.md) | Return an array of the addressable data at a particular index. |
| [all()](numpyro_forecast.typing.Array.all.md) | Test whether all array elements along a given axis evaluate to True. |
| [any()](numpyro_forecast.typing.Array.any.md) | Test whether any array elements along a given axis evaluate to True. |
| [argmax()](numpyro_forecast.typing.Array.argmax.md) | Return the index of the maximum value. |
| [argmin()](numpyro_forecast.typing.Array.argmin.md) | Return the index of the minimum value. |
| [argpartition()](numpyro_forecast.typing.Array.argpartition.md) | Return the indices that partially sort the array. |
| [argsort()](numpyro_forecast.typing.Array.argsort.md) | Return the indices that sort the array. |
| [astype()](numpyro_forecast.typing.Array.astype.md) | Copy the array and cast to a specified dtype. |
| [byteswap()](numpyro_forecast.typing.Array.byteswap.md) | Swap the bytes of the array elements. |
| [choose()](numpyro_forecast.typing.Array.choose.md) | Construct an array choosing from elements of multiple arrays. |
| [clip()](numpyro_forecast.typing.Array.clip.md) | Return an array whose values are limited to a specified range. |
| [compress()](numpyro_forecast.typing.Array.compress.md) | Return selected slices of this array along given axis. |
| [conj()](numpyro_forecast.typing.Array.conj.md) | Return the complex conjugate of the array. |
| [conjugate()](numpyro_forecast.typing.Array.conjugate.md) | Return the complex conjugate of the array. |
| [copy()](numpyro_forecast.typing.Array.copy.md) | Return a copy of the array. |
| [copy_to_host_async()](numpyro_forecast.typing.Array.copy_to_host_async.md) | Copies an [Array](../reference/typing.Array.md#numpyro_forecast.typing.Array) to the host asynchronously. |
| [cumprod()](numpyro_forecast.typing.Array.cumprod.md) | Return the cumulative product of the array. |
| [cumsum()](numpyro_forecast.typing.Array.cumsum.md) | Return the cumulative sum of the array. |
| [diagonal()](numpyro_forecast.typing.Array.diagonal.md) | Return the specified diagonal from the array. |
| [dot()](numpyro_forecast.typing.Array.dot.md) | Compute the dot product of two arrays. |
| [flatten()](numpyro_forecast.typing.Array.flatten.md) | Flatten array into a 1-dimensional shape. |
| [item()](numpyro_forecast.typing.Array.item.md) | Copy an element of an array to a standard Python scalar and return it. |
| [max()](numpyro_forecast.typing.Array.max.md) | Return the maximum of array elements along a given axis. |
| [mean()](numpyro_forecast.typing.Array.mean.md) | Return the mean of array elements along a given axis. |
| [min()](numpyro_forecast.typing.Array.min.md) | Return the minimum of array elements along a given axis. |
| [nonzero()](numpyro_forecast.typing.Array.nonzero.md) | Return indices of nonzero elements of an array. |
| [prod()](numpyro_forecast.typing.Array.prod.md) | Return product of the array elements over a given axis. |
| [ptp()](numpyro_forecast.typing.Array.ptp.md) | Return the peak-to-peak range along a given axis. |
| [ravel()](numpyro_forecast.typing.Array.ravel.md) | Flatten array into a 1-dimensional shape. |
| [repeat()](numpyro_forecast.typing.Array.repeat.md) | Construct an array from repeated elements. |
| [reshape()](numpyro_forecast.typing.Array.reshape.md) | Returns an array containing the same data with a new shape. |
| [round()](numpyro_forecast.typing.Array.round.md) | Round array elements to a given decimal. |
| [searchsorted()](numpyro_forecast.typing.Array.searchsorted.md) | Perform a binary search within a sorted array. |
| [sort()](numpyro_forecast.typing.Array.sort.md) | Return a sorted copy of an array. |
| [squeeze()](numpyro_forecast.typing.Array.squeeze.md) | Remove one or more length-1 axes from array. |
| [std()](numpyro_forecast.typing.Array.std.md) | Compute the standard deviation along a given axis. |
| [sum()](numpyro_forecast.typing.Array.sum.md) | Sum of the elements of the array over a given axis. |
| [swapaxes()](numpyro_forecast.typing.Array.swapaxes.md) | Swap two axes of an array. |
| [take()](numpyro_forecast.typing.Array.take.md) | Take elements from an array. |
| [to_device()](numpyro_forecast.typing.Array.to_device.md) | Return a copy of the array on the specified device |
| [trace()](numpyro_forecast.typing.Array.trace.md) | Return the sum along the diagonal. |
| [transpose()](numpyro_forecast.typing.Array.transpose.md) | Returns a copy of the array with axes transposed. |
| [var()](numpyro_forecast.typing.Array.var.md) | Compute the variance along a given axis. |
| [view()](numpyro_forecast.typing.Array.view.md) | Return a bitwise copy of the array, viewed as a new dtype. |
