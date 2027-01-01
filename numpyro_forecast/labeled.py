#   Copyright 2026 - 2027 Juan Camilo Orduz (juanitorduz)
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Adapters that run the array functions of the package on labeled ``xarray`` inputs.

A function such as `~~numpyro_forecast.stacking.mixture_crps()` takes plain
arrays with a fixed layout and also ``xarray.DataArray`` inputs with named
dimensions. The helpers here are that second mode: they order the inputs by
dimension name, call the array function, and label its result.

**Memory.** An xarray object of this package always wraps a NumPy array in
pageable host memory, never a jax array (xarray would copy an accelerator
array to the host on every access). So every result goes through
`to_host()`, and `map_dim()` sends the inputs to the default device in chunks
of windows, which bounds the accelerator memory of a function that reads
forecast draws.
"""

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import jax.numpy as jnp
import numpy as np
import xarray as xr
from jax import lax

from numpyro_forecast.offload import host_array
from numpyro_forecast.typing import Array

_CHUNK_SIZE = 2**24
"""Largest number of values of the first array in one call of `map_dim()`: 64 MiB in float32."""


def apply_labeled(
    function: Callable[..., Any],
    arrays: Sequence[object],
    input_core_dims: Sequence[Sequence[str]],
    output_core_dims: Sequence[Sequence[str]] = ((),),
    *,
    map_last: bool = False,
) -> Any:
    """Call an array function on labeled arrays and label its result.

    The adapter behind the labeled mode of
    `~~numpyro_forecast.stacking.mixture_crps()` and
    `~~numpyro_forecast.stacking.log_score()`.
    The arrays must agree on the coordinates of the dimensions they share
    (models in another order raise). Each array is then made full size along
    every dimension that is not a core dimension, the core dimensions go last
    in the given order, and ``function`` gets NumPy arrays in the layout of
    the array mode. So the array function, with its checks, is the only place
    that computes.

    With ``map_last=True``, a dimension that only the last argument has (the
    draws of a posterior of the weights) is not made full size on the other
    arguments, and the last argument keeps its own size. ``function`` runs
    once per entry of that dimension (``jax.lax.map``), so the working memory
    is that of one entry, and the result has the dimension last. The last
    argument is traced in that loop, so a check of ``function`` that reads
    its values does not run: check it before the call. Each call compiles
    the loop again (some tens of milliseconds).

    Parameters
    ----------
    function
        An array function of the package.
    arrays
        Its arguments, in order. Each must be an ``xarray.DataArray``.
    input_core_dims
        For each argument, the dimensions that ``function`` reads along its
        last axes, such as ``("model",)``.
    output_core_dims
        For each output of ``function``, the dimensions of its last axes. One
        output without core dimensions by default.
    map_last
        Whether to loop over the dimensions that only the last argument has.
        For a function with one output.

    Returns
    -------
    xarray.DataArray or tuple of xarray.DataArray
        The outputs of ``function`` as writable NumPy-backed arrays in host
        memory, with the other dimensions of the arguments first.

    Raises
    ------
    TypeError
        If an argument is not an ``xarray.DataArray``.
    ValueError
        If an argument lacks one of its core dimensions, or if two arguments
        differ on the coordinates of a shared dimension.
    """
    labeled = [array for array in arrays if isinstance(array, xr.DataArray)]
    if len(labeled) != len(arrays):
        msg = (
            "labeled and array arguments do not mix: every array argument must be an "
            f"xarray.DataArray, got {[type(array).__name__ for array in arrays]}"
        )
        raise TypeError(msg)
    for position, (array, dims) in enumerate(zip(labeled, input_core_dims, strict=True)):
        missing = [dim for dim in dims if dim not in array.dims]
        if missing:
            msg = (
                f"labeled argument {position} needs the dimensions {missing}, but has "
                f"{list(array.dims)}"
            )
            raise ValueError(msg)
    core = {dim for dims in input_core_dims for dim in dims}
    *first, last = xr.align(*labeled, join="exact")
    shared = {dim for array in first for dim in array.dims}
    mapped = [str(dim) for dim in last.dims if dim not in core | shared] if map_last else []
    if not mapped:
        return xr.apply_ufunc(
            lambda *values: to_host(function(*values)),
            *xr.broadcast(*first, last, exclude=core),
            input_core_dims=input_core_dims,
            output_core_dims=output_core_dims,
            join="exact",
        )
    # The mapped dimensions are core dimensions of the last argument and of the result, so
    # xarray puts them last and keeps their coordinates (also a MultiIndex or repeated labels).
    return xr.apply_ufunc(
        partial(_map_last_axes, function, len(mapped)),
        *xr.broadcast(*first, exclude=core),
        last,
        input_core_dims=[*input_core_dims[:-1], [*input_core_dims[-1], *mapped]],
        output_core_dims=[mapped],
        join="exact",
    )


def _map_last_axes(function: Callable[..., Any], num_axes: int, *values: np.ndarray) -> np.ndarray:
    """Call ``function`` once per entry of the last ``num_axes`` axes of its last argument."""
    *others, last = values
    lead, sizes = last.shape[: last.ndim - num_axes], last.shape[last.ndim - num_axes :]
    # one axis of entries, first for the loop
    entries = np.moveaxis(last.reshape(*lead, int(np.prod(sizes))), -1, 0)
    result = lax.map(lambda entry: function(*others, entry), jnp.asarray(entries))
    # the entries go last again and get their axes back
    shaped = jnp.moveaxis(result, 0, -1).reshape(*result.shape[1:], *sizes)
    return np.array(host_array(shaped))


def to_host(result: Array | tuple[Array, ...]) -> np.ndarray | tuple[np.ndarray, ...]:
    """Return the result of an array function as writable NumPy arrays in host memory.

    Parameters
    ----------
    result
        One jax array or a tuple of them.

    Returns
    -------
    np.ndarray or tuple of np.ndarray
        A copy of the values on the host
        (`~~numpyro_forecast.offload.host_array()` gives a view that may be
        read-only), so the caller gets arrays that it can write to.
    """
    if isinstance(result, tuple):
        return tuple(np.array(host_array(value)) for value in result)
    return np.array(host_array(result))


def map_dim(function: Callable[..., Any], dim: str, *arrays: xr.DataArray) -> list[Any]:
    """Call ``function`` on the NumPy values of ``arrays``, one chunk of ``dim`` at a time.

    The loop behind the labeled mode of the functions that read forecast
    draws (`~~numpyro_forecast.stacking.mixture_crps_terms()`,
    `~~numpyro_forecast.stacking.stack_forecasts()`), with ``dim`` the window
    dimension. Each call moves the draws of a chunk of windows to the default
    device, and ``function`` must return host arrays (`to_host()`), so an
    accelerator never holds more than one chunk. A chunk is as many entries
    of ``dim`` as keep the first array at ``2**24`` values or fewer, and one
    entry when a single entry is larger.

    Parameters
    ----------
    function
        Called with one NumPy array per entry of ``arrays``.
    dim
        The dimension to loop over.
    *arrays
        Labeled arrays. An array with the dimension ``dim`` is sliced along
        it and keeps the dimension, and an array without it is passed whole
        to every call.

    Returns
    -------
    list
        The result of each call, in the order of ``dim``: one entry per
        chunk, or one entry when the first array has no dimension ``dim``.
    """
    if dim not in arrays[0].dims:
        return [function(*(array.values for array in arrays))]
    size = arrays[0].sizes[dim]
    step = max(1, _CHUNK_SIZE // max(1, arrays[0].size // max(1, size)))
    return [
        function(
            *(
                array.isel({dim: slice(start, start + step)}).values
                if dim in array.dims
                else array.values
                for array in arrays
            )
        )
        # no entry along dim: one call on the empty arrays, so the result has its shape
        for start in range(0, max(size, 1), step)
    ]


def cell_dims(array: xr.DataArray, *core: str, first: str) -> list[str]:
    """Return the dimensions of a labeled array that are not core dimensions.

    Parameters
    ----------
    array
        A labeled array.
    *core
        The dimensions that the array function reads by position, such as
        ``"sample"`` and ``"model"``.
    first
        A dimension to put first when ``array`` has it: the dimension that
        `map_dim()` loops over.

    Returns
    -------
    list[str]
        Every dimension of ``array`` that is not in ``core``, in the order of
        ``array``, but with ``first`` at the front.

    Raises
    ------
    ValueError
        If ``array`` lacks a dimension of ``core``.
    """
    missing = [dim for dim in core if dim not in array.dims]
    if missing:
        msg = f"the labeled array needs the dimensions {missing}, but has {list(array.dims)}"
        raise ValueError(msg)
    rest = [str(dim) for dim in array.dims if dim not in (*core, first)]
    return [first, *rest] if first in array.dims else rest
