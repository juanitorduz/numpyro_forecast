"""Tests for host placement helpers of ``numpyro_forecast.offload``."""

import jax.numpy as jnp
import numpy as np
import pytest
from conftest import assert_host_resident, commit_host

from numpyro_forecast.offload import host_array, host_resident


class TestHostArray:
    @pytest.mark.parametrize("committed", [False, True], ids=["device", "cpu_committed"])
    def test_jax_array_comes_back_as_numpy_with_the_same_values(self, committed: bool) -> None:
        values = np.arange(12, dtype=np.float32).reshape(3, 4)
        leaf = jnp.asarray(values)
        result = host_array(commit_host(leaf, "cpu") if committed else leaf)
        assert type(result) is np.ndarray
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, values)

    def test_numpy_array_is_returned_as_it_is(self) -> None:
        values = np.arange(12, dtype=np.int32).reshape(3, 4)
        assert host_array(values) is values


class TestHostResident:
    def test_jax_array_comes_back_committed_to_the_cpu_device(self) -> None:
        values = np.arange(12, dtype=np.float32).reshape(3, 4)
        result = host_resident(jnp.asarray(values))
        assert_host_resident(result)
        np.testing.assert_array_equal(result, values)

    def test_numpy_array_is_returned_as_it_is(self) -> None:
        values = np.arange(12, dtype=np.int32).reshape(3, 4)
        assert host_resident(values) is values
