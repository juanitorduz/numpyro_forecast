#   Copyright 2027 - 2027 Juan Camilo Orduz (juanitorduz)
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
"""Tests for the adapters that run array functions on labeled ``xarray`` inputs."""

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from jax import Array

from numpyro_forecast.labeled import apply_labeled, cell_dims, map_dim, to_host


def _weighted_sum(values: np.ndarray, weights: np.ndarray | Array) -> Array:
    return jnp.sum(jnp.asarray(values) * jnp.asarray(weights), axis=-1)


def _values_and_weights() -> tuple[xr.DataArray, xr.DataArray]:
    """Values ``(model, cell)`` and weights ``(model,)`` with coordinates on both dimensions."""
    values = xr.DataArray(
        np.arange(6, dtype=np.float32).reshape(2, 3),
        dims=("model", "cell"),
        coords={"model": ["a", "b"], "cell": [10, 20, 30]},
    )
    weights = xr.DataArray(
        np.array([0.25, 0.75], np.float32), dims="model", coords={"model": ["a", "b"]}
    )
    return values, weights


class TestApplyLabeled:
    def test_core_dimensions_go_last_and_labels_are_kept(self) -> None:
        values, weights = _values_and_weights()
        result = apply_labeled(_weighted_sum, (values, weights), (("model",), ("model",)))
        assert result.dims == ("cell",)
        assert result["cell"].values.tolist() == [10, 20, 30]
        assert type(result.data) is np.ndarray
        np.testing.assert_allclose(result, [2.25, 3.25, 4.25], rtol=1e-6)

    def test_array_next_to_labeled_argument_raises(self) -> None:
        values, weights = _values_and_weights()
        with pytest.raises(TypeError, match="labeled and array arguments do not mix"):
            apply_labeled(_weighted_sum, (values, weights.values), (("model",), ("model",)))

    def test_missing_core_dimension_raises(self) -> None:
        values, weights = _values_and_weights()
        with pytest.raises(ValueError, match=r"argument 0 needs the dimensions \['model'\]"):
            apply_labeled(
                _weighted_sum, (values.isel(model=0, drop=True), weights), (("model",), ("model",))
            )

    def test_differing_coordinates_raise(self) -> None:
        """Also on a dimension that is no core dimension: the arrays are never joined."""
        values, weights = _values_and_weights()
        with pytest.raises(ValueError, match="model"):
            apply_labeled(
                _weighted_sum, (values, weights.isel(model=[1, 0])), (("model",), ("model",))
            )
        other_cells = (weights * xr.ones_like(values)).assign_coords(cell=[10, 20, 40])
        with pytest.raises(ValueError, match="cell"):
            apply_labeled(_weighted_sum, (values, other_cells), (("model",), ("model",)))


class TestApplyLabeledMapLast:
    """``map_last=True`` loops over the dimensions that only the last argument has."""

    @pytest.mark.parametrize("labeled", [False, True], ids=["no_coordinate", "coordinate"])
    def test_one_result_per_entry_of_the_last_argument(self, labeled: bool) -> None:
        """No argument is made full size along a dimension that it does not have."""
        values, _ = _values_and_weights()
        draws = np.array([[0.25, 0.75], [1.0, 0.0], [0.5, 0.5], [0.1, 0.9]], np.float32)
        coords: dict[str, list] = {"model": ["a", "b"]}
        if labeled:
            coords["draw"] = [10, 11, 12, 13]
        weights = xr.DataArray(draws, dims=("draw", "model"), coords=coords)
        shapes = []

        def weighted_sum(first: np.ndarray, last: Array) -> Array:
            shapes.append((first.shape, last.shape))
            return _weighted_sum(first, last)

        result = apply_labeled(
            weighted_sum, (values, weights), (("model",), ("model",)), map_last=True
        )

        assert result.dims == ("cell", "draw")
        assert ("draw" in result.coords) == labeled
        if labeled:
            assert result["draw"].values.tolist() == [10, 11, 12, 13]
        assert result["cell"].values.tolist() == [10, 20, 30]
        assert type(result.data) is np.ndarray
        assert set(shapes) == {((3, 2), (2,))}
        for draw in range(4):
            np.testing.assert_allclose(
                result.isel(draw=draw), _weighted_sum(values.values.T, draws[draw]), rtol=1e-6
            )

    def test_two_looped_dimensions_keep_their_order(self) -> None:
        values, _ = _values_and_weights()
        first = np.linspace(0.0, 1.0, 6, dtype=np.float32).reshape(2, 3)
        weights = xr.DataArray(
            np.stack([first, 1 - first], axis=-1),
            dims=("chain", "draw", "model"),
            coords={"model": ["a", "b"]},
        )
        result = apply_labeled(
            _weighted_sum, (values, weights), (("model",), ("model",)), map_last=True
        )
        assert result.dims == ("cell", "chain", "draw")
        for chain in range(2):
            for draw in range(3):
                np.testing.assert_allclose(
                    result.isel(chain=chain, draw=draw),
                    _weighted_sum(values.values.T, weights.values[chain, draw]),
                    rtol=1e-6,
                )

    @pytest.mark.parametrize(
        "index",
        [
            lambda weights: weights.stack(sample=("chain", "draw")),
            lambda weights: weights.isel(chain=0).assign_coords(draw=[7, 7, 8]),
        ],
        ids=["multi_index", "repeated_labels"],
    )
    def test_looped_dimension_keeps_its_index(
        self, index: Callable[[xr.DataArray], xr.DataArray]
    ) -> None:
        """A MultiIndex and repeated labels have no unique entry to look up by label."""
        values, _ = _values_and_weights()
        first = np.linspace(0.0, 1.0, 6, dtype=np.float32).reshape(2, 3)
        weights = index(
            xr.DataArray(
                np.stack([first, 1 - first], axis=-1),
                dims=("chain", "draw", "model"),
                coords={"model": ["a", "b"]},
            )
        ).transpose(..., "model")
        looped = str(weights.dims[0])
        result = apply_labeled(
            _weighted_sum, (values, weights), (("model",), ("model",)), map_last=True
        )
        assert result.dims == ("cell", looped)
        assert result.indexes[looped].equals(weights.indexes[looped])
        assert result.indexes[looped].nlevels == weights.indexes[looped].nlevels
        for entry in range(weights.sizes[looped]):
            np.testing.assert_allclose(
                result.isel({looped: entry}),
                _weighted_sum(values.values.T, weights.values[entry]),
                rtol=1e-6,
            )


class TestMapDim:
    def test_chunks_keep_the_dimension_and_join_to_one_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An array without the dimension is passed whole to every call."""
        monkeypatch.setattr("numpyro_forecast.labeled._CHUNK_SIZE", 4)
        draws = xr.DataArray(np.arange(10.0).reshape(2, 5), dims=("step", "window"))
        weights = xr.DataArray(np.array([0.5, 1.5]), dims="step")
        results = map_dim(lambda d, w: d * w[:, None], "window", draws, weights)
        assert [result.shape for result in results] == [(2, 2), (2, 2), (2, 1)]
        np.testing.assert_array_equal(
            np.concatenate(results, axis=1), draws.values * weights.values[:, None]
        )

    def test_one_call_without_the_dimension(self) -> None:
        draws = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("step", "obs_dim"))
        weights = xr.DataArray(np.array([0.5, 1.5]), dims="step")
        results = map_dim(lambda d, w: (d, w), "window", draws, weights)
        assert len(results) == 1
        np.testing.assert_array_equal(results[0][0], draws.values)
        np.testing.assert_array_equal(results[0][1], weights.values)


class TestCellDims:
    def test_keeps_the_order_and_puts_first_at_the_front(self) -> None:
        array = xr.DataArray(
            np.zeros((2, 3, 4, 5, 6)), dims=("sample", "step", "window", "obs_dim", "model")
        )
        assert cell_dims(array, "sample", "model", first="window") == ["window", "step", "obs_dim"]
        assert cell_dims(array.isel(window=0), "sample", "model", first="window") == [
            "step",
            "obs_dim",
        ]

    def test_missing_core_dimension_raises(self) -> None:
        array = xr.DataArray(np.zeros((2, 3)), dims=("window", "model"))
        with pytest.raises(ValueError, match=r"needs the dimensions \['sample'\]"):
            cell_dims(array, "sample", "model", first="window")


class TestToHost:
    def test_tuple_and_single_array_come_back_as_numpy(self) -> None:
        first, second = jnp.arange(3.0), jnp.ones((2, 2))
        pair = to_host((first, second))
        assert isinstance(pair, tuple)
        assert [type(value) for value in pair] == [np.ndarray, np.ndarray]
        np.testing.assert_array_equal(pair[0], first)
        np.testing.assert_array_equal(pair[1], second)
        single = to_host(first)
        assert type(single) is np.ndarray
        np.testing.assert_array_equal(single, first)

    def test_result_is_a_copy_that_can_be_written(self) -> None:
        first, second = jnp.arange(3.0), jnp.ones((2, 2))
        pair = to_host((first, second))
        single = to_host(first)
        assert isinstance(pair, tuple)
        assert isinstance(single, np.ndarray)
        assert all(value.flags.writeable for value in (*pair, single))
        single[0] = 7.0
        np.testing.assert_array_equal(first, jnp.arange(3.0))
        np.testing.assert_array_equal(pair[0], first)
