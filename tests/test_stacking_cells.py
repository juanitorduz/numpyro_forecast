"""Tests for `stacking_cells()`: the cells of several backtests on a last model axis."""

import dataclasses
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from conftest import rw_model_factory
from jax import Array, random

from numpyro_forecast.evaluate import (
    BacktestResult,
    StackingCells,
    VectorizedBacktestResult,
    backtest,
    stacking_cells,
)

WINDOWS, DRAWS, FUTURE, OBS = 4, 6, 3, 2
FIRST = 10


def _arrays(
    seed: int, *, num_windows: int = WINDOWS, num_draws: int = DRAWS, obs: int = OBS
) -> tuple[np.ndarray, np.ndarray]:
    """Return a truth ``(window, future, obs)`` and draws ``(window, sample, future, obs)``.

    The truth is the same for every ``seed``; the draws are not.
    """
    truth = np.random.default_rng(0).normal(size=(num_windows, FUTURE, obs)).astype(np.float32)
    draws = np.random.default_rng(seed).normal(size=(num_windows, num_draws, FUTURE, obs))
    return truth, draws.astype(np.float32)


def _loop(
    truth: np.ndarray | None,
    draws: np.ndarray | None,
    *,
    num_windows: int = WINDOWS,
    first: int = FIRST,
    stride: int = FUTURE,
    lengths: tuple[int, ...] | None = None,
) -> list[BacktestResult]:
    """Build the list of `backtest()` by hand; window ``w`` has ``t0 = w``."""
    lengths = (FUTURE,) * num_windows if lengths is None else lengths
    return [
        BacktestResult(
            t0=w,
            t1=first + w * stride,
            t2=first + w * stride + lengths[w],
            num_samples=DRAWS,
            walltime=0.0,
            metrics={},
            prediction=None if draws is None else jnp.asarray(draws[w]),
            truth=None if truth is None else jnp.asarray(truth[w]),
        )
        for w in range(num_windows)
    ]


def _vectorized(
    truth: np.ndarray | None,
    draws: np.ndarray | None,
    *,
    num_windows: int = WINDOWS,
    first: int = FIRST,
    stride: int = FUTURE,
) -> VectorizedBacktestResult:
    """Build the result of `backtest_vectorized()` by hand; every window has ``t0 = 0``."""
    t1 = first + stride * jnp.arange(num_windows)
    return VectorizedBacktestResult(
        t0=jnp.zeros_like(t1),
        t1=t1,
        t2=t1 + FUTURE,
        num_samples=DRAWS,
        losses=jnp.zeros((num_windows, 1)),
        metrics={},
        predictions=None if draws is None else jnp.asarray(draws),
        truth=None if truth is None else jnp.asarray(truth),
    )


def _assert_cells_equal(got: StackingCells, expected: StackingCells) -> None:
    np.testing.assert_array_equal(got.truth, expected.truth)
    assert got.draws is not None
    assert expected.draws is not None
    np.testing.assert_array_equal(got.draws, expected.draws)


@pytest.mark.parametrize("batch", [(), (5,)], ids=["no_batch", "batch"])
def test_loop_and_vectorized_results_from_the_same_arrays_give_the_same_cells(
    batch: tuple[int, ...],
) -> None:
    """The two result classes convert to one layout: sample first, window second, model last."""
    rng = np.random.default_rng(1)
    truth = rng.normal(size=(WINDOWS, *batch, FUTURE, OBS)).astype(np.float32)
    draws_a = rng.normal(size=(WINDOWS, DRAWS, *batch, FUTURE, OBS)).astype(np.float32)
    draws_b = rng.normal(size=(WINDOWS, DRAWS, *batch, FUTURE, OBS)).astype(np.float32)

    cells = stacking_cells({"a": _loop(truth, draws_a), "b": _vectorized(truth, draws_b)})

    assert isinstance(cells, StackingCells)
    assert type(cells.truth) is np.ndarray
    assert type(cells.draws) is np.ndarray
    assert cells.draws.shape == (DRAWS, WINDOWS, *batch, FUTURE, OBS, 2)
    assert cells.draws.dtype == np.float32
    np.testing.assert_array_equal(cells.truth, truth)
    np.testing.assert_array_equal(cells.draws[..., 0], np.moveaxis(draws_a, 1, 0))
    np.testing.assert_array_equal(cells.draws[..., 1], np.moveaxis(draws_b, 1, 0))
    assert cells.log_density is None
    assert cells.log_density_ess is None
    for build_a, build_b in ((_vectorized, _loop), (_loop, _loop), (_vectorized, _vectorized)):
        other = stacking_cells({"a": build_a(truth, draws_a), "b": build_b(truth, draws_b)})
        _assert_cells_equal(other, cells)


def test_model_axis_follows_the_key_order() -> None:
    truth, draws_a = _arrays(1)
    _, draws_b = _arrays(2)
    forward = stacking_cells({"a": _loop(truth, draws_a), "b": _loop(truth, draws_b)})
    backward = stacking_cells({"b": _loop(truth, draws_b), "a": _loop(truth, draws_a)})
    assert forward.draws is not None
    assert backward.draws is not None
    np.testing.assert_array_equal(forward.draws, backward.draws[..., ::-1])


def test_integer_and_float_draws_stack_to_the_joint_dtype() -> None:
    truth, draws = _arrays(1)
    counts = np.arange(draws.size, dtype=np.int32).reshape(draws.shape)
    cells = stacking_cells({"counts": _loop(truth, counts), "floats": _vectorized(truth, draws)})
    assert cells.draws is not None
    assert cells.draws.dtype == np.float32
    np.testing.assert_array_equal(cells.draws[..., 0], np.moveaxis(counts, 1, 0))


@pytest.mark.parametrize("build", [_loop, _vectorized], ids=["loop", "vectorized"])
def test_thin_keeps_every_thin_th_window_and_removes_the_overlap(
    build: Callable[..., Any],
) -> None:
    """A ``stride=1`` backtest overlaps; ``thin=FUTURE`` keeps blocks that do not."""
    num_windows = 7
    truth, draws = _arrays(1, num_windows=num_windows)
    results = {"a": build(truth, draws, num_windows=num_windows, stride=1)}

    with pytest.raises(ValueError, match=r"model 'a'.*windows 0 and 1 overlap.*stride >= test_w"):
        stacking_cells(results)
    with pytest.raises(ValueError, match=r"windows 0 and 1 overlap.*thin"):
        stacking_cells(results, thin=2)

    cells = stacking_cells(results, thin=FUTURE)
    assert cells.draws is not None
    np.testing.assert_array_equal(cells.truth, truth[::FUTURE])
    np.testing.assert_array_equal(cells.draws[..., 0], np.moveaxis(draws[::FUTURE], 1, 0))


@pytest.mark.parametrize("thin", [0, -1])
def test_thin_below_one_raises(thin: int) -> None:
    truth, draws = _arrays(1)
    with pytest.raises(ValueError, match="thin must be 1 or more"):
        stacking_cells({"a": _loop(truth, draws)}, thin=thin)


def test_overlap_is_found_for_windows_in_any_order() -> None:
    truth, draws = _arrays(1, num_windows=3)
    windows = _loop(truth, draws, num_windows=3, stride=2 * FUTURE)
    moved = BacktestResult(
        t0=0,
        t1=FIRST + 1,
        t2=FIRST + 1 + FUTURE,
        num_samples=DRAWS,
        walltime=0.0,
        metrics={},
        prediction=windows[2].prediction,
        truth=windows[2].truth,
    )
    with pytest.raises(ValueError, match="windows 0 and 2 overlap"):
        stacking_cells({"a": [*windows[:2], moved]})


def test_different_test_blocks_raise_with_the_model_and_the_window() -> None:
    truth, draws = _arrays(1)
    results = {"a": _loop(truth, draws), "b": _vectorized(truth, draws, first=FIRST + 1)}
    with pytest.raises(
        ValueError, match=r"model 'b', window 0.*\(11, 14\).*model 'a'.*\(10, 13\)"
    ):
        stacking_cells(results)

    shifted = _loop(truth, draws)
    last = shifted[-1]
    shifted[-1] = BacktestResult(
        t0=last.t0,
        t1=last.t1 + 1,
        t2=last.t2 + 1,
        num_samples=DRAWS,
        walltime=0.0,
        metrics={},
        prediction=last.prediction,
        truth=last.truth,
    )
    with pytest.raises(ValueError, match=r"model 'b', window 3"):
        stacking_cells({"a": _loop(truth, draws), "b": shifted})


def test_different_window_counts_raise() -> None:
    truth, draws = _arrays(1)
    results = {"a": _loop(truth, draws), "b": _loop(truth, draws, num_windows=WINDOWS - 1)}
    with pytest.raises(ValueError, match=r"model 'b' has 3 windows, but model 'a' has 4"):
        stacking_cells(results)


def test_blocks_of_different_lengths_raise_and_name_test_window() -> None:
    truth, draws = _arrays(1, num_windows=2)
    results = {"a": _loop(truth, draws, num_windows=2, lengths=(FUTURE, FUTURE - 1))}
    with pytest.raises(ValueError, match=r"model 'a', window 1.*has 2 steps.*pass test_window"):
        stacking_cells(results)


def test_different_truth_shapes_raise() -> None:
    truth, draws = _arrays(1)
    wide_truth, wide_draws = _arrays(1, obs=OBS + 1)
    results = {"a": _loop(truth, draws), "b": _vectorized(wide_truth, wide_draws)}
    with pytest.raises(ValueError, match=r"model 'b', window 0 \(t1=10, t2=13\): the truth has"):
        stacking_cells(results)


@pytest.mark.parametrize("build", [_loop, _vectorized], ids=["loop", "vectorized"])
def test_different_sample_counts_raise(build: Callable[..., Any]) -> None:
    truth, draws = _arrays(1)
    _, more_draws = _arrays(2, num_draws=DRAWS + 1)
    results = {"a": _loop(truth, draws), "b": build(truth, more_draws)}
    with pytest.raises(ValueError, match=r"model 'b', window 0.*draws have shape \(7, 3, 2\)"):
        stacking_cells(results)


def test_draws_that_do_not_have_the_shape_of_the_truth_raise() -> None:
    truth, _ = _arrays(1)
    _, wide_draws = _arrays(1, obs=OBS + 1)
    with pytest.raises(ValueError, match=r"model 'a', window 0.*draws have shape \(6, 3, 3\)"):
        stacking_cells({"a": _vectorized(truth, wide_draws)})


@pytest.mark.parametrize("build", [_loop, _vectorized], ids=["loop", "vectorized"])
def test_a_result_without_truth_raises_and_names_keep_predictions(
    build: Callable[..., Any],
) -> None:
    truth, draws = _arrays(1)
    results = {"a": _loop(truth, draws), "b": build(None, draws)}
    with pytest.raises(ValueError, match=r"model 'b', window 0.*keep_predictions=True"):
        stacking_cells(results)


def test_a_truth_that_differs_between_models_raises() -> None:
    truth, draws = _arrays(1)
    other = truth.copy()
    other[2, 0, 0] += 1.0
    results = {"a": _loop(truth, draws), "b": _vectorized(other, draws)}
    with pytest.raises(ValueError, match=r"model 'b', window 2.*not the truth of model 'a'"):
        stacking_cells(results)


def test_missing_truth_values_compare_equal() -> None:
    truth, draws = _arrays(1)
    truth[1, 0, 0] = np.nan
    cells = stacking_cells({"a": _loop(truth, draws), "b": _vectorized(truth, draws)})
    np.testing.assert_array_equal(cells.truth, truth)


@pytest.mark.parametrize("batch", [(), (5,)], ids=["no_batch", "batch"])
def test_density_fields_stack_on_a_last_model_axis_for_both_result_classes(
    batch: tuple[int, ...],
) -> None:
    """Both classes give ``(window, *batch, future, obs, K)``; a result without them raises."""
    rng = np.random.default_rng(2)
    shape = (WINDOWS, *batch, FUTURE, OBS)
    truth = rng.normal(size=shape).astype(np.float32)
    density = rng.normal(size=(2, *shape)).astype(np.float32)
    ess = rng.uniform(1.0, DRAWS, size=(2, *shape)).astype(np.float32)

    loop = [
        [
            dataclasses.replace(
                r,
                log_density=jnp.asarray(density[k, w]),
                log_density_ess=jnp.asarray(ess[k, w]),
            )
            for w, r in enumerate(_loop(truth, None))
        ]
        for k in range(2)
    ]
    vectorized = [
        dataclasses.replace(
            _vectorized(truth, None),
            log_density=jnp.asarray(density[k]),
            log_density_ess=jnp.asarray(ess[k]),
        )
        for k in range(2)
    ]

    cells = stacking_cells({"a": loop[0], "b": vectorized[1]})
    assert cells.draws is None
    assert cells.log_density is not None
    assert cells.log_density_ess is not None
    assert type(cells.log_density) is np.ndarray
    assert cells.log_density.shape == cells.log_density_ess.shape == (*shape, 2)
    np.testing.assert_array_equal(cells.log_density, np.moveaxis(density, 0, -1))
    np.testing.assert_array_equal(cells.log_density_ess, np.moveaxis(ess, 0, -1))
    for model_a, model_b in (
        (vectorized[0], loop[1]),
        (loop[0], loop[1]),
        (vectorized[0], vectorized[1]),
    ):
        other = stacking_cells({"a": model_a, "b": model_b})
        assert other.log_density is not None
        assert other.log_density_ess is not None
        np.testing.assert_array_equal(other.log_density, cells.log_density)
        np.testing.assert_array_equal(other.log_density_ess, cells.log_density_ess)

    no_ess = dataclasses.replace(vectorized[1], log_density_ess=None)
    for without in (_loop(truth, None), _vectorized(truth, None), no_ess):
        with pytest.raises(
            ValueError, match=r"model 'b' holds no forecast log densities.*log_density=True"
        ):
            stacking_cells({"a": loop[0], "b": without})
    other_shape = dataclasses.replace(vectorized[1], log_density=jnp.asarray(density[1][..., :1]))
    assert stacking_cells({"a": loop[0], "b": other_shape}).log_density is None


def test_draws_are_none_when_no_result_kept_its_predictions() -> None:
    truth, _ = _arrays(1)
    cells = stacking_cells({"a": _loop(truth, None), "b": _vectorized(truth, None)})
    assert cells.draws is None
    assert cells.log_density is None
    np.testing.assert_array_equal(cells.truth, truth)


@pytest.mark.parametrize("build", [_loop, _vectorized], ids=["loop", "vectorized"])
def test_a_result_without_draws_next_to_one_with_draws_raises_and_names_the_flag(
    build: Callable[..., Any],
) -> None:
    truth, draws = _arrays(1)
    results = {"a": _loop(truth, None), "b": build(truth, draws), "c": build(truth, None)}
    with pytest.raises(
        ValueError, match=r"model 'a' holds no forecast draws.*keep_predictions=True"
    ):
        stacking_cells(results)


def test_empty_results_and_a_model_without_windows_raise() -> None:
    truth, draws = _arrays(1)
    with pytest.raises(ValueError, match="results is empty"):
        stacking_cells({})
    with pytest.raises(ValueError, match="model 'b' has no window"):
        stacking_cells({"a": _loop(truth, draws), "b": []})


def _shifted_forecast_fn(shift: float) -> Callable[..., Array]:
    def forecast_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
        full_covariates: Array,
        num_samples: int,
        *,
        batch_size: int | None = None,
    ) -> Array:
        del model, batch_size
        future = full_covariates.shape[-2] - train_covariates.shape[-2]
        noise = random.normal(rng_key, (num_samples, future, train_data.shape[-1]))
        return shift + train_data[-1] + noise

    return forecast_fn


def _exp_transform(pred: Array, truth: Array) -> tuple[Array, Array]:
    return jnp.exp(pred), jnp.exp(truth)


@pytest.mark.parametrize("transform", [None, _exp_transform], ids=["plain", "transform"])
def test_a_rolling_and_an_expanding_backtest_with_the_same_test_blocks_stack(
    rng_key: Array, transform: Callable[[Array, Array], tuple[Array, Array]] | None
) -> None:
    """``t0`` is not compared, and the truth is the truth after ``transform``."""
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    common: dict[str, Any] = {
        "transform": transform,
        "test_window": 4,
        "stride": 4,
        "num_samples": 5,
        "keep_predictions": True,
    }
    results = {
        "expanding": backtest(
            rng_key,
            rw_model_factory,
            data,
            jnp.zeros((24, 0)),
            forecast_fn=_shifted_forecast_fn(0.0),
            min_train_window=12,
            **common,
        ),
        "rolling": backtest(
            rng_key,
            rw_model_factory,
            data,
            jnp.zeros((24, 0)),
            forecast_fn=_shifted_forecast_fn(1.0),
            train_window=12,
            **common,
        ),
    }
    assert [r.t0 for r in results["expanding"]] != [r.t0 for r in results["rolling"]]

    cells = stacking_cells(results)

    blocks = jnp.stack([data[t1 : t1 + 4] for t1 in (12, 16, 20)])
    np.testing.assert_array_equal(cells.truth, blocks if transform is None else jnp.exp(blocks))
    assert cells.draws is not None
    assert cells.draws.shape == (5, 3, 4, 1, 2)
    for model, name in enumerate(results):
        for window, result in enumerate(results[name]):
            np.testing.assert_array_equal(cells.draws[:, window, ..., model], result.prediction)


def test_backtests_with_different_transforms_do_not_stack(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    results = {
        name: backtest(
            rng_key,
            rw_model_factory,
            data,
            jnp.zeros((24, 0)),
            forecast_fn=_shifted_forecast_fn(0.0),
            transform=transform,
            min_train_window=12,
            test_window=4,
            stride=4,
            num_samples=5,
            keep_predictions=True,
        )
        for name, transform in (("plain", None), ("exp", _exp_transform))
    }
    with pytest.raises(ValueError, match=r"model 'exp', window 0.*not the truth of model 'plain'"):
        stacking_cells(results)
