"""Tests for model stacking: the array functions, their labeled mode and the solver steps."""

import dataclasses
import itertools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from conftest import commit_host, rw_model_factory
from jax import Array, random
from scipy.optimize import minimize
from scipy.special import logsumexp as scipy_logsumexp

from numpyro_forecast.evaluate import BacktestResult, VectorizedBacktestResult, backtest
from numpyro_forecast.stacking import (
    StackingSolution,
    _cells_dataset,
    _cross_mean_distance,
    _crps_pair_step,
    _half_mean_difference,
    _log_score_and_gradient,
    _pair_step_state,
    _squarem_jump,
    _squarem_step,
    _SquaremState,
    _stack_windows,
    crps_stacking_weights,
    log_score,
    mixture_crps,
    mixture_crps_terms,
    stack_forecasts,
    stacking_cells,
    stacking_weights,
)

CELLS = (5, 2, 4, 1)
LEGAL_WEIGHT_SHAPES = [(3,), (4, 1, 3), (1, 2, 1, 1, 3), (5, 2, 4, 1, 3)]
ENLARGING_WEIGHT_SHAPES = [(7, 5, 2, 4, 1, 3), (4, 4, 3), (2, 4, 6, 3), (3, 1, 3)]
WINDOWS, DRAWS, FUTURE, OBS = 4, 6, 3, 2
FIRST = 10
CELL_DIMS = ("window", "step", "obs_dim")


def _weights_of_shape(shape: tuple[int, ...]) -> Array:
    return jnp.full(shape, 1.0 / shape[-1])


def _cross_brute_force(u: Array, v: Array) -> Array:
    """Mean of ``|u[i] - v[j]|`` over all pairs, for ``(half, *cells)`` operands."""
    return jnp.abs(u[:, None] - v[None, :]).mean(axis=(0, 1))


def _ar1_chain(rng_key: Array, shape: tuple[int, ...], share: float) -> Array:
    """Unit-variance draws with ``share`` of the variance from an AR(1) along axis 0."""
    key_iid, key_start, key_steps = random.split(rng_key, 3)
    rho = 0.9
    steps = random.normal(key_steps, shape) * np.sqrt(1 - rho**2)
    _, chain = jax.lax.scan(
        lambda state, step: (rho * state + step,) * 2, random.normal(key_start, shape[1:]), steps
    )
    return np.sqrt(1 - share) * random.normal(key_iid, shape) + np.sqrt(share) * chain


def _shifted_copy_terms(num_draws: int, *, shared: bool) -> tuple[Array, Array]:
    """Averaged CRPS terms of the true model and a copy shifted by 2, on 2,000 cells."""
    key_truth, key_first, key_second = random.split(random.PRNGKey(num_draws), 3)
    truth = random.normal(key_truth, (2_000,))
    first = random.normal(key_first, (num_draws, 2_000))
    second = first if shared else random.normal(key_second, (num_draws, 2_000))
    a, b = mixture_crps_terms(jnp.stack([first, second + 2.0], axis=-1), truth)
    return a.mean(axis=0), b.mean(axis=0)


def _simplex_grid(num_models: int, steps: int) -> Array:
    points = [p for p in itertools.product(range(steps + 1), repeat=num_models) if sum(p) == steps]
    return jnp.asarray(points) / steps


def _log_density_case(name: str) -> np.ndarray:
    """Log densities ``(cells, models)`` of unit normals at separated or shared means."""
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(300, 1))
    means = {
        "interior": np.array([-1.0, 0.0, 1.0]),
        "boundary": np.array([0.0, 0.1, 3.0]),
        "one_far_worse": np.array([-0.5, 0.5, 40.0]),
        "near_duplicates": 1e-3 * np.arange(8),
        "very_low": np.array([-1.0, 0.0, 1.0]),
    }[name]
    log_density = -0.5 * (truth - means) ** 2 - 0.5 * np.log(2 * np.pi)
    return log_density - 26_000.0 if name == "very_low" else log_density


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


def _full_results(
    place: Callable[[Any], Any] = jnp.asarray,
    place_vectorized: Callable[[Any], Any] = jnp.asarray,
) -> dict[str, list[BacktestResult] | VectorizedBacktestResult]:
    """Results of two models with draws and densities, their arrays built by the two callables.

    ``place`` builds the arrays of the list of model ``a`` and ``place_vectorized`` the ones of
    the vectorized result of model ``b``, which takes jax arrays only.
    """
    truth, draws_a = _arrays(1)
    _, draws_b = _arrays(2)
    rng = np.random.default_rng(3)
    density = rng.normal(size=(2, *truth.shape)).astype(np.float32)
    ess = rng.uniform(1.0, DRAWS, size=(2, *truth.shape)).astype(np.float32)
    loop = [
        dataclasses.replace(
            result,
            prediction=place(draws_a[w]),
            truth=place(truth[w]),
            log_density=place(density[0, w]),
            log_density_ess=place(ess[0, w]),
        )
        for w, result in enumerate(_loop(truth, draws_a))
    ]
    vectorized = dataclasses.replace(
        _vectorized(truth, draws_b),
        predictions=place_vectorized(draws_b),
        truth=place_vectorized(truth),
        log_density=place_vectorized(density[1]),
        log_density_ess=place_vectorized(ess[1]),
    )
    return {"a": loop, "b": vectorized}


def _density_results(
    batch: tuple[int, ...],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[list[BacktestResult]],
    list[VectorizedBacktestResult],
]:
    """Results of two models that hold densities and no draws, in both result classes.

    Returns the truth, the density and the ESS with shape ``(model, window, *batch, future,
    obs)``, and for each model the list of `backtest()` and the vectorized result.
    """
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
    return truth, density, ess, loop, vectorized


def _cpu_committed(values: np.ndarray) -> Array:
    return commit_host(jnp.asarray(values), "cpu")


def _model_weights(values: Any, *dims: str) -> xr.DataArray:
    """Labeled weights of the models ``a`` and ``b``, with ``dims`` before ``model``."""
    return xr.DataArray(
        np.asarray(values, np.float32), dims=(*dims, "model"), coords={"model": ["a", "b"]}
    )


def _three_model_cells() -> xr.Dataset:
    """Cells with the draws of the models ``A``, ``B`` and ``C``, which all get weight."""
    truth, _ = _arrays(1)
    rng = np.random.default_rng(0)
    shape = (WINDOWS, 40, FUTURE, OBS)
    results = {
        name: _loop(truth, (shift + scale * rng.normal(size=shape)).astype(np.float32))
        for name, (shift, scale) in {"A": (1.0, 0.6), "B": (-1.0, 0.6), "C": (0.0, 0.4)}.items()
    }
    return stacking_cells(results)


def _three_model_terms() -> xr.Dataset:
    """Labeled CRPS terms of the models of `_three_model_cells()`."""
    cells = _three_model_cells()
    return mixture_crps_terms(cells["draws"], cells["truth"])


def _per_cell(weights: np.ndarray) -> np.ndarray:
    """Array weights at full size ``(window, future, obs, models)``, as the labeled mode runs."""
    return np.broadcast_to(weights, (WINDOWS, FUTURE, OBS, 2))


def _squarem_start(log_density: Array) -> tuple[_SquaremState, Array]:
    """The state of the log-score solver at equal weights, and equal cell weights."""
    num_models = log_density.shape[-1]
    cell_weights = jnp.full(log_density.shape[:-1], 1.0 / log_density[..., 0].size)
    equal = jnp.full(num_models, 1.0 / num_models)
    score, gradient = _log_score_and_gradient(log_density, cell_weights, equal)
    return _SquaremState(
        equal, score, gradient, gradient.max() - 1.0, jnp.asarray(0)
    ), cell_weights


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


class TestHalfMeanDifference:
    def test_matches_brute_force_over_all_pairs(self) -> None:
        z = random.normal(random.PRNGKey(0), (9, 4)) * jnp.array([1.0, 0.1, 5.0, 2.0])
        expected = 0.5 * jnp.abs(z[:, None] - z[None, :]).mean(axis=(0, 1))
        np.testing.assert_allclose(_half_mean_difference(z), expected, rtol=1e-5)


class TestCrossMeanDistance:
    def test_matches_brute_force_for_every_pair_of_models(self) -> None:
        key_first, key_second = random.split(random.PRNGKey(0))
        first = random.normal(key_first, (2, 7, 3)) + jnp.array([[[0.0]], [[1.5]]])
        second = 2.0 * random.normal(key_second, (2, 7, 3))
        expected = jnp.stack(
            [
                jnp.stack([_cross_brute_force(first[k], second[m]) for m in range(2)])
                for k in range(2)
            ]
        )
        cross = _cross_mean_distance(first, second)
        assert cross.shape == (2, 2, 3)
        np.testing.assert_allclose(cross, expected, rtol=1e-5)


class TestMixtureCrpsTerms:
    def test_matches_brute_force_over_the_two_halves(self) -> None:
        with jax.enable_x64(True):
            draws = random.normal(random.PRNGKey(0), (20, 3, 2, 3)) * jnp.array([1.0, 2.0, 0.5])
            truth = random.normal(random.PRNGKey(1), (3, 2))
            a, b = mixture_crps_terms(draws, truth)
            u, v = draws[:10], draws[10:]
            expected = jnp.stack(
                [
                    jnp.stack(
                        [
                            0.5
                            * (
                                _cross_brute_force(u[..., k], v[..., m])
                                + _cross_brute_force(v[..., k], u[..., m])
                            )
                            for m in range(3)
                        ],
                        axis=-1,
                    )
                    for k in range(3)
                ],
                axis=-2,
            )
            np.testing.assert_allclose(b, expected, rtol=1e-12)
            np.testing.assert_allclose(
                a, jnp.abs(draws - truth[..., None]).mean(axis=0), rtol=1e-12
            )

    def test_b_is_symmetric_and_equal_for_copied_draws(self) -> None:
        draws = random.normal(random.PRNGKey(0), (51, 4, 3))
        _, b = mixture_crps_terms(jnp.concatenate([draws, draws[..., :1]], axis=-1), jnp.zeros(4))
        np.testing.assert_array_equal(b, jnp.swapaxes(b, -1, -2))
        np.testing.assert_array_equal(b[..., 0, 0], b[..., 0, 3])
        np.testing.assert_array_equal(b[..., 0, 0], b[..., 3, 3])
        np.testing.assert_array_equal(b[..., 1, 0], b[..., 1, 3])

    @pytest.mark.parametrize("offset", [1e4, 1e6])
    def test_keeps_float32_precision_far_from_zero(self, offset: float) -> None:
        draws = random.normal(random.PRNGKey(0), (100, 6, 2))
        assert draws.dtype == jnp.float32
        a_near, b_near = mixture_crps_terms(draws, jnp.zeros(6))
        _, b_far_truth = mixture_crps_terms(draws, jnp.full(6, offset))
        np.testing.assert_array_equal(b_far_truth, b_near)
        exact = offset + jnp.round(draws * 16) / 16
        a_shifted, b_shifted = mixture_crps_terms(exact, jnp.full(6, offset))
        a_exact, b_exact = mixture_crps_terms(exact - offset, jnp.zeros(6))
        np.testing.assert_allclose(a_shifted, a_exact, rtol=1e-5)
        np.testing.assert_allclose(b_shifted, b_exact, rtol=1e-4)
        assert a_near.dtype == jnp.float32

    def test_odd_draw_count_drops_the_last_draw_from_b_only(self) -> None:
        draws = random.normal(random.PRNGKey(0), (21, 4, 2))
        truth = jnp.zeros(4)
        a_odd, b_odd = mixture_crps_terms(draws, truth)
        a_even, b_even = mixture_crps_terms(draws[:-1], truth)
        np.testing.assert_array_equal(b_odd, b_even)
        np.testing.assert_allclose(a_odd, jnp.abs(draws).mean(axis=0), rtol=1e-6)
        assert not np.allclose(a_odd, a_even)

    def test_fewer_than_four_draws_raise(self) -> None:
        with pytest.raises(ValueError, match="at least 4 draws, got 3"):
            mixture_crps_terms(jnp.zeros((3, 2, 2)), jnp.zeros(2))

    def test_accepts_integer_numpy_draws(self) -> None:
        draws = np.random.default_rng(0).poisson(3.0, size=(20, 4, 2))
        truth = np.array([1, 2, 3, 4])
        a, b = mixture_crps_terms(draws, truth)
        a_float, b_float = mixture_crps_terms(draws.astype(np.float32), truth.astype(np.float32))
        assert a.dtype == jnp.float32
        np.testing.assert_array_equal(a, a_float)
        np.testing.assert_array_equal(b, b_float)

    def test_nanmean_leaves_out_a_missing_truth(self) -> None:
        with jax.enable_x64(True):
            missing = jnp.arange(400) >= 200
            scale = jnp.stack([jnp.ones(400), jnp.where(missing, 10.0, 1.0)], axis=-1)
            draws = random.normal(random.PRNGKey(0), (100, 400, 2)) * scale
            draws = draws + jnp.array([0.5, -0.5])
            truth = random.normal(random.PRNGKey(1), (400,))
            a, b = mixture_crps_terms(draws, jnp.where(missing, jnp.nan, truth))
            assert jnp.isnan(a[200:]).all()
            assert jnp.isnan(b[200:]).all()
            a_observed, b_observed = mixture_crps_terms(draws[:, :200], truth[:200])
            weights = crps_stacking_weights(jnp.nanmean(a, axis=0), jnp.nanmean(b, axis=0)).weights
            reference = crps_stacking_weights(
                a_observed.mean(axis=0), b_observed.mean(axis=0)
            ).weights
            assert 0.01 < reference[1] < 0.99
            np.testing.assert_allclose(weights, reference, atol=1e-8)


class TestMixtureCrps:
    def test_one_hot_weights_give_the_score_of_that_model(self) -> None:
        draws = random.normal(random.PRNGKey(0), (40, 6, 3))
        a, b = mixture_crps_terms(draws, jnp.zeros(6))
        for k in range(3):
            np.testing.assert_allclose(
                mixture_crps(a, b, jnp.eye(3)[k]), a[..., k] - 0.5 * b[..., k, k], rtol=1e-6
            )

    @pytest.mark.parametrize("share", [0.0, 0.2, 1.0])
    def test_draw_sets_of_one_model_show_no_gain(self, share: float) -> None:
        """Equal weights over three draw sets of one model gain nothing, also for chain draws."""
        with jax.enable_x64(True):
            draws = _ar1_chain(random.PRNGKey(0), (400, 200, 3), share)
            truth = random.normal(random.PRNGKey(1_000), (200,))
            a, b = mixture_crps_terms(draws, truth)
            single = jax.vmap(lambda w: mixture_crps(a, b, w))(jnp.eye(3))
            gain = single.mean(axis=0) - mixture_crps(a, b, jnp.full(3, 1 / 3))
            assert abs(gain.mean()) <= 2 * gain.std(ddof=1) / np.sqrt(gain.size)


class TestMixtureWeights:
    """The weight rules that `mixture_crps`, `log_score` and `stack_forecasts` share."""

    @pytest.mark.parametrize("shape", LEGAL_WEIGHT_SHAPES)
    def test_weights_apply_per_cell(self, shape: tuple[int, ...]) -> None:
        key_a, key_b, key_weights = random.split(random.PRNGKey(0), 3)
        a = random.normal(key_a, (*CELLS, 3))
        b = random.normal(key_b, (*CELLS, 3, 3))
        weights = random.dirichlet(key_weights, jnp.ones(3), shape[:-1])
        by_cell = jnp.broadcast_to(weights, a.shape).reshape(-1, 3)
        crps = jax.vmap(mixture_crps)(a.reshape(-1, 3), b.reshape(-1, 3, 3), by_cell)
        score = jax.vmap(log_score)(a.reshape(-1, 3), by_cell).reshape(CELLS)
        for mixed in (
            mixture_crps(a, b, weights),
            mixture_crps(np.asarray(a), np.asarray(b), np.asarray(weights)),
        ):
            np.testing.assert_allclose(mixed, crps.reshape(CELLS), rtol=1e-5, atol=1e-6)
        for scored in (log_score(a, weights), jax.jit(log_score)(a, weights)):
            np.testing.assert_allclose(scored, score, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("shape", ENLARGING_WEIGHT_SHAPES)
    def test_weights_that_enlarge_the_cells_raise(self, shape: tuple[int, ...]) -> None:
        a = jnp.ones((*CELLS, 3))
        b = jnp.ones((*CELLS, 3, 3))
        weights = _weights_of_shape(shape)
        with pytest.raises(ValueError, match="without enlarging"):
            mixture_crps(a, b, weights)
        with pytest.raises(ValueError, match="without enlarging"):
            log_score(a, weights)
        with pytest.raises(ValueError, match="without enlarging"):
            jax.jit(log_score)(a, weights)
        with pytest.raises(ValueError, match="without enlarging"):
            stack_forecasts(random.PRNGKey(0), jnp.ones((8, *CELLS, 3)), weights)

    @pytest.mark.parametrize(
        "weights", [[0.5, 0.6], [2.0, 0.0], [1.5, -0.5], [jnp.nan, 1.0], [[0.5, 0.5], [0.5, 0.4]]]
    )
    def test_concrete_weights_off_the_simplex_raise(self, weights: list) -> None:
        draws = jnp.zeros((8, 2, 2))
        concrete = jnp.asarray(weights)
        with pytest.raises(ValueError, match="sum to one"):
            stack_forecasts(random.PRNGKey(0), draws, concrete)
        with pytest.raises(ValueError, match="sum to one"):
            jax.jit(lambda key: stack_forecasts(key, draws, concrete))(random.PRNGKey(0))
        with pytest.raises(ValueError, match="sum to one"):
            mixture_crps(draws[0], jnp.zeros((2, 2, 2)), concrete)
        with pytest.raises(ValueError, match="sum to one"):
            log_score(draws[0], concrete)
        with pytest.raises(ValueError, match="sum to one"):
            jax.jit(lambda log_density: log_score(log_density, concrete))(draws[0])


class TestCrpsSolverSteps:
    """`_pair_step_state` and `_crps_pair_step`, the two steps of the CRPS solver."""

    @pytest.fixture(scope="class")
    @classmethod
    def terms(cls) -> tuple[Array, Array]:
        draws = random.normal(random.PRNGKey(0), (200, 300, 3)) * jnp.array([0.6, 1.5, 1.0])
        draws = draws + jnp.array([0.5, 0.0, -0.7])
        a, b = mixture_crps_terms(draws, random.normal(random.PRNGKey(1), (300,)))
        return a.mean(axis=0), b.mean(axis=0)

    def test_gradient_is_the_gradient_of_the_mixture_crps(
        self, terms: tuple[Array, Array]
    ) -> None:
        a, b = terms
        weights = random.dirichlet(random.PRNGKey(2), jnp.ones(3))
        expected = jax.grad(lambda w: w @ a - 0.5 * w @ b @ w)(weights)
        state = _pair_step_state(a, b, weights, 0)
        np.testing.assert_allclose(state.gradient, expected, rtol=1e-5)
        np.testing.assert_array_equal(state.weights, weights)

    def test_gap_is_zero_at_the_solution_only(self, terms: tuple[Array, Array]) -> None:
        a, b = terms
        solution = crps_stacking_weights(a, b).weights
        equal = jnp.full(3, 1 / 3)
        assert not np.allclose(solution, equal, atol=0.05)
        assert abs(_pair_step_state(a, b, solution, 0).gap) <= 1e-6
        assert _pair_step_state(a, b, equal, 0).gap > 1e-2

    @pytest.mark.parametrize(
        ("worse", "emptied"), [(1.1, False), (2.0, True)], ids=["interior", "clipped"]
    )
    def test_step_is_the_minimizer_along_the_pair(self, worse: float, emptied: bool) -> None:
        """Model 1 gives weight to model 0 until the slope is zero or its weight is."""
        a = jnp.array([1.0, worse, 1.05])
        b = jnp.array([[1.0, 1.2, 1.1], [1.2, 1.0, 1.1], [1.1, 1.1, 1.0]])
        start = jnp.array([0.4, 0.4, 0.2])
        gradient = _pair_step_state(a, b, start, 0).gradient
        assert (int(gradient.argmin()), int(gradient.argmax())) == (0, 1)
        weights = _crps_pair_step(b, start, gradient)
        np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-6)
        assert (weights >= 0).all()
        np.testing.assert_array_equal(weights[2], start[2])
        after = _pair_step_state(a, b, weights, 1).gradient
        if emptied:
            assert weights[1] == 0.0
            assert after[1] > after[0]
        else:
            assert weights[1] > 0.0
            np.testing.assert_allclose(after[0] - after[1], 0.0, atol=1e-6)

    def test_pair_that_is_not_convex_moves_all_the_weight(self) -> None:
        a = jnp.array([1.0, 1.1])
        b = jnp.array([[1.2, 1.0], [1.0, 1.2]])
        start = jnp.array([0.5, 0.5])
        gradient = _pair_step_state(a, b, start, 0).gradient
        np.testing.assert_array_equal(_crps_pair_step(b, start, gradient), [1.0, 0.0])

    def test_steps_from_equal_weights_stay_on_the_simplex(
        self, terms: tuple[Array, Array]
    ) -> None:
        a, b = terms
        state = _pair_step_state(a, b, jnp.full(3, 1 / 3), 0)
        for iteration in range(1, 4):
            weights = _crps_pair_step(b, state.weights, state.gradient)
            np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-6)
            assert (weights >= 0).all()
            state = _pair_step_state(a, b, weights, iteration)


class TestCrpsStackingWeights:
    @pytest.mark.parametrize("num_models", [2, 3])
    def test_matches_a_grid_search(self, num_models: int) -> None:
        with jax.enable_x64(True):
            scales = jnp.array([0.6, 1.5, 1.0])[:num_models]
            shifts = jnp.array([0.5, 0.0, -0.7])[:num_models]
            draws = random.normal(random.PRNGKey(0), (200, 300, num_models)) * scales + shifts
            a, b = mixture_crps_terms(draws, random.normal(random.PRNGKey(1), (300,)))
            a, b = a.mean(axis=0), b.mean(axis=0)
            solution = crps_stacking_weights(a, b)
            assert isinstance(solution, StackingSolution)
            assert solution.gap <= 1e-6
            np.testing.assert_allclose(solution.weights.sum(), 1.0, rtol=1e-12)
            assert (solution.weights >= 0).all()
            grid = _simplex_grid(num_models, 200)
            grid_best = jax.vmap(lambda w: mixture_crps(a, b, w))(grid).min()
            equal = mixture_crps(a, b, jnp.full(num_models, 1 / num_models))
            assert mixture_crps(a, b, solution.weights) <= grid_best + 1e-6 * equal
            assert grid_best <= mixture_crps(a, b, solution.weights) + 1e-4 * equal

    def test_does_not_depend_on_the_unit_of_the_data(self) -> None:
        with jax.enable_x64(True):
            draws = random.normal(random.PRNGKey(0), (100, 200, 3)) + jnp.array([0.0, 0.4, -0.3])
            a, b = mixture_crps_terms(draws, random.normal(random.PRNGKey(1), (200,)))
            a, b = a.mean(axis=0), b.mean(axis=0)
            reference = crps_stacking_weights(a, b).weights
            for factor in (1e-6, 1e6):
                np.testing.assert_allclose(
                    crps_stacking_weights(a * factor, b * factor).weights, reference, atol=1e-9
                )

    @pytest.mark.parametrize("shift", [1e2, 1e4, 1e7])
    def test_ignores_a_candidate_that_is_far_off(self, shift: float) -> None:
        truth_key, draws_key = random.split(random.PRNGKey(0))
        draws = random.normal(draws_key, (200, 300, 3)) + jnp.array([0.0, 2.0, shift])
        a, b = mixture_crps_terms(draws, random.normal(truth_key, (300,)))
        a, b = a.mean(axis=0), b.mean(axis=0)
        solution = crps_stacking_weights(a, b)
        without = crps_stacking_weights(a[:2], b[:2, :2])
        assert solution.gap <= 1e-6
        assert solution.weights[2] < 1e-6
        np.testing.assert_allclose(solution.weights[:2], without.weights, atol=1e-3)

    @pytest.mark.parametrize("num_draws", [50, 400])
    @pytest.mark.parametrize("shared", [False, True])
    def test_prefers_the_true_model_to_a_shifted_copy(self, num_draws: int, shared: bool) -> None:
        solution = crps_stacking_weights(*_shifted_copy_terms(num_draws, shared=shared))
        assert solution.weights[0] > 0.98

    def test_draw_sets_of_one_model_stay_on_the_simplex(self) -> None:
        draws = random.normal(random.PRNGKey(0), (50, 100, 2))
        a, b = mixture_crps_terms(draws, random.normal(random.PRNGKey(1), (100,)))
        weights = crps_stacking_weights(a.mean(axis=0), b.mean(axis=0)).weights
        assert jnp.isfinite(weights).all()
        assert (weights >= 0).all()
        np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-6)

    def test_one_model_gets_all_the_weight(self) -> None:
        one = crps_stacking_weights(jnp.array([0.7]), jnp.array([[0.4]]))
        np.testing.assert_array_equal(one.weights, [1.0])

    def test_exact_forecasts_give_equal_weights(self) -> None:
        truth = jnp.arange(6.0)
        exact = jnp.broadcast_to(truth[None, :, None], (8, 6, 3))
        a, b = mixture_crps_terms(exact, truth)
        np.testing.assert_allclose(
            crps_stacking_weights(a.mean(axis=0), b.mean(axis=0)).weights, jnp.full(3, 1 / 3)
        )

    def test_nan_terms_give_nan_weights(self) -> None:
        nan = crps_stacking_weights(jnp.array([0.7, jnp.nan]), jnp.ones((2, 2)))
        assert jnp.isnan(nan.weights).all()
        nan = crps_stacking_weights(jnp.array([0.7, 0.5]), jnp.array([[0.4, jnp.nan], [0.3, 0.4]]))
        assert jnp.isnan(nan.weights).all()

    def test_integer_tol_gives_the_weights_of_float_tol(self) -> None:
        a = jnp.array([1.0, 1.1, 1.05])
        b = jnp.array([[1.0, 1.2, 1.1], [1.2, 1.0, 1.1], [1.1, 1.1, 1.0]])
        weights = crps_stacking_weights(a, b, tol=0, max_iter=5).weights
        np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-6)
        np.testing.assert_array_equal(
            weights, crps_stacking_weights(a, b, tol=0.0, max_iter=5).weights
        )

    def test_vmap_and_jit_equal_the_loop(self) -> None:
        with jax.enable_x64(True):
            draws = random.normal(random.PRNGKey(0), (60, 4, 50, 3)) + jnp.array([0.0, 0.5, -0.5])
            a, b = mixture_crps_terms(draws, random.normal(random.PRNGKey(1), (4, 50)))
            a, b = a.mean(axis=1), b.mean(axis=1)
            mapped = jax.jit(jax.vmap(crps_stacking_weights))(a, b)
            for i in range(4):
                single = crps_stacking_weights(a[i], b[i])
                np.testing.assert_allclose(mapped.weights[i], single.weights, atol=1e-10)
                np.testing.assert_allclose(mapped.gap[i], single.gap, atol=1e-10)


class TestStackForecasts:
    @pytest.mark.parametrize("model", [0, 1, 2])
    def test_one_hot_weights_select_that_model(self, model: int) -> None:
        draws = jnp.broadcast_to(jnp.arange(3, dtype=jnp.int8), (400, 2, 3))
        weights = jnp.eye(3)[model]
        stacked = jax.vmap(lambda seed: stack_forecasts(random.PRNGKey(seed), draws, weights))(
            jnp.arange(2_000)
        )
        np.testing.assert_array_equal(stacked, model)

    @pytest.mark.parametrize(
        ("weights", "last"), [([1.0, 0.0, 0.0], 0), ([0.0, 1.0, 0.0], 1), ([0.25, 0.75, 0.0], 1)]
    )
    def test_u_that_rounds_to_one_skips_a_last_model_of_weight_zero(
        self, monkeypatch: pytest.MonkeyPatch, weights: list[float], last: int
    ) -> None:
        """In float32, ``(399 + u) / 400`` is exactly 1.0 for the largest ``u`` below one."""
        below_one = jnp.nextafter(1.0, 0.0)
        assert (399 + below_one) / 400 == 1.0
        monkeypatch.setattr(random, "uniform", lambda key, shape: jnp.full(shape, below_one))
        draws = jnp.broadcast_to(jnp.arange(3, dtype=jnp.int8), (400, 2, 3))
        stacked = stack_forecasts(random.PRNGKey(0), draws, jnp.array(weights))
        assert stacked.max() == last

    def test_one_weight_vector_gives_whole_paths_with_stratified_shares(self) -> None:
        num = 200
        weights = jnp.array([0.23, 0.0, 0.41, 0.36])
        draws = jnp.broadcast_to(jnp.arange(4), (num, 3, 5, 4))
        stacked = stack_forecasts(random.PRNGKey(0), draws, weights)
        assert stacked.shape == (num, 3, 5)
        assert jnp.issubdtype(stacked.dtype, jnp.integer)
        np.testing.assert_array_equal(stacked, jnp.broadcast_to(stacked[:, :1, :1], stacked.shape))
        share = (stacked[:, 0, 0, None] <= jnp.arange(4)).mean(axis=0)
        assert jnp.abs(share - jnp.cumsum(weights)).max() <= 1 / num + 1e-6

    def test_monotone_weights_switch_a_path_at_most_once(self) -> None:
        first = jnp.linspace(0.86, 0.40, 14)
        weights = jnp.stack([first, 1 - first], axis=-1)[:, None, :]
        draws = jnp.broadcast_to(jnp.arange(2.0), (400, 3, 14, 2, 2))
        stacked = stack_forecasts(random.PRNGKey(0), draws, weights)
        switches = (jnp.diff(stacked, axis=-2) != 0).sum(axis=-2)
        assert switches.max() == 1
        assert (jnp.diff(stacked, axis=-2) >= 0).all()
        np.testing.assert_allclose(stacked.mean(axis=(0, 1, 3)), 1 - first, atol=1 / 400 + 1e-6)

    def test_is_pure_under_jit_and_vmap(self) -> None:
        draws = random.normal(random.PRNGKey(0), (50, 3, 2))
        weights = jnp.array([[0.2, 0.8], [0.5, 0.5], [1.0, 0.0]])
        key = random.PRNGKey(1)
        eager = stack_forecasts(key, draws, weights)
        np.testing.assert_array_equal(jax.jit(stack_forecasts)(key, draws, weights), eager)
        mapped = jax.vmap(lambda w: stack_forecasts(key, draws, w))(
            jnp.stack([weights, 2 * weights])
        )
        np.testing.assert_array_equal(mapped[0], eager)
        np.testing.assert_array_equal(stack_forecasts(key, np.asarray(draws), weights), eager)

    def test_model_choice_does_not_follow_the_draw_index(self) -> None:
        """Paths in index order would take draws 0 to 199 from model 0, with mean 99.5."""
        index = jnp.broadcast_to(jnp.arange(400)[:, None, None], (400, 1, 2))
        draws = index.at[..., 1].add(1_000)
        stacked = np.asarray(stack_forecasts(random.PRNGKey(0), draws, jnp.array([0.5, 0.5])))
        from_first = stacked[stacked < 1_000]
        assert from_first.size == 200
        assert abs(from_first.mean() - 199.5) < 25


class TestLogScore:
    def test_is_the_log_of_the_weighted_density(self) -> None:
        log_density = random.normal(random.PRNGKey(0), (6, 4, 3))
        weights = jnp.array([0.2, 0.0, 0.8])
        expected = jnp.log((jnp.exp(log_density) * weights).sum(axis=-1))
        np.testing.assert_allclose(log_score(log_density, weights), expected, rtol=1e-5)
        low = log_score(log_density - 26_000.0, weights)
        np.testing.assert_allclose(low, expected - 26_000.0, rtol=1e-6)


class TestLogScoreAndGradient:
    def test_score_and_gradient_match_log_score_and_autodiff(self) -> None:
        key_density, key_cells, key_weights = random.split(random.PRNGKey(0), 3)
        log_density = random.normal(key_density, (5, 8, 3))
        cell_weights = random.dirichlet(key_cells, jnp.ones(40)).reshape(5, 8)
        weights = random.dirichlet(key_weights, jnp.ones(3))

        def mean_score(w: Array) -> Array:
            return (cell_weights * log_score(log_density, w)).sum()

        score, gradient = _log_score_and_gradient(log_density, cell_weights, weights)
        np.testing.assert_allclose(score, mean_score(weights), rtol=1e-5)
        np.testing.assert_allclose(gradient, jax.grad(mean_score)(weights), rtol=1e-5)


class TestSquaremJump:
    @pytest.mark.parametrize("rate", [0.3, 0.9])
    def test_lands_on_the_fixed_point_of_a_linear_map(self, rate: float) -> None:
        fixed = jnp.array([0.5, 0.3, 0.2])
        start = jnp.array([0.2, 0.2, 0.6])
        once = fixed + rate * (start - fixed)
        twice = fixed + rate * (once - fixed)
        np.testing.assert_allclose(_squarem_jump(start, once, twice), fixed, atol=1e-5)


class TestSquaremStep:
    @pytest.mark.parametrize("name", ["interior", "near_duplicates"])
    def test_score_never_decreases_on_the_simplex(self, name: str) -> None:
        """Also in the steps whose jump leaves the simplex, which both cases have."""
        log_density = jnp.asarray(_log_density_case(name), dtype=jnp.float32)
        state, cell_weights = _squarem_start(log_density)
        step = jax.jit(_squarem_step)
        left = []
        for _ in range(6):
            once = state.weights * state.gradient
            twice = once * _log_score_and_gradient(log_density, cell_weights, once).gradient
            left.append(bool((_squarem_jump(state.weights, once, twice) < 0).any()))
            new = step(state, log_density, cell_weights)
            assert new.score >= state.score
            assert (new.weights >= 0).all()
            np.testing.assert_allclose(new.weights.sum(), 1.0, atol=1e-5)
            state = new
        assert any(left)

    def test_jump_that_lowers_the_score_is_not_kept(self) -> None:
        log_density = jnp.asarray(
            np.random.default_rng(19).normal(scale=0.5, size=(30, 3)), jnp.float32
        )
        state, cell_weights = _squarem_start(log_density)
        lowers = []
        for _ in range(8):
            once = state.weights * state.gradient
            twice = once * _log_score_and_gradient(log_density, cell_weights, once).gradient
            jump = _squarem_jump(state.weights, once, twice)
            jump_score = _log_score_and_gradient(log_density, cell_weights, jump).score
            lowers.append(bool((jump > 0).all() & (jump_score < state.score - 1e-4)))
            new = _squarem_step(state, log_density, cell_weights)
            assert new.score >= state.score - 1e-6
            state = new
        assert any(lowers)


class TestStackingWeights:
    @pytest.fixture(scope="class")
    @classmethod
    def dropped_windows(cls) -> tuple[Array, Array, StackingSolution]:
        """Float64 densities, cell weights of zero in every third window, the solution without."""
        with jax.enable_x64(True):
            log_density = jnp.asarray(_log_density_case("interior")).reshape(30, 10, 3)
            cell_weights = jnp.ones((30, 10)).at[::3].set(0.0)
            dropped = stacking_weights(log_density[cell_weights[:, 0] > 0])
            return log_density, cell_weights, dropped

    @pytest.mark.parametrize(
        "name", ["interior", "boundary", "one_far_worse", "near_duplicates", "very_low"]
    )
    def test_reaches_the_score_of_a_scipy_reference(self, name: str) -> None:
        """The mean of `log_score()` is the objective, and the gap bounds the distance to it."""
        with jax.enable_x64(True):
            log_density = _log_density_case(name)
            num_models = log_density.shape[-1]
            tol, max_iter = 1e-6, 10_000
            solution = stacking_weights(log_density, tol=tol, max_iter=max_iter)
            np.testing.assert_allclose(solution.weights.sum(), 1.0, rtol=1e-12)
            assert (solution.weights >= 0).all()
            assert solution.gap >= -1e-12
            if name == "near_duplicates":
                limited = stacking_weights(log_density, tol=0.0, max_iter=5)
                assert limited.gap > 0
                np.testing.assert_allclose(limited.weights.sum(), 1.0, rtol=1e-12)
            else:
                assert solution.gap <= tol
            reference = minimize(
                lambda w: -scipy_logsumexp(log_density, b=w, axis=-1).mean(),
                np.full(num_models, 1 / num_models),
                method="SLSQP",
                bounds=[(0.0, 1.0)] * num_models,
                constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
                options={"ftol": 1e-12, "maxiter": 500},
            )
            score = log_score(log_density, solution.weights).mean()
            assert score >= -reference.fun - max(float(solution.gap), 0.0) - 1e-9
            assert score <= -reference.fun + 1e-4

    def test_needs_few_iterations_with_the_truth_among_the_models(self) -> None:
        with jax.enable_x64(True):
            truth = np.random.default_rng(0).normal(size=(2_000, 1))
            means, scales = np.array([0.0, 0.4, -0.3]), np.array([1.0, 1.3, 0.8])
            log_density = -0.5 * ((truth - means) / scales) ** 2 - np.log(scales)
            assert stacking_weights(log_density, tol=1e-6, max_iter=200).gap <= 1e-6

    def test_one_model_and_duplicated_models(self) -> None:
        with jax.enable_x64(True):
            log_density = jnp.asarray(_log_density_case("interior"))
            np.testing.assert_array_equal(stacking_weights(log_density[:, :1]).weights, [1.0])
            plain = stacking_weights(log_density[:, :2], tol=1e-10).weights
            doubled = stacking_weights(log_density[:, [0, 0, 1]], tol=1e-10).weights
            np.testing.assert_allclose(doubled[0] + doubled[1], plain[0], atol=1e-4)
            np.testing.assert_allclose(doubled[2], plain[1], atol=1e-4)

    def test_common_shift_of_a_cell_changes_nothing(self) -> None:
        with jax.enable_x64(True):
            log_density = jnp.asarray(_log_density_case("interior"))
            shift = 50.0 * random.normal(random.PRNGKey(0), (300, 1))
            plain = stacking_weights(log_density)
            shifted = stacking_weights(log_density + shift)
            np.testing.assert_allclose(shifted.weights, plain.weights, atol=1e-10)
            np.testing.assert_allclose(shifted.gap, plain.gap, atol=1e-10)

    @pytest.mark.parametrize("bad", [jnp.nan, -jnp.inf])
    def test_zero_cell_weights_equal_dropped_cells(
        self, dropped_windows: tuple[Array, Array, StackingSolution], bad: float
    ) -> None:
        """Also when the cells of weight zero hold no finite density."""
        log_density, cell_weights, dropped = dropped_windows
        with jax.enable_x64(True):
            for values in (log_density, log_density.at[::3].set(bad)):
                kept = stacking_weights(values, cell_weights=cell_weights)
                np.testing.assert_allclose(kept.weights, dropped.weights, atol=1e-12)
                np.testing.assert_allclose(kept.gap, dropped.gap, atol=1e-12)

    def test_cell_weights_per_window_apply_to_every_step(
        self, dropped_windows: tuple[Array, Array, StackingSolution]
    ) -> None:
        log_density, cell_weights, dropped = dropped_windows
        with jax.enable_x64(True):
            by_window = stacking_weights(log_density, cell_weights=cell_weights[:, :1])
            np.testing.assert_allclose(by_window.weights, dropped.weights, atol=1e-12)

    def test_boolean_and_integer_masks_are_cell_weights(
        self, dropped_windows: tuple[Array, Array, StackingSolution]
    ) -> None:
        log_density, cell_weights, dropped = dropped_windows
        with jax.enable_x64(True):
            keep = np.asarray(cell_weights > 0)
            for mask in (keep, keep.astype(int), jnp.asarray(keep)):
                masked = stacking_weights(log_density, cell_weights=mask)
                np.testing.assert_allclose(masked.weights, dropped.weights, atol=1e-12)

    def test_integer_tol_gives_the_weights_of_float_tol(self) -> None:
        log_density = jnp.asarray(_log_density_case("interior"), jnp.float32)
        weights = stacking_weights(log_density, tol=0, max_iter=5).weights
        np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-6)
        np.testing.assert_array_equal(
            weights, stacking_weights(log_density, tol=0.0, max_iter=5).weights
        )

    def test_nan_when_the_input_has_no_answer(self) -> None:
        log_density = jnp.asarray(_log_density_case("interior"), dtype=jnp.float32)
        assert jnp.isnan(stacking_weights(log_density.at[3, 1].set(jnp.nan)).weights).all()
        assert jnp.isnan(stacking_weights(log_density.at[3].set(-jnp.inf)).weights).all()
        assert jnp.isnan(stacking_weights(log_density, cell_weights=jnp.zeros(300)).weights).all()
        partly_negative = jnp.ones(300).at[:30].set(-1.0)
        assert jnp.isnan(stacking_weights(log_density, cell_weights=partly_negative).weights).all()
        one_impossible = stacking_weights(log_density.at[3, 1].set(-jnp.inf))
        assert jnp.isfinite(one_impossible.weights).all()

    def test_vmap_and_jit_equal_the_loop(self) -> None:
        with jax.enable_x64(True):
            log_density = jnp.asarray(_log_density_case("interior")).reshape(30, 10, 3)
            mapped = jax.jit(jax.vmap(stacking_weights, in_axes=-2))(log_density)
            assert mapped.weights.shape == (10, 3)
            for step in range(10):
                single = stacking_weights(log_density[:, step])
                np.testing.assert_allclose(mapped.weights[step], single.weights, atol=1e-10)
                np.testing.assert_allclose(mapped.gap[step], single.gap, atol=1e-10)
            pi = random.dirichlet(random.PRNGKey(0), jnp.ones(30), (4,))
            bootstrap = jax.vmap(
                lambda p: stacking_weights(log_density, cell_weights=p.reshape(-1, 1))
            )(pi)
            single = stacking_weights(log_density, cell_weights=pi[2][:, None])
            np.testing.assert_allclose(bootstrap.weights[2], single.weights, atol=1e-10)


class TestStackWindows:
    @pytest.mark.parametrize("window_axis", [0, 1])
    def test_layout_and_joint_dtype(self, window_axis: int) -> None:
        """``values[model][window]`` lands at the window axis and the last model axis."""
        rng = np.random.default_rng(0)
        counts = [jnp.asarray(rng.poisson(3.0, size=(5, 2)), jnp.int32) for _ in range(3)]
        floats = [rng.normal(size=(5, 2)).astype(np.float32) for _ in range(3)]
        stacked = _stack_windows([counts, floats], window_axis=window_axis)
        assert type(stacked) is np.ndarray
        assert stacked.dtype == np.float32
        assert stacked.shape == ((3, 5, 2, 2), (5, 3, 2, 2))[window_axis]
        for model, values in enumerate((counts, floats)):
            for window, value in enumerate(values):
                np.testing.assert_array_equal(
                    np.take(stacked[..., model], window, axis=window_axis), value
                )

    def test_dtype_follows_every_window(self) -> None:
        """An integer first window does not truncate a float window after it."""
        windows = [np.array([1, 2], np.int32), np.array([2.7, 0.5], np.float32)]
        stacked = _stack_windows([windows], window_axis=0)
        assert stacked is not None
        assert stacked.dtype == np.float32
        np.testing.assert_array_equal(stacked[1, :, 0], windows[1])


class TestCellsDataset:
    @pytest.mark.parametrize(
        ("batch", "names"), [((), ()), ((5,), ("batch_0",))], ids=["no_batch", "batch"]
    )
    def test_names_the_dimensions(self, batch: tuple[int, ...], names: tuple[str, ...]) -> None:
        truth = np.zeros((WINDOWS, *batch, FUTURE, OBS), np.float32)
        cells = _cells_dataset(
            ["a", "b"],
            range(WINDOWS),
            range(FUTURE, FUTURE + WINDOWS),
            truth,
            draws=np.zeros((DRAWS, *truth.shape, 2), np.float32),
            log_density=np.zeros((*truth.shape, 2), np.float32),
            log_density_ess=np.ones((*truth.shape, 2), np.float32),
        )
        dims = ("window", *names, "step", "obs_dim")
        assert cells["truth"].dims == dims
        assert cells["draws"].dims == ("sample", *dims, "model")
        assert cells["log_density"].dims == cells["log_density_ess"].dims == (*dims, "model")
        assert cells["t1"].dims == cells["t2"].dims == ("window",)
        for dim, size in zip(dims, truth.shape, strict=True):
            np.testing.assert_array_equal(cells.indexes[dim], np.arange(size))

    def test_truth_with_two_axes_keeps_step(self) -> None:
        cells = _cells_dataset(["a"], [1, 2], [2, 3], np.zeros((2, 3), np.float32))
        assert cells["truth"].dims == ("window", "step")


class TestStackingCells:
    @pytest.mark.parametrize("batch", [(), (5,)], ids=["no_batch", "batch"])
    def test_loop_and_vectorized_results_give_the_same_cells(self, batch: tuple[int, ...]) -> None:
        """The two result classes convert to one layout: sample first, window second, model last."""
        rng = np.random.default_rng(1)
        truth = rng.normal(size=(WINDOWS, *batch, FUTURE, OBS)).astype(np.float32)
        draws_a = rng.normal(size=(WINDOWS, DRAWS, *batch, FUTURE, OBS)).astype(np.float32)
        draws_b = rng.normal(size=(WINDOWS, DRAWS, *batch, FUTURE, OBS)).astype(np.float32)

        cells = stacking_cells({"a": _loop(truth, draws_a), "b": _vectorized(truth, draws_b)})

        assert isinstance(cells, xr.Dataset)
        assert type(cells["truth"].data) is np.ndarray
        assert type(cells["draws"].data) is np.ndarray
        assert cells["draws"].shape == (DRAWS, WINDOWS, *batch, FUTURE, OBS, 2)
        assert cells["draws"].dtype == np.float32
        assert cells["model"].values.tolist() == ["a", "b"]
        np.testing.assert_array_equal(cells["t1"], FIRST + FUTURE * np.arange(WINDOWS))
        np.testing.assert_array_equal(cells["t2"], cells["t1"] + FUTURE)
        np.testing.assert_array_equal(cells["truth"], truth)
        np.testing.assert_array_equal(cells["draws"].values[..., 0], np.moveaxis(draws_a, 1, 0))
        np.testing.assert_array_equal(cells["draws"].values[..., 1], np.moveaxis(draws_b, 1, 0))
        assert "log_density" not in cells
        assert "log_density_ess" not in cells
        for build_a, build_b in ((_vectorized, _loop), (_loop, _loop), (_vectorized, _vectorized)):
            other = stacking_cells({"a": build_a(truth, draws_a), "b": build_b(truth, draws_b)})
            xr.testing.assert_identical(other, cells)

    def test_model_axis_follows_the_key_order(self) -> None:
        truth, draws_a = _arrays(1)
        _, draws_b = _arrays(2)
        forward = stacking_cells({"a": _loop(truth, draws_a), "b": _loop(truth, draws_b)})
        backward = stacking_cells({"b": _loop(truth, draws_b), "a": _loop(truth, draws_a)})
        np.testing.assert_array_equal(forward["draws"], backward["draws"].values[..., ::-1])
        assert backward["model"].values.tolist() == ["b", "a"]

    def test_integer_and_float_draws_stack_to_the_joint_dtype(self) -> None:
        truth, draws = _arrays(1)
        counts = np.arange(draws.size, dtype=np.int32).reshape(draws.shape)
        cells = stacking_cells(
            {"counts": _loop(truth, counts), "floats": _vectorized(truth, draws)}
        )
        assert cells["draws"].dtype == np.float32
        np.testing.assert_array_equal(cells["draws"].values[..., 0], np.moveaxis(counts, 1, 0))

    @pytest.mark.parametrize(
        ("place", "place_vectorized"),
        [(np.asarray, jnp.asarray), (_cpu_committed, _cpu_committed)],
        ids=["numpy", "cpu_committed"],
    )
    def test_host_arrays_give_the_cells_of_device_arrays(
        self, place: Callable[[Any], Any], place_vectorized: Callable[[Any], Any]
    ) -> None:
        expected = stacking_cells(_full_results())
        cells = stacking_cells(_full_results(place, place_vectorized))
        xr.testing.assert_identical(cells, expected)
        assert set(cells.data_vars) == {"truth", "draws", "log_density", "log_density_ess"}
        for cell_set in (cells, expected):
            for name in cell_set.data_vars:
                assert type(cell_set[name].data) is np.ndarray

    @pytest.mark.parametrize("build", [_loop, _vectorized], ids=["loop", "vectorized"])
    def test_thin_keeps_every_thin_th_window(self, build: Callable[..., Any]) -> None:
        """A ``stride=1`` backtest overlaps; ``thin=FUTURE`` keeps blocks that do not."""
        num_windows = 7
        truth, draws = _arrays(1, num_windows=num_windows)
        results = {"a": build(truth, draws, num_windows=num_windows, stride=1)}

        with pytest.raises(
            ValueError, match=r"model 'a'.*windows 0 and 1 overlap.*stride >= test_w"
        ):
            stacking_cells(results)
        with pytest.raises(ValueError, match=r"windows 0 and 1 overlap.*thin"):
            stacking_cells(results, thin=2)

        cells = stacking_cells(results, thin=FUTURE)
        np.testing.assert_array_equal(cells["truth"], truth[::FUTURE])
        np.testing.assert_array_equal(
            cells["draws"].values[..., 0], np.moveaxis(draws[::FUTURE], 1, 0)
        )

    def test_nan_truth_values_compare_equal(self) -> None:
        truth, draws = _arrays(1)
        truth[1, 0, 0] = np.nan
        cells = stacking_cells({"a": _loop(truth, draws), "b": _vectorized(truth, draws)})
        np.testing.assert_array_equal(cells["truth"], truth)

    @pytest.mark.parametrize("batch", [(), (5,)], ids=["no_batch", "batch"])
    def test_density_fields_stack_on_a_last_model_axis(self, batch: tuple[int, ...]) -> None:
        """Both result classes give ``(window, *batch, future, obs, K)``."""
        truth, density, ess, loop, vectorized = _density_results(batch)

        cells = stacking_cells({"a": loop[0], "b": vectorized[1]})
        assert "draws" not in cells
        assert type(cells["log_density"].data) is np.ndarray
        assert cells["log_density"].shape == cells["log_density_ess"].shape == (*truth.shape, 2)
        np.testing.assert_array_equal(cells["log_density"], np.moveaxis(density, 0, -1))
        np.testing.assert_array_equal(cells["log_density_ess"], np.moveaxis(ess, 0, -1))
        for model_a, model_b in (
            (vectorized[0], loop[1]),
            (loop[0], loop[1]),
            (vectorized[0], vectorized[1]),
        ):
            other = stacking_cells({"a": model_a, "b": model_b})
            np.testing.assert_array_equal(other["log_density"], cells["log_density"])
            np.testing.assert_array_equal(other["log_density_ess"], cells["log_density_ess"])

    @pytest.mark.parametrize("batch", [(), (5,)], ids=["no_batch", "batch"])
    def test_densities_without_the_shape_of_the_truth_are_left_out(
        self, batch: tuple[int, ...]
    ) -> None:
        _, density, _, loop, vectorized = _density_results(batch)
        other_shape = dataclasses.replace(
            vectorized[1], log_density=jnp.asarray(density[1][..., :1])
        )
        assert "log_density" not in stacking_cells({"a": loop[0], "b": other_shape})

    @pytest.mark.parametrize("transform", [None, _exp_transform], ids=["plain", "transform"])
    def test_rolling_and_expanding_backtests_stack(
        self, rng_key: Array, transform: Callable[[Array, Array], tuple[Array, Array]] | None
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
        np.testing.assert_array_equal(
            cells["truth"], blocks if transform is None else jnp.exp(blocks)
        )
        assert cells["draws"].shape == (5, 3, 4, 1, 2)
        for model, name in enumerate(results):
            for window, result in enumerate(results[name]):
                np.testing.assert_array_equal(
                    cells["draws"].values[:, window, ..., model], result.prediction
                )


class TestStackingCellsErrors:
    @pytest.mark.parametrize("thin", [0, -1])
    def test_thin_below_one_raises(self, thin: int) -> None:
        truth, draws = _arrays(1)
        with pytest.raises(ValueError, match="thin must be 1 or more"):
            stacking_cells({"a": _loop(truth, draws)}, thin=thin)

    def test_overlap_is_found_for_windows_in_any_order(self) -> None:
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

    def test_different_test_blocks_name_the_model_and_the_window(self) -> None:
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

    def test_different_window_counts_raise(self) -> None:
        truth, draws = _arrays(1)
        results = {"a": _loop(truth, draws), "b": _loop(truth, draws, num_windows=WINDOWS - 1)}
        with pytest.raises(ValueError, match=r"model 'b' has 3 windows, but model 'a' has 4"):
            stacking_cells(results)

    def test_blocks_of_different_lengths_name_test_window(self) -> None:
        truth, draws = _arrays(1, num_windows=2)
        results = {"a": _loop(truth, draws, num_windows=2, lengths=(FUTURE, FUTURE - 1))}
        with pytest.raises(
            ValueError, match=r"model 'a', window 1.*has 2 steps.*pass test_window"
        ):
            stacking_cells(results)

    def test_different_truth_shapes_raise(self) -> None:
        truth, draws = _arrays(1)
        wide_truth, wide_draws = _arrays(1, obs=OBS + 1)
        results = {"a": _loop(truth, draws), "b": _vectorized(wide_truth, wide_draws)}
        with pytest.raises(
            ValueError, match=r"model 'b', window 0 \(t1=10, t2=13\): the truth has"
        ):
            stacking_cells(results)

    @pytest.mark.parametrize("build", [_loop, _vectorized], ids=["loop", "vectorized"])
    def test_different_sample_counts_raise(self, build: Callable[..., Any]) -> None:
        truth, draws = _arrays(1)
        _, more_draws = _arrays(2, num_draws=DRAWS + 1)
        results = {"a": _loop(truth, draws), "b": build(truth, more_draws)}
        with pytest.raises(ValueError, match=r"model 'b', window 0.*draws have shape \(7, 3, 2\)"):
            stacking_cells(results)

    def test_draws_without_the_shape_of_the_truth_raise(self) -> None:
        truth, _ = _arrays(1)
        _, wide_draws = _arrays(1, obs=OBS + 1)
        with pytest.raises(ValueError, match=r"model 'a', window 0.*draws have shape \(6, 3, 3\)"):
            stacking_cells({"a": _vectorized(truth, wide_draws)})

    @pytest.mark.parametrize("build", [_loop, _vectorized], ids=["loop", "vectorized"])
    def test_result_without_truth_names_keep_predictions(self, build: Callable[..., Any]) -> None:
        truth, draws = _arrays(1)
        results = {"a": _loop(truth, draws), "b": build(None, draws)}
        with pytest.raises(ValueError, match=r"model 'b', window 0.*keep_predictions=True"):
            stacking_cells(results)

    def test_truth_that_differs_between_models_raises(self) -> None:
        truth, draws = _arrays(1)
        other = truth.copy()
        other[2, 0, 0] += 1.0
        results = {"a": _loop(truth, draws), "b": _vectorized(other, draws)}
        with pytest.raises(ValueError, match=r"model 'b', window 2.*not the truth of model 'a'"):
            stacking_cells(results)

    @pytest.mark.parametrize("build", [_loop, _vectorized], ids=["loop", "vectorized"])
    def test_draws_in_some_models_only_name_the_flag(self, build: Callable[..., Any]) -> None:
        truth, draws = _arrays(1)
        results = {"a": _loop(truth, None), "b": build(truth, draws), "c": build(truth, None)}
        with pytest.raises(
            ValueError, match=r"model 'a' holds no forecast draws.*keep_predictions=True"
        ):
            stacking_cells(results)

    @pytest.mark.parametrize("batch", [(), (5,)], ids=["no_batch", "batch"])
    def test_densities_in_some_models_only_name_the_flag(self, batch: tuple[int, ...]) -> None:
        """A result with one of the two density fields counts as a result without them."""
        truth, _, _, loop, vectorized = _density_results(batch)
        no_ess = dataclasses.replace(vectorized[1], log_density_ess=None)
        for without in (_loop(truth, None), _vectorized(truth, None), no_ess):
            with pytest.raises(
                ValueError, match=r"model 'b' holds no forecast log densities.*log_density=True"
            ):
                stacking_cells({"a": loop[0], "b": without})

    def test_empty_results_and_a_model_without_windows_raise(self) -> None:
        truth, draws = _arrays(1)
        with pytest.raises(ValueError, match="results is empty"):
            stacking_cells({})
        with pytest.raises(ValueError, match="model 'b' has no window"):
            stacking_cells({"a": _loop(truth, draws), "b": []})


class TestLabeledMode:
    """`xarray.DataArray` inputs give the values of the array mode, with named dimensions."""

    @pytest.fixture(scope="class")
    @classmethod
    def cells(cls) -> xr.Dataset:
        return stacking_cells(_full_results())

    @pytest.fixture(scope="class")
    @classmethod
    def terms(cls, cells: xr.Dataset) -> xr.Dataset:
        return mixture_crps_terms(cells["draws"], cells["truth"])

    @pytest.fixture(scope="class")
    @classmethod
    def three_terms(cls) -> xr.Dataset:
        return _three_model_terms()

    def test_mixture_crps_terms(self, cells: xr.Dataset, terms: xr.Dataset) -> None:
        """The loop over the windows gives the terms of one call on all windows."""
        a, b = mixture_crps_terms(cells["draws"].values, cells["truth"].values)
        assert terms["a"].dims == (*CELL_DIMS, "model")
        assert terms["b"].dims == (*CELL_DIMS, "model", "model_other")
        assert terms["model_other"].values.tolist() == ["a", "b"]
        assert type(terms["a"].data) is type(terms["b"].data) is np.ndarray
        np.testing.assert_array_equal(terms["a"], a)
        np.testing.assert_array_equal(terms["b"], b)

    def test_mixture_crps(self, terms: xr.Dataset) -> None:
        weights = _model_weights([0.3, 0.7])
        crps = mixture_crps(terms["a"], terms["b"], weights)
        assert crps.dims == CELL_DIMS
        assert type(crps.data) is np.ndarray
        np.testing.assert_array_equal(
            crps, mixture_crps(terms["a"].values, terms["b"].values, _per_cell(weights.values))
        )

    def test_crps_stacking_weights(self, terms: xr.Dataset) -> None:
        mean = terms.mean(CELL_DIMS)
        solution = crps_stacking_weights(mean["a"], mean["b"])
        expected = crps_stacking_weights(mean["a"].values, mean["b"].values)
        assert solution["weights"].dims == ("model",)
        assert solution["model"].values.tolist() == ["a", "b"]
        assert solution["gap"].dims == ()
        assert type(solution["weights"].data) is type(solution["gap"].data) is np.ndarray
        np.testing.assert_array_equal(solution["weights"], expected.weights)
        np.testing.assert_array_equal(solution["gap"], expected.gap)

    @pytest.mark.parametrize("dtype", [np.float32, np.int32], ids=["float", "integer"])
    def test_stack_forecasts(self, cells: xr.Dataset, dtype: type) -> None:
        """The loop over the windows gives the paths of one call, with the dtype of the draws."""
        draws = (10 * cells["draws"]).astype(dtype)
        weights = _model_weights([0.3, 0.7])
        key = random.PRNGKey(0)
        paths = stack_forecasts(key, draws, weights)
        assert paths.dims == ("sample", *CELL_DIMS)
        assert type(paths.data) is np.ndarray
        assert paths.dtype == dtype
        np.testing.assert_array_equal(paths, stack_forecasts(key, draws.values, weights.values))
        assert len(np.unique(paths.values == draws.values[..., 0])) == 2

    def test_chunks_below_one_window_give_the_result_of_the_default_chunks(
        self, cells: xr.Dataset, terms: xr.Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        weights = _model_weights([0.3, 0.7])
        key = random.PRNGKey(0)
        paths = stack_forecasts(key, cells["draws"], weights)
        monkeypatch.setattr("numpyro_forecast.labeled._CHUNK_SIZE", 1)
        chunked = mixture_crps_terms(cells["draws"], cells["truth"])
        np.testing.assert_allclose(chunked["a"], terms["a"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(chunked["b"], terms["b"], rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(stack_forecasts(key, cells["draws"], weights), paths)

    def test_no_window_gives_an_empty_result(self, cells: xr.Dataset) -> None:
        empty = cells.isel(window=slice(0, 0))
        terms = mixture_crps_terms(empty["draws"], empty["truth"])
        assert dict(terms["a"].sizes) == {"window": 0, "step": FUTURE, "obs_dim": OBS, "model": 2}
        assert dict(terms["b"].sizes) == {**terms["a"].sizes, "model_other": 2}
        paths = stack_forecasts(random.PRNGKey(0), empty["draws"], _model_weights([0.3, 0.7]))
        assert dict(paths.sizes) == {"sample": DRAWS, "window": 0, "step": FUTURE, "obs_dim": OBS}

    def test_weights_with_a_dimension_that_the_draws_lack_raise(self, cells: xr.Dataset) -> None:
        weights = _model_weights([[0.3, 0.7], [0.5, 0.5]], "chain")
        with pytest.raises(ValueError, match=r"weights have the dimensions \['chain'\]"):
            stack_forecasts(random.PRNGKey(0), cells["draws"], weights)

    def test_log_score(self, cells: xr.Dataset) -> None:
        weights = _model_weights([0.3, 0.7])
        score = log_score(cells["log_density"], weights)
        assert score.dims == CELL_DIMS
        assert type(score.data) is np.ndarray
        np.testing.assert_array_equal(
            score, log_score(cells["log_density"].values, weights.values)
        )

    def test_stacking_weights(self, cells: xr.Dataset) -> None:
        solution = stacking_weights(cells["log_density"])
        expected = stacking_weights(cells["log_density"].values)
        assert solution["weights"].dims == ("model",)
        assert solution["model"].values.tolist() == ["a", "b"]
        assert type(solution["weights"].data) is type(solution["gap"].data) is np.ndarray
        np.testing.assert_array_equal(solution["weights"], expected.weights)
        np.testing.assert_array_equal(solution["gap"], expected.gap)

    def test_cell_weights_per_window_match_by_name(self, cells: xr.Dataset) -> None:
        per_window = np.array([0.0, 1.0, 2.0, 0.5], np.float32)
        solution = stacking_weights(
            cells["log_density"], cell_weights=xr.DataArray(per_window, dims="window")
        )
        expected = stacking_weights(
            cells["log_density"].values, cell_weights=per_window[:, None, None]
        )
        equal = stacking_weights(cells["log_density"].values)
        assert not np.allclose(expected.weights, equal.weights, atol=1e-3)
        np.testing.assert_array_equal(solution["weights"], expected.weights)

    def test_cell_weights_of_other_windows_raise(self, cells: xr.Dataset) -> None:
        three = xr.DataArray(
            np.array([1.0, 2.0, 3.0], np.float32), dims="window", coords={"window": [0, 1, 2]}
        )
        with pytest.raises(ValueError, match="window"):
            stacking_weights(cells["log_density"], cell_weights=three)

    @pytest.mark.parametrize(
        "solve",
        [
            lambda cells, terms: crps_stacking_weights(
                terms["a"].mean(CELL_DIMS), terms["b"].mean(CELL_DIMS), max_iter=0
            ),
            lambda cells, terms: stacking_weights(cells["log_density"], max_iter=0),
        ],
        ids=["crps_stacking_weights", "stacking_weights"],
    )
    def test_max_iter_zero_gives_equal_weights(
        self, cells: xr.Dataset, terms: xr.Dataset, solve: Callable[..., xr.Dataset]
    ) -> None:
        np.testing.assert_array_equal(solve(cells, terms)["weights"], [0.5, 0.5])

    def test_terms_that_are_not_averaged_raise(self, terms: xr.Dataset) -> None:
        with pytest.raises(ValueError, match="take the mean"):
            crps_stacking_weights(terms["a"], terms["b"])

    @pytest.mark.parametrize(
        ("call", "atol"),
        [
            (lambda cells: mixture_crps_terms(cells["draws"], cells["truth"]), 0.0),
            (
                lambda cells: stack_forecasts(
                    random.PRNGKey(0), cells["draws"], _model_weights([0.3, 0.7])
                ),
                0.0,
            ),
            (lambda cells: stacking_weights(cells["log_density"]), 1e-5),
        ],
        ids=["mixture_crps_terms", "stack_forecasts", "stacking_weights"],
    )
    def test_dimension_order_of_the_input_does_not_matter(
        self, cells: xr.Dataset, call: Callable[..., Any], atol: float
    ) -> None:
        """Dimensions are read by name: the solver sums the cells in another order."""
        reverse = cells.map(lambda variable: variable.transpose(*variable.dims[::-1]))
        assert reverse["draws"].dims == cells["draws"].dims[::-1]
        expected = call(cells)
        result = call(reverse).transpose(*expected.sizes)
        xr.testing.assert_allclose(result, expected, rtol=0.0, atol=atol)

    @pytest.mark.parametrize(
        "change",
        [
            lambda terms: terms.drop_vars("model_other"),
            lambda terms: terms.assign_coords(model=["x", "y"]),
            lambda terms: terms.isel(model_other=[0]),
        ],
        ids=["labels_on_model_only", "model_renamed_alone", "subset_of_model_other"],
    )
    def test_model_and_model_other_must_name_the_same_models(
        self, terms: xr.Dataset, change: Callable[[xr.Dataset], xr.Dataset]
    ) -> None:
        changed = change(terms)
        mean = changed.mean(CELL_DIMS)
        weights = _model_weights([0.3, 0.7]).assign_coords(model=changed["model"].values)
        with pytest.raises(ValueError, match="must name the same models"):
            mixture_crps(changed["a"], changed["b"], weights)
        with pytest.raises(ValueError, match="must name the same models"):
            crps_stacking_weights(mean["a"], mean["b"])

    def test_weight_draws_per_window_give_a_result_per_draw(
        self, cells: xr.Dataset, terms: xr.Dataset
    ) -> None:
        """Weights with a cell dimension and a new dimension at once."""
        first = np.linspace(0.1, 0.9, 3 * WINDOWS, dtype=np.float32).reshape(3, WINDOWS)
        weights = _model_weights(np.stack([first, 1 - first], axis=-1), "draw", "window")
        crps = mixture_crps(terms["a"], terms["b"], weights)
        score = log_score(cells["log_density"], weights)
        assert crps.dims == score.dims == (*CELL_DIMS, "draw")
        for draw in range(3):
            one = weights.values[draw][:, None, None, :]
            np.testing.assert_allclose(
                crps.isel(draw=draw),
                mixture_crps(terms["a"].values, terms["b"].values, one),
                rtol=1e-5,
            )
            np.testing.assert_allclose(
                score.isel(draw=draw), log_score(cells["log_density"].values, one), rtol=1e-5
            )

    def test_weights_per_step_match_by_name(self, cells: xr.Dataset, terms: xr.Dataset) -> None:
        """Labeled ``(step, model)`` weights are the array weights ``(future, 1, models)``."""
        first = np.array([0.9, 0.5, 0.1], np.float32)
        weights = _model_weights(np.stack([first, 1 - first], axis=-1), "step")
        by_axis = weights.values[:, None, :]
        key = random.PRNGKey(0)
        np.testing.assert_array_equal(
            mixture_crps(terms["a"], terms["b"], weights),
            mixture_crps(terms["a"].values, terms["b"].values, _per_cell(by_axis)),
        )
        np.testing.assert_array_equal(
            log_score(cells["log_density"], weights),
            log_score(cells["log_density"].values, by_axis),
        )
        np.testing.assert_array_equal(
            stack_forecasts(key, cells["draws"], weights),
            stack_forecasts(key, cells["draws"].values, by_axis),
        )

    def test_weight_draws_give_a_result_per_draw(
        self, cells: xr.Dataset, terms: xr.Dataset
    ) -> None:
        first = np.array([0.1, 0.4, 0.8], np.float32)
        weights = _model_weights(np.stack([first, 1 - first], axis=-1), "draw")
        crps = mixture_crps(terms["a"], terms["b"], weights)
        score = log_score(cells["log_density"], weights)
        assert crps.dims == score.dims == (*CELL_DIMS, "draw")
        assert "draw" not in crps.coords
        assert "draw" not in score.coords
        for draw in range(3):
            one = weights.values[draw]
            np.testing.assert_allclose(
                crps.isel(draw=draw),
                mixture_crps(terms["a"].values, terms["b"].values, one),
                rtol=1e-5,
            )
            np.testing.assert_allclose(
                score.isel(draw=draw), log_score(cells["log_density"].values, one), rtol=1e-5
            )

    def test_weight_draws_off_the_simplex_raise(
        self, cells: xr.Dataset, terms: xr.Dataset
    ) -> None:
        weights = _model_weights([[0.3, 0.7], [0.5, 0.6]], "draw")
        with pytest.raises(ValueError, match="sum to one"):
            mixture_crps(terms["a"], terms["b"], weights)
        with pytest.raises(ValueError, match="sum to one"):
            log_score(cells["log_density"], weights)

    def test_model_order_of_the_terms_does_not_matter(self, three_terms: xr.Dataset) -> None:
        """``sel(model=...)`` moves ``model`` only, and ``model_other`` follows it."""
        order = ["C", "A", "B"]
        mean = three_terms.mean(CELL_DIMS)
        weights = crps_stacking_weights(mean["a"], mean["b"])["weights"]
        assert weights.min() > 0.1
        moved = three_terms.sel(model=order)
        moved_mean = moved.mean(CELL_DIMS)
        moved_weights = crps_stacking_weights(moved_mean["a"], moved_mean["b"])["weights"]
        assert moved_weights["model"].values.tolist() == order
        np.testing.assert_allclose(moved_weights.sel(model=["A", "B", "C"]), weights, atol=1e-5)
        np.testing.assert_allclose(
            mixture_crps(moved["a"], moved["b"], weights.sel(model=order)),
            mixture_crps(three_terms["a"], three_terms["b"], weights),
            rtol=1e-5,
        )

    def test_two_of_three_models_give_the_weights_of_those_two(
        self, three_terms: xr.Dataset
    ) -> None:
        mean = three_terms.mean(CELL_DIMS)
        two = mean.sel(model=["A", "C"])
        expected = crps_stacking_weights(
            mean["a"].values[[0, 2]], mean["b"].values[[0, 2]][:, [0, 2]]
        )
        assert 0.05 < expected.weights[0] < 0.95
        np.testing.assert_array_equal(
            crps_stacking_weights(two["a"], two["b"])["weights"], expected.weights
        )

    @pytest.mark.parametrize(
        ("call", "dim"),
        [
            (
                lambda cells, terms: mixture_crps_terms(
                    cells["draws"].isel(window=[0, 1]), cells["truth"].isel(window=[2, 3])
                ),
                "window",
            ),
            (
                lambda cells, terms: log_score(
                    cells["log_density"].isel(window=[0, 1]),
                    _model_weights([[0.3, 0.7], [0.5, 0.5]], "window").assign_coords(
                        window=[2, 3]
                    ),
                ),
                "window",
            ),
            (
                lambda cells, terms: mixture_crps(
                    terms["a"].isel(step=[0, 1]),
                    terms["b"].isel(step=[1, 2]),
                    _model_weights([0.3, 0.7]),
                ),
                "step",
            ),
        ],
        ids=["mixture_crps_terms", "log_score", "mixture_crps"],
    )
    def test_different_slices_of_a_cell_dimension_raise(
        self, cells: xr.Dataset, terms: xr.Dataset, call: Callable[..., Any], dim: str
    ) -> None:
        with pytest.raises(ValueError, match=dim):
            call(cells, terms)

    def test_results_are_writable(self, cells: xr.Dataset, terms: xr.Dataset) -> None:
        """Also for draws without a ``window`` dimension, which run in one call."""
        weights = _model_weights([0.3, 0.7])
        key = random.PRNGKey(0)
        mean = terms.mean(CELL_DIMS)
        one = cells.isel(window=1)
        results = [
            terms,
            mixture_crps(terms["a"], terms["b"], weights),
            crps_stacking_weights(mean["a"], mean["b"]),
            stack_forecasts(key, cells["draws"], weights),
            log_score(cells["log_density"], weights),
            stacking_weights(cells["log_density"]),
            mixture_crps_terms(one["draws"], one["truth"]),
            stack_forecasts(key, one["draws"], weights),
        ]
        for result in results:
            variables = result.data_vars.values() if isinstance(result, xr.Dataset) else [result]
            for variable in variables:
                assert variable.data.flags.writeable

    def test_models_without_labels_are_matched_by_position(
        self, cells: xr.Dataset, terms: xr.Dataset
    ) -> None:
        bare = cells.drop_vars("model")
        bare_terms = mixture_crps_terms(bare["draws"], bare["truth"])
        xr.testing.assert_identical(
            bare_terms, terms.assign_coords(model=[0, 1], model_other=[0, 1])
        )
        weights = xr.DataArray(np.array([0.3, 0.7], np.float32), dims="model")
        expected = mixture_crps(terms["a"], terms["b"], _model_weights([0.3, 0.7]))
        hand_built = bare_terms.drop_vars(["model", "model_other"])
        for unlabeled in (bare_terms, hand_built):
            np.testing.assert_array_equal(
                mixture_crps(unlabeled["a"], unlabeled["b"], weights), expected
            )

    @pytest.mark.parametrize("keep", [[2, 0, 1], [0, 2]], ids=["reorder", "subset"])
    def test_selection_of_models_without_labels_gives_the_array_result(
        self, keep: list[int]
    ) -> None:
        bare = _three_model_cells().drop_vars("model")
        terms = mixture_crps_terms(bare["draws"], bare["truth"])
        kept = terms.isel(model=keep)
        a, b = terms["a"].values[..., keep], terms["b"].values[..., keep, :][..., keep]
        weights = np.array([0.5, 0.3, 0.2], np.float32)[: len(keep)]
        weights = weights / weights.sum()
        np.testing.assert_allclose(
            mixture_crps(kept["a"], kept["b"], xr.DataArray(weights, dims="model")),
            mixture_crps(a, b, weights),
            rtol=1e-5,
            atol=1e-6,
        )
        mean = kept.mean(CELL_DIMS)
        expected = crps_stacking_weights(a.mean(axis=(0, 1, 2)), b.mean(axis=(0, 1, 2)))
        np.testing.assert_allclose(
            crps_stacking_weights(mean["a"], mean["b"])["weights"], expected.weights, atol=1e-4
        )

    def test_draws_without_a_window_dimension(self, cells: xr.Dataset, terms: xr.Dataset) -> None:
        one = cells.isel(window=1)
        weights = _model_weights([0.3, 0.7])
        key = random.PRNGKey(0)
        xr.testing.assert_identical(
            mixture_crps_terms(one["draws"], one["truth"]), terms.isel(window=1)
        )
        xr.testing.assert_identical(
            stack_forecasts(key, one["draws"], weights),
            stack_forecasts(key, cells["draws"], weights).isel(window=1),
        )

    @pytest.mark.parametrize(
        "call",
        [
            lambda cells, terms, other: mixture_crps(terms["a"], terms["b"], other),
            lambda cells, terms, other: log_score(cells["log_density"], other),
            lambda cells, terms, other: stack_forecasts(random.PRNGKey(0), cells["draws"], other),
            lambda cells, terms, other: crps_stacking_weights(
                terms["a"].mean(CELL_DIMS), terms["b"].mean(CELL_DIMS).isel(model=[1, 0])
            ),
        ],
        ids=["mixture_crps", "log_score", "stack_forecasts", "crps_stacking_weights"],
    )
    def test_models_in_another_order_raise(
        self, cells: xr.Dataset, terms: xr.Dataset, call: Callable[..., Any]
    ) -> None:
        other = _model_weights([0.3, 0.7]).isel(model=[1, 0])
        with pytest.raises(ValueError, match="model"):
            call(cells, terms, other)

    @pytest.mark.parametrize(
        "call",
        [
            lambda cells, terms: mixture_crps_terms(cells["draws"], cells["truth"].values),
            lambda cells, terms: mixture_crps(terms["a"], terms["b"], np.array([0.3, 0.7])),
            lambda cells, terms: crps_stacking_weights(
                terms["a"].mean(CELL_DIMS), terms["b"].mean(CELL_DIMS).values
            ),
            lambda cells, terms: stack_forecasts(
                random.PRNGKey(0), cells["draws"], np.array([0.3, 0.7])
            ),
            lambda cells, terms: log_score(cells["log_density"], np.array([0.3, 0.7])),
            lambda cells, terms: stacking_weights(
                cells["log_density"], cell_weights=np.ones(WINDOWS)[:, None, None]
            ),
            lambda cells, terms: stacking_weights(
                cells["log_density"].values,
                cell_weights=xr.DataArray(np.ones(WINDOWS, np.float32), dims="window"),
            ),
        ],
        ids=[
            "mixture_crps_terms",
            "mixture_crps",
            "crps_stacking_weights",
            "stack_forecasts",
            "log_score",
            "stacking_weights",
            "stacking_weights_labeled_cell_weights",
        ],
    )
    def test_labeled_next_to_array_argument_raises(
        self, cells: xr.Dataset, terms: xr.Dataset, call: Callable[..., Any]
    ) -> None:
        with pytest.raises(TypeError, match=r"xarray\.DataArray"):
            call(cells, terms)
