"""Tests for the array functions of model stacking."""

import dataclasses
import itertools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import rw_model_factory
from jax import Array, random
from scipy.optimize import minimize
from scipy.special import logsumexp as scipy_logsumexp

from numpyro_forecast.evaluate import BacktestResult, VectorizedBacktestResult, backtest
from numpyro_forecast.stacking import (
    StackingCells,
    StackingSolution,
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


def test_terms_match_brute_force_over_the_two_halves() -> None:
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
        np.testing.assert_allclose(a, jnp.abs(draws - truth[..., None]).mean(axis=0), rtol=1e-12)


def test_terms_are_exactly_symmetric_and_equal_for_copied_draws() -> None:
    draws = random.normal(random.PRNGKey(0), (51, 4, 3))
    _, b = mixture_crps_terms(jnp.concatenate([draws, draws[..., :1]], axis=-1), jnp.zeros(4))
    np.testing.assert_array_equal(b, jnp.swapaxes(b, -1, -2))
    np.testing.assert_array_equal(b[..., 0, 0], b[..., 0, 3])
    np.testing.assert_array_equal(b[..., 0, 0], b[..., 3, 3])
    np.testing.assert_array_equal(b[..., 1, 0], b[..., 1, 3])


@pytest.mark.parametrize("offset", [1e4, 1e6])
def test_terms_keep_float32_precision_far_from_zero(offset: float) -> None:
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


def test_terms_drop_the_last_of_an_odd_number_of_draws_from_b_only() -> None:
    draws = random.normal(random.PRNGKey(0), (21, 4, 2))
    truth = jnp.zeros(4)
    a_odd, b_odd = mixture_crps_terms(draws, truth)
    a_even, b_even = mixture_crps_terms(draws[:-1], truth)
    np.testing.assert_array_equal(b_odd, b_even)
    np.testing.assert_allclose(a_odd, jnp.abs(draws).mean(axis=0), rtol=1e-6)
    assert not np.allclose(a_odd, a_even)


def test_terms_need_four_draws() -> None:
    with pytest.raises(ValueError, match="at least 4 draws, got 3"):
        mixture_crps_terms(jnp.zeros((3, 2, 2)), jnp.zeros(2))


def test_terms_accept_integer_numpy_draws() -> None:
    draws = np.random.default_rng(0).poisson(3.0, size=(20, 4, 2))
    truth = np.array([1, 2, 3, 4])
    a, b = mixture_crps_terms(draws, truth)
    a_float, b_float = mixture_crps_terms(draws.astype(np.float32), truth.astype(np.float32))
    assert a.dtype == jnp.float32
    np.testing.assert_array_equal(a, a_float)
    np.testing.assert_array_equal(b, b_float)


def test_nanmean_of_the_terms_leaves_out_cells_with_a_missing_truth() -> None:
    with jax.enable_x64(True):
        missing = jnp.arange(400) >= 200
        scale = jnp.stack([jnp.ones(400), jnp.where(missing, 10.0, 1.0)], axis=-1)
        draws = random.normal(random.PRNGKey(0), (100, 400, 2)) * scale + jnp.array([0.5, -0.5])
        truth = random.normal(random.PRNGKey(1), (400,))
        a, b = mixture_crps_terms(draws, jnp.where(missing, jnp.nan, truth))
        assert jnp.isnan(a[200:]).all()
        assert jnp.isnan(b[200:]).all()
        a_observed, b_observed = mixture_crps_terms(draws[:, :200], truth[:200])
        weights = crps_stacking_weights(jnp.nanmean(a, axis=0), jnp.nanmean(b, axis=0)).weights
        reference = crps_stacking_weights(a_observed.mean(axis=0), b_observed.mean(axis=0)).weights
        assert 0.01 < reference[1] < 0.99
        np.testing.assert_allclose(weights, reference, atol=1e-8)


def test_mixture_crps_of_one_hot_weights_is_the_score_of_that_model() -> None:
    draws = random.normal(random.PRNGKey(0), (40, 6, 3))
    a, b = mixture_crps_terms(draws, jnp.zeros(6))
    for k in range(3):
        np.testing.assert_allclose(
            mixture_crps(a, b, jnp.eye(3)[k]), a[..., k] - 0.5 * b[..., k, k], rtol=1e-6
        )


@pytest.mark.parametrize("share", [0.0, 0.2, 1.0])
def test_mixing_draw_sets_of_one_model_shows_no_gain(share: float) -> None:
    """Equal weights over three draw sets of one model gain nothing, also for chain draws."""
    with jax.enable_x64(True):
        draws = _ar1_chain(random.PRNGKey(0), (400, 200, 3), share)
        truth = random.normal(random.PRNGKey(1_000), (200,))
        a, b = mixture_crps_terms(draws, truth)
        single = jax.vmap(lambda w: mixture_crps(a, b, w))(jnp.eye(3))
        gain = single.mean(axis=0) - mixture_crps(a, b, jnp.full(3, 1 / 3))
        assert abs(gain.mean()) <= 2 * gain.std(ddof=1) / np.sqrt(gain.size)


@pytest.mark.parametrize("shape", LEGAL_WEIGHT_SHAPES)
def test_mixture_crps_and_log_score_use_the_weights_of_each_cell(
    shape: tuple[int, ...],
) -> None:
    key_a, key_b, key_weights = random.split(random.PRNGKey(0), 3)
    a = random.normal(key_a, (*CELLS, 3))
    b = random.normal(key_b, (*CELLS, 3, 3))
    weights = random.dirichlet(key_weights, jnp.ones(3), shape[:-1])
    by_cell = jnp.broadcast_to(weights, a.shape).reshape(-1, 3)
    crps = jax.vmap(mixture_crps)(a.reshape(-1, 3), b.reshape(-1, 3, 3), by_cell).reshape(CELLS)
    score = jax.vmap(log_score)(a.reshape(-1, 3), by_cell).reshape(CELLS)
    for mixed in (
        mixture_crps(a, b, weights),
        mixture_crps(np.asarray(a), np.asarray(b), np.asarray(weights)),
    ):
        np.testing.assert_allclose(mixed, crps, rtol=1e-5, atol=1e-6)
    for scored in (log_score(a, weights), jax.jit(log_score)(a, weights)):
        np.testing.assert_allclose(scored, score, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shape", ENLARGING_WEIGHT_SHAPES)
def test_weights_that_enlarge_the_cells_raise(shape: tuple[int, ...]) -> None:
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


@pytest.mark.parametrize("num_models", [2, 3])
def test_crps_weights_match_a_grid_search(num_models: int) -> None:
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


def test_crps_weights_do_not_depend_on_the_unit_of_the_data() -> None:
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
def test_crps_weights_ignore_a_candidate_that_is_far_off(shift: float) -> None:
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
def test_crps_weights_prefer_the_true_model_to_a_shifted_copy(
    num_draws: int, shared: bool
) -> None:
    solution = crps_stacking_weights(*_shifted_copy_terms(num_draws, shared=shared))
    assert solution.weights[0] > 0.98


def test_crps_weights_of_two_draw_sets_of_one_model_are_on_the_simplex() -> None:
    draws = random.normal(random.PRNGKey(0), (50, 100, 2))
    a, b = mixture_crps_terms(draws, random.normal(random.PRNGKey(1), (100,)))
    weights = crps_stacking_weights(a.mean(axis=0), b.mean(axis=0)).weights
    assert jnp.isfinite(weights).all()
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-6)


def test_crps_weights_edge_cases() -> None:
    one = crps_stacking_weights(jnp.array([0.7]), jnp.array([[0.4]]))
    np.testing.assert_array_equal(one.weights, [1.0])
    truth = jnp.arange(6.0)
    exact = jnp.broadcast_to(truth[None, :, None], (8, 6, 3))
    a, b = mixture_crps_terms(exact, truth)
    np.testing.assert_allclose(
        crps_stacking_weights(a.mean(axis=0), b.mean(axis=0)).weights, jnp.full(3, 1 / 3)
    )
    nan = crps_stacking_weights(jnp.array([0.7, jnp.nan]), jnp.ones((2, 2)))
    assert jnp.isnan(nan.weights).all()
    nan = crps_stacking_weights(jnp.array([0.7, 0.5]), jnp.array([[0.4, jnp.nan], [0.3, 0.4]]))
    assert jnp.isnan(nan.weights).all()


def test_crps_weights_under_vmap_and_jit_equal_the_loop() -> None:
    with jax.enable_x64(True):
        draws = random.normal(random.PRNGKey(0), (60, 4, 50, 3)) + jnp.array([0.0, 0.5, -0.5])
        a, b = mixture_crps_terms(draws, random.normal(random.PRNGKey(1), (4, 50)))
        a, b = a.mean(axis=1), b.mean(axis=1)
        mapped = jax.jit(jax.vmap(crps_stacking_weights))(a, b)
        for i in range(4):
            single = crps_stacking_weights(a[i], b[i])
            np.testing.assert_allclose(mapped.weights[i], single.weights, atol=1e-10)
            np.testing.assert_allclose(mapped.gap[i], single.gap, atol=1e-10)


@pytest.mark.parametrize("model", [0, 1, 2])
def test_one_hot_weights_select_that_model_for_every_key(model: int) -> None:
    draws = jnp.broadcast_to(jnp.arange(3, dtype=jnp.int8), (400, 2, 3))
    weights = jnp.eye(3)[model]
    stacked = jax.vmap(lambda seed: stack_forecasts(random.PRNGKey(seed), draws, weights))(
        jnp.arange(2_000)
    )
    np.testing.assert_array_equal(stacked, model)


@pytest.mark.parametrize(
    ("weights", "last"), [([1.0, 0.0, 0.0], 0), ([0.0, 1.0, 0.0], 1), ([0.25, 0.75, 0.0], 1)]
)
def test_a_number_that_rounds_to_one_never_selects_a_last_model_of_weight_zero(
    monkeypatch: pytest.MonkeyPatch, weights: list[float], last: int
) -> None:
    """In float32, ``(399 + u) / 400`` is exactly 1.0 for the largest ``u`` below one."""
    below_one = jnp.nextafter(1.0, 0.0)
    assert (399 + below_one) / 400 == 1.0
    monkeypatch.setattr(random, "uniform", lambda key, shape: jnp.full(shape, below_one))
    draws = jnp.broadcast_to(jnp.arange(3, dtype=jnp.int8), (400, 2, 3))
    stacked = stack_forecasts(random.PRNGKey(0), draws, jnp.array(weights))
    assert stacked.max() == last


def test_one_weight_vector_gives_whole_paths_with_stratified_shares() -> None:
    num = 200
    weights = jnp.array([0.23, 0.0, 0.41, 0.36])
    draws = jnp.broadcast_to(jnp.arange(4), (num, 3, 5, 4))
    stacked = stack_forecasts(random.PRNGKey(0), draws, weights)
    assert stacked.shape == (num, 3, 5)
    assert jnp.issubdtype(stacked.dtype, jnp.integer)
    np.testing.assert_array_equal(stacked, jnp.broadcast_to(stacked[:, :1, :1], stacked.shape))
    share = (stacked[:, 0, 0, None] <= jnp.arange(4)).mean(axis=0)
    assert jnp.abs(share - jnp.cumsum(weights)).max() <= 1 / num + 1e-6


def test_monotone_weights_switch_a_path_at_most_once() -> None:
    first = jnp.linspace(0.86, 0.40, 14)
    weights = jnp.stack([first, 1 - first], axis=-1)[:, None, :]
    draws = jnp.broadcast_to(jnp.arange(2.0), (400, 3, 14, 2, 2))
    stacked = stack_forecasts(random.PRNGKey(0), draws, weights)
    switches = (jnp.diff(stacked, axis=-2) != 0).sum(axis=-2)
    assert switches.max() == 1
    assert (jnp.diff(stacked, axis=-2) >= 0).all()
    np.testing.assert_allclose(stacked.mean(axis=(0, 1, 3)), 1 - first, atol=1 / 400 + 1e-6)


@pytest.mark.parametrize(
    "weights", [[0.5, 0.6], [2.0, 0.0], [1.5, -0.5], [jnp.nan, 1.0], [[0.5, 0.5], [0.5, 0.4]]]
)
def test_concrete_weights_off_the_simplex_raise(weights: list) -> None:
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


def test_stack_forecasts_is_pure_under_jit_and_vmap() -> None:
    draws = random.normal(random.PRNGKey(0), (50, 3, 2))
    weights = jnp.array([[0.2, 0.8], [0.5, 0.5], [1.0, 0.0]])
    key = random.PRNGKey(1)
    eager = stack_forecasts(key, draws, weights)
    np.testing.assert_array_equal(jax.jit(stack_forecasts)(key, draws, weights), eager)
    mapped = jax.vmap(lambda w: stack_forecasts(key, draws, w))(jnp.stack([weights, 2 * weights]))
    np.testing.assert_array_equal(mapped[0], eager)
    np.testing.assert_array_equal(stack_forecasts(key, np.asarray(draws), weights), eager)


def test_log_score_is_the_log_of_the_weighted_density() -> None:
    log_density = random.normal(random.PRNGKey(0), (6, 4, 3))
    weights = jnp.array([0.2, 0.0, 0.8])
    expected = jnp.log((jnp.exp(log_density) * weights).sum(axis=-1))
    np.testing.assert_allclose(log_score(log_density, weights), expected, rtol=1e-5)
    low = log_score(log_density - 26_000.0, weights)
    np.testing.assert_allclose(low, expected - 26_000.0, rtol=1e-6)


@pytest.mark.parametrize(
    "name", ["interior", "boundary", "one_far_worse", "near_duplicates", "very_low"]
)
def test_stacking_weights_reach_the_score_of_a_scipy_reference(name: str) -> None:
    """The mean of `log_score()` is the objective, and the gap bounds the distance to its top."""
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


def test_stacking_weights_need_few_iterations_with_the_truth_among_the_models() -> None:
    with jax.enable_x64(True):
        truth = np.random.default_rng(0).normal(size=(2_000, 1))
        means, scales = np.array([0.0, 0.4, -0.3]), np.array([1.0, 1.3, 0.8])
        log_density = -0.5 * ((truth - means) / scales) ** 2 - np.log(scales)
        assert stacking_weights(log_density, tol=1e-6, max_iter=200).gap <= 1e-6


def test_stacking_weights_of_one_model_and_of_duplicated_models() -> None:
    with jax.enable_x64(True):
        log_density = jnp.asarray(_log_density_case("interior"))
        np.testing.assert_array_equal(stacking_weights(log_density[:, :1]).weights, [1.0])
        plain = stacking_weights(log_density[:, :2], tol=1e-10).weights
        doubled = stacking_weights(log_density[:, [0, 0, 1]], tol=1e-10).weights
        np.testing.assert_allclose(doubled[0] + doubled[1], plain[0], atol=1e-4)
        np.testing.assert_allclose(doubled[2], plain[1], atol=1e-4)


def test_a_common_shift_of_a_cell_changes_nothing() -> None:
    with jax.enable_x64(True):
        log_density = jnp.asarray(_log_density_case("interior"))
        shift = 50.0 * random.normal(random.PRNGKey(0), (300, 1))
        plain = stacking_weights(log_density)
        shifted = stacking_weights(log_density + shift)
        np.testing.assert_allclose(shifted.weights, plain.weights, atol=1e-10)
        np.testing.assert_allclose(shifted.gap, plain.gap, atol=1e-10)


@pytest.mark.parametrize("bad", [jnp.nan, -jnp.inf])
def test_zero_cell_weights_equal_dropped_cells(bad: float) -> None:
    with jax.enable_x64(True):
        log_density = jnp.asarray(_log_density_case("interior")).reshape(30, 10, 3)
        cell_weights = jnp.ones((30, 10)).at[::3].set(0.0)
        dropped = stacking_weights(log_density[cell_weights[:, 0] > 0])
        for values in (log_density, log_density.at[::3].set(bad)):
            kept = stacking_weights(values, cell_weights=cell_weights)
            np.testing.assert_allclose(kept.weights, dropped.weights, atol=1e-12)
            np.testing.assert_allclose(kept.gap, dropped.gap, atol=1e-12)
        by_window = stacking_weights(log_density, cell_weights=cell_weights[:, :1])
        np.testing.assert_allclose(by_window.weights, dropped.weights, atol=1e-12)
        assert jnp.isnan(stacking_weights(log_density.at[0, 0, 0].set(jnp.nan)).weights).all()
        keep = np.asarray(cell_weights > 0)
        for mask in (keep, keep.astype(int), jnp.asarray(keep)):
            masked = stacking_weights(log_density, cell_weights=mask)
            np.testing.assert_allclose(masked.weights, dropped.weights, atol=1e-12)


def test_stacking_weights_are_nan_when_the_input_has_no_answer() -> None:
    log_density = jnp.asarray(_log_density_case("interior"), dtype=jnp.float32)
    assert jnp.isnan(stacking_weights(log_density.at[3, 1].set(jnp.nan)).weights).all()
    assert jnp.isnan(stacking_weights(log_density.at[3].set(-jnp.inf)).weights).all()
    assert jnp.isnan(stacking_weights(log_density, cell_weights=jnp.zeros(300)).weights).all()
    partly_negative = jnp.ones(300).at[:30].set(-1.0)
    assert jnp.isnan(stacking_weights(log_density, cell_weights=partly_negative).weights).all()
    one_impossible = stacking_weights(log_density.at[3, 1].set(-jnp.inf))
    assert jnp.isfinite(one_impossible.weights).all()


def test_stacking_weights_under_vmap_and_jit_equal_the_loop() -> None:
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
