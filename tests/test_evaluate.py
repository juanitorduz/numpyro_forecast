"""Tests for backtesting and evaluation metrics."""

import math
from collections.abc import Callable
from functools import partial
from time import sleep
from typing import Any, TypedDict, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from arviz_stats.base import array_stats
from conftest import (
    assert_host_resident,
    commit_host,
    poisson_counts,
    poisson_model,
    rw_model,
    rw_model_factory,
    svi_forecast_fn,
    svi_in_sample_fn,
)
from jax import Array, random
from numpyro.infer import MCMC, NUTS, Predictive
from numpyro.infer.autoguide import AutoNormal

from numpyro_forecast.evaluate import (
    DEFAULT_METRICS,
    BacktestResult,
    _compile_log_joint_terms,
    _expanding_windows,
    _iter_windows,
    _psis_weights,
    _PsisFit,
    _resolve_window_type,
    _rolling_windows,
    _run_window,
    _slice_window,
    _systematic_resample,
    _window_log_joint,
    backtest,
    backtest_vectorized,
    eval_coverage,
    eval_crps,
    eval_mae,
    eval_rmse,
    evaluate_forecast,
    make_psis_fit,
    posterior_forecast,
)
from numpyro_forecast.exceptions import BacktestWindowError, DeviceMemoryError
from numpyro_forecast.metrics import crps_empirical, eval_pinball, make_mase
from numpyro_forecast.models import Horizon, predict, ssoe
from numpyro_forecast.names import Site
from numpyro_forecast.predictive import (
    forecast,
    forecast_log_density,
    log_predictive_density,
    predict_in_sample,
)
from numpyro_forecast.typing import FitFn, ForecastFn, ForecastModel, Metric, PsisRecord
from numpyro_forecast.validation import scalar_metric_value

FLOAT6 = getattr(jnp, "float6_e2m3fn", None)


def _canned_forecast_fn(
    rng_key: Array,
    model: object,
    train_data: Array,
    train_covariates: Array,
    test_covariates: Array,
    num_samples: int,
    *,
    batch_size: int | None = None,
) -> Array:
    """An rng-sensitive, shape-correct stand-in forecast with no real inference.

    Deterministic given ``rng_key`` (so identical keys give identical draws, the
    property the ``eval_train``/coverage tests below rely on) but does no actual
    model fitting; used wherever a test only needs a *working* closure, not a
    faithfully fitted one.
    """
    del model
    horizon = test_covariates.shape[-2] - train_data.shape[-2]
    return train_data.mean() + random.normal(rng_key, (num_samples, horizon, train_data.shape[-1]))


def _canned_in_sample_fn(
    rng_key: Array,
    model: object,
    train_data: Array,
    train_covariates: Array,
    num_samples: int,
    *,
    batch_size: int | None = None,
) -> Array:
    """The in-sample counterpart of `_canned_forecast_fn()`."""
    del model
    return train_data.mean() + random.normal(rng_key, (num_samples, *train_data.shape))


def _spy_closure(calls: list[dict[str, Any]]) -> ForecastFn:
    """A closure recording every call's ``batch_size`` kwarg, returning canned draws."""

    def forecast_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
        test_covariates: Array,
        num_samples: int,
        *,
        batch_size: int | None = None,
    ) -> Array:
        calls.append({"batch_size": batch_size})
        return _canned_forecast_fn(
            rng_key,
            model,
            train_data,
            train_covariates,
            test_covariates,
            num_samples,
            batch_size=batch_size,
        )

    return forecast_fn


def _never_called(*_args: object, **_kwargs: object) -> Array:
    """A closure that fails the test if ``backtest`` ever invokes it."""
    pytest.fail("this closure should never have been called")


def _never_model_fn() -> ForecastModel:
    """A model factory that fails the test if ``backtest`` ever invokes it."""
    pytest.fail("this model factory should never have been called")


class _WindowKwargs(TypedDict, total=False):
    train_window: int
    min_train_window: int
    test_window: int | None
    min_test_window: int
    stride: int


@pytest.mark.slow
def test_walltime_includes_compute() -> None:
    t = jnp.linspace(0, 4 * jnp.pi, 60)
    data = (jnp.sin(t) + 0.1 * random.normal(random.PRNGKey(0), (60,)))[:, None]
    covariates = jnp.zeros((60, 0))

    results = backtest(
        random.PRNGKey(1),
        rw_model_factory,
        data,
        covariates,
        forecast_fn=svi_forecast_fn(num_steps=100),
        train_window=40,
        test_window=5,
        num_samples=50,
    )
    assert results
    assert all(r.walltime > 0.0 for r in results)


def test_eval_mae_uses_median() -> None:
    pred = jnp.array([1.0, 2.0, 9.0]).reshape(3, 1)
    truth = jnp.array([0.0])
    assert eval_mae(pred, truth) == 2.0


def test_eval_rmse_uses_mean() -> None:
    pred = jnp.array([0.0, 4.0]).reshape(2, 1)
    truth = jnp.array([0.0])
    assert eval_rmse(pred, truth) == 2.0


@pytest.mark.parametrize(
    ("dtype", "error"), [(jnp.float16, 300.0), (jnp.float8_e4m3fn, 30.0)], ids=["f16", "f8"]
)
def test_eval_rmse_low_precision_does_not_overflow_a_representable_result(
    dtype: jnp.dtype, error: float
) -> None:
    pred = jnp.full((20, 3), error, dtype=dtype)
    truth = jnp.zeros((3,), dtype=dtype)
    value = eval_rmse(pred, truth)
    assert value.dtype == dtype
    assert value == error


def test_eval_crps_returns_scalar_array() -> None:
    pred = random.normal(random.PRNGKey(0), (50, 4))
    truth = random.normal(random.PRNGKey(1), (4,))
    value = eval_crps(pred, truth)
    assert value.shape == ()
    assert float(value) >= 0.0


def test_eval_coverage_perfect_and_zero() -> None:
    pred = jnp.linspace(-1.0, 1.0, 101).reshape(101, 1)
    assert eval_coverage(pred, jnp.array([0.0])) == 1.0
    assert eval_coverage(pred, jnp.array([100.0])) == 0.0


def test_eval_coverage_returns_scalar_array() -> None:
    pred = random.normal(random.PRNGKey(0), (200, 4))
    truth = random.normal(random.PRNGKey(1), (4,))
    value = eval_coverage(pred, truth, alpha=0.8)
    assert value.shape == ()
    assert 0.0 <= float(value) <= 1.0


def test_eval_coverage_default_level_matches_the_uniform_closed_form() -> None:
    """The default level is ``0.9``: ``[0.05, 0.95]`` holds 900 of the 1_000 midpoints."""
    pred = jnp.broadcast_to(jnp.linspace(0.0, 1.0, 201)[:, None], (201, 1_000))
    truth = (jnp.arange(1_000) + 0.5) / 1_000
    assert float(eval_coverage(pred, truth)) == pytest.approx(0.9)
    assert float(eval_coverage(pred, truth, alpha=0.5)) == pytest.approx(0.5)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_eval_coverage_rejects_out_of_range_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match=r"alpha must be in"):
        eval_coverage(jnp.zeros((5, 2)), jnp.zeros((2,)), alpha=alpha)


def test_default_metrics_keys() -> None:
    assert set(DEFAULT_METRICS) == {"mae", "rmse", "crps", "coverage"}


def _metric_inputs(n_cells: int = 30) -> tuple[Array, Array]:
    pred = random.normal(random.PRNGKey(0), (40, 3, n_cells // 3))
    truth = random.normal(random.PRNGKey(1), (3, n_cells // 3))
    return pred, truth


def _host(x: Array) -> Array:
    """Commit ``x`` to pinned host memory, the ``device="host"`` fallback target."""
    return commit_host(x, "pinned")


@pytest.mark.parametrize(
    ("commit_pred", "commit_truth"),
    [(True, False), (False, True), (True, True)],
    ids=["host_pred_device_truth", "device_pred_host_truth", "both_host"],
)
def test_unchunked_metrics_accept_host_committed_inputs(
    commit_pred: bool, commit_truth: bool
) -> None:
    """Every unchunked metric must accept any mix of host-committed/device-resident inputs.

    Mixing a pinned ``jax.Array`` (the ``device="host"`` fallback) with a
    device-resident one inside a fused ``jnp``/jitted kernel used to raise
    (``memory_space of all inputs ... must be the same``); each metric now
    moves a host-resident operand to device memory first, so any mix produces
    the same value as the fully device-resident call.
    """
    pred, truth = _metric_inputs()
    pred_in = _host(pred) if commit_pred else pred
    truth_in = _host(truth) if commit_truth else truth

    np.testing.assert_allclose(eval_mae(pred_in, truth_in), eval_mae(pred, truth))
    np.testing.assert_allclose(eval_rmse(pred_in, truth_in), eval_rmse(pred, truth))
    np.testing.assert_allclose(eval_crps(pred_in, truth_in), eval_crps(pred, truth))
    np.testing.assert_allclose(eval_coverage(pred_in, truth_in), eval_coverage(pred, truth))

    expected = evaluate_forecast(pred, truth)
    got = evaluate_forecast(pred_in, truth_in)
    assert got.keys() == expected.keys()
    for name in expected:
        np.testing.assert_allclose(got[name], expected[name])


@pytest.mark.parametrize(
    ("commit_pred", "commit_truth"),
    [(True, False), (False, True), (True, True)],
    ids=["host_pred_device_truth", "device_pred_host_truth", "both_host"],
)
def test_chunked_metrics_accept_host_committed_inputs(
    commit_pred: bool, commit_truth: bool
) -> None:
    """The chunked (``batch_size``-bounded) path must accept the same input mixes.

    `~~numpyro_forecast.evaluate._chunked_cell_metric()` slices ``pred``
    and ``truth`` into cell blocks through
    `~~numpyro_forecast.offload.leaf_view()` rather than the
    fused kernel used by the unchunked path, so it needs its own coverage: any
    mix of host-committed/device-resident inputs must reproduce the
    all-device, unchunked result.
    """
    pred, truth = _metric_inputs()
    pred_in = _host(pred) if commit_pred else pred
    truth_in = _host(truth) if commit_truth else truth

    np.testing.assert_allclose(
        eval_crps(pred_in, truth_in, batch_size=7), eval_crps(pred, truth), rtol=1e-6
    )
    np.testing.assert_allclose(
        eval_coverage(pred_in, truth_in, batch_size=7),
        eval_coverage(pred, truth),
        rtol=1e-6,
    )


def test_metrics_accept_cpu_committed_inputs_under_accelerator_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CPU-committed ``pred`` (the primary ``device="host"`` result) scores unchanged.

    On a CPU-only machine the move in ``device_view`` is a same-device no-op,
    so this pins the branch structurally: with the default backend reported as
    an accelerator, the metric kernels must still accept the operand and
    reproduce the plain value (both fused and chunked paths).
    """
    pred, truth = _metric_inputs()
    pred_in = commit_host(pred, "cpu")
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")

    np.testing.assert_allclose(eval_mae(pred_in, truth), eval_mae(pred, truth))
    np.testing.assert_allclose(eval_crps(pred_in, truth), eval_crps(pred, truth))
    np.testing.assert_allclose(
        eval_crps(pred_in, truth, batch_size=7), eval_crps(pred, truth), rtol=1e-6
    )


def test_eval_crps_chunked_matches_single_pass() -> None:
    pred, truth = _metric_inputs()
    single = float(eval_crps(pred, truth))
    chunked = float(eval_crps(pred, truth, batch_size=7))
    assert np.isclose(single, chunked, rtol=1e-6)


def test_eval_coverage_chunked_preserves_the_count() -> None:
    pred, truth = _metric_inputs()
    single = float(eval_coverage(pred, truth, alpha=0.8))
    chunked = float(eval_coverage(pred, truth, alpha=0.8, batch_size=7))
    n_cells = truth.size
    assert round(single * n_cells) == round(chunked * n_cells)
    assert np.isclose(single, chunked, rtol=1e-6)


def test_eval_metrics_batch_ge_cells_is_passthrough() -> None:
    pred, truth = _metric_inputs()
    assert float(eval_crps(pred, truth, batch_size=64)) == float(eval_crps(pred, truth))
    assert float(eval_coverage(pred, truth, batch_size=64)) == float(eval_coverage(pred, truth))


def test_eval_metrics_accept_numpy_inputs() -> None:
    pred, truth = _metric_inputs()
    pred_np, truth_np = np.asarray(pred), np.asarray(truth)
    assert np.isclose(
        float(eval_crps(pred_np, truth_np, batch_size=7)),
        float(eval_crps(pred, truth, batch_size=7)),
        rtol=1e-6,
    )
    assert float(eval_coverage(pred_np, truth_np, batch_size=7)) == float(
        eval_coverage(pred, truth, batch_size=7)
    )


def test_eval_crps_chunked_single_compile(count_compilations) -> None:
    """Wrapped fixed-size cell blocks keep the chunked metric at one compiled kernel."""
    pred, truth = _metric_inputs()
    eval_crps(pred, truth, batch_size=7)

    with count_compilations() as tally:
        eval_crps(pred, truth, batch_size=7)
    assert tally.count == 0


def test_eval_crps_rejects_non_positive_batch_size() -> None:
    pred, truth = _metric_inputs()
    with pytest.raises(ValueError, match="batch_size must be positive"):
        eval_crps(pred, truth, batch_size=0)


def test_chunked_metric_oom_reports_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpyro_forecast.evaluate as evaluate_mod

    def raise_oom(pred: Array, truth: Array) -> Array:
        msg = "RESOURCE_EXHAUSTED: Out of memory while trying to allocate 3800000000 bytes."
        raise RuntimeError(msg)

    monkeypatch.setattr(evaluate_mod, "_crps_cells", raise_oom)
    pred, truth = _metric_inputs()
    with pytest.raises(DeviceMemoryError, match=r"metric evaluation.*lower batch_size"):
        eval_crps(pred, truth, batch_size=7)


def test_evaluate_forecast_matches_individual_metrics() -> None:
    pred = random.normal(random.PRNGKey(0), (200, 4))
    truth = random.normal(random.PRNGKey(1), (4,))
    report = evaluate_forecast(pred, truth)
    assert set(report) == set(DEFAULT_METRICS)
    assert report["mae"] == eval_mae(pred, truth)
    assert report["rmse"] == eval_rmse(pred, truth)
    assert report["crps"] == eval_crps(pred, truth)
    assert report["coverage"] == eval_coverage(pred, truth)


def test_evaluate_forecast_honors_custom_metrics() -> None:
    pred = random.normal(random.PRNGKey(0), (50, 3))
    truth = random.normal(random.PRNGKey(1), (3,))
    report = evaluate_forecast(pred, truth, metrics={"mae": eval_mae})
    assert set(report) == {"mae"}
    assert report["mae"] == eval_mae(pred, truth)


def test_evaluate_forecast_honors_partial_coverage_metric() -> None:
    pred = jnp.linspace(-1.0, 1.0, 101).reshape(101, 1)
    truth = jnp.array([0.85])
    metrics_80 = {**DEFAULT_METRICS, "coverage": partial(eval_coverage, alpha=0.8)}
    report_80 = evaluate_forecast(pred, truth, metrics=metrics_80)
    report_90 = evaluate_forecast(pred, truth)
    assert report_80["coverage"] == eval_coverage(pred, truth, alpha=0.8)
    assert report_90["coverage"] == eval_coverage(pred, truth, alpha=0.9)
    assert report_80["coverage"] != report_90["coverage"]


def test_evaluate_forecast_multidim_batch() -> None:
    pred = random.normal(random.PRNGKey(0), (200, 5, 2))
    truth = random.normal(random.PRNGKey(1), (5, 2))
    report = evaluate_forecast(pred, truth)
    assert set(report) == set(DEFAULT_METRICS)
    assert all(isinstance(value, float) for value in report.values())


def _n_inside(pred: Array, truth: Array) -> Array:
    """An integer-valued metric: the number of cells inside the range of the samples."""
    return ((truth >= pred.min(axis=0)) & (truth <= pred.max(axis=0))).sum()


def _all_inside(pred: Array, truth: Array) -> Array:
    """A boolean-valued metric: whether every cell is inside the range of the samples."""
    return ((truth >= pred.min(axis=0)) & (truth <= pred.max(axis=0))).all()


def _complex_mae(pred: Array, truth: Array) -> Array:
    """A 0-d metric with a complex dtype, which is not a real score."""
    return jnp.abs(pred - truth).mean() + 0j


@pytest.mark.parametrize(
    "value",
    [jnp.asarray(0.1), jnp.asarray(0.1, jnp.bfloat16), np.float64(0.1), 0.1],
    ids=["jax_float32", "jax_bfloat16", "numpy_float64", "python_float"],
)
def test_scalar_metric_value_keeps_floating_values(value: object) -> None:
    """A floating value keeps its value up to the default float dtype; a jax Array its object.

    ``0.1`` is not exact in ``float32`` or ``bfloat16``, so a host value that is
    canonicalized to the default dtype is only ``approx`` equal, which is what
    the docstring of ``scalar_metric_value`` promises for host floats.
    """
    out = scalar_metric_value("m", value)
    assert out.shape == ()
    assert jnp.issubdtype(out.dtype, jnp.floating)
    assert float(out) == pytest.approx(0.1, rel=float(jnp.finfo(out.dtype).eps))
    if isinstance(value, jax.Array):
        assert out is value
    else:
        assert out.dtype == jnp.result_type(float)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(jnp.asarray(3), 3.0), (jnp.asarray(True), 1.0), (np.int64(2), 2.0), (True, 1.0), (7, 7.0)],
    ids=["jax_int", "jax_bool", "numpy_int", "python_bool", "python_int"],
)
def test_scalar_metric_value_casts_bool_and_integer_to_default_float(
    value: object, expected: float
) -> None:
    out = scalar_metric_value("m", value)
    assert out.shape == ()
    assert out.dtype == jnp.result_type(float)
    assert float(out) == expected


@pytest.mark.parametrize(
    ("value", "shape", "dtype"),
    [
        (jnp.zeros((4, 1)), r"\(4, 1\)", str(jnp.result_type(float))),
        (jnp.zeros(1), r"\(1,\)", str(jnp.result_type(float))),
        (jnp.asarray(1.0 + 2.0j), r"\(\)", str(jnp.result_type(complex))),
        (random.key(0), r"\(\)", r"key<\w+>"),
        (None, r"\(\)", "object"),
        ("0.5", r"\(\)", "<U3"),
        (np.timedelta64(1, "D"), r"\(\)", r"timedelta64\[D\]"),
    ],
    ids=["per_cell", "length_one", "complex", "prng_key", "none", "string", "timedelta"],
)
def test_scalar_metric_value_rejects_non_scalar_or_non_real(
    value: object, shape: str, dtype: str
) -> None:
    """The error names the metric, its shape and dtype, and points at the Metric contract."""
    match = rf"metric 'bad' returned shape {shape} and dtype {dtype};.*typing\.Metric"
    with pytest.raises(ValueError, match=match):
        scalar_metric_value("bad", value)


@pytest.mark.parametrize(
    "metric",
    [lambda p, t: (p, t), lambda p, t: (p.mean(0), t), lambda p, t: [p.mean(), t.mean()]],
    ids=["pred_truth_pair", "same_shape_pair", "list_of_scalars"],
)
def test_evaluate_forecast_rejects_a_container_result_by_name(metric: Metric) -> None:
    """A metric that returns a tuple or list is a bad result, in the message that names it.

    The ragged ``(pred, truth)`` pair would otherwise surface NumPy's own error, and a
    same-shape pair would be copied to the host before being rejected.
    """
    pred, truth = random.normal(random.PRNGKey(0), (50, 4, 1)), jnp.zeros((4, 1))
    with pytest.raises(ValueError, match=r"metric 'two' returned a (tuple|list) of 2 values"):
        evaluate_forecast(pred, truth, metrics={"two": metric})


def test_scalar_metric_value_rejects_a_tuple_of_traced_values() -> None:
    """Under ``vmap`` the same tuple result raises the same error, not a host conversion."""

    def two_statistics(pred: Array, truth: Array) -> tuple[Array, Array]:
        return pred.mean(), truth.mean()

    pred, truth = jnp.zeros((3, 20, 4, 1)), jnp.zeros((3, 4, 1))
    with pytest.raises(ValueError, match=r"metric 'two' returned a tuple of 2 values"):
        jax.vmap(lambda p, t: scalar_metric_value("two", two_statistics(p, t)))(pred, truth)


def test_evaluate_forecast_does_not_demote_a_result_next_to_a_bfloat16_metric() -> None:
    """The stack joins the result dtypes, so a weak float32 result keeps its precision."""
    pred, truth = random.normal(random.PRNGKey(0), (50, 4, 1)), jnp.zeros((4, 1))
    metrics = {
        "const": lambda p, t: jnp.asarray(0.1),
        "half": lambda p, t: jnp.abs(p - t).mean().astype(jnp.bfloat16),
    }
    report = evaluate_forecast(pred, truth, metrics=metrics)
    assert report["const"] == pytest.approx(0.1, rel=1e-6)
    assert report["half"] == float(metrics["half"](pred, truth))


@pytest.mark.parametrize("dtype", [jnp.float8_e4m3fn, jnp.float8_e5m2, jnp.float4_e2m1fn])
def test_scalar_metric_value_casts_a_sub_16_bit_float_to_default_float(dtype: Any) -> None:
    """A float8 or float4 result is cast to the default float dtype, with its value kept."""
    value = jnp.asarray(0.5, dtype)
    out = scalar_metric_value("m", value)
    assert out.dtype == jnp.result_type(float)
    assert float(out) == float(value)


@pytest.mark.skipif(FLOAT6 is None, reason="no float6 in this jax")
def test_scalar_metric_value_returns_a_float6_result_as_is() -> None:
    """XLA on CPU cannot convert float6, so a float6 result is returned as is."""
    value = jnp.asarray(0.5, FLOAT6)
    out = scalar_metric_value("m", value)
    assert out is value
    assert float(out) == 0.5


@pytest.mark.parametrize("with_defaults", [False, True], ids=["alone", "with_defaults"])
def test_evaluate_forecast_accepts_a_float8_metric(with_defaults: bool) -> None:
    """A float8 result joins the float32 results without a type promotion error."""
    pred, truth = random.normal(random.PRNGKey(0), (50, 4, 1)), jnp.zeros((4, 1))

    def float8_mae(p: Array, t: Array) -> Array:
        return jnp.abs(p - t).mean().astype(jnp.float8_e4m3fn)

    metrics = {**DEFAULT_METRICS, "f8": float8_mae} if with_defaults else {"f8": float8_mae}
    report = evaluate_forecast(pred, truth, metrics=metrics)
    assert report["f8"] == float(float8_mae(pred, truth))
    if with_defaults:
        assert report["mae"] == pytest.approx(float(eval_mae(pred, truth)), rel=1e-6)


def test_scalar_metric_value_reads_static_shapes_of_tracers() -> None:
    """Under ``jit`` and ``vmap`` the check sees one window's value and needs no host value."""

    def score(fn: Metric, pred: Array, truth: Array) -> Array:
        return scalar_metric_value("score", fn(pred, truth))

    pred = random.normal(random.PRNGKey(0), (3, 20, 4, 1))
    truth = jnp.zeros((3, 4, 1))
    counts = jax.jit(jax.vmap(partial(score, _n_inside)))(pred, truth)
    assert counts.shape == (3,)
    assert counts.dtype == jnp.result_type(float)
    with pytest.raises(ValueError, match=r"metric 'score' returned shape \(4, 1\)"):
        jax.jit(jax.vmap(partial(score, crps_empirical)))(pred, truth)


@pytest.mark.parametrize("with_defaults", [False, True], ids=["alone", "with_defaults"])
@pytest.mark.parametrize(
    ("metric", "expected"), [(_n_inside, 4.0), (_all_inside, 1.0)], ids=["integer", "bool"]
)
def test_evaluate_forecast_converts_bool_and_integer_metrics_to_float(
    metric: Metric, expected: float, with_defaults: bool
) -> None:
    """A bool or integer metric gives a Python float, whatever the other metrics are."""
    pred = random.normal(random.PRNGKey(0), (50, 4, 1))
    truth = jnp.zeros((4, 1))
    metrics = {**DEFAULT_METRICS, "custom": metric} if with_defaults else {"custom": metric}
    report = evaluate_forecast(pred, truth, metrics=metrics)
    assert set(report) == set(metrics)
    assert all(type(value) is float for value in report.values())
    assert report["custom"] == expected
    if with_defaults:
        assert report["crps"] == float(eval_crps(pred, truth))


@pytest.mark.parametrize("with_defaults", [False, True], ids=["alone", "with_defaults"])
@pytest.mark.parametrize(
    ("metric", "shape", "dtype"),
    [
        (crps_empirical, r"\(4, 1\)", str(jnp.result_type(float))),
        (_complex_mae, r"\(\)", str(jnp.result_type(complex))),
    ],
    ids=["per_cell", "complex"],
)
def test_evaluate_forecast_rejects_a_metric_that_breaks_the_contract(
    metric: Metric, shape: str, dtype: str, with_defaults: bool
) -> None:
    """The same metric raises the same ``ValueError``, alone or next to the defaults."""
    pred = random.normal(random.PRNGKey(0), (50, 4, 1))
    truth = jnp.zeros((4, 1))
    metrics = {**DEFAULT_METRICS, "bad": metric} if with_defaults else {"bad": metric}
    match = rf"metric 'bad' returned shape {shape} and dtype {dtype}"
    with pytest.raises(ValueError, match=match):
        evaluate_forecast(pred, truth, metrics=metrics)


def test_evaluate_forecast_accepts_host_metric_values() -> None:
    """``backtest`` allows host-side metrics, so Python and NumPy scalars still pass."""
    pred = random.normal(random.PRNGKey(0), (50, 4, 1))
    truth = jnp.zeros((4, 1))
    metrics: dict[str, Any] = {
        "py_float": lambda p, t: float(jnp.abs(p - t).mean()),
        "np_int": lambda p, t: np.int64(np.asarray(t).size),
    }
    report = evaluate_forecast(pred, truth, metrics=metrics)
    assert report["py_float"] == pytest.approx(float(jnp.abs(pred - truth).mean()))
    assert report["np_int"] == 4.0
    assert all(type(value) is float for value in report.values())


@pytest.mark.parametrize("eval_train", [False, True], ids=["test_metrics", "train_metrics"])
def test_backtest_rejects_a_per_cell_metric_with_its_name(
    rng_key: Array, eval_train: bool
) -> None:
    """``backtest`` scores each window with ``evaluate_forecast``, so it raises the same error."""
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    with pytest.raises(ValueError, match=r"metric 'crps_cells' returned shape \((12|4), 1\)"):
        backtest(
            rng_key,
            rw_model_factory,
            data,
            covariates,
            forecast_fn=_canned_forecast_fn,
            in_sample_fn=_canned_in_sample_fn,
            metrics={**DEFAULT_METRICS, "crps_cells": crps_empirical},
            test_window=4,
            min_train_window=12,
            stride=4,
            num_samples=10,
            eval_train=eval_train,
        )


def test_backtest_converts_integer_metric_to_float(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_canned_forecast_fn,
        in_sample_fn=_canned_in_sample_fn,
        metrics={"n_inside": _n_inside},
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=10,
        eval_train=True,
    )
    assert results
    for result in results:
        assert type(result.metrics["n_inside"]) is float
        assert type(result.train_metrics["n_inside"]) is float
        assert 0.0 <= result.metrics["n_inside"] <= 4.0


def test_backtest_expanding_window(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_canned_forecast_fn,
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=20,
    )
    assert [r.t1 for r in results] == [12, 16, 20]
    for r in results:
        assert isinstance(r, BacktestResult)
        assert r.t0 == 0
        assert set(r.metrics) == {"mae", "rmse", "crps", "coverage"}
        assert r.walltime >= 0.0


def test_backtest_rolling_window(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_canned_forecast_fn,
        window_type="rolling",
        train_window=12,
        test_window=4,
        stride=4,
        num_samples=20,
    )
    assert [r.t1 for r in results] == [12, 16, 20]
    for r in results:
        assert isinstance(r, BacktestResult)
        assert r.t1 - r.t0 == 12
        assert set(r.metrics) == {"mae", "rmse", "crps", "coverage"}


def test_backtest_infers_rolling_from_train_window(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    run = partial(
        backtest,
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_canned_forecast_fn,
        train_window=12,
        test_window=4,
        stride=4,
        num_samples=20,
    )
    inferred = run()
    explicit = run(window_type="rolling")
    assert [(r.t0, r.t1, r.t2) for r in inferred] == [(r.t0, r.t1, r.t2) for r in explicit]
    assert all(r.t1 - r.t0 == 12 for r in inferred)


def test_backtest_rolling_requires_train_window(rng_key: Array) -> None:
    with pytest.raises(BacktestWindowError, match="'rolling' requires a fixed train_window"):
        backtest(
            rng_key,
            rw_model_factory,
            jnp.zeros((24, 1)),
            jnp.zeros((24, 0)),
            forecast_fn=_never_called,
            window_type="rolling",
            test_window=4,
        )


def test_backtest_expanding_rejects_train_window(rng_key: Array) -> None:
    with pytest.raises(BacktestWindowError, match="'expanding' is incompatible with train_window"):
        backtest(
            rng_key,
            rw_model_factory,
            jnp.zeros((24, 1)),
            jnp.zeros((24, 0)),
            forecast_fn=_never_called,
            window_type="expanding",
            train_window=12,
            test_window=4,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"test_window": 4, "stride": 0}, "stride must be >= 1"),
        ({"test_window": 4, "stride": -1}, "stride must be >= 1"),
        ({"test_window": 0}, "test_window must be >= 1"),
        ({"test_window": None, "min_test_window": 0}, "min_test_window must be >= 1"),
        ({"min_train_window": 0, "test_window": 4}, "min_train_window must be >= 1"),
        ({"train_window": 0, "test_window": 4}, "train_window must be >= 1"),
        (
            {"train_window": 25, "test_window": 4},
            r"train_window \+ test_window.*no window fits",
        ),
        (
            {"min_train_window": 21, "test_window": 4},
            r"min_train_window \+ test_window.*no window fits",
        ),
        (
            {"min_train_window": 21, "test_window": None, "min_test_window": 4},
            r"min_train_window \+ min_test_window.*no window fits",
        ),
        (
            {"train_window": 21, "test_window": None, "min_test_window": 4},
            r"train_window \+ min_test_window.*no window fits",
        ),
    ],
    ids=[
        "zero_stride",
        "negative_stride",
        "zero_test_window",
        "zero_min_test_window",
        "zero_min_train_window",
        "zero_train_window",
        "rolling_no_window",
        "expanding_no_window",
        "expanding_min_test_window_no_window",
        "rolling_min_test_window_no_window",
    ],
)
def test_backtest_rejects_invalid_windows_before_user_closures(
    rng_key: Array, kwargs: _WindowKwargs, message: str
) -> None:
    with pytest.raises(BacktestWindowError, match=message):
        backtest(
            rng_key,
            _never_model_fn,
            jnp.zeros((24, 1)),
            jnp.zeros((24, 0)),
            forecast_fn=_never_called,
            in_sample_fn=_never_called,
            num_samples=2,
            eval_train=True,
            **kwargs,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_train_window": 1, "test_window": 1, "min_test_window": 1, "stride": 1},
        {"train_window": 1, "test_window": 1, "min_train_window": 1},
        {"min_train_window": 1, "test_window": None, "min_test_window": 1},
    ],
    ids=["smallest_expanding", "smallest_rolling", "smallest_to_end"],
)
def test_backtest_accepts_window_validation_boundaries(
    rng_key: Array, kwargs: _WindowKwargs
) -> None:
    results = backtest(
        rng_key,
        rw_model_factory,
        jnp.zeros((2, 1)),
        jnp.zeros((2, 0)),
        forecast_fn=_canned_forecast_fn,
        metrics={"mae": eval_mae},
        num_samples=1,
        **kwargs,
    )
    assert [(result.t0, result.t1, result.t2) for result in results] == [(0, 1, 2)]


def test_backtest_honors_partial_coverage_metric(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    run = partial(
        backtest,
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_canned_forecast_fn,
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=50,
    )
    narrow = run(metrics={**DEFAULT_METRICS, "coverage": partial(eval_coverage, alpha=0.5)})
    wide = run()
    assert narrow and len(narrow) == len(wide)
    for r_narrow, r_wide in zip(narrow, wide, strict=True):
        assert set(r_wide.metrics) == {"mae", "rmse", "crps", "coverage"}
        assert r_wide.metrics["coverage"] >= r_narrow.metrics["coverage"]


def test_backtest_result_to_dict() -> None:
    result = BacktestResult(
        t0=0,
        t1=10,
        t2=14,
        num_samples=20,
        walltime=0.5,
        metrics={"mae": 1.0},
    )
    flat = result.to_dict()
    assert flat["t0"] == 0
    assert flat["t1"] == 10
    assert flat["metrics"] == {"mae": 1.0}
    assert flat["train_metrics"] == {}
    assert flat["prediction"] is None
    assert set(flat) == {
        "t0",
        "t1",
        "t2",
        "num_samples",
        "walltime",
        "metrics",
        "train_metrics",
        "prediction",
        "truth",
        "log_density",
        "log_density_ess",
    }


def test_backtest_rejects_covariates_without_time_axis() -> None:
    with pytest.raises(ValueError, match=r"covariates must have time at axis -2"):
        backtest(
            random.PRNGKey(0),
            rw_model_factory,
            jnp.zeros((20, 1)),
            jnp.zeros(20),
            forecast_fn=_never_called,
        )


@pytest.mark.parametrize("kind", ["jax", "numpy"])
def test_backtest_result_to_dict_does_not_copy_prediction(kind: str) -> None:
    """``to_dict()`` is a view: the kept prediction is the result's own object (#199).

    ``dataclasses.asdict`` deep-copied every array, which for
    ``keep_predictions=True`` doubled the memory of the forecast draws on each
    call. The small metric mappings stay independent copies, so mutating the
    returned dict never changes the frozen result.
    """
    prediction = jnp.ones((20, 4, 1)) if kind == "jax" else np.ones((20, 4, 1))
    result = BacktestResult(
        t0=0,
        t1=10,
        t2=14,
        num_samples=20,
        walltime=0.5,
        metrics={"mae": 1.0},
        train_metrics={"mae": 0.5},
        prediction=prediction,
    )
    flat = result.to_dict()
    assert flat["prediction"] is prediction
    flat["metrics"]["mae"] = 2.0
    flat["train_metrics"]["mae"] = 3.0
    assert result.metrics == {"mae": 1.0}
    assert result.train_metrics == {"mae": 0.5}


def test_backtest_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="share the time axis length"):
        backtest(
            random.PRNGKey(0),
            rw_model_factory,
            jnp.zeros((20, 1)),
            jnp.zeros((18, 0)),
            forecast_fn=_never_called,
        )


def test_backtest_defaults_leave_train_metrics_and_prediction_empty(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_canned_forecast_fn,
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=20,
    )
    assert results
    for r in results:
        assert r.train_metrics == {}
        assert r.prediction is None


def test_backtest_per_window_metrics_hook(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))

    def per_window(t0: int, t1: int, t2: int) -> dict[str, object]:
        return {"mase": make_mase(data[..., t0:t1, :], seasonality=1)}

    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_canned_forecast_fn,
        metrics={"crps": eval_crps},
        per_window_metrics=cast("Any", per_window),
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=20,
    )
    assert results
    for r in results:
        assert set(r.metrics) == {"crps", "mase"}
        assert isinstance(r.metrics["mase"], float)


def test_backtest_eval_train_populates_train_metrics(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=svi_forecast_fn(num_steps=20),
        in_sample_fn=svi_in_sample_fn(num_steps=20),
        metrics={"crps": eval_crps},
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=20,
        eval_train=True,
    )
    assert results
    for r in results:
        assert set(r.train_metrics) == set(r.metrics) == {"crps"}
        assert isinstance(r.train_metrics["crps"], float)


def test_backtest_eval_train_does_not_change_oos_metrics(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))

    def run(*, eval_train: bool) -> list[BacktestResult]:
        return backtest(
            rng_key,
            rw_model_factory,
            data,
            covariates,
            forecast_fn=_canned_forecast_fn,
            in_sample_fn=_canned_in_sample_fn,
            metrics={"crps": eval_crps},
            test_window=4,
            min_train_window=12,
            stride=4,
            num_samples=20,
            eval_train=eval_train,
        )

    without_train = run(eval_train=False)
    with_train = run(eval_train=True)
    assert without_train and len(without_train) == len(with_train)
    for a, b in zip(without_train, with_train, strict=True):
        assert a.metrics == b.metrics


def test_backtest_shared_fit_runs_once_and_is_passed_by_identity(rng_key: Array) -> None:
    data = jnp.arange(12.0).reshape(12, 1)
    covariates = jnp.zeros((12, 0))
    fits: list[dict[str, Array]] = []
    forecast_fits: list[dict[str, Array]] = []
    in_sample_fits: list[dict[str, Array]] = []
    fit_keys: list[Array] = []
    forecast_keys: list[Array] = []
    in_sample_keys: list[Array] = []
    batch_sizes: list[int | None] = []

    def fit_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
    ) -> dict[str, Array]:
        del model, train_covariates
        fit = {"loc": train_data.mean()}
        fits.append(fit)
        fit_keys.append(rng_key)
        return fit

    def forecast_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
        full_covariates: Array,
        num_samples: int,
        *,
        fit: dict[str, Array],
        batch_size: int | None = None,
    ) -> Array:
        del model, train_covariates
        forecast_fits.append(fit)
        forecast_keys.append(rng_key)
        batch_sizes.append(batch_size)
        horizon = full_covariates.shape[-2] - train_data.shape[-2]
        return jnp.full((num_samples, horizon, train_data.shape[-1]), fit["loc"])

    def in_sample_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
        num_samples: int,
        *,
        fit: dict[str, Array],
        batch_size: int | None = None,
    ) -> Array:
        del model, train_covariates
        in_sample_fits.append(fit)
        in_sample_keys.append(rng_key)
        batch_sizes.append(batch_size)
        return jnp.full((num_samples, *train_data.shape), fit["loc"])

    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        fit_fn=fit_fn,
        forecast_fn=forecast_fn,
        in_sample_fn=in_sample_fn,
        test_window=2,
        min_train_window=6,
        stride=2,
        num_samples=4,
        batch_size=7,
        eval_train=True,
    )
    assert len(results) == len(fits) == 3
    assert all(forecast_fit is fit for forecast_fit, fit in zip(forecast_fits, fits, strict=True))
    assert all(
        in_sample_fit is fit for in_sample_fit, fit in zip(in_sample_fits, fits, strict=True)
    )
    expected_forecast_key, expected_in_sample_key = random.split(rng_key)
    expected_fit_key = random.fold_in(rng_key, 2)
    assert all(bool(jnp.array_equal(key, expected_fit_key)) for key in fit_keys)
    assert all(bool(jnp.array_equal(key, expected_forecast_key)) for key in forecast_keys)
    assert all(bool(jnp.array_equal(key, expected_in_sample_key)) for key in in_sample_keys)
    assert batch_sizes == [7, 7] * 3


def _legacy_forecast_never_called(
    rng_key: Array,
    model: object,
    train_data: Array,
    train_covariates: Array,
    full_covariates: Array,
    num_samples: int,
    *,
    batch_size: int | None = None,
) -> Array:
    """A forecast closure without ``fit`` that fails the test if called."""
    pytest.fail("this closure should never have been called")


def _fit_forecast_never_called(
    rng_key: Array,
    model: object,
    train_data: Array,
    train_covariates: Array,
    full_covariates: Array,
    num_samples: int,
    *,
    fit: object,
    batch_size: int | None = None,
) -> Array:
    """A forecast closure that requires ``fit`` and fails the test if called."""
    pytest.fail("this closure should never have been called")


def _legacy_in_sample_never_called(
    rng_key: Array,
    model: object,
    train_data: Array,
    train_covariates: Array,
    num_samples: int,
    *,
    batch_size: int | None = None,
) -> Array:
    """An in-sample closure without ``fit`` that fails the test if called."""
    pytest.fail("this closure should never have been called")


def _fit_in_sample_never_called(
    rng_key: Array,
    model: object,
    train_data: Array,
    train_covariates: Array,
    num_samples: int,
    *,
    fit: object,
    batch_size: int | None = None,
) -> Array:
    """An in-sample closure that requires ``fit`` and fails the test if called."""
    pytest.fail("this closure should never have been called")


@pytest.mark.parametrize(
    ("fit_fn", "forecast_fn", "in_sample_fn", "closure"),
    [
        pytest.param(
            _never_called,
            _legacy_forecast_never_called,
            _fit_in_sample_never_called,
            "forecast_fn",
            id="fit_fn-legacy-forecast",
        ),
        pytest.param(
            _never_called,
            _fit_forecast_never_called,
            _legacy_in_sample_never_called,
            "in_sample_fn",
            id="fit_fn-legacy-in-sample",
        ),
        pytest.param(
            None,
            _legacy_forecast_never_called,
            _fit_in_sample_never_called,
            "in_sample_fn",
            id="no-fit_fn-fit-in-sample",
        ),
    ],
)
def test_backtest_rejects_a_closure_of_the_other_fit_mode_before_any_fit(
    rng_key: Array, fit_fn: Any, forecast_fn: Any, in_sample_fn: Any, closure: str
) -> None:
    with pytest.raises(TypeError, match=f"{closure} cannot take the arguments backtest passes"):
        backtest(
            rng_key,
            rw_model_factory,
            jnp.arange(4.0).reshape(4, 1),
            jnp.zeros((4, 0)),
            fit_fn=fit_fn,
            forecast_fn=forecast_fn,
            in_sample_fn=in_sample_fn,
            eval_train=True,
            test_window=2,
            min_train_window=2,
            num_samples=4,
        )


def test_backtest_shared_fit_without_train_evaluation_ignores_in_sample_fn(
    rng_key: Array,
) -> None:
    fit_calls = {"count": 0}

    def fit_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
    ) -> dict[str, Array]:
        del rng_key, model, train_covariates
        fit_calls["count"] += 1
        return {"loc": train_data.mean()}

    def forecast_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
        full_covariates: Array,
        num_samples: int,
        *,
        fit: dict[str, Array],
        batch_size: int | None = None,
    ) -> Array:
        del rng_key, model, train_covariates, batch_size
        horizon = full_covariates.shape[-2] - train_data.shape[-2]
        return jnp.full((num_samples, horizon, train_data.shape[-1]), fit["loc"])

    results = backtest(
        rng_key,
        rw_model_factory,
        jnp.arange(12.0).reshape(12, 1),
        jnp.zeros((12, 0)),
        fit_fn=fit_fn,
        forecast_fn=forecast_fn,
        in_sample_fn=_legacy_in_sample_never_called,
        test_window=2,
        min_train_window=6,
        stride=2,
        num_samples=4,
    )
    assert len(results) == fit_calls["count"] == 3
    assert all(result.train_metrics == {} for result in results)


def test_backtest_shared_fit_walltime_includes_fit_fn(rng_key: Array) -> None:
    sleep_seconds = 0.02

    def fit_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
    ) -> dict[str, Array]:
        del rng_key, model, train_covariates
        sleep(sleep_seconds)
        return {"loc": train_data.mean()}

    def forecast_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
        full_covariates: Array,
        num_samples: int,
        *,
        fit: dict[str, Array],
        batch_size: int | None = None,
    ) -> Array:
        del rng_key, model, train_covariates, full_covariates, batch_size
        return jnp.full((num_samples, 2, train_data.shape[-1]), fit["loc"])

    result = backtest(
        rng_key,
        rw_model_factory,
        jnp.arange(4.0).reshape(4, 1),
        jnp.zeros((4, 0)),
        fit_fn=fit_fn,
        forecast_fn=forecast_fn,
        test_window=2,
        min_train_window=2,
        num_samples=4,
    )[0]
    assert result.walltime >= sleep_seconds


def test_backtest_eval_train_key_is_independent_of_forecast_fn_split_keys(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    forecast_keys: list[Array] = []
    in_sample_keys: list[Array] = []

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
        forecast_keys.append(rng_key)
        _, _, key_pred = random.split(rng_key, 3)
        return _canned_forecast_fn(
            key_pred, model, train_data, train_covariates, full_covariates, num_samples
        )

    def in_sample_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
        num_samples: int,
        *,
        batch_size: int | None = None,
    ) -> Array:
        in_sample_keys.append(rng_key)
        return _canned_in_sample_fn(rng_key, model, train_data, train_covariates, num_samples)

    backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=forecast_fn,
        in_sample_fn=in_sample_fn,
        metrics={"crps": eval_crps},
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=20,
        eval_train=True,
    )
    assert forecast_keys and len(forecast_keys) == len(in_sample_keys)
    expected_forecast_key, expected_in_sample_key = random.split(rng_key)
    for forecast_key, in_sample_key in zip(forecast_keys, in_sample_keys, strict=True):
        assert bool(jnp.array_equal(forecast_key, expected_forecast_key))
        assert bool(jnp.array_equal(in_sample_key, expected_in_sample_key))
    derived = [
        expected_forecast_key,
        *(k for n in range(2, 9) for k in random.split(expected_forecast_key, n)),
    ]
    for key in derived:
        assert not bool(jnp.array_equal(expected_in_sample_key, key))
    large_split = random.split(expected_forecast_key, 100_000)
    assert not bool((large_split == expected_in_sample_key).all(axis=-1).any())


def test_backtest_keep_predictions_stores_oos_samples(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_canned_forecast_fn,
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=20,
        keep_predictions=True,
    )
    assert results
    for r in results:
        assert r.prediction is not None
        assert r.prediction.shape == (20, 4, 1)


def test_backtest_keeps_numpy_predictions_from_host_forecast_fn(rng_key: Array) -> None:
    """A ``forecast_fn`` returning NumPy (the backend-free ``device="host"`` result) is kept as is.

    ``BacktestResult.prediction`` is type-checked at construction by the
    jaxtyping import hook, so it must admit the NumPy container the host path
    returns when no CPU backend is initialized.
    """
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))

    def numpy_forecast_fn(*args: object, **kwargs: object) -> np.ndarray:
        return np.asarray(_canned_forecast_fn(*args, **kwargs))  # ty: ignore[invalid-argument-type]

    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=numpy_forecast_fn,
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=20,
        keep_predictions=True,
    )
    assert results
    for r in results:
        assert isinstance(r.prediction, np.ndarray)
        assert r.prediction.shape == (20, 4, 1)


def test_backtest_eval_train_applies_transform_twice_per_window(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    transform_calls = {"count": 0}

    def transform(pred: Array, truth: Array) -> tuple[Array, Array]:
        transform_calls["count"] += 1
        return jnp.exp(pred), jnp.exp(truth)

    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_canned_forecast_fn,
        in_sample_fn=_canned_in_sample_fn,
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=20,
        transform=transform,
        eval_train=True,
    )
    assert len(results) == 3
    assert transform_calls["count"] == 6


def test_backtest_eval_train_requires_in_sample_fn(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    with pytest.raises(ValueError, match="eval_train=True requires in_sample_fn"):
        backtest(
            rng_key,
            rw_model_factory,
            data,
            covariates,
            forecast_fn=_never_called,
            test_window=4,
            min_train_window=12,
            stride=4,
            num_samples=10,
            eval_train=True,
        )


@pytest.mark.parametrize(
    ("num_samples", "metrics", "match"),
    [
        (0, None, "num_samples must be positive"),
        (-3, {"mae": eval_mae}, "num_samples must be positive"),
        (1, None, r"num_samples=1 is too small for the metrics \['crps'\]"),
        (1, {"crps_chunked": partial(eval_crps, batch_size=2)}, "num_samples=1 is too small"),
    ],
)
def test_backtest_rejects_too_few_samples_before_any_fit(
    rng_key: Array,
    num_samples: int,
    metrics: dict[str, Any] | None,
    match: str,
) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    with pytest.raises(ValueError, match=match):
        backtest(
            rng_key,
            rw_model_factory,
            data,
            covariates,
            forecast_fn=_never_called,
            in_sample_fn=_never_called,
            metrics=metrics,
            test_window=4,
            min_train_window=12,
            stride=4,
            num_samples=num_samples,
            eval_train=True,
        )


def test_backtest_rejects_bool_data_before_any_fit(rng_key: Array) -> None:
    with pytest.raises(ValueError, match=r"data\.astype\('int32'\)"):
        backtest(
            rng_key,
            _never_model_fn,
            jnp.ones((24, 1), dtype=jnp.bool_),
            jnp.zeros((24, 0)),
            forecast_fn=_never_called,
            test_window=4,
            min_train_window=12,
            stride=4,
        )


def test_backtest_scores_bool_data_through_a_casting_transform(rng_key: Array) -> None:
    results = backtest(
        rng_key,
        rw_model_factory,
        jnp.ones((24, 1), dtype=jnp.bool_),
        jnp.zeros((24, 0)),
        forecast_fn=_canned_forecast_fn,
        metrics={"mae": eval_mae},
        transform=lambda pred, truth: (pred, truth.astype(jnp.float32)),
        test_window=4,
        min_train_window=12,
        stride=4,
    )
    assert len(results) == 3


def test_backtest_accepts_one_sample_without_crps(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_canned_forecast_fn,
        metrics={"mae": eval_mae, "rmse": eval_rmse},
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=1,
    )
    assert results and all(set(r.metrics) == {"mae", "rmse"} for r in results)


def test_backtest_forwards_batch_size_into_both_closures(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    covariates = jnp.zeros((24, 0))
    forecast_calls: list[dict[str, Any]] = []
    in_sample_calls: list[dict[str, Any]] = []

    def in_sample_fn(
        rng_key: Array,
        model: object,
        train_data: Array,
        train_covariates: Array,
        num_samples: int,
        *,
        batch_size: int | None = None,
    ) -> Array:
        in_sample_calls.append({"batch_size": batch_size})
        return _canned_in_sample_fn(
            rng_key, model, train_data, train_covariates, num_samples, batch_size=batch_size
        )

    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        covariates,
        forecast_fn=_spy_closure(forecast_calls),
        in_sample_fn=in_sample_fn,
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=10,
        batch_size=7,
        eval_train=True,
    )
    assert results
    assert forecast_calls and all(call["batch_size"] == 7 for call in forecast_calls)
    assert in_sample_calls and all(call["batch_size"] == 7 for call in in_sample_calls)


def test_iter_windows_expanding() -> None:
    windows = list(
        _iter_windows(
            24,
            window_type="expanding",
            train_window=None,
            min_train_window=12,
            test_window=4,
            min_test_window=1,
            stride=4,
        )
    )
    assert windows == [(0, 12, 16), (0, 16, 20), (0, 20, 24)]


def test_iter_windows_fixed_train_window_rolls() -> None:
    windows = list(
        _iter_windows(
            24,
            window_type="rolling",
            train_window=6,
            min_train_window=1,
            test_window=4,
            min_test_window=1,
            stride=4,
        )
    )
    assert windows == [(0, 6, 10), (4, 10, 14), (8, 14, 18), (12, 18, 22)]
    assert all(t1 - t0 == 6 for t0, t1, _ in windows)


def test_iter_windows_test_window_none_forecasts_to_end() -> None:
    windows = list(
        _iter_windows(
            10,
            window_type="expanding",
            train_window=None,
            min_train_window=8,
            test_window=None,
            min_test_window=1,
            stride=1,
        )
    )
    assert windows == [(0, 8, 10), (0, 9, 10)]
    assert all(t2 == 10 for _, _, t2 in windows)


def test_iter_windows_default_stride_steps_by_one() -> None:
    windows = list(
        _iter_windows(
            8,
            window_type="expanding",
            train_window=None,
            min_train_window=4,
            test_window=2,
            min_test_window=1,
            stride=1,
        )
    )
    assert [t1 for _, t1, _ in windows] == [4, 5, 6]


def test_iter_windows_rolling_requires_train_window() -> None:
    with pytest.raises(ValueError, match="rolling windows require train_window"):
        list(
            _iter_windows(
                24,
                window_type="rolling",
                train_window=None,
                min_train_window=1,
                test_window=4,
                min_test_window=1,
                stride=4,
            )
        )


def test_resolve_window_type_infers_expanding_without_train_window() -> None:
    assert _resolve_window_type(None, None) == "expanding"


def test_resolve_window_type_infers_rolling_from_train_window() -> None:
    assert _resolve_window_type(None, 6) == "rolling"


def test_resolve_window_type_explicit_expanding_passes_through() -> None:
    assert _resolve_window_type("expanding", None) == "expanding"


def test_resolve_window_type_explicit_rolling_passes_through() -> None:
    assert _resolve_window_type("rolling", 6) == "rolling"


def test_resolve_window_type_rolling_requires_train_window() -> None:
    with pytest.raises(ValueError, match="'rolling' requires a fixed train_window"):
        _resolve_window_type("rolling", None)


def test_resolve_window_type_expanding_rejects_train_window() -> None:
    with pytest.raises(ValueError, match="'expanding' is incompatible with train_window"):
        _resolve_window_type("expanding", 6)


def test_expanding_windows_start_at_zero() -> None:
    windows = list(
        _expanding_windows(24, min_train_window=12, test_window=4, min_test_window=1, stride=4)
    )
    assert windows == [(0, 12, 16), (0, 16, 20), (0, 20, 24)]
    assert all(t0 == 0 for t0, _, _ in windows)


def test_expanding_windows_test_window_none_forecasts_to_end() -> None:
    windows = list(
        _expanding_windows(10, min_train_window=8, test_window=None, min_test_window=1, stride=1)
    )
    assert windows == [(0, 8, 10), (0, 9, 10)]
    assert all(t2 == 10 for _, _, t2 in windows)


def test_rolling_windows_have_constant_train_length() -> None:
    windows = list(
        _rolling_windows(24, train_window=6, test_window=4, min_test_window=1, stride=4)
    )
    assert windows == [(0, 6, 10), (4, 10, 14), (8, 14, 18), (12, 18, 22)]
    assert all(t1 - t0 == 6 for t0, t1, _ in windows)


def test_rolling_windows_test_window_none_forecasts_to_end() -> None:
    windows = list(
        _rolling_windows(10, train_window=4, test_window=None, min_test_window=1, stride=1)
    )
    assert windows == [(0, 4, 10), (1, 5, 10), (2, 6, 10), (3, 7, 10), (4, 8, 10), (5, 9, 10)]
    assert all(t2 == 10 for _, _, t2 in windows)
    assert all(t1 - t0 == 4 for t0, t1, _ in windows)


def test_slice_window_returns_train_test_truth() -> None:
    data = jnp.arange(10, dtype=jnp.float32).reshape(10, 1)
    covariates = jnp.arange(20, dtype=jnp.float32).reshape(10, 2)
    train_data, train_covariates, test_covariates, truth = _slice_window(data, covariates, 2, 6, 8)
    assert jnp.array_equal(train_data, data[2:6])
    assert jnp.array_equal(train_covariates, covariates[2:6])
    assert jnp.array_equal(test_covariates, covariates[2:8])
    assert jnp.array_equal(truth, data[6:8])


def _fake_forecast_fn(
    rng_key: Array,
    model: object,
    data: Array,
    covariates: Array,
    test_covariates: Array,
    num_samples: int,
    *,
    batch_size: int | None = None,
) -> Array:
    """Deterministic stand-in forecast for ``_run_window`` unit tests."""
    horizon = test_covariates.shape[-2] - data.shape[-2]
    return jnp.ones((num_samples, horizon, data.shape[-1]))


def test_run_window_builds_result_and_applies_transform() -> None:
    data = jnp.arange(8, dtype=jnp.float32).reshape(8, 1)
    covariates = jnp.zeros((8, 0))
    transform_calls = {"count": 0}

    def transform(pred: Array, truth: Array) -> tuple[Array, Array]:
        transform_calls["count"] += 1
        return 2.0 * pred, 2.0 * truth

    result = _run_window(
        random.PRNGKey(0),
        2,
        6,
        8,
        data=data,
        covariates=covariates,
        model_fn=rw_model_factory,
        shared_model=None,
        forecast_fn=_fake_forecast_fn,
        in_sample_fn=None,
        num_samples=16,
        batch_size=None,
        metrics=DEFAULT_METRICS,
        per_window_metrics=None,
        transform=transform,
        eval_train=False,
        keep_predictions=False,
    )
    assert isinstance(result, BacktestResult)
    assert (result.t0, result.t1, result.t2) == (2, 6, 8)
    assert result.num_samples == 16
    assert set(result.metrics) == {"mae", "rmse", "crps", "coverage"}
    assert result.walltime >= 0.0
    assert result.train_metrics == {}
    assert result.prediction is None
    assert transform_calls["count"] == 1


def _make_result(t0: int, **kwargs: object) -> BacktestResult:
    base: dict[str, Any] = {
        "t0": t0,
        "t1": t0 + 10,
        "t2": t0 + 14,
        "num_samples": 20,
        "walltime": 0.5,
        "metrics": {"crps": 1.0, "mae": 2.0},
        "train_metrics": {"crps": 0.8},
    }
    base.update(kwargs)
    return BacktestResult(**cast("Any", base))


def test_results_to_dataframe_schema_and_row_count() -> None:
    from numpyro_forecast.evaluate import results_to_dataframe

    results = [_make_result(0), _make_result(4)]
    df = results_to_dataframe(results)
    assert len(df) == 2
    assert set(df.columns) == {
        "t0",
        "t1",
        "t2",
        "num_samples",
        "walltime",
        "metric_crps",
        "metric_mae",
        "train_metric_crps",
    }
    assert list(df["t0"]) == [0, 4]
    assert list(df["metric_crps"]) == [1.0, 1.0]
    assert list(df["walltime"]) == [0.5, 0.5]


def test_results_to_dataframe_empty_input() -> None:
    from numpyro_forecast.evaluate import results_to_dataframe

    df = results_to_dataframe([])
    assert len(df) == 0


def test_results_to_dataframe_heterogeneous_metrics() -> None:
    from numpyro_forecast.evaluate import results_to_dataframe

    a = _make_result(0)
    b = _make_result(4, metrics={"crps": 1.0, "mae": 2.0, "mase": 0.9})
    df = results_to_dataframe([a, b])
    assert "metric_mase" in df.columns
    assert df["metric_mase"].isna().tolist() == [True, False]


def test_results_to_dataframe_no_metrics_or_params() -> None:
    from numpyro_forecast.evaluate import results_to_dataframe

    r = _make_result(0, metrics={}, train_metrics={})
    df = results_to_dataframe([r])
    assert set(df.columns) == {
        "t0",
        "t1",
        "t2",
        "num_samples",
        "walltime",
    }


def test_results_to_dataframe_missing_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    from numpyro_forecast.evaluate import results_to_dataframe

    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> object:
        if name == "pandas":
            raise ModuleNotFoundError("No module named 'pandas'", name="pandas")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(ImportError, match=r"dataframes"):
        results_to_dataframe([_make_result(0)])


@pytest.mark.parametrize(
    ("window_type", "reuse_model"),
    [("rolling", True), ("rolling", False), ("expanding", True)],
)
def test_backtest_reuse_model_controls_model_fn_calls(
    rng_key: Array, window_type: str, reuse_model: bool
) -> None:
    """``reuse_model=True`` builds one model for rolling windows; otherwise one per window."""
    duration, train, test, stride = 40, 25, 5, 5
    data = jnp.sin(jnp.linspace(0, 6, duration))[:, None]
    cov = jnp.zeros((duration, 0))
    calls: list[ForecastModel] = []

    def model_fn() -> ForecastModel:
        model = rw_model_factory()
        calls.append(model)
        return model

    results = backtest(
        rng_key,
        model_fn,
        data,
        cov,
        forecast_fn=svi_forecast_fn(num_steps=5),
        train_window=train if window_type == "rolling" else None,
        min_train_window=train,
        test_window=test,
        stride=stride,
        num_samples=10,
        reuse_model=reuse_model,
    )
    shared = reuse_model and window_type == "rolling"
    assert len(calls) == (1 if shared else len(results))
    assert len(results) == (duration - train - test) // stride + 1


_COUNT_POSTERIOR = {"log_rate": jnp.full((50,), jnp.log(3.0))}
"""A fixed posterior for `poisson_model`: the closures below forecast without a fit."""


def _count_forecast_fn(
    rng_key: Array,
    model: ForecastModel,
    train_data: Array,
    train_covariates: Array,
    full_covariates: Array,
    num_samples: int,
    *,
    batch_size: int | None = None,
) -> Array | np.ndarray:
    del train_covariates, num_samples
    return forecast(
        rng_key, model, _COUNT_POSTERIOR, train_data, full_covariates, batch_size=batch_size
    )


def _count_in_sample_fn(
    rng_key: Array,
    model: ForecastModel,
    train_data: Array,
    train_covariates: Array,
    num_samples: int,
    *,
    batch_size: int | None = None,
) -> Array | np.ndarray:
    del train_data, num_samples
    return predict_in_sample(
        rng_key, model, _COUNT_POSTERIOR, train_covariates, batch_size=batch_size
    )


def _to_float(pred: Array, truth: Array) -> tuple[Array, Array]:
    """The manual workaround before #163: cast the count draws and truth to float."""
    return pred.astype(jnp.float32), truth.astype(jnp.float32)


def test_evaluate_forecast_scores_count_model_draws() -> None:
    """The reproduction of #163: the int32 draws of ``predict()`` score like their float cast."""
    data, covariates = poisson_counts(24)
    pred = forecast(random.PRNGKey(1), poisson_model, _COUNT_POSTERIOR, data[:20], covariates)
    truth = data[20:]
    assert jnp.issubdtype(pred.dtype, jnp.integer)
    got = evaluate_forecast(pred, truth)
    expected = evaluate_forecast(*_to_float(jnp.asarray(pred), truth))
    assert got.keys() == expected.keys()
    for name in expected:
        np.testing.assert_allclose(got[name], expected[name], rtol=1e-6)


def test_evaluate_forecast_hands_custom_metrics_floating_arrays() -> None:
    """A custom metric never sees the integer dtype, so it cannot wrap (``|pred - truth|``)."""
    seen: list[tuple[jnp.dtype, jnp.dtype]] = []

    def max_abs_error(pred: Array, truth: Array) -> Array:
        seen.append((pred.dtype, truth.dtype))
        return jnp.abs(pred - truth).max()

    pred = jnp.zeros((5, 3, 1), dtype=jnp.uint8)
    truth = jnp.full((3, 1), 200, dtype=jnp.uint8)
    report = evaluate_forecast(pred, truth, metrics={"max_abs_error": max_abs_error})
    assert seen == [(jnp.result_type(float), jnp.result_type(float))]
    assert report["max_abs_error"] == 200.0


@pytest.mark.parametrize("batch_size", [None, 2], ids=["single_pass", "chunked"])
def test_backtest_scores_count_model_like_its_float_cast(batch_size: int | None) -> None:
    """``backtest()`` over a Poisson model: metrics, train metrics and MASE (#163).

    Before the fix every window raised ``TypeCheckError`` after the first fit.
    The oracle is the same run with a ``transform`` that casts to float, the
    manual workaround; ``keep_predictions`` keeps the draws after
    ``transform``: the integer draws without one, the float cast with it.
    """
    data, covariates = poisson_counts(28)
    metrics = {
        **DEFAULT_METRICS,
        "crps": partial(eval_crps, batch_size=batch_size),
        "coverage": partial(eval_coverage, batch_size=batch_size),
    }

    def per_window(t0: int, t1: int, t2: int) -> dict[str, object]:
        del t2
        return {"mase": make_mase(data[..., t0:t1, :], seasonality=1)}

    def run(transform: Any) -> list[BacktestResult]:
        return backtest(
            random.PRNGKey(2),
            lambda: poisson_model,
            data,
            covariates,
            forecast_fn=_count_forecast_fn,
            in_sample_fn=_count_in_sample_fn,
            metrics=metrics,
            per_window_metrics=cast("Any", per_window),
            transform=transform,
            eval_train=True,
            keep_predictions=True,
            min_train_window=16,
            test_window=4,
            stride=4,
            num_samples=50,
            batch_size=batch_size,
        )

    got, expected = run(None), run(_to_float)
    assert len(got) == len(expected) == 3
    for window, oracle in zip(got, expected, strict=True):
        assert window.prediction is not None
        assert oracle.prediction is not None
        assert jnp.issubdtype(window.prediction.dtype, jnp.integer)
        assert oracle.prediction.dtype == jnp.float32
        np.testing.assert_array_equal(oracle.prediction, window.prediction.astype(jnp.float32))
        assert window.metrics.keys() == {*DEFAULT_METRICS, "mase"}
        for name, value in oracle.metrics.items():
            np.testing.assert_allclose(window.metrics[name], value, rtol=1e-6)
        assert window.train_metrics.keys() == oracle.train_metrics.keys()
        for name, value in oracle.train_metrics.items():
            np.testing.assert_allclose(window.train_metrics[name], value, rtol=1e-6)


def test_backtest_scores_host_offloaded_count_draws() -> None:
    """Count draws returned in host memory (``device="host"``) score like device ones."""
    data, covariates = poisson_counts(24)

    def host_forecast_fn(*args: Any, **kwargs: Any) -> Array | np.ndarray:
        return commit_host(jnp.asarray(_count_forecast_fn(*args, **kwargs)), "pinned")

    def run(forecast_fn: ForecastFn) -> list[BacktestResult]:
        return backtest(
            random.PRNGKey(3),
            lambda: poisson_model,
            data,
            covariates,
            forecast_fn=forecast_fn,
            min_train_window=16,
            test_window=4,
            stride=4,
            num_samples=50,
        )

    host, device = run(host_forecast_fn), run(_count_forecast_fn)
    assert len(host) == len(device) == 2
    for h, d in zip(host, device, strict=True):
        for name in d.metrics:
            np.testing.assert_allclose(h.metrics[name], d.metrics[name], rtol=1e-6)


def _by_operand(x: Array, kind: str) -> Array | np.ndarray:
    """Pass ``x`` as a jax array, a NumPy array or a host-committed jax array."""
    if kind == "numpy":
        return np.asarray(x)
    return _host(x) if kind == "host" else x


@pytest.mark.parametrize("by", [-2, (-1, -3)], ids=["step", "obs_and_series"])
@pytest.mark.parametrize("kind", ["jax", "numpy", "host"])
@pytest.mark.parametrize("metric", [eval_crps, eval_coverage])
def test_chunked_metric_with_by_matches_the_single_pass(
    metric: Callable[..., Array], kind: str, by: int | tuple[int, ...]
) -> None:
    pred = random.normal(random.PRNGKey(0), (200, 3, 4, 2))
    truth = random.normal(random.PRNGKey(1), (3, 4, 2))
    chunked = metric(_by_operand(pred, kind), _by_operand(truth, kind), by=by, batch_size=5)
    np.testing.assert_allclose(chunked, metric(pred, truth, by=by), rtol=1e-6)


def test_evaluate_forecast_rejects_a_metric_called_with_by() -> None:
    pred = random.normal(random.PRNGKey(0), (50, 4, 1))
    truth = jnp.zeros((4, 1))
    with pytest.raises(ValueError, match="'crps_by_step'"):
        evaluate_forecast(pred, truth, metrics={"crps_by_step": partial(eval_crps, by=-2)})


@pytest.mark.parametrize(
    "metrics",
    [
        {"crps_by_step": partial(eval_crps, by=-2)},
        {"pinball_by_series": partial(eval_pinball, quantile=0.3, by=-1)},
    ],
    ids=["crps_by_step", "pinball_by_series"],
)
def test_backtest_rejects_a_metric_called_with_by_before_any_fit(
    rng_key: Array, metrics: dict[str, Metric]
) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    (name,) = metrics
    with pytest.raises(ValueError, match=rf"'{name}'.*\bby\b.*not a Metric"):
        backtest(
            rng_key,
            _never_model_fn,
            data,
            jnp.zeros((24, 0)),
            forecast_fn=_never_called,
            in_sample_fn=_never_called,
            metrics=metrics,
            train_window=12,
            test_window=4,
            stride=4,
            eval_train=True,
        )


def test_backtest_scores_a_metric_that_binds_by_none(rng_key: Array) -> None:
    data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)
    results = backtest(
        rng_key,
        rw_model_factory,
        data,
        jnp.zeros((24, 0)),
        forecast_fn=_canned_forecast_fn,
        metrics={"crps": partial(eval_crps, by=None)},
        test_window=4,
        min_train_window=12,
        stride=4,
    )
    assert len(results) == 3
    assert all(np.isfinite(r.metrics["crps"]) for r in results)


_DENSITY_DURATION, _DENSITY_TRAIN, _DENSITY_TEST, _DENSITY_SAMPLES = 26, 20, 3, 16
_DENSITY_WINDOWS = 2
_DENSITY_SERIES = 2
_DENSITY_FIELDS = ("log_density", "log_density_ess")
_DENSITY_SEED = 42
_DENSITY_CASES = pytest.mark.parametrize(
    ("fixture", "data_shape"),
    [
        ("scored", (_DENSITY_DURATION, 1)),
        ("scored_panel", (_DENSITY_SERIES, _DENSITY_DURATION, 2)),
    ],
    ids=["univariate", "panel"],
)


def panel_model(covariates: Array, data: Array | None = None) -> None:
    """Constant-mean series under a series plate at ``dim=-3``, with two columns each."""
    h = Horizon.from_data(covariates, data)
    with numpyro.plate("series", _DENSITY_SERIES, dim=-3):
        bias = numpyro.sample("bias", dist.Normal(0.0, 10.0))
    predict(h, dist.Normal(0.0, 1.0), jnp.broadcast_to(bias, (_DENSITY_SERIES, h.duration, 2)))


def no_site_model(covariates: Array, data: Array | None = None) -> None:
    """A model whose ``forecast`` site has no ``obs_future`` sample site behind it."""
    h = Horizon.from_data(covariates, data)
    bias = jnp.asarray(numpyro.sample("bias", dist.Normal(0.0, 10.0)))
    with numpyro.plate("time", h.t_obs, dim=-2):
        numpyro.sample("obs", dist.Normal(bias, 1.0), obs=data)
    if h.future:
        numpyro.deterministic("forecast", jnp.broadcast_to(bias, (h.future, 1)))


def covariate_model(covariates: Array, data: Array | None = None) -> None:
    """A regression on one covariate with unit noise: the mean of a step is its covariate."""
    h = Horizon.from_data(covariates, data)
    beta = jnp.asarray(numpyro.sample("beta", dist.Normal(0.0, 1.0)))
    predict(h, dist.Normal(0.0, 1.0), beta * covariates)


def _covariate_delta_guide(covariates: Array, data: Array | None = None) -> None:
    """A point mass of ``beta`` at two, so the forecast density of ``covariate_model`` is known."""
    numpyro.sample("beta", dist.Delta(jnp.asarray(numpyro.param("loc", 2.0))))


def _rw_delta_guide(covariates: Array, data: Array | None = None) -> None:
    """A point mass for every latent site of ``rw_model``: only the future path is random."""
    duration = covariates.shape[-2]
    numpyro.sample("drift_scale", dist.Delta(jnp.asarray(numpyro.param("drift_scale_loc", 1.0))))
    numpyro.sample("sigma", dist.Delta(jnp.asarray(numpyro.param("sigma_loc", 1.0))))
    with numpyro.plate("time", duration, dim=-2):
        numpyro.sample("drift", dist.Delta(jnp.zeros((duration, 1))))


def _density_series(shape: tuple[int, ...] = (_DENSITY_DURATION, 1)) -> tuple[Array, Array]:
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), shape), axis=-2)
    return data, jnp.zeros((_DENSITY_DURATION, 0))


def _density_fit(calls: list[int]) -> FitFn:
    """Build a ``fit_fn`` that returns prior draws: no test here checks the quality of a fit."""

    def fit_fn(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        calls.append(train_data.shape[-2])
        draws = Predictive(model, num_samples=_DENSITY_SAMPLES, parallel=True)(
            rng_key, train_covariates
        )
        return {name: value for name, value in draws.items() if name != Site.OBS}

    return fit_fn


def _density_forecast_fn(
    rng_key: Array,
    model: ForecastModel,
    train_data: Array,
    train_covariates: Array,
    full_covariates: Array,
    num_samples: int,
    *,
    fit: dict[str, Array],
    batch_size: int | None = None,
) -> Array | np.ndarray:
    return forecast(rng_key, model, fit, train_data, full_covariates, batch_size=batch_size)


def _density_backtest(
    rng_key: Array,
    model: ForecastModel = rw_model,
    data_shape: tuple[int, ...] = (_DENSITY_DURATION, 1),
    *,
    calls: list[int] | None = None,
    **kwargs: Any,
) -> list[BacktestResult]:
    data, covariates = _density_series(data_shape)
    return backtest(
        rng_key,
        lambda: model,
        data,
        covariates,
        fit_fn=_density_fit([] if calls is None else calls),
        forecast_fn=_density_forecast_fn,
        train_window=_DENSITY_TRAIN,
        test_window=_DENSITY_TEST,
        stride=_DENSITY_TEST,
        num_samples=_DENSITY_SAMPLES,
        **kwargs,
    )


def _density_vectorized(
    rng_key: Array,
    model: ForecastModel = rw_model,
    data_shape: tuple[int, ...] = (_DENSITY_DURATION, 1),
    **kwargs: Any,
) -> Any:
    data, covariates = _density_series(data_shape)
    return backtest_vectorized(
        rng_key,
        lambda: model,
        data,
        covariates,
        train_window=_DENSITY_TRAIN,
        test_window=_DENSITY_TEST,
        stride=_DENSITY_TEST,
        guide=kwargs.pop("guide", None) or AutoNormal(model),
        num_steps=20,
        num_samples=_DENSITY_SAMPLES,
        **kwargs,
    )


def _density_fields(result: Any) -> tuple[np.ndarray, np.ndarray]:
    assert result.log_density is not None
    assert result.log_density_ess is not None
    return np.asarray(result.log_density), np.asarray(result.log_density_ess)


def _assert_same_fields(got: Any, expected: Any, skip: tuple[str, ...]) -> None:
    got_fields, expected_fields = got.to_dict(), expected.to_dict()
    assert got_fields.keys() == expected_fields.keys()
    for name in got_fields.keys() - set(skip):
        jax.tree.map(np.testing.assert_array_equal, got_fields[name], expected_fields[name])


_PSIS_PRIOR_SCALE = 10.0
_PSIS_CENTER_SCALE = 0.1
_PSIS_BLOCK = 8
_PSIS_ALWAYS_KEEP: dict[str, Any] = {"k_threshold": math.inf, "min_ess_fraction": 0.0}


def _psis_series(duration: int, seed: int = 0) -> Array:
    """Return an AR(1) series with coefficient 0.8 and unit noise, shaped ``(duration, 1)``."""
    noise = np.random.default_rng(seed).normal(size=duration)
    values = np.zeros(duration)
    for t in range(1, duration):
        values[t] = 0.8 * values[t - 1] + noise[t]
    return jnp.asarray(values[:, None], jnp.float32)


def _psis_noise(duration: int, seed: int = 0) -> Array:
    """Return independent standard normal values, shaped ``(duration, 1)``."""
    return jnp.asarray(np.random.default_rng(seed).normal(size=(duration, 1)), jnp.float32)


def mean_model(covariates: Array, data: Array | None = None) -> None:
    """A normal mean with unit noise and a deterministic site; its posterior is conjugate."""
    h = Horizon.from_data(covariates, data)
    mu = jnp.asarray(numpyro.sample("mu", dist.Normal(0.0, _PSIS_PRIOR_SCALE)))
    level = numpyro.deterministic("level", mu + jnp.zeros((h.duration, 1)))
    predict(h, dist.Normal(0.0, 1.0), jnp.asarray(level))


def improper_prior_model(covariates: Array, data: Array | None = None) -> None:
    """A normal mean with unit noise and an improper flat prior."""
    h = Horizon.from_data(covariates, data)
    mu = jnp.asarray(numpyro.sample("mu", dist.ImproperUniform(dist.constraints.real, (), ())))
    predict(h, dist.Normal(0.0, 1.0), mu + jnp.zeros((h.duration, 1)))


def ar1_model(covariates: Array, data: Array | None = None) -> None:
    """An AR(1) through `ssoe()` that reads the series from the covariates."""
    h = Horizon.from_data(covariates, data)
    phi = jnp.asarray(numpyro.sample("phi", dist.Uniform(-1.0, 1.0)))
    sigma = jnp.asarray(numpyro.sample("sigma", dist.HalfNormal(1.0)))
    r = ssoe(
        h,
        "eps",
        covariates[: h.t_obs],
        jnp.zeros((1,)),
        lambda carry, _: phi * carry,
        lambda carry, y_t, eps_t, _: y_t,
        dist.Normal(0.0, sigma),
    )
    numpyro.sample("obs", dist.Normal(r.mu, sigma), obs=h.data)


def centered_prior_model(covariates: Array, data: Array | None = None) -> None:
    """A normal mean whose prior is centered on the mean of the training window."""
    mu = numpyro.sample("mu", dist.Normal(covariates.mean(), _PSIS_CENTER_SCALE))
    numpyro.sample("obs", dist.Normal(mu, 1.0), obs=data)


def masked_model(covariates: Array, data: Array | None = None) -> None:
    """A normal mean; an observation counts only where the covariate is positive."""
    mu = numpyro.sample("mu", dist.Normal(0.0, _PSIS_PRIOR_SCALE))
    numpyro.sample("obs", dist.Normal(mu, 1.0).mask(covariates > 0), obs=data)


def block_model(covariates: Array, data: Array | None = None) -> None:
    """One effect per block of ``_PSIS_BLOCK`` steps, so the latent grows with the window."""
    duration = covariates.shape[-2]
    prior = dist.Normal(0.0, 1.0).expand([-(-duration // _PSIS_BLOCK)]).to_event(1)
    effect = jnp.asarray(numpyro.sample("effect", prior))
    numpyro.sample(
        "obs", dist.Normal(jnp.repeat(effect, _PSIS_BLOCK)[:duration, None], 1.0), obs=data
    )


def _psis_mean_fit(
    num_draws: int, calls: list[int] | None = None, prior_scale: float = _PSIS_PRIOR_SCALE
) -> FitFn:
    """Build a ``fit_fn`` that draws the exact posterior of ``mu`` under a zero-mean prior."""

    def fit(
        rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
    ) -> dict[str, Array]:
        if calls is not None:
            calls.append(train_data.shape[-2])
        precision = 1.0 / prior_scale**2 + train_data.shape[-2]
        loc = train_data.sum() / precision
        return {"mu": loc + random.normal(rng_key, (num_draws,)) / jnp.sqrt(precision)}

    return fit


def _normal_log_prob(value: np.ndarray, loc: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return -0.5 * ((value - loc) / scale) ** 2 - np.log(scale) - 0.5 * math.log(2 * math.pi)


def _ar1_new_terms(
    series: Array, phi: np.ndarray, sigma: np.ndarray, t1: int, t2: int
) -> np.ndarray:
    """Chain-rule sum of ``log p(y_t | y_{t-1})`` over ``t1 <= t < t2``, per draw, in float64."""
    y = np.asarray(series, np.float64)[:, 0]
    loc = phi[:, None] * y[None, t1 - 1 : t2 - 1]
    return _normal_log_prob(y[None, t1:t2], loc, sigma[:, None]).sum(-1)


class TestBacktestTruth:
    """The ``truth`` field of `backtest()`."""

    @pytest.mark.parametrize("with_transform", [False, True], ids=["plain", "transform"])
    def test_is_the_scored_truth_of_each_window(
        self, rng_key: Array, with_transform: bool
    ) -> None:
        """``truth`` holds the window's truth after ``transform``, only with kept predictions."""
        data = jnp.cumsum(0.1 * random.normal(rng_key, (24, 1)), axis=-2)

        def transform(pred: Array, truth: Array) -> tuple[Array, Array]:
            return jnp.exp(pred), jnp.exp(truth)

        def run(keep_predictions: bool) -> list[BacktestResult]:
            return backtest(
                rng_key,
                rw_model_factory,
                data,
                jnp.zeros((24, 0)),
                forecast_fn=_canned_forecast_fn,
                transform=transform if with_transform else None,
                test_window=4,
                min_train_window=12,
                stride=4,
                num_samples=20,
                keep_predictions=keep_predictions,
            )

        kept = run(keep_predictions=True)
        assert len(kept) == 3
        for r in kept:
            expected = data[r.t1 : r.t2]
            assert r.truth is not None
            np.testing.assert_array_equal(
                r.truth, jnp.exp(expected) if with_transform else expected
            )
            assert r.to_dict()["truth"] is r.truth
        assert all(r.truth is None and r.prediction is None for r in run(keep_predictions=False))


class TestBacktestLogDensity:
    """`backtest()` with ``log_density=True``."""

    @pytest.fixture(scope="class")
    @classmethod
    def scored(cls) -> list[BacktestResult]:
        return _density_backtest(
            random.PRNGKey(_DENSITY_SEED), keep_predictions=True, log_density=True
        )

    @pytest.fixture(scope="class")
    @classmethod
    def scored_panel(cls) -> list[BacktestResult]:
        return _density_backtest(
            random.PRNGKey(_DENSITY_SEED),
            panel_model,
            (_DENSITY_SERIES, _DENSITY_DURATION, 2),
            log_density=True,
        )

    def test_without_fit_fn_raises_before_any_forecast(self, rng_key: Array) -> None:
        data, covariates = _density_series()
        calls: list[int] = []

        def forecast_fn(*args: object, batch_size: int | None = None) -> Array:
            calls.append(1)
            return jnp.zeros((_DENSITY_SAMPLES, _DENSITY_TEST, 1))

        with pytest.raises(ValueError, match="log_density=True requires fit_fn"):
            backtest(
                rng_key,
                lambda: rw_model,
                data,
                covariates,
                forecast_fn=forecast_fn,
                train_window=_DENSITY_TRAIN,
                test_window=_DENSITY_TEST,
                num_samples=_DENSITY_SAMPLES,
                log_density=True,
            )
        assert calls == []

    def test_fit_that_is_not_a_mapping_raises_before_the_forecast(
        self,
        rng_key: Array,
    ) -> None:
        data, covariates = _density_series()
        calls: list[int] = []

        def forecast_fn(*args: object, fit: object, batch_size: int | None = None) -> Array:
            calls.append(1)
            return jnp.zeros((_DENSITY_SAMPLES, _DENSITY_TEST, 1))

        with pytest.raises(TypeError, match=r"fit_fn must return a mapping.*it returned a list"):
            backtest(
                rng_key,
                lambda: rw_model,
                data,
                covariates,
                fit_fn=lambda *args: [jnp.zeros(_DENSITY_SAMPLES)],
                forecast_fn=forecast_fn,
                train_window=_DENSITY_TRAIN,
                test_window=_DENSITY_TEST,
                num_samples=_DENSITY_SAMPLES,
                log_density=True,
            )
        assert calls == []

    def test_changes_no_other_field(self, scored: list[BacktestResult]) -> None:
        """The draws, the metrics and the truth do not depend on ``log_density``."""
        plain = _density_backtest(random.PRNGKey(_DENSITY_SEED), keep_predictions=True)
        assert len(plain) == len(scored) == _DENSITY_WINDOWS
        for plain_window, scored_window in zip(plain, scored, strict=True):
            _assert_same_fields(scored_window, plain_window, skip=("walltime", *_DENSITY_FIELDS))
            assert plain_window.log_density is None
            assert plain_window.log_density_ess is None
            assert scored_window.log_density is not None

    def test_key_is_the_third_fold_of_the_base_key(self, scored: list[BacktestResult]) -> None:
        """The stored fields equal the reduction of a hand-made pass with ``fold_in(key, 3)``."""
        rng_key = random.PRNGKey(_DENSITY_SEED)
        data, covariates = _density_series()
        result = scored[0]
        train_data, truth = (
            data[:_DENSITY_TRAIN],
            data[_DENSITY_TRAIN : _DENSITY_TRAIN + _DENSITY_TEST],
        )
        posterior = _density_fit([])(
            random.fold_in(rng_key, 2), rw_model, train_data, covariates[:_DENSITY_TRAIN]
        )
        expected, expected_ess = log_predictive_density(
            jnp.asarray(
                forecast_log_density(
                    random.fold_in(rng_key, 3),
                    rw_model,
                    posterior,
                    train_data,
                    covariates[: _DENSITY_TRAIN + _DENSITY_TEST],
                    truth,
                )
            )
        )
        density, ess = _density_fields(result)
        np.testing.assert_allclose(density, expected, rtol=1e-6)
        np.testing.assert_allclose(ess, expected_ess, rtol=1e-6)
        other, _ = log_predictive_density(
            jnp.asarray(
                forecast_log_density(
                    random.fold_in(rng_key, 2),
                    rw_model,
                    posterior,
                    train_data,
                    covariates[: _DENSITY_TRAIN + _DENSITY_TEST],
                    truth,
                )
            )
        )
        assert not np.allclose(density, other, rtol=1e-6)

    def test_unscorable_model_fails_before_the_first_fit(self, rng_key: Array) -> None:
        calls: list[int] = []
        with pytest.raises(ValueError, match=r"no sample site 'obs_future'"):
            _density_backtest(rng_key, no_site_model, calls=calls, log_density=True)
        assert calls == []
        assert len(_density_backtest(rng_key, no_site_model, calls=calls)) == _DENSITY_WINDOWS
        assert calls == [_DENSITY_TRAIN] * _DENSITY_WINDOWS

    @_DENSITY_CASES
    def test_fields_have_the_shape_of_the_test_window(
        self, request: pytest.FixtureRequest, fixture: str, data_shape: tuple[int, ...]
    ) -> None:
        cell_shape = (*data_shape[:-2], _DENSITY_TEST, data_shape[-1])
        results = request.getfixturevalue(fixture)
        assert len(results) == _DENSITY_WINDOWS
        for result in results:
            assert result.truth is not None
            density, ess = _density_fields(result)
            assert density.shape == ess.shape == result.truth.shape == cell_shape
            assert np.all(np.isfinite(density))
            assert np.all((ess > 0) & (ess <= _DENSITY_SAMPLES))

    def test_transform_changes_the_truth_and_not_the_density(
        self, scored: list[BacktestResult]
    ) -> None:
        data, _ = _density_series()
        doubled = _density_backtest(
            random.PRNGKey(_DENSITY_SEED), log_density=True, transform=lambda p, t: (2 * p, 2 * t)
        )
        for plain_window, doubled_window in zip(scored, doubled, strict=True):
            truth = data[plain_window.t1 : plain_window.t2]
            assert doubled_window.prediction is None
            np.testing.assert_array_equal(plain_window.truth, truth)
            np.testing.assert_array_equal(doubled_window.truth, 2 * truth)
            np.testing.assert_array_equal(doubled_window.log_density, plain_window.log_density)
            np.testing.assert_array_equal(
                doubled_window.log_density_ess, plain_window.log_density_ess
            )


class TestBacktestVectorizedLogDensity:
    """`backtest_vectorized()` with ``log_density=True``."""

    @pytest.fixture(scope="class")
    @classmethod
    def scored(cls) -> Any:
        return _density_vectorized(
            random.PRNGKey(_DENSITY_SEED), keep_predictions=True, log_density=True
        )

    @pytest.fixture(scope="class")
    @classmethod
    def scored_panel(cls) -> Any:
        return _density_vectorized(
            random.PRNGKey(_DENSITY_SEED),
            panel_model,
            (_DENSITY_SERIES, _DENSITY_DURATION, 2),
            log_density=True,
        )

    @_DENSITY_CASES
    def test_fields_have_the_shape_of_the_test_window(
        self, request: pytest.FixtureRequest, fixture: str, data_shape: tuple[int, ...]
    ) -> None:
        cell_shape = (*data_shape[:-2], _DENSITY_TEST, data_shape[-1])
        data, _ = _density_series(data_shape)
        vectorized = request.getfixturevalue(fixture)
        starts = [_DENSITY_TRAIN + w * _DENSITY_TEST for w in range(_DENSITY_WINDOWS)]
        np.testing.assert_array_equal(
            vectorized.truth, np.stack([data[..., t1 : t1 + _DENSITY_TEST, :] for t1 in starts])
        )
        for value in (vectorized.log_density, vectorized.log_density_ess):
            assert value.shape == (_DENSITY_WINDOWS, *cell_shape)
        assert np.all(np.isfinite(vectorized.log_density))
        assert np.all(
            (vectorized.log_density_ess > 0) & (vectorized.log_density_ess <= _DENSITY_SAMPLES)
        )

    def test_changes_no_other_field(self, scored: Any) -> None:
        plain = _density_vectorized(random.PRNGKey(_DENSITY_SEED), keep_predictions=True)
        _assert_same_fields(scored, plain, skip=_DENSITY_FIELDS)
        assert plain.log_density is None
        assert plain.log_density_ess is None

    def test_density_is_the_closed_form_of_each_window(self) -> None:
        """Overlapping windows: each one is scored on its own truth and covariates."""
        num_samples = 8
        data = random.normal(random.PRNGKey(0), (_DENSITY_DURATION, 1))
        covariates = random.normal(random.PRNGKey(1), (_DENSITY_DURATION, 1))
        result = backtest_vectorized(
            random.PRNGKey(0),
            lambda: covariate_model,
            data,
            covariates,
            train_window=_DENSITY_TRAIN,
            test_window=_DENSITY_TEST,
            stride=2,
            guide=_covariate_delta_guide,
            num_steps=0,
            num_samples=num_samples,
            log_density=True,
        )
        assert result.predictions is None
        assert result.truth is not None
        assert result.t1.tolist() == [_DENSITY_TRAIN, _DENSITY_TRAIN + 2]
        density, ess = _density_fields(result)
        for window, t1 in enumerate(result.t1.tolist()):
            test = slice(t1, t1 + _DENSITY_TEST)
            np.testing.assert_array_equal(result.truth[window], data[test])
            expected = dist.Normal(2.0 * covariates[test], 1.0).log_prob(data[test])
            np.testing.assert_allclose(density[window], expected, rtol=1e-5)
        np.testing.assert_allclose(ess, num_samples, rtol=1e-5)

    def test_each_window_draws_its_own_future_path(self) -> None:
        """On constant data with fixed latents, only its key tells one window from the next."""
        result = backtest_vectorized(
            random.PRNGKey(0),
            lambda: rw_model,
            jnp.zeros((_DENSITY_DURATION, 1)),
            jnp.zeros((_DENSITY_DURATION, 0)),
            train_window=_DENSITY_TRAIN,
            test_window=_DENSITY_TEST,
            stride=_DENSITY_TEST,
            guide=_rw_delta_guide,
            num_steps=0,
            num_samples=8,
            log_density=True,
        )
        density, _ = _density_fields(result)
        assert density.shape == (_DENSITY_WINDOWS, _DENSITY_TEST, 1)
        assert not np.allclose(density[0], density[1])

    def test_unscorable_model_fails_before_the_fit(self, rng_key: Array) -> None:
        """The same model runs without ``log_density``, and then stores no density and no truth."""
        calls: list[int] = []

        def guide(covariates: Array, data: Array | None = None) -> None:
            calls.append(1)
            numpyro.sample("bias", dist.Normal(jnp.asarray(numpyro.param("loc", 0.0)), 1.0))

        with pytest.raises(ValueError, match=r"no sample site 'obs_future'"):
            _density_vectorized(rng_key, no_site_model, guide=guide, log_density=True)
        assert calls == []
        plain = _density_vectorized(rng_key, no_site_model, guide=guide)
        assert plain.log_density is None
        assert plain.truth is None
        assert calls


class TestWindowLogJoint:
    """`_window_log_joint()`: the log joint density of a training window per draw."""

    def test_difference_is_the_chain_rule_sum_of_an_ar1(self) -> None:
        series = _psis_series(60)
        phi = np.linspace(-0.5, 0.95, 30)
        sigma = np.linspace(0.6, 1.6, 30)
        draws = {"phi": jnp.asarray(phi, jnp.float32), "sigma": jnp.asarray(sigma, jnp.float32)}
        log_joint_terms = _compile_log_joint_terms(ar1_model)

        before = _window_log_joint(log_joint_terms, draws, series[:40], series[:40])
        after = _window_log_joint(log_joint_terms, draws, series[:60], series[:60])

        assert before.dtype == np.float64
        assert before.shape == (30,)
        expected = _ar1_new_terms(series, phi.astype(np.float32), sigma.astype(np.float32), 40, 60)
        np.testing.assert_allclose(after - before, expected, rtol=1e-4, atol=1e-3)

    def test_one_new_row_keeps_its_digits_on_a_large_window(self) -> None:
        """A float32 sum over 100,000 rows loses the term of the new row (error 0.02)."""
        series = _psis_noise(100_001)
        mu = np.linspace(-0.01, 0.01, 50)
        draws = {"mu": jnp.asarray(mu, jnp.float32)}
        log_joint_terms = _compile_log_joint_terms(mean_model)

        before = _window_log_joint(log_joint_terms, draws, jnp.zeros((100_000, 0)), series[:-1])
        after = _window_log_joint(log_joint_terms, draws, jnp.zeros((100_001, 0)), series)

        new_row = np.asarray(series[-1], np.float64)
        expected = _normal_log_prob(new_row, mu.astype(np.float32), np.ones(50))
        np.testing.assert_allclose(after - before, expected, atol=1e-4)


class TestPsisWeights:
    """`_psis_weights()`: Pareto smoothed importance weights."""

    def test_short_tail_gives_normalized_weights_and_a_small_k(self) -> None:
        log_ratio = np.random.default_rng(0).normal(0.0, 0.1, 400)
        weights, pareto_k, ess = _psis_weights(log_ratio)
        assert weights.shape == (400,)
        np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-12)
        np.testing.assert_allclose(ess, 1.0 / np.sum(weights**2), rtol=1e-12)
        assert math.isfinite(pareto_k)
        assert pareto_k < 0.7
        assert 300 < ess <= 400

    def test_weights_grow_with_the_log_ratio(self) -> None:
        log_ratio = np.random.default_rng(1).normal(0.0, 1.0, 400)
        weights = _psis_weights(log_ratio).weights
        assert np.all(np.diff(weights[np.argsort(log_ratio)]) >= 0)
        assert weights[np.argmax(log_ratio)] > 10 * weights[np.argmin(log_ratio)]

    @pytest.mark.filterwarnings("error::RuntimeWarning", "ignore::UserWarning")
    @pytest.mark.parametrize(
        "log_ratio",
        [np.full(400, 1.5), np.random.default_rng(0).normal(0.0, 0.1, 20)],
        ids=["constant", "20_draws"],
    )
    def test_k_is_nan_where_the_tail_has_no_fit(self, log_ratio: np.ndarray) -> None:
        """The floating-point warnings of ``psislw`` do not reach the caller."""
        assert math.isnan(_psis_weights(log_ratio).pareto_k)


class TestSystematicResample:
    """`_systematic_resample()`: sorted indices with the share of each draw."""

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_takes_each_draw_floor_or_ceil_times(self, seed: int) -> None:
        num_draws = 50
        weights = np.random.default_rng(seed).dirichlet(np.full(num_draws, 0.5))
        index = _systematic_resample(random.PRNGKey(seed), weights)
        assert index.shape == (num_draws,)
        assert np.all(np.diff(index) >= 0)
        counts = np.bincount(index, minlength=num_draws)
        assert counts.max() > 1
        assert np.all(counts >= np.floor(num_draws * weights))
        assert np.all(counts <= np.ceil(num_draws * weights))

    @pytest.mark.parametrize("num_draws", [7, 400])
    def test_equal_weights_keep_every_draw_once(self, num_draws: int) -> None:
        index = _systematic_resample(random.PRNGKey(0), np.full(num_draws, 1.0 / num_draws))
        np.testing.assert_array_equal(index, np.arange(num_draws))

    def test_two_keys_give_different_indices(self) -> None:
        weights = np.random.default_rng(0).dirichlet(np.full(50, 0.5))
        first, second = (_systematic_resample(random.PRNGKey(seed), weights) for seed in (0, 1))
        assert np.any(first != second)


class TestPsisFit:
    """`make_psis_fit()` and the `_PsisFit` that it returns."""

    def test_resampled_draws_follow_the_new_likelihood(self) -> None:
        """The weights grow with the log ratio: this pins the sign passed to ``psislw``.

        The window of 60 rows follows a kept window of 50 rows, and its weights still
        compare with the window of the fit (40 rows), not with the last window.
        """
        series = _psis_series(60)
        phi = np.linspace(0.0, 0.95, 200).astype(np.float32)
        sigma = np.ones(200, np.float32)
        history: list[PsisRecord] = []

        def fixed_fit(*args: object) -> dict[str, Array]:
            return {"phi": jnp.asarray(phi), "sigma": jnp.asarray(sigma)}

        fit = make_psis_fit(fixed_fit, history=history, **_PSIS_ALWAYS_KEEP)
        key = random.PRNGKey(0)
        first = fit(key, ar1_model, series[:40], series[:40])
        fit(key, ar1_model, series[:50], series[:50])
        second = fit(key, ar1_model, series[:60], series[:60])

        np.testing.assert_array_equal(first["phi"], phi)
        assert [refit for _, _, refit in history] == [True, False, False]
        log_ratio = _ar1_new_terms(series, phi, sigma, 40, 60)
        weights = np.exp(log_ratio - log_ratio.max())
        wrong = np.exp(log_ratio.min() - log_ratio)
        last_window = _ar1_new_terms(series, phi, sigma, 50, 60)
        from_last_window = np.exp(last_window - last_window.max())
        expected = float(np.sum(weights * phi) / weights.sum())
        wrong_sign = float(np.sum(wrong * phi) / wrong.sum())
        wrong_reference = float(np.sum(from_last_window * phi) / from_last_window.sum())
        assert abs(expected - wrong_sign) > 0.3
        assert abs(expected - wrong_reference) > 0.1
        assert float(second["phi"].mean()) == pytest.approx(expected, abs=0.02)
        assert np.all(np.diff(np.asarray(second["phi"])) >= 0)
        np.testing.assert_array_equal(second["sigma"], sigma)

    def test_k_threshold_minus_inf_equals_the_plain_backtest(self) -> None:
        data = _psis_noise(52) + 2.0
        covariates = jnp.zeros((52, 0))
        calls: list[int] = []
        history: list[PsisRecord] = []
        common: dict[str, Any] = {
            "forecast_fn": _density_forecast_fn,
            "min_train_window": 40,
            "test_window": 4,
            "stride": 4,
            "num_samples": 100,
            "keep_predictions": True,
        }
        plain = backtest(
            random.PRNGKey(1),
            lambda: mean_model,
            data,
            covariates,
            fit_fn=_psis_mean_fit(100),
            **common,
        )
        wrapped = backtest(
            random.PRNGKey(1),
            lambda: mean_model,
            data,
            covariates,
            fit_fn=make_psis_fit(
                _psis_mean_fit(100, calls), k_threshold=-math.inf, history=history
            ),
            **common,
        )

        assert calls == [40, 44, 48]
        assert len(history) == len(plain) == len(wrapped) == 3
        assert all(refit for _, _, refit in history)
        assert math.isnan(history[0][0])
        assert math.isnan(history[0][1])
        assert all(math.isfinite(ess) for _, ess, _ in history[1:])
        for got, expected in zip(wrapped, plain, strict=True):
            np.testing.assert_array_equal(got.prediction, expected.prediction)
            assert got.metrics == expected.metrics

    def test_improper_prior_gives_a_finite_k(self) -> None:
        data = _psis_noise(48) + 2.0
        history: list[PsisRecord] = []
        results = backtest(
            random.PRNGKey(1),
            lambda: improper_prior_model,
            data,
            jnp.zeros((48, 0)),
            fit_fn=make_psis_fit(_psis_mean_fit(400, prior_scale=math.inf), history=history),
            forecast_fn=_density_forecast_fn,
            min_train_window=40,
            test_window=4,
            stride=4,
            num_samples=100,
        )

        assert len(results) == len(history) == 2
        assert math.isfinite(history[1][0])
        assert math.isfinite(history[1][1])

    def test_history_has_one_entry_per_window(self) -> None:
        """A posterior with a deterministic site runs through ``backtest`` and ``forecast``."""
        data = _psis_noise(52) + 2.0
        calls: list[int] = []
        history: list[PsisRecord] = []
        exact = _psis_mean_fit(400, calls)

        def fit_with_deterministic(
            rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
        ) -> dict[str, Array]:
            posterior = exact(rng_key, model, train_data, train_covariates)
            level = posterior["mu"][:, None, None] + jnp.zeros((train_data.shape[-2], 1))
            return {**posterior, "level": level}

        results = backtest(
            random.PRNGKey(1),
            lambda: mean_model,
            data,
            jnp.zeros((52, 0)),
            fit_fn=make_psis_fit(fit_with_deterministic, history=history),
            forecast_fn=_density_forecast_fn,
            min_train_window=40,
            test_window=4,
            stride=4,
            num_samples=400,
            keep_predictions=True,
        )

        assert len(history) == len(results) == 3
        assert [refit for _, _, refit in history] == [size in calls for size in (40, 44, 48)]
        assert 1 <= len(calls) < 3
        for (k, ess, refit), result in zip(history, results, strict=True):
            assert refit or (k <= 0.7 and ess >= 200)
            assert result.prediction is not None
            assert result.prediction.shape == (400, 4, 1)
            assert np.all(np.isfinite(result.prediction))
            posterior_loc = float(
                data[: result.t1].sum() / (1.0 / _PSIS_PRIOR_SCALE**2 + result.t1)
            )
            assert float(result.prediction.mean()) == pytest.approx(posterior_loc, abs=0.1)

    @pytest.mark.parametrize(
        ("fit_value", "error"),
        [
            (MCMC(NUTS(mean_model), num_warmup=1, num_samples=1), TypeError),
            ({"mu": jnp.zeros((2, 50))}, ValueError),
        ],
        ids=["mcmc_object", "chain_axis"],
    )
    def test_fit_that_is_not_the_latent_draws_raises(
        self, fit_value: object, error: type[Exception]
    ) -> None:
        fit = make_psis_fit(lambda *args: fit_value)
        with pytest.raises(error, match=r"mcmc\.get_samples\(\)"):
            fit(random.PRNGKey(0), mean_model, _psis_noise(40), jnp.zeros((40, 0)))

    def test_log_ratio_before_the_first_fit_raises(self) -> None:
        fit = make_psis_fit(_psis_mean_fit(100))
        assert isinstance(fit, _PsisFit)
        with pytest.raises(RuntimeError, match="no fit is kept yet"):
            fit.log_ratio(mean_model, _psis_noise(40), jnp.zeros((40, 0)))

    @pytest.mark.parametrize(
        ("to_leaf", "kind"),
        [(jnp.asarray, Array), (np.asarray, np.ndarray)],
        ids=["jax", "numpy"],
    )
    def test_returns_the_latent_sites_only(
        self, to_leaf: Callable[[Array], Array | np.ndarray], kind: type
    ) -> None:
        """A kept window returns leaves of the kind that ``fit_fn`` returned."""
        series = _psis_noise(44)
        exact = _psis_mean_fit(100)

        def fit_with_deterministic(
            rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
        ) -> dict[str, Array | np.ndarray]:
            mu = exact(rng_key, model, train_data, train_covariates)["mu"]
            level = jnp.zeros((100, train_data.shape[-2], 1))
            return {"mu": to_leaf(mu), "level": to_leaf(level)}

        history: list[PsisRecord] = []
        fit = make_psis_fit(fit_with_deterministic, history=history, **_PSIS_ALWAYS_KEEP)
        key = random.PRNGKey(0)
        fitted = fit(key, mean_model, series[:40], jnp.zeros((40, 0)))
        kept = fit(key, mean_model, series[:44], jnp.zeros((44, 0)))

        assert [record.refit for record in history] == [True, False]
        assert set(fitted) == set(kept) == {"mu"}
        assert isinstance(fitted["mu"], kind)
        assert isinstance(kept["mu"], kind)
        assert kept["mu"].shape == (100,)

    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize("failure", ["nan", "raises"])
    def test_refits_when_k_is_nan(self, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
        """A NaN ``k`` fails the test also at ``k_threshold=inf`` with uniform weights.

        The floating-point warnings of ``psislw`` do not reach the caller.
        """

        def psislw(ary: np.ndarray, r_eff: float = 1, axis: int = -1) -> tuple[np.ndarray, float]:
            if failure == "raises":
                raise ValueError("flat tail")
            return np.full_like(ary, -math.log(ary.shape[0])), float(np.log(np.zeros(1))[0] * 0)

        monkeypatch.setattr(array_stats, "psislw", psislw)
        series = _psis_noise(44)
        calls: list[int] = []
        history: list[PsisRecord] = []
        fit = make_psis_fit(_psis_mean_fit(100, calls), history=history, **_PSIS_ALWAYS_KEEP)
        key = random.PRNGKey(0)
        fit(key, mean_model, series[:40], jnp.zeros((40, 0)))
        fit(key, mean_model, series[:44], jnp.zeros((44, 0)))

        assert calls == [40, 44]
        k, ess, refit = history[1]
        assert refit
        assert math.isnan(k)
        assert math.isnan(ess) if failure == "raises" else ess == pytest.approx(100.0)

    def test_ess_floor_refits_where_k_keeps_the_fit(self) -> None:
        series = _psis_noise(48)
        windows = [(series[:t], jnp.zeros((t, 0))) for t in (40, 48)]
        key = random.PRNGKey(0)
        outcomes = {}
        for floor in (0.0, 0.999):
            calls: list[int] = []
            history: list[PsisRecord] = []
            fit = make_psis_fit(
                _psis_mean_fit(400, calls), min_ess_fraction=floor, history=history
            )
            assert isinstance(fit, _PsisFit)
            for train_data, train_covariates in windows:
                fit(key, mean_model, train_data, train_covariates)
            outcomes[floor] = (calls, history[1])

        assert outcomes[0.0][0] == [40]
        assert outcomes[0.999][0] == [40, 48]
        record = outcomes[0.999][1]
        k, ess, refit = record
        assert refit
        assert k <= 0.7
        assert 1.0 < ess < 0.999 * 400
        assert outcomes[0.0][1] == (k, ess, False)
        assert isinstance(record, PsisRecord)
        assert (record.pareto_k, record.ess, record.refit) == (k, ess, True)

    @pytest.mark.parametrize("window_type", ["expanding", "rolling"])
    def test_refits_an_innovations_model_at_every_window(self, window_type: str) -> None:
        """One latent per time step: the shapes change, or the weights collapse."""
        data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (28, 1)), axis=-2)
        calls: list[int] = []
        history: list[PsisRecord] = []

        def increments_fit(
            rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
        ) -> dict[str, Array]:
            """Draws of the drift around the increments of the window, as its posterior has them."""
            calls.append(train_data.shape[-2])
            increments = jnp.diff(train_data, axis=-2, prepend=0.0)
            noise = random.normal(rng_key, (100, *train_data.shape))
            return {
                "drift_scale": jnp.full(100, 0.1),
                "sigma": jnp.full(100, 0.1),
                "drift": increments + 0.05 * noise,
            }

        fit = make_psis_fit(increments_fit, history=history)
        for t1 in (20, 24, 28):
            t0 = t1 - 20 if window_type == "rolling" else 0
            fit(random.PRNGKey(1), rw_model, data[t0:t1], jnp.zeros((t1 - t0, 0)))

        assert len(calls) == 3
        assert [refit for _, _, refit in history] == [True, True, True]
        if window_type == "expanding":
            assert all(math.isnan(k) and math.isnan(ess) for k, ess, _ in history)
        else:
            assert all(not (k <= 0.7 and ess >= 50) for k, ess, _ in history[1:])

    def test_refits_where_a_latent_changes_shape(self) -> None:
        series = _psis_series(18)
        calls: list[int] = []
        history: list[PsisRecord] = []

        def exact_fit(
            rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
        ) -> dict[str, Array]:
            duration = train_data.shape[-2]
            calls.append(duration)
            blocks = jnp.arange(duration) // _PSIS_BLOCK
            count = jnp.zeros(-(-duration // _PSIS_BLOCK)).at[blocks].add(1.0)
            total = jnp.zeros_like(count).at[blocks].add(train_data[:, 0])
            noise = random.normal(rng_key, (200, count.shape[0]))
            return {"effect": total / (1.0 + count) + noise / jnp.sqrt(1.0 + count)}

        fit = make_psis_fit(exact_fit, history=history, **_PSIS_ALWAYS_KEEP)
        key = random.PRNGKey(0)
        shapes = [
            fit(key, block_model, series[:t], jnp.zeros((t, 0)))["effect"].shape
            for t in (12, 14, 18)
        ]

        assert shapes == [(200, 2), (200, 2), (200, 3)]
        assert calls == [12, 18]
        assert [refit for _, _, refit in history] == [True, False, True]
        assert math.isnan(history[2][0])
        assert math.isnan(history[2][1])

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_refits_when_the_new_observations_are_masked(self) -> None:
        series = _psis_noise(30)
        keep = jnp.concatenate([jnp.ones((20, 1)), jnp.zeros((10, 1))])
        calls: list[int] = []
        history: list[PsisRecord] = []
        fit = make_psis_fit(_psis_mean_fit(100, calls), history=history, **_PSIS_ALWAYS_KEEP)
        key = random.PRNGKey(0)
        for t in (20, 25, 30):
            fit(key, masked_model, series[:t], keep[:t])

        assert calls == [20, 25, 30]
        assert all(math.isnan(k) for k, _, _ in history)

    def test_weights_start_from_the_window_of_the_last_fit(self) -> None:
        """After the fit at 48 rows, the window of 49 rows is one step away, not nine."""
        series = _psis_noise(52)
        history: list[PsisRecord] = []
        fit = make_psis_fit(_psis_mean_fit(400), min_ess_fraction=0.8, history=history)
        for t in (40, 41, 48, 49):
            fit(random.PRNGKey(t), mean_model, series[:t], jnp.zeros((t, 0)))

        assert [refit for _, _, refit in history] == [True, False, True, False]

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_refits_a_posterior_of_20_draws_at_every_window(self) -> None:
        series = _psis_noise(48)
        calls: list[int] = []
        history: list[PsisRecord] = []
        fit = make_psis_fit(_psis_mean_fit(20, calls), history=history, **_PSIS_ALWAYS_KEEP)
        key = random.PRNGKey(0)
        for t in (40, 44, 48):
            assert fit(key, mean_model, series[:t], jnp.zeros((t, 0)))["mu"].shape == (20,)

        assert calls == [40, 44, 48]
        assert all(math.isnan(k) for k, _, _ in history)

    def test_counts_a_prior_centered_on_the_training_mean(self) -> None:
        """The exact posterior mean is the window mean; the kept draws must move to it."""
        series = _psis_noise(44, seed=2)
        num_draws = 2_000
        history: list[PsisRecord] = []

        def exact_fit(
            rng_key: Array, model: ForecastModel, train_data: Array, train_covariates: Array
        ) -> dict[str, Array]:
            scale = 1.0 / jnp.sqrt(1.0 / _PSIS_CENTER_SCALE**2 + train_data.shape[-2])
            return {"mu": train_data.mean() + scale * random.normal(rng_key, (num_draws,))}

        fit = make_psis_fit(exact_fit, min_ess_fraction=0.1, history=history)
        key = random.PRNGKey(0)
        fit(key, centered_prior_model, series[:40], series[:40])
        kept = fit(key, centered_prior_model, series[4:], series[4:])

        k, ess, refit = history[1]
        assert not refit
        assert k <= 0.7
        scale = 1.0 / math.sqrt(1.0 / _PSIS_CENTER_SCALE**2 + 40)
        tolerance = 4.0 * scale / math.sqrt(ess)
        shift = abs(float(series[4:].mean() - series[:40].mean()))
        assert shift > 5.0 * tolerance
        assert float(kept["mu"].mean()) == pytest.approx(float(series[4:].mean()), abs=tolerance)
        assert float(kept["mu"].std()) == pytest.approx(scale, rel=0.15)


class TestPosteriorForecast:
    """`posterior_forecast()`, the default ``forecast_fn`` of `backtest()` with a ``fit_fn``."""

    @pytest.fixture(scope="class")
    @classmethod
    def runs(cls) -> list[list[BacktestResult]]:
        """One backtest without ``forecast_fn`` and one with an explicit `forecast()` call."""
        data = _psis_noise(48) + 2.0
        return [
            backtest(
                random.PRNGKey(1),
                lambda: mean_model,
                data,
                jnp.zeros((48, 0)),
                fit_fn=_psis_mean_fit(20),
                forecast_fn=forecast_fn,
                min_train_window=40,
                test_window=4,
                stride=4,
                num_samples=20,
                batch_size=8,
                keep_predictions=True,
            )
            for forecast_fn in (None, _density_forecast_fn)
        ]

    def test_default_equals_an_explicit_forecast_call(
        self, runs: list[list[BacktestResult]]
    ) -> None:
        default, explicit = runs
        assert len(default) == len(explicit) == 2
        for got, expected in zip(default, explicit, strict=True):
            assert got.prediction is not None
            assert got.prediction.shape == (20, 4, 1)
            np.testing.assert_array_equal(got.prediction, expected.prediction)
            assert got.metrics == expected.metrics

    def test_kept_draws_move_to_host_memory_after_the_scores(self) -> None:
        """The ``transform`` and the metric get draws that are not committed to the host."""
        committed: list[bool] = []

        def transform(pred: Array, truth: Array) -> tuple[Array, Array]:
            committed.append(pred.committed)
            return pred, truth

        def mae(pred: Array, truth: Array) -> Array:
            committed.append(pred.committed)
            return jnp.abs(pred.mean(0) - truth).mean()

        results = backtest(
            random.PRNGKey(1),
            lambda: mean_model,
            _psis_noise(48),
            jnp.zeros((48, 0)),
            fit_fn=_psis_mean_fit(20),
            transform=transform,
            metrics={"mae": mae},
            min_train_window=40,
            test_window=4,
            stride=4,
            num_samples=20,
            keep_predictions=True,
        )
        assert committed == [False] * 4
        for result in results:
            assert_host_resident(result.prediction)

    def test_no_forecast_fn_and_no_fit_fn_raises_before_any_fit(self, rng_key: Array) -> None:
        with pytest.raises(ValueError, match="backtest needs forecast_fn, or a fit_fn"):
            backtest(
                rng_key,
                _never_model_fn,
                jnp.zeros((24, 1)),
                jnp.zeros((24, 0)),
                min_train_window=12,
                test_window=4,
                num_samples=20,
            )

    @pytest.mark.parametrize(
        ("fit", "error", "match"),
        [
            ([jnp.zeros(20)], TypeError, r"fit_fn must return a mapping.*it returned a list"),
            (
                {"mu": jnp.zeros(10)},
                ValueError,
                r"num_samples=20 draws of every site, but it holds \[10\]",
            ),
        ],
        ids=["not_a_mapping", "other_number_of_draws"],
    )
    def test_fit_without_num_samples_draws_raises(
        self, fit: object, error: type[Exception], match: str
    ) -> None:
        with pytest.raises(error, match=match):
            posterior_forecast(
                random.PRNGKey(0),
                mean_model,
                _psis_noise(40),
                jnp.zeros((40, 0)),
                jnp.zeros((44, 0)),
                20,
                fit=fit,
            )
