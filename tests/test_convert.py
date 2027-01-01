"""Tests for the ArviZ DataTree export (roadmap §5)."""

import re
import types
import warnings
from collections.abc import Callable, Collection, Hashable, Mapping
from contextlib import AbstractContextManager
from datetime import datetime
from enum import Enum
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
import xarray
import xarray.testing as xarray_testing
from conftest import (
    as_model,
    empty_covariates,
    fail_devices_for,
    nuts_samples,
    rw_model,
    svi_guide_params,
)
from jax import Array, random
from jax.typing import ArrayLike
from jaxtyping import TypeCheckError
from numpyro.handlers import scope
from numpyro.infer import SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoDiagonalNormal, AutoNormal
from numpyro.infer.reparam import LocScaleReparam

from numpyro_forecast.convert import (
    _require_no_slash_in_site_names,
    _require_posterior_names_match_sites,
    _reshape_chains,
    add_forecast_groups,
    predictions_to_datatree,
    to_datatree,
)
from numpyro_forecast.models import Horizon, innovations, predict
from numpyro_forecast.predictive import draw_posterior, forecast, predict_in_sample
from numpyro_forecast.reparam import time_reparam
from numpyro_forecast.typing import ForecastModel

arviz_base = pytest.importorskip("arviz_base")
arviz_stats = pytest.importorskip("arviz_stats")


def _model() -> ForecastModel:
    """The functional random-walk model matching conftest's posterior-drawing helpers."""
    return rw_model


def _series(n: int = 18) -> Array:
    return jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (n, 1)), axis=-2)


def _mcmc_posterior(
    num_chains: int = 2, t: int = 18, num_warmup: int = 50, num_samples: int = 50
) -> tuple[dict[str, Array], Array, Array]:
    """An MCMC posterior plus the data/covariates it was fit on.

    ``nuts_samples`` builds ``data`` internally with the exact deterministic
    recipe `_series()` reproduces, so calling both with the same ``t``
    yields the data the posterior was actually fit on. The model never reads
    covariate *values* (only the time-axis length, via ``Horizon``), so the
    ``covariates`` passed to ``to_datatree``/``forecast`` in a given test may
    differ in shape from ``empty_covariates(t)`` used here for fitting.
    """
    posterior = nuts_samples(
        t, num_warmup=num_warmup, num_samples=num_samples, num_chains=num_chains
    )
    return posterior, _series(t), empty_covariates(t)


def _svi_posterior(
    num_draws: int, t: int = 18, num_steps: int = 40
) -> tuple[dict[str, Array], Array, Array]:
    """An SVI-drawn posterior plus the data/covariates it was fit on."""
    guide, params = svi_guide_params(t, num_steps=num_steps)
    posterior = cast(
        "dict[str, Array]", draw_posterior(random.PRNGKey(3), guide, params, num_draws)
    )
    return posterior, _series(t), empty_covariates(t)


def test_to_datatree_mcmc_groups_and_dims() -> None:
    posterior, data, covariates = _mcmc_posterior()
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, num_chains=2)
    assert set(tree.children) == {
        "posterior",
        "posterior_predictive",
        "observed_data",
        "constant_data",
    }
    post = tree["posterior"]
    assert post.sizes["chain"] == 2
    assert post.sizes["draw"] == 50
    pp = tree["posterior_predictive"]
    assert pp.sizes["time"] == data.shape[-2]
    assert pp.sizes["obs_dim"] == 1
    assert tree.attrs["inference_library"] == "numpyro"
    assert tree.attrs["creation_library"] == "numpyro_forecast"


def test_to_datatree_observed_and_constant_roundtrip() -> None:
    posterior, data, covariates = _mcmc_posterior()
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, num_chains=2)
    obs = np.asarray(tree["observed_data"]["obs"])
    np.testing.assert_allclose(obs, np.asarray(data), rtol=1e-6)
    const = np.asarray(tree["constant_data"]["covariates"])
    assert const.shape == (data.shape[-2], 0)


def test_mcmc_chain_reshape_roundtrip() -> None:
    """The (num_samples,...) -> (chain, draw, ...) reshape matches group_by_chain."""
    posterior, data, covariates = _mcmc_posterior(num_chains=2)
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, num_chains=2)
    reshaped = np.asarray(tree["posterior"]["sigma"])
    flat = np.asarray(posterior["sigma"])
    np.testing.assert_allclose(reshaped.reshape(-1), flat, rtol=1e-6)
    assert reshaped.shape == (2, flat.shape[0] // 2)


def test_rhat_runs_warning_free_on_two_chain_posterior() -> None:
    """Acceptance: az rhat runs warning-free on a 2-chain posterior."""
    posterior, data, covariates = _mcmc_posterior(num_chains=2)
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, num_chains=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rhat = arviz_stats.rhat(tree["posterior"].dataset)
    assert "sigma" in rhat


def test_to_datatree_svi_posterior_single_chain_has_no_variational_attrs() -> None:
    """A variational (SVI-drawn) posterior gets a single pseudo-chain and no dropped attrs.

    The fit-type-derived ``variational``/``is_mcmc`` attrs are gone now that
    ``to_datatree`` never sees a fit object, only a posterior dict.
    """
    posterior, data, covariates = _svi_posterior(num_draws=40)
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates)
    assert tree["posterior"].sizes["chain"] == 1
    assert tree["posterior"].sizes["draw"] == 40
    assert "variational" not in tree["posterior"].dataset.attrs
    assert "is_mcmc" not in tree["posterior"].dataset.attrs


def test_to_datatree_time_coord_threading() -> None:
    posterior, data, covariates = _mcmc_posterior()
    n = data.shape[-2]
    custom_time = list(range(100, 100 + n))
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        covariates,
        num_chains=2,
        time_coord=custom_time,
    )
    np.testing.assert_array_equal(tree["observed_data"].coords["time"].values, custom_time)
    np.testing.assert_array_equal(tree["posterior_predictive"].coords["time"].values, custom_time)


def test_add_forecast_groups_adds_groups_and_time_continuation() -> None:
    posterior, data, covariates = _mcmc_posterior()
    n = data.shape[-2]
    future_covariates = empty_covariates(n + 5)
    fc = forecast(random.PRNGKey(4), _model(), posterior, data, future_covariates)
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, num_chains=2)
    out = add_forecast_groups(tree, fc, future_covariates[n:])
    assert "predictions" in out.children
    assert "predictions_constant_data" in out.children
    times = out["predictions"].coords["time"].values
    np.testing.assert_array_equal(times, np.arange(n, n + 5))
    assert out["predictions"]["obs"].dims == ("chain", "draw", "time", "obs_dim")
    assert "predictions" not in tree.children


def test_add_forecast_groups_explicit_time_coord() -> None:
    posterior, data, covariates = _mcmc_posterior()
    n = data.shape[-2]
    future_covariates = empty_covariates(n + 3)
    fc = forecast(random.PRNGKey(4), _model(), posterior, data, future_covariates)
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, num_chains=2)
    out = add_forecast_groups(tree, fc, future_covariates[n:], time_coord=[900, 901, 902])
    np.testing.assert_array_equal(out["predictions"].coords["time"].values, [900, 901, 902])


def test_add_forecast_groups_rejects_wrong_length_time_coord() -> None:
    """A ``time_coord`` whose length differs from the forecast horizon raises by name.

    Without the guard the mismatch flowed into ``dict_to_dataset`` and died deep
    in xarray with a shape message that never mentioned ``time_coord``.
    """
    posterior, data, covariates = _mcmc_posterior()
    n = data.shape[-2]
    future_covariates = empty_covariates(n + 3)
    fc = forecast(random.PRNGKey(4), _model(), posterior, data, future_covariates)
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, num_chains=2)
    with pytest.raises(ValueError, match="time_coord has length 2"):
        add_forecast_groups(tree, fc, future_covariates[n:], time_coord=[900, 901])


def test_add_forecast_groups_noninteger_time_requires_explicit_coord() -> None:
    """A datetime64 in-sample time coordinate demands an explicit forecast ``time_coord``.

    The default integer continuation would otherwise raise an opaque cast error;
    the frequency of a datetime index is deliberately not guessed.
    """
    posterior, data, covariates = _mcmc_posterior()
    n = data.shape[-2]
    days = np.datetime64("2024-01-01") + np.arange(n)
    future_covariates = empty_covariates(n + 3)
    fc = forecast(random.PRNGKey(4), _model(), posterior, data, future_covariates)
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        covariates,
        num_chains=2,
        time_coord=days,
    )
    with pytest.raises(ValueError, match="pass explicit time_coord"):
        add_forecast_groups(tree, fc, future_covariates[n:])
    future_days = days[-1] + np.arange(1, 4)
    out = add_forecast_groups(tree, fc, future_covariates[n:], time_coord=future_days)
    np.testing.assert_array_equal(out["predictions"].coords["time"].values, future_days)


def test_to_datatree_forecast_covariates_add_prediction_groups() -> None:
    """Covariates extending beyond the data attach the forecast groups in one call."""
    posterior, data, _ = _mcmc_posterior()
    n = data.shape[-2]
    tree = to_datatree(
        random.PRNGKey(2), _model(), posterior, data, empty_covariates(n + 5), num_chains=2
    )
    assert "predictions" in tree.children
    assert "predictions_constant_data" in tree.children
    np.testing.assert_array_equal(tree["predictions"].coords["time"].values, np.arange(n, n + 5))
    assert tree["constant_data"].sizes["time"] == n
    assert tree["predictions_constant_data"].sizes["time"] == 5


def test_to_datatree_forecast_keeps_mcmc_chain_structure() -> None:
    """The predictions group preserves the requested (chain, draw) layout."""
    posterior, data, _ = _mcmc_posterior(num_chains=2)
    n = data.shape[-2]
    tree = to_datatree(
        random.PRNGKey(2), _model(), posterior, data, empty_covariates(n + 4), num_chains=2
    )
    preds = tree["predictions"]
    assert preds.sizes["chain"] == 2
    assert preds.sizes["draw"] == 50
    assert preds.sizes["time"] == 4


def test_to_datatree_forecast_variational_draw_count() -> None:
    """A variational posterior forecasts with the same draws as the in-sample predictive."""
    posterior, data, _ = _svi_posterior(num_draws=20)
    n = data.shape[-2]
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, empty_covariates(n + 3))
    preds = tree["predictions"]
    assert preds.sizes["chain"] == 1
    assert preds.sizes["draw"] == 20
    assert tree["posterior_predictive"].sizes["draw"] == 20


def test_to_datatree_forecast_full_length_time_coord_splits() -> None:
    """With a horizon, an explicit time_coord covers the full covariates length."""
    posterior, data, _ = _mcmc_posterior()
    n = data.shape[-2]
    custom_time = list(range(300, 300 + n + 3))
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        empty_covariates(n + 3),
        num_chains=2,
        time_coord=custom_time,
    )
    np.testing.assert_array_equal(tree["observed_data"].coords["time"].values, custom_time[:n])
    np.testing.assert_array_equal(tree["predictions"].coords["time"].values, custom_time[n:])


def test_to_datatree_forecast_rejects_insample_length_time_coord() -> None:
    """An in-sample-length time_coord with a horizon present raises by name."""
    posterior, data, _ = _mcmc_posterior()
    n = data.shape[-2]
    with pytest.raises(ValueError, match="time_coord has length"):
        to_datatree(
            random.PRNGKey(2),
            _model(),
            posterior,
            data,
            empty_covariates(n + 3),
            num_chains=2,
            time_coord=list(range(n)),
        )


def _two_series_model(covariates: Array, data: Array | None = None) -> None:
    """A level shared by two series, broadcast to a ``(duration, 2)`` predictor."""
    h = Horizon.from_data(covariates, data)
    level = jnp.asarray(numpyro.sample("level", dist.Normal(0.0, 1.0)))
    predict(h, dist.Normal(0.0, 1.0), jnp.full((h.duration, 2), level))


def _two_series_tree(duration: int = 5, **kwargs: Any) -> xarray.DataTree:
    """Export `_two_series_model` on 3 in-sample steps, with a horizon when ``duration > 3``."""
    return to_datatree(
        random.PRNGKey(0),
        _two_series_model,
        {"level": jnp.zeros(4)},
        jnp.ones((3, 2)),
        empty_covariates(duration),
        **kwargs,
    )


def _time_coord(kind: str) -> Collection[Any]:
    """Five time labels in the container that ``kind`` names."""
    if kind == "ndarray-int":
        return np.arange(100, 105)
    if kind == "ndarray-datetime64":
        return np.datetime64("2024-01-01") + np.arange(5)
    pd = pytest.importorskip("pandas")
    if kind == "range-index":
        return pd.RangeIndex(100, 105)
    if kind == "naive-datetime-index":
        return pd.date_range("2024-01-01", periods=5, freq="D", name="date")
    return pd.date_range("2020-01-10 22:00", periods=5, freq="h", tz="America/Los_Angeles")


def _labels(kind: str, labels: list[str]) -> Collection[Any]:
    """``labels`` as a NumPy array or as a named pandas index."""
    if kind == "ndarray":
        return np.array(labels)
    return pytest.importorskip("pandas").Index(labels, name="store")


@pytest.mark.parametrize(
    ("kind", "dtype_kind"),
    [
        ("ndarray-int", "i"),
        ("ndarray-datetime64", "M"),
        ("range-index", "i"),
        ("naive-datetime-index", "M"),
        ("aware-datetime-index", "O"),
    ],
)
def test_to_datatree_accepts_array_and_index_time_coord(kind: str, dtype_kind: str) -> None:
    """Issue #164: a NumPy array or pandas index is a ``time_coord``, split like a list.

    The dtype check matters: ``assert_array_equal`` treats ``datetime64`` values
    and ``pd.Timestamp`` objects as equal, so only the dtype shows that naive
    times stay a datetime coordinate. Only an aware index is an object array.
    """
    time_coord = _time_coord(kind)
    expected = np.asarray(list(time_coord))
    tree = _two_series_tree(time_coord=time_coord)
    for group in ("posterior_predictive", "observed_data", "constant_data"):
        np.testing.assert_array_equal(tree[group].coords["time"].values, expected[:3])
    for group in ("predictions", "predictions_constant_data"):
        np.testing.assert_array_equal(tree[group].coords["time"].values, expected[3:])
    for group in set(tree.children) - {"posterior"}:
        assert tree[group].coords["time"].dtype.kind == dtype_kind


@pytest.mark.parametrize("route", ["to_datatree", "add_forecast_groups"])
def test_aware_time_coord_keeps_its_zone(route: str) -> None:
    """A timezone-aware index keeps its zone and clock time, never naive UTC values."""
    pd = pytest.importorskip("pandas")
    local = pd.date_range("2020-01-10 22:00", periods=5, freq="h", tz="America/Los_Angeles")
    if route == "to_datatree":
        tree = _two_series_tree(time_coord=local)
    else:
        tree = add_forecast_groups(
            _two_series_tree(duration=3, time_coord=local[:3]),
            jnp.zeros((4, 2, 2)),
            empty_covariates(2),
            time_coord=local[3:],
        )
    stored = [
        str(t)
        for group in ("observed_data", "predictions")
        for t in tree[group].coords["time"].values
    ]
    assert stored == [
        "2020-01-10 22:00:00-08:00",
        "2020-01-10 23:00:00-08:00",
        "2020-01-11 00:00:00-08:00",
        "2020-01-11 01:00:00-08:00",
        "2020-01-11 02:00:00-08:00",
    ]


_DATES = np.datetime64("2024-01-01") + np.arange(3)


def _forecast_with_time_coords(route: str, labels: Collection[Any]) -> xarray.DataTree:
    """Attach a 2-step forecast to 3 in-sample steps labeled ``coords["time"] = labels``."""
    if route == "to_datatree":
        return _two_series_tree(coords={"time": labels})
    return add_forecast_groups(
        _two_series_tree(duration=3, coords={"time": labels}),
        jnp.zeros((4, 2, 2)),
        empty_covariates(2),
    )


@pytest.mark.parametrize("route", ["to_datatree", "add_forecast_groups"])
def test_integer_coords_time_continues_into_the_forecast_on_both_routes(route: str) -> None:
    """Issue #179: the forecast ``time`` continues an integer ``coords["time"]``.

    `to_datatree()` used to restart it at ``n_time`` (``[3, 4]``) while
    `add_forecast_groups()` continued it.
    """
    tree = _forecast_with_time_coords(route, [100, 101, 102])
    for group in ("posterior_predictive", "observed_data", "constant_data"):
        np.testing.assert_array_equal(tree[group].coords["time"].values, [100, 101, 102])
    for group in ("predictions", "predictions_constant_data"):
        np.testing.assert_array_equal(tree[group].coords["time"].values, [103, 104])


@pytest.mark.parametrize(
    ("route", "match"),
    [
        pytest.param(
            "to_datatree",
            r"coords\['time'\] is non-integer \(dtype datetime64.*pass time_coord",
            id="to_datatree",
        ),
        pytest.param("add_forecast_groups", "pass explicit time_coord", id="add_forecast_groups"),
    ],
)
def test_datetime_coords_time_with_a_horizon_raises_on_both_routes(route: str, match: str) -> None:
    """Issue #179: no route guesses the frequency of a datetime ``coords["time"]``.

    `to_datatree()` used to label the forecast with integers next to the
    datetime in-sample labels.
    """
    with pytest.raises(ValueError, match=match):
        _forecast_with_time_coords(route, _DATES)


def _model_that_fails(covariates: Array, data: Array | None = None) -> None:
    """A model function that raises ``AssertionError`` whenever it runs."""
    msg = "to_datatree ran the model before it checked coords['time']"
    raise AssertionError(msg)


@pytest.mark.parametrize(
    ("duration", "kwargs", "match"),
    [
        pytest.param(
            5,
            {"coords": {"time": _DATES}},
            r"coords\['time'\] is non-integer \(dtype datetime64.*time_coord",
            id="datetime-with-horizon",
        ),
        pytest.param(
            5,
            {"coords": {"time": [100, 101, 102]}, "time_coord": list(range(200, 205))},
            r"coords\['time'\] and time_coord.*only one",
            id="both-with-horizon",
        ),
        pytest.param(
            3,
            {"coords": {"time": [0, 1, 2]}, "time_coord": [0, 1, 2]},
            r"coords\['time'\] and time_coord.*only one",
            id="both-identical-without-horizon",
        ),
        pytest.param(
            5,
            {"coords": {"time": list(range(5))}},
            r"coords\['time'\] has length 5 .*3 in-sample.*time_coord",
            id="full-length-with-horizon",
        ),
        pytest.param(
            3,
            {"coords": {"time": [0, 1]}},
            r"coords\['time'\] has length 2 .*3 in-sample",
            id="short-without-horizon",
        ),
    ],
)
def test_to_datatree_rejects_coords_time_before_running_the_model(
    duration: int, kwargs: dict[str, Any], match: str
) -> None:
    """Issue #179: a ``coords["time"]`` that cannot label the tree raises before any draw."""
    with pytest.raises(ValueError, match=match):
        to_datatree(
            random.PRNGKey(0),
            _model_that_fails,
            {"level": jnp.zeros(4)},
            jnp.ones((3, 2)),
            empty_covariates(duration),
            **kwargs,
        )


def test_datetime_coords_time_without_a_horizon_labels_the_in_sample_window() -> None:
    tree = _two_series_tree(duration=3, coords={"time": _DATES})
    np.testing.assert_array_equal(tree["observed_data"].coords["time"].values, _DATES)
    assert tree["observed_data"].coords["time"].dtype.kind == "M"
    assert "predictions" not in tree.children


@pytest.mark.parametrize("kind", ["ndarray", "named-index"])
def test_to_datatree_coords_accept_array_and_index(kind: str) -> None:
    """Issue #164: array and index labels reach every ``obs`` group.

    A named ``pd.Index`` handed to xarray as is labels a dimension named after
    the index (``store``), which ``dict_to_dataset`` rejects.
    """
    tree = _two_series_tree(coords={"obs_dim": _labels(kind, ["a", "b"])})
    for group in ("posterior_predictive", "observed_data", "predictions"):
        assert tree[group]["obs"].dims[-2:] == ("time", "obs_dim")
        assert tree[group].coords["obs_dim"].values.tolist() == ["a", "b"]


_COORDINATE_NAMES = {
    "time_coord": "time_coord",
    "coords": "coords['obs_dim']",
    "add_forecast_groups": "time_coord",
    "series": "series",
}


def _export_with_coordinate(site: str, value: Any) -> None:
    """Pass ``value`` as the coordinate that ``site`` names, to the function that takes it."""
    if site == "time_coord":
        _two_series_tree(time_coord=value)
    elif site == "coords":
        _two_series_tree(coords={"obs_dim": value})
    elif site == "add_forecast_groups":
        tree = _two_series_tree(duration=3)
        add_forecast_groups(tree, jnp.zeros((4, 2, 2)), empty_covariates(2), time_coord=value)
    else:
        predictions, x, _ = _prediction_draws(series=2)
        predictions_to_datatree(predictions, x, value)


@pytest.mark.parametrize("site", list(_COORDINATE_NAMES))
@pytest.mark.parametrize(
    "value",
    [
        pytest.param({"b", "a"}, id="set"),
        pytest.param({"a": 0, "b": 1}, id="dict"),
        pytest.param(np.array(5), id="scalar"),
        pytest.param(np.zeros((2, 2)), id="2d-array"),
        pytest.param([("a", 1), ("b",)], id="ragged"),
    ],
)
def test_not_one_dimensional_coordinate_raises(site: str, value: Any) -> None:
    """A set, a dict, a scalar, a 2-D array or ragged input is no coordinate: it raises by name.

    ``np.asarray`` makes a set or a dict a 0-d array, which used to fail inside
    xarray or with an ``IndexError`` on the length check; ragged input used to
    raise NumPy's own error, which does not name the argument.
    """
    name = re.escape(_COORDINATE_NAMES[site])
    with pytest.raises(ValueError, match=rf"{name} must be a one-dimensional collection"):
        _export_with_coordinate(site, value)


@pytest.mark.parametrize("site", list(_COORDINATE_NAMES))
@pytest.mark.parametrize("levels", [1, 2])
def test_multi_index_coordinate_raises(site: str, levels: int) -> None:
    """A ``pd.MultiIndex``, also a single-level one, would become tuples and lose its levels."""
    pd = pytest.importorskip("pandas")
    value = pd.MultiIndex.from_arrays([["a", "b"], [1, 2]][:levels])
    name = re.escape(_COORDINATE_NAMES[site])
    with pytest.raises(ValueError, match=rf"{name} is a pandas MultiIndex with {levels} level"):
        _export_with_coordinate(site, value)


@pytest.mark.parametrize("site", ["time_coord", "add_forecast_groups"])
@pytest.mark.parametrize(
    ("zones", "match"),
    [(["UTC", "Asia/Tokyo"], r"\['Asia/Tokyo', 'UTC'\]"), (["UTC", None], r"\['UTC', 'naive'\]")],
    ids=["two-zones", "aware-and-naive"],
)
def test_time_coord_mixing_time_zones_raises(
    site: str, zones: list[str | None], match: str
) -> None:
    """Times in several zones (or aware and naive times) do not share a clock."""
    pd = pytest.importorskip("pandas")
    times = [pd.Timestamp("2020-01-01", tz=zone) for zone in zones]
    value = times + times[:1] * 3 if site == "time_coord" else times
    with pytest.raises(ValueError, match=rf"time_coord mixes time zones {match}"):
        _export_with_coordinate(site, value)


def _in_sample_and_forecast_times(case: str) -> tuple[Collection[Any] | None, Collection[Any]]:
    """The in-sample (``None``: default integers) and forecast time labels that ``case`` names."""
    if case == "integer-then-float":
        return None, np.array([3.0, 4.0])
    if case == "integer-then-datetime64":
        return None, np.datetime64("2024-01-04") + np.arange(2)
    if case == "strings-of-other-lengths":
        return ["d1", "d2", "d3"], ["d10", "d11"]
    if case == "datetime64-then-dates":
        return _DATES, (np.datetime64("2024-01-04") + np.arange(2)).tolist()
    if case == "datetime64-then-strings":
        return _DATES, ["2024-01-04", "2024-01-05"]
    pd = pytest.importorskip("pandas")
    local = pd.date_range("2020-01-10 22:00", periods=5, freq="h", tz="America/Los_Angeles")
    if case == "aware-then-naive":
        return local[:3], local[3:].tz_localize(None)
    return local[:3], local[3:].tz_convert("Asia/Tokyo")


def _add_forecast_times(case: str) -> xarray.DataTree:
    """Attach two forecast steps with the time labels of ``case`` to a three-step tree."""
    in_time, future_time = _in_sample_and_forecast_times(case)
    tree = _two_series_tree(duration=3, time_coord=in_time)
    return add_forecast_groups(
        tree, jnp.zeros((4, 2, 2)), empty_covariates(2), time_coord=future_time
    )


@pytest.mark.parametrize("case", ["integer-then-float", "strings-of-other-lengths"])
def test_add_forecast_groups_accepts_time_labels_of_the_same_type(case: str) -> None:
    """The type check compares kinds of time, not dtypes: ``<U2`` and ``<U3`` labels match."""
    _, future_time = _in_sample_and_forecast_times(case)
    tree = _add_forecast_times(case)
    assert tree["predictions"].coords["time"].values.tolist() == list(future_time)


@pytest.mark.parametrize(
    "case", ["datetime-list", "timestamp-list", "array-then-list", "list-then-array"]
)
def test_add_forecast_groups_matches_automatic_export_for_naive_datetimes(case: str) -> None:
    labels = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05T00:00:00.000001"]
    if case == "timestamp-list":
        pd = pytest.importorskip("pandas")
        times = [pd.Timestamp(label) for label in labels]
    else:
        times = [datetime.fromisoformat(label) for label in labels]
    in_time = (
        np.asarray(times[:3], dtype="datetime64[us]") if case == "array-then-list" else times[:3]
    )
    future_time = (
        np.asarray(times[3:], dtype="datetime64[us]") if case == "list-then-array" else times[3:]
    )
    automatic = _two_series_tree(time_coord=times)
    manual = add_forecast_groups(
        _two_series_tree(duration=3, time_coord=in_time),
        jnp.zeros((4, 2, 2)),
        empty_covariates(2),
        time_coord=future_time,
    )
    actual = manual["predictions"].coords["time"]
    assert actual.dtype.kind == "M"
    xarray_testing.assert_identical(actual, automatic["predictions"].coords["time"])


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("integer-then-datetime64", r"holds datetime64 times .* holds numeric times"),
        ("datetime64-then-dates", r"holds other times .* holds datetime64 times"),
        ("datetime64-then-strings", r"holds other times .* holds datetime64 times"),
        ("aware-then-naive", r"holds datetime64 times .* holds aware \(America/Los_Angeles\)"),
        (
            "aware-then-other-zone",
            r"holds aware \(Asia/Tokyo\) times .* holds aware \(America/Los_Angeles\)",
        ),
    ],
)
def test_add_forecast_groups_rejects_time_labels_of_another_type(case: str, match: str) -> None:
    """Forecast times of another type or zone would give the tree two kinds of ``time``."""
    with pytest.raises(ValueError, match=rf"time_coord {match}"):
        _add_forecast_times(case)


_DIMENSION_NAME_ARGUMENTS = {
    "obs_dims": "obs_dims",
    "covariate_dims": "covariate_dims",
    "add_forecast_groups": "covariate_dims",
    "posterior_dims": "posterior_dims['drift']",
}


def _dims_named_by(argument: str, names: Any) -> tuple[Hashable, ...]:
    """Pass ``names`` as the dimension names ``argument`` takes; return the dims they name."""
    if argument == "obs_dims":
        tree = _two_series_tree(obs_dims=names)
        group, variable, sample_axes = "predictions", "obs", 2
    elif argument == "covariate_dims":
        tree = _two_series_tree(covariate_dims=names)
        group, variable, sample_axes = "predictions_constant_data", "covariates", 0
    elif argument == "add_forecast_groups":
        tree = _two_series_tree(duration=3, covariate_dims=["time", "feature"])
        tree = add_forecast_groups(
            tree, jnp.zeros((4, 2, 2)), empty_covariates(2), covariate_dims=names
        )
        group, variable, sample_axes = "predictions_constant_data", "covariates", 0
    else:
        tree = to_datatree(
            random.PRNGKey(0),
            _model(),
            {"level": jnp.zeros(4), "drift": jnp.zeros((4, 6, 1))},
            jnp.zeros((6, 1)),
            empty_covariates(6),
            posterior_dims={"drift": names},
        )
        group, variable, sample_axes = "posterior", "drift", 2
    return tree.children[group].dataset[variable].dims[sample_axes:]


@pytest.mark.parametrize("kind", ["ndarray", "named-index"])
@pytest.mark.parametrize("argument", list(_DIMENSION_NAME_ARGUMENTS))
def test_dimension_names_accept_array_and_index(argument: str, kind: str) -> None:
    """Issue #265: dimension names may be a NumPy array or a pandas index, like labels."""
    assert _dims_named_by(argument, _labels(kind, ["time", "feature"])) == ("time", "feature")


@pytest.mark.parametrize("argument", list(_DIMENSION_NAME_ARGUMENTS))
@pytest.mark.parametrize(
    ("value", "match"),
    [
        pytest.param({"feature", "time"}, r"got set that converts to shape \(\)", id="set"),
        pytest.param(
            {"time": 0, "feature": 1}, r"got dict that converts to shape \(\)", id="dict"
        ),
        pytest.param("time", r"got str that converts to shape \(\)", id="str"),
    ],
)
def test_unordered_dimension_names_raise(argument: str, value: Any, match: str) -> None:
    """A set or a dict is not a sequence of names, and a ``str`` is one name: each raises by name.

    All three pass the ``Collection[str]`` hint. A ``str`` also passed the old
    ``Sequence[str]`` hint and was split into one name per character.
    """
    name = re.escape(_DIMENSION_NAME_ARGUMENTS[argument])
    with pytest.raises(
        ValueError,
        match=rf"{name} must be a one-dimensional collection of dimension names .*{match}",
    ):
        _dims_named_by(argument, value)


@pytest.mark.parametrize("argument", list(_DIMENSION_NAME_ARGUMENTS))
def test_non_string_dimension_name_raises(argument: str) -> None:
    """beartype checks one element of a collection, so the export checks every name."""
    name = re.escape(_DIMENSION_NAME_ARGUMENTS[argument])
    with pytest.raises(TypeError, match=rf"{name} must hold str dimension names, got \[0\]"):
        _dims_named_by(argument, ["time", 0])


class _Axis(str, Enum):  # noqa: UP042 (the str and Enum mixin is the case under test)
    TIME = "time"


def test_str_enum_mixin_dimension_name_keeps_its_value() -> None:
    """A ``(str, Enum)`` member names the axis by its value, as a plain ``str``.

    ``str()`` of such a member is ``"_Axis.TIME"``, which would silently move
    the ``drift`` axis off the tree-wide ``time`` coordinate. The member also
    compares and hashes equal to ``"time"``, so the equality alone would pass
    with the member stored as the dimension name; the type check is what
    pins the conversion.
    """
    dims = _dims_named_by("posterior_dims", [_Axis.TIME, "feature"])
    assert dims == ("time", "feature")
    assert all(type(dim) is str for dim in dims)


def test_to_datatree_rejects_short_covariates() -> None:
    """Covariates shorter than the data raise a clear error instead of a shape failure."""
    posterior, data, _ = _mcmc_posterior()
    n = data.shape[-2]
    with pytest.raises(ValueError, match="covariates cover"):
        to_datatree(
            random.PRNGKey(2), _model(), posterior, data, empty_covariates(n - 3), num_chains=2
        )


@pytest.mark.parametrize(
    ("data", "covariates", "name"),
    [
        (jnp.zeros((6, 1)), jnp.arange(8.0), "covariates"),
        (jnp.zeros(6), jnp.zeros((8, 0)), "data"),
    ],
)
def test_to_datatree_rejects_inputs_without_time_axis(
    data: Array, covariates: Array, name: str
) -> None:
    posterior = {"level": jnp.zeros(4), "drift": jnp.zeros((4, 6, 1))}
    with pytest.raises(ValueError, match=rf"{name} must have time at axis -2"):
        to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates)


def test_to_datatree_rejects_posterior_leaf_without_sample_axis() -> None:
    posterior = {"level": jnp.array(0.0), "drift": jnp.zeros((4, 6, 1))}
    with pytest.raises(ValueError, match=r"posterior sites \['level'\] have no sample axis"):
        to_datatree(random.PRNGKey(2), _model(), posterior, jnp.zeros((6, 1)), empty_covariates(8))


def test_to_datatree_rejects_horizon_sites_before_drawing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #161: a posterior with horizon values raises before any predictive draw.

    The drivers check the posterior too, but `to_datatree()` calls them only
    after it has built the posterior group, and the in-sample draws come first.
    """
    import numpyro_forecast.convert as convert_mod

    def fail(*args: object, **kwargs: object) -> object:
        msg = "to_datatree drew predictive samples before it checked the posterior"
        raise AssertionError(msg)

    monkeypatch.setattr(convert_mod, "predict_in_sample", fail)
    monkeypatch.setattr(convert_mod, "forecast", fail)
    posterior = {
        "drift_scale": jnp.ones(4),
        "sigma": jnp.ones(4),
        "drift": jnp.zeros((4, 6, 1)),
        "drift_future": jnp.zeros((4, 2, 1)),
    }
    with pytest.raises(ValueError, match=r"forecast-horizon sites \['drift_future'\]"):
        to_datatree(random.PRNGKey(2), _model(), posterior, jnp.zeros((6, 1)), empty_covariates(8))


@pytest.mark.parametrize(
    ("posterior", "offending"),
    [
        pytest.param(
            {"trend/drift": jnp.zeros((4, 6, 1)), "sigma": jnp.ones(4)},
            ["trend/drift"],
            id="scoped-latent",
        ),
        pytest.param({"a/b/drift": jnp.zeros((4, 6, 1))}, ["a/b/drift"], id="nested-scopes"),
        pytest.param(
            {"a/drift_haar": jnp.zeros((4, 6, 1)), "a/drift": jnp.zeros((4, 6, 1))},
            ["a/drift", "a/drift_haar"],
            id="scoped-time-reparam",
        ),
        pytest.param(
            {"trend/drift_future": jnp.zeros((4, 0, 1)), "sigma": jnp.ones(4)},
            ["trend/drift_future"],
            id="empty-scoped-horizon-key",
        ),
    ],
)
def test_require_no_slash_in_site_names_lists_every_offending_key(
    posterior: dict[str, Array], offending: list[str]
) -> None:
    """Issue #238: the message names every key with ``/``, sorted, and the scope divider fix.

    The advice is one change to the model and the posterior together: the
    message must say so, because ``forecast()`` and ``predict_in_sample()``
    ignore a key that matches no site and draw that site from the prior with
    a ``UserWarning`` (``to_datatree()`` raises for a half-applied rename,
    issue #277).
    """
    with pytest.raises(
        ValueError, match=re.escape(f"posterior sites {offending} have names that contain '/'")
    ) as excinfo:
        _require_no_slash_in_site_names(posterior)
    message = str(excinfo.value)
    example = offending[0]
    assert f"for example {example.replace('/', '_')!r} instead of {example!r}" in message
    assert "divider='_'" in message
    assert "the model and the posterior must change together" in message
    assert "from the prior with a UserWarning (strict=True raises ValueError" in message
    assert "keep predict outside every scope" in message


def test_require_no_slash_in_site_names_accepts_names_without_slash() -> None:
    """Plain names and names scoped with ``divider="_"`` pass."""
    _require_no_slash_in_site_names(
        {"trend_drift": jnp.zeros((4, 6, 1)), "sigma": jnp.ones(4), "a_drift_haar": jnp.zeros(4)}
    )


def _fail_before_the_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``_reshape_chains``, both drivers and ``dict_to_dataset`` raise when called."""
    import numpyro_forecast.convert as convert_mod

    def fail(*args: object, **kwargs: object) -> object:
        msg = "to_datatree touched the posterior arrays before it checked the site names"
        raise AssertionError(msg)

    for name in ("_reshape_chains", "predict_in_sample", "forecast"):
        monkeypatch.setattr(convert_mod, name, fail)
    monkeypatch.setattr(arviz_base, "dict_to_dataset", fail)


def test_to_datatree_rejects_slash_in_site_names_before_the_host_transfer_and_the_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #238: a ``/`` key raises before ``_reshape_chains``, both drivers and every group.

    The patched names are ``_reshape_chains`` (the host transfer),
    ``predict_in_sample`` and ``forecast`` (the draws) and
    ``arviz_base.dict_to_dataset`` (the groups). xarray rejects the name only
    when `to_datatree()` assembles the groups at the end, after both predictive
    drivers have run. The coordinate helpers still run first.
    """
    _fail_before_the_draws(monkeypatch)
    posterior = {
        "drift_scale": jnp.ones(4),
        "sigma": jnp.ones(4),
        "trend/drift": jnp.zeros((4, 6, 1)),
    }
    with pytest.raises(ValueError, match=r"posterior sites \['trend/drift'\] have names"):
        to_datatree(random.PRNGKey(2), _model(), posterior, jnp.zeros((6, 1)), empty_covariates(8))


def _trend(covariates: Array, data: Array | None = None) -> Array:
    """A latent random-walk building block, the scoped component of issue #238."""
    h = Horizon.from_data(covariates, data)
    return jnp.cumsum(innovations(h, "drift", dist.Normal(0.0, 1.0)), axis=-2)


def _scoped_trend_model(divider: str) -> ForecastModel:
    """The issue #238 model: only the latent block is scoped, ``predict`` stays outside."""

    def model(covariates: Array, data: Array | None = None) -> None:
        h = Horizon.from_data(covariates, data)
        level = scope(_trend, prefix="trend", divider=divider)(covariates, data)
        predict(h, dist.Normal(0.0, 0.1), level)

    return model


def test_to_datatree_scoped_latent_exports_with_the_advice_of_the_error() -> None:
    """Issue #238: the default divider raises by name; the advice exports the same fit.

    The message says to scope with ``divider="_"`` and rename the posterior
    keys together instead of fitting again. The divider changes only the
    names: the ``_`` model with the renamed posterior must give the in-sample
    draws of the ``/`` model with the original posterior, which the drivers
    accept with ``/`` names, and the export must hold the renamed variable.
    """
    key = random.PRNGKey(0)
    posterior = {"trend/drift": random.normal(random.PRNGKey(1), (4, 6, 1))}
    data, covariates = jnp.zeros((6, 1)), empty_covariates(6)
    with pytest.raises(ValueError, match=r"divider='_'.*for example 'trend_drift'"):
        to_datatree(key, _scoped_trend_model("/"), posterior, data, covariates)

    renamed = {name.replace("/", "_"): value for name, value in posterior.items()}
    good = predict_in_sample(key, _scoped_trend_model("_"), renamed, covariates)
    np.testing.assert_array_equal(
        good, predict_in_sample(key, _scoped_trend_model("/"), posterior, covariates)
    )
    np.testing.assert_allclose(good, jnp.cumsum(posterior["trend/drift"], axis=-2), atol=0.5)
    tree = to_datatree(key, _scoped_trend_model("_"), renamed, data, covariates)
    assert set(tree["posterior"].data_vars) == {"trend_drift"}
    assert tree["posterior_predictive"]["obs"].shape == (1, 4, 6, 1)


def _drift_component(covariates: Array, data: Array | None = None) -> None:
    h = Horizon.from_data(covariates, data)
    innovations(h, "drift", dist.Normal(0.0, 1.0))


def _scoped_time_reparam_model(divider: str, *, reparam: bool = True) -> ForecastModel:
    """The ``time_reparam`` Notes example: a reparameterized component under a scope.

    With ``reparam=False`` the component is the plain one, so the model has the
    sample site ``a<divider>drift`` and no auxiliary site.
    """
    block = time_reparam(_drift_component, "haar") if reparam else _drift_component
    component = scope(block, prefix="a", divider=divider)

    def model(covariates: Array, data: Array | None = None) -> None:
        h = Horizon.from_data(covariates, data)
        component(covariates, data)
        predict(h, dist.Normal(0.0, 0.1), jnp.zeros((h.duration, 1)))

    return model


def _prior_draws(model: ForecastModel, names: list[str], data: Array) -> dict[str, Array]:
    """Prior draws of the in-sample sites ``names``, as a posterior stand-in."""
    covariates = empty_covariates(data.shape[-2])
    draws = Predictive(model, num_samples=4)(random.PRNGKey(1), covariates, data)
    return {name: draws[name] for name in names}


def test_to_datatree_scoped_time_reparam_exports_with_the_underscore_divider() -> None:
    """The ``time_reparam`` Notes example exports only with ``divider="_"``.

    The transform finds the ``time`` plate by its own name, so it targets
    ``drift`` under either divider; only the names of the two sites change.
    """
    data, covariates = jnp.zeros((6, 1)), empty_covariates(8)
    slash_model = _scoped_time_reparam_model("/")
    slash_names = ["a/drift", "a/drift_haar"]
    with pytest.raises(ValueError, match=re.escape(f"posterior sites {slash_names} have names")):
        to_datatree(
            random.PRNGKey(0),
            slash_model,
            _prior_draws(slash_model, slash_names, data),
            data,
            covariates,
        )

    model = _scoped_time_reparam_model("_")
    names = ["a_drift", "a_drift_haar"]
    tree = to_datatree(
        random.PRNGKey(0), model, _prior_draws(model, names, data), data, covariates
    )
    assert set(tree["posterior"].data_vars) == set(names)
    assert {"predictions", "predictions_constant_data"} <= set(tree.children)


def test_to_datatree_rejects_a_half_applied_divider_rename(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #277: renamed keys with the model still on ``/`` raise before any draw.

    The drivers would ignore ``trend_drift`` and draw ``trend/drift`` from the
    prior; the export names both and raises before the host transfer.
    """
    posterior = {"trend_drift": random.normal(random.PRNGKey(1), (4, 6, 1))}
    data, covariates = jnp.zeros((6, 1)), empty_covariates(8)
    _fail_before_the_draws(monkeypatch)
    with pytest.raises(ValueError, match=r"'trend_drift'.*'trend/drift'") as excinfo:
        to_datatree(random.PRNGKey(0), _scoped_trend_model("/"), posterior, data, covariates)
    assert "divider='_'" in str(excinfo.value)


def _time_reparam_svi(t: int = 18) -> tuple[ForecastModel, AutoNormal, dict[str, Array]]:
    """A short ``AutoNormal`` fit of the Haar-reparameterized random walk."""
    model = time_reparam(rw_model, "haar")
    guide = AutoNormal(model)
    svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    result = svi.run(random.PRNGKey(1), 20, empty_covariates(t), _series(t), progress_bar=False)
    return model, guide, result.params


def test_to_datatree_rejects_the_guide_draws_of_a_time_reparam_fit_with_the_plain_model() -> None:
    """Issue #277: ``Predictive(guide)`` draws hold ``drift_haar`` and no ``drift``.

    With the plain model ``drift`` is a latent sample site without a posterior
    key, so the drivers would draw it from the prior.
    """
    model, guide, params = _time_reparam_svi()
    data, covariates = _series(), empty_covariates(18)
    posterior = Predictive(guide, params=params, num_samples=4)(
        random.PRNGKey(2), covariates, data
    )
    assert "drift_haar" in posterior
    assert "drift" not in posterior
    with pytest.raises(ValueError, match=r"'drift_haar'.*'drift'") as excinfo:
        to_datatree(random.PRNGKey(0), rw_model, posterior, data, covariates)
    assert "time_reparam" in str(excinfo.value)
    tree = to_datatree(random.PRNGKey(0), model, posterior, data, covariates)
    assert "drift_haar" in tree["posterior"].data_vars


def test_to_datatree_rejects_a_scoped_time_reparam_key_with_the_plain_scoped_model() -> None:
    """Issue #277: ``a_drift_haar`` with the plain model, whose site is ``a_drift``."""
    data, covariates = jnp.zeros((6, 1)), empty_covariates(6)
    posterior = _prior_draws(_scoped_time_reparam_model("_"), ["a_drift_haar"], data)
    with pytest.raises(ValueError, match=r"'a_drift_haar'.*'a_drift'"):
        to_datatree(
            random.PRNGKey(0),
            _scoped_time_reparam_model("_", reparam=False),
            posterior,
            data,
            covariates,
        )


def _drift_model(loc_scale: bool) -> ForecastModel:
    """A random walk whose ``drift`` innovations use ``LocScaleReparam(0)`` or not."""

    def model(covariates: Array, data: Array | None = None) -> None:
        h = Horizon.from_data(covariates, data)
        reparam = LocScaleReparam(0) if loc_scale else None
        drift = innovations(h, "drift", dist.Normal(0.0, 0.1), reparam=reparam)
        predict(h, dist.Normal(0.0, 0.1), jnp.cumsum(drift, axis=-2))

    return model


@pytest.mark.parametrize(
    ("wrap_fit", "wrap_export", "key", "site"),
    [
        (False, False, "drift_decentered", "drift"),
        (True, False, "drift_decentered_haar", "drift"),
        (True, True, "drift_decentered_haar", "drift_haar"),
    ],
    ids=["loc_scale", "loc_scale_and_time_reparam", "time_reparam_without_loc_scale"],
)
def test_to_datatree_rejects_the_guide_draws_of_a_loc_scale_fit_with_the_plain_model(
    wrap_fit: bool, wrap_export: bool, key: str, site: str
) -> None:
    """Issue #277: ``LocScaleReparam`` renames the latent to ``drift_decentered``.

    The guide draws of such a fit hold only ``drift_decentered`` (or
    ``drift_decentered_haar`` under ``time_reparam``). A model without the
    reparam has the site ``drift``, or ``drift_haar`` when it is wrapped with
    ``time_reparam`` too, and that site would be drawn from the prior.
    """
    fit_model = _drift_model(loc_scale=True)
    fit_model = time_reparam(fit_model, "haar") if wrap_fit else fit_model
    export_model = _drift_model(loc_scale=False)
    export_model = time_reparam(export_model, "haar") if wrap_export else export_model
    data, covariates = _series(), empty_covariates(18)
    guide = AutoNormal(fit_model)
    svi = SVI(fit_model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    params = svi.run(random.PRNGKey(1), 20, covariates, data, progress_bar=False).params
    posterior = Predictive(guide, params=params, num_samples=4)(
        random.PRNGKey(2), covariates, data
    )
    assert set(posterior) == {key}
    with pytest.raises(ValueError, match=rf"'{key}' for site '{site}'") as excinfo:
        to_datatree(random.PRNGKey(0), export_model, posterior, data, covariates)
    assert "LocScaleReparam" in str(excinfo.value)
    to_datatree(random.PRNGKey(0), fit_model, posterior, data, covariates)


def test_to_datatree_accepts_derived_keys_named_after_obs() -> None:
    """Issue #277: ``obs`` is the likelihood, never a latent the posterior should hold.

    The check traces the model without data, so ``obs`` is an unobserved site
    with no posterior key; a derived key such as ``obs_decentered`` must not
    be read as a reparameterized ``obs``.
    """
    posterior, data, covariates = _svi_posterior(8)
    derived = {name: jnp.zeros((8,)) for name in ("obs_decentered", "obs_haar", "obs_dct")}
    tree = to_datatree(random.PRNGKey(0), rw_model, {**posterior, **derived}, data, covariates)
    assert set(derived) <= set(tree["posterior"].data_vars)


def test_to_datatree_exports_a_loc_scale_posterior_that_holds_the_site() -> None:
    """Issue #277: ``draw_posterior`` also holds the deterministic ``drift``, so nothing raises."""
    fit_model = _drift_model(loc_scale=True)
    data, covariates = _series(), empty_covariates(18)
    guide = AutoNormal(fit_model)
    svi = SVI(fit_model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    params = svi.run(random.PRNGKey(1), 20, covariates, data, progress_bar=False).params
    posterior = cast(
        "dict[str, Array]", draw_posterior(random.PRNGKey(3), guide, params, 4, device=None)
    )
    assert {"drift", "drift_decentered"} <= set(posterior)
    plain = _drift_model(loc_scale=False)
    tree = to_datatree(random.PRNGKey(0), plain, posterior, data, covariates)
    np.testing.assert_array_equal(
        tree["posterior_predictive"]["obs"].to_numpy()[0],
        predict_in_sample(random.PRNGKey(0), plain, posterior, covariates),
    )


def test_to_datatree_exports_a_time_reparam_posterior_with_the_plain_model() -> None:
    """Issue #277: ``draw_posterior`` holds ``drift`` next to ``drift_haar``, so nothing raises.

    The plain model substitutes ``drift`` itself, so its in-sample draws are
    those of the wrapped model, which recomputes ``drift`` from ``drift_haar``.
    """
    model, guide, params = _time_reparam_svi()
    data, covariates = _series(), empty_covariates(18)
    posterior = cast(
        "dict[str, Array]", draw_posterior(random.PRNGKey(3), guide, params, 4, device=None)
    )
    assert {"drift", "drift_haar"} <= set(posterior)
    plain = to_datatree(random.PRNGKey(0), rw_model, posterior, data, covariates)
    wrapped = to_datatree(random.PRNGKey(0), model, posterior, data, covariates)
    assert set(plain["posterior"].data_vars) == set(posterior)
    np.testing.assert_allclose(
        plain["posterior_predictive"]["obs"], wrapped["posterior_predictive"]["obs"], atol=1e-5
    )


def test_to_datatree_accepts_keys_that_name_no_missing_site() -> None:
    """Issue #277: ``_auto_latent`` and a derived key are stored and change no draw.

    ``Predictive(guide)`` over an ``AutoContinuous`` guide returns
    ``_auto_latent`` next to the latents, and users add derived quantities to
    land them in the ``posterior`` group; neither names a site of the model.
    """
    data, covariates = _series(), empty_covariates(18)
    guide = AutoDiagonalNormal(rw_model)
    svi = SVI(rw_model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    params = svi.run(random.PRNGKey(1), 20, covariates, data, progress_bar=False).params
    posterior = Predictive(guide, params=params, num_samples=4)(
        random.PRNGKey(2), covariates, data
    )
    assert "_auto_latent" in posterior
    posterior["level"] = jnp.cumsum(posterior["drift"], axis=-2)
    tree = to_datatree(random.PRNGKey(0), rw_model, posterior, data, covariates)
    assert {"_auto_latent", "level"} <= set(tree["posterior"].data_vars)
    np.testing.assert_array_equal(
        tree["posterior_predictive"]["obs"].to_numpy()[0],
        predict_in_sample(random.PRNGKey(0), rw_model, posterior, covariates),
    )


def _flat_scale_model(covariates: Array, data: Array | None = None) -> None:
    """A random walk whose noise scale has a flat prior that cannot be sampled.

    ``ImproperUniform`` has no ``sample``: NUTS fits it, and the drivers never
    sample it because ``Predictive`` substitutes the posterior value first.
    """
    h = Horizon.from_data(covariates, data)
    flat = dist.ImproperUniform(dist.constraints.positive, (), ())
    sigma = jnp.asarray(numpyro.sample("sigma", flat))
    drift = innovations(h, "drift", dist.Normal(0.0, 0.1))
    predict(h, dist.Normal(0.0, sigma), jnp.cumsum(drift, axis=-2))


def test_to_datatree_site_check_substitutes_the_posterior_like_the_drivers() -> None:
    """Issue #277: a latent with a sample-less prior exports, as it does without the check.

    The check traces the model with the posterior substituted, as ``Predictive``
    does, so it never samples a site that the posterior provides.
    """
    data, covariates = _series(), empty_covariates(18)
    posterior = {"sigma": jnp.full((4,), 0.3), "drift": jnp.zeros((4, 18, 1))}
    tree = to_datatree(random.PRNGKey(0), _flat_scale_model, posterior, data, covariates)
    np.testing.assert_array_equal(
        tree["posterior_predictive"]["obs"].to_numpy()[0],
        predict_in_sample(random.PRNGKey(0), _flat_scale_model, posterior, covariates),
    )


def test_to_datatree_site_check_keeps_the_draws_of_the_drivers() -> None:
    """Issue #277: the site check draws nothing, so a valid export equals the drivers' draws."""
    posterior, data, _ = _svi_posterior(8)
    covariates = empty_covariates(18 + 3)
    tree = to_datatree(random.PRNGKey(5), rw_model, posterior, data, covariates)
    key_pred, key_forecast = random.split(random.PRNGKey(5), 2)
    np.testing.assert_array_equal(
        tree["posterior_predictive"]["obs"].to_numpy()[0],
        predict_in_sample(key_pred, rw_model, posterior, covariates[:18], device="host"),
    )
    np.testing.assert_array_equal(
        tree["predictions"]["obs"].to_numpy()[0],
        forecast(key_forecast, rw_model, posterior, data, covariates, device="host"),
    )


def test_site_check_compiles_nothing(
    count_compilations: Callable[[], AbstractContextManager[types.SimpleNamespace]],
) -> None:
    """Issue #277: the site check traces the model abstractly, with no backend compile.

    Every argument is built before the counting window, so only the check's own
    work is counted (a key or a ``jnp.zeros`` built inside it compiles when the
    test runs alone).
    """
    key = random.PRNGKey(0)
    renamed = {"trend_drift": jnp.zeros((4, 6, 1))}
    matching = {"trend/drift": jnp.zeros((4, 6, 1))}
    covariates = empty_covariates(6)

    def fresh_model(covariates: Array, data: Array | None = None) -> None:
        _scoped_trend_model("/")(covariates, data)

    with count_compilations() as tally, pytest.raises(ValueError, match="'trend/drift'"):
        _require_posterior_names_match_sites(key, fresh_model, renamed, covariates)
    assert tally.count == 0
    with count_compilations() as tally:
        _require_posterior_names_match_sites(key, fresh_model, matching, covariates)
    assert tally.count == 0


def _always_future_model(covariates: Array, data: Array | None = None) -> None:
    """A random walk that registers its ``eps_future`` sample site on every call.

    At horizon 0 the site has shape ``(0, 1)``; a training run records an empty
    leaf for it, which ``predict_in_sample`` drops before ``Predictive``.
    """
    h = Horizon.from_data(covariates, data)
    eps = numpyro.sample("eps", dist.Normal(0.0, 0.1).expand([h.t_obs, 1]).to_event(2))
    future = dist.Normal(0.0, 0.1).expand([h.future, 1]).to_event(2)
    eps_future = numpyro.sample("eps_future", future)
    level = jnp.cumsum(jnp.concatenate([eps, eps_future], axis=-2), axis=-2)
    predict(h, dist.Normal(0.0, 0.1), level)


def test_site_check_drops_the_empty_horizon_keys_like_the_drivers() -> None:
    """Issue #277: an empty horizon key is dropped, as ``predict_in_sample`` drops it.

    The leaf has no obs axis, so substituting it would break the concatenation
    that the driver never sees.
    """
    data, covariates = _series(), empty_covariates(18)
    posterior = {"eps": jnp.zeros((4, 18, 1)), "eps_future": jnp.zeros((4, 0))}
    tree = to_datatree(random.PRNGKey(0), _always_future_model, posterior, data, covariates)
    np.testing.assert_array_equal(
        tree["posterior_predictive"]["obs"].to_numpy()[0],
        predict_in_sample(random.PRNGKey(0), _always_future_model, posterior, covariates),
    )


def test_to_datatree_rejects_data_without_observations() -> None:
    posterior = {"level": jnp.zeros(4), "drift": jnp.zeros((4, 0, 1))}
    with pytest.raises(ValueError, match=r"data has no observed time steps \(shape \(0, 1\)\)"):
        to_datatree(random.PRNGKey(2), _model(), posterior, jnp.zeros((0, 1)), empty_covariates(8))


def test_to_datatree_coords_reach_forecast_groups() -> None:
    """User coords propagate to the forecast groups; the forecast time coordinate wins."""
    posterior, data, _ = _mcmc_posterior(num_chains=1)
    n = data.shape[-2]
    labels = ["x0", "x1"]
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        jnp.zeros((n + 3, 2)),
        coords={"covariate_dim": labels},
    )
    np.testing.assert_array_equal(tree["constant_data"].coords["covariate_dim"].values, labels)
    np.testing.assert_array_equal(
        tree["predictions_constant_data"].coords["covariate_dim"].values, labels
    )
    np.testing.assert_array_equal(tree["predictions"].coords["time"].values, np.arange(n, n + 3))


def test_to_datatree_covariate_dims_panel_tensor() -> None:
    """3-D (channel, time, series) covariates keep their layout under covariate_dims."""
    posterior, data, _ = _svi_posterior(num_draws=40)
    n = data.shape[-2]
    labels = ["availability", "discount", "holiday"]
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        jnp.zeros((3, n + 2, 1)),
        coords={"channel": labels},
        covariate_dims=["channel", "time", "series"],
    )
    const = tree["constant_data"]["covariates"]
    assert const.dims == ("channel", "time", "series")
    assert const.sizes == {"channel": 3, "time": n, "series": 1}
    np.testing.assert_array_equal(const.coords["channel"].values, labels)
    future = tree["predictions_constant_data"]["covariates"]
    assert future.dims == ("channel", "time", "series")
    assert future.sizes == {"channel": 3, "time": 2, "series": 1}
    np.testing.assert_array_equal(future.coords["channel"].values, labels)


def test_to_datatree_rejects_wrong_covariate_dims_length() -> None:
    """A covariate_dims length mismatch raises a clear error before any sampling."""
    posterior, data, covariates = _mcmc_posterior()
    with pytest.raises(ValueError, match="covariate_dims"):
        to_datatree(
            random.PRNGKey(2),
            _model(),
            posterior,
            data,
            covariates,
            num_chains=2,
            covariate_dims=["time"],
        )


def test_add_forecast_groups_covariate_dims() -> None:
    """add_forecast_groups stores tensor covariates under the given dim names."""
    posterior, data, _ = _mcmc_posterior()
    n = data.shape[-2]
    future_covariates = jnp.zeros((2, n + 5, 1))
    fc = forecast(random.PRNGKey(4), _model(), posterior, data, future_covariates)
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        future_covariates[..., :n, :],
        num_chains=2,
        covariate_dims=["channel", "time", "series"],
    )
    out = add_forecast_groups(
        tree,
        fc,
        future_covariates[..., n:, :],
        covariate_dims=["channel", "time", "series"],
    )
    future = out["predictions_constant_data"]["covariates"]
    assert future.dims == ("channel", "time", "series")
    assert future.sizes == {"channel": 2, "time": 5, "series": 1}


def test_add_forecast_groups_inherits_covariate_dims() -> None:
    """Omitted covariate_dims inherits the names stored on the tree's constant_data.

    Before the cross-check, custom but still 2-D names (here ``feature`` for the
    trailing axis) were silently replaced by the default ``covariate_dim``,
    leaving constant_data and predictions_constant_data disagreeing on axis
    names.
    """
    posterior, data, covariates = _mcmc_posterior()
    n = data.shape[-2]
    future_covariates = empty_covariates(n + 5)
    fc = forecast(random.PRNGKey(4), _model(), posterior, data, future_covariates)
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        covariates,
        num_chains=2,
        covariate_dims=["time", "feature"],
    )
    out = add_forecast_groups(tree, fc, future_covariates[n:])
    assert out["constant_data"]["covariates"].dims == ("time", "feature")
    assert out["predictions_constant_data"]["covariates"].dims == ("time", "feature")


def test_add_forecast_groups_rejects_mismatched_covariate_dims() -> None:
    """Explicit covariate_dims disagreeing with the tree's stored names raise."""
    from numpyro_forecast.exceptions import CovariateDimsError

    posterior, data, covariates = _mcmc_posterior()
    n = data.shape[-2]
    future_covariates = empty_covariates(n + 5)
    fc = forecast(random.PRNGKey(4), _model(), posterior, data, future_covariates)
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        covariates,
        num_chains=2,
        covariate_dims=["time", "feature"],
    )
    with pytest.raises(CovariateDimsError, match="disagree with the names"):
        add_forecast_groups(
            tree, fc, future_covariates[n:], covariate_dims=["time", "covariate_dim"]
        )


def test_add_forecast_groups_inherited_dims_reject_wrong_ndim() -> None:
    """Inherited dims that cannot cover every covariates_future axis raise by name."""
    from numpyro_forecast.exceptions import CovariateDimsError

    posterior, data, _ = _mcmc_posterior()
    n = data.shape[-2]
    insample_covariates = jnp.zeros((2, n, 1))
    future_covariates = empty_covariates(n + 5)
    fc = forecast(random.PRNGKey(4), _model(), posterior, data, future_covariates)
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        insample_covariates,
        num_chains=2,
        covariate_dims=["channel", "time", "series"],
    )
    with pytest.raises(CovariateDimsError, match="carry 3 axis names"):
        add_forecast_groups(tree, fc, future_covariates[n:])


def _panel_body(h: Horizon, covariates: Array) -> None:
    """A model whose predictor takes the ``(batch, time, obs)`` layout of ``covariates``."""
    sigma = numpyro.sample("sigma", dist.LogNormal(-1.0, 0.5))
    drift = innovations(h, "drift", dist.Normal(0.0, 0.1))
    predict(h, dist.Normal(0.0, sigma), covariates + jnp.cumsum(drift, axis=-2))


def _panel(
    batch: int, t: int, horizon: int, num_draws: int = 4
) -> tuple[ForecastModel, dict[str, Array], Array, Array]:
    """A batched export setup: ``data`` of shape ``(batch, t, 2)`` with distinct values."""
    data = jnp.arange(batch * t * 2, dtype=jnp.float32).reshape(batch, t, 2)
    covariates = jnp.zeros((batch, t + horizon, 2))
    posterior = {"sigma": jnp.full((num_draws,), 0.3), "drift": jnp.zeros((num_draws, t, 1))}
    return as_model(_panel_body), posterior, data, covariates


@pytest.mark.parametrize(
    ("batch", "t", "horizon"),
    [(3, 5, 0), (3, 5, 2), (5, 5, 0), (5, 5, 2)],
    ids=["batch-ne-time", "batch-ne-time-horizon", "batch-eq-time", "batch-eq-time-horizon"],
)
def test_to_datatree_batched_data_keeps_time_at_axis_minus_two(
    batch: int, t: int, horizon: int
) -> None:
    """``(batch, time, obs)`` data puts the ``time`` dim on axis -2 of every ``obs`` group.

    The fixed ``("time", "obs_dim")`` names used to land on the batch and time
    axes: a batch size other than the time length failed with a size conflict,
    and an equal one exported a tree whose ``sel(time=k)`` returned batch row
    ``k``.
    """
    model, posterior, data, covariates = _panel(batch, t, horizon)
    tree = to_datatree(
        random.PRNGKey(1),
        model,
        posterior,
        data,
        covariates,
        covariate_dims=["batch", "time", "covariate_dim"],
    )
    dims = ("obs_batch_0", "time", "obs_dim")
    observed = tree["observed_data"]["obs"]
    assert observed.dims == dims
    for k in range(t):
        np.testing.assert_array_equal(observed.sel(time=k).values, np.asarray(data)[..., k, :])
    assert tree["posterior_predictive"]["obs"].dims == ("chain", "draw", *dims)
    if horizon:
        predictions = tree["predictions"]["obs"]
        assert predictions.dims == ("chain", "draw", *dims)
        np.testing.assert_array_equal(predictions.coords["time"].values, np.arange(t, t + horizon))


def test_to_datatree_obs_dims_name_every_data_axis() -> None:
    """``obs_dims`` names the axes of all three ``obs`` groups, which share the user coords."""
    model, posterior, data, covariates = _panel(3, 5, 2)
    origins = ["SFO", "OAK", "SJC"]
    tree = to_datatree(
        random.PRNGKey(1),
        model,
        posterior,
        data,
        covariates,
        coords={"origin": origins},
        covariate_dims=["origin", "time", "covariate_dim"],
        obs_dims=["origin", "time", "destin"],
    )
    for group in ("observed_data", "posterior_predictive", "predictions"):
        obs = tree[group]["obs"]
        assert obs.dims[-3:] == ("origin", "time", "destin")
        np.testing.assert_array_equal(obs.coords["origin"].values, origins)
    np.testing.assert_array_equal(
        tree["observed_data"]["obs"].sel(origin="OAK").values, np.asarray(data)[1]
    )


_LEVEL_COVARIATE_DIMS = ["covariate", "time", "obs_dim"]
_LEVEL_COORDS = {"covariate": ["sales", "availability"], "obs_dim": ["s1", "s2"]}


def _level_model(covariates: Array, data: Array | None = None) -> None:
    """``obs = level + covariates[1]`` over two series, for ``(covariate, time, k)`` covariates.

    The near-zero observation noise makes every draw equal its own posterior
    ``level`` plus the covariate, so a forecast group can be checked against
    the posterior draw by draw. ``k`` is ``2`` or ``1`` (one column broadcast
    over both series).
    """
    h = Horizon.from_data(covariates, data)
    level = jnp.asarray(numpyro.sample("level", dist.Normal(0.0, 1.0)))
    predict(h, dist.Normal(0.0, 1e-6), level + covariates[1] + jnp.zeros(2))


def _level_tree(
    posterior: Mapping[str, ArrayLike],
    covariates: Array,
    covariate_dims: list[str] = _LEVEL_COVARIATE_DIMS,
    coords: Mapping[str, list[str]] = _LEVEL_COORDS,
    num_chains: int = 4,
) -> xarray.DataTree:
    """Export `_level_model` on ``(4, 2)`` data with the given chains and labels."""
    return to_datatree(
        random.PRNGKey(0),
        _level_model,
        posterior,
        jnp.ones((4, 2)),
        covariates,
        num_chains=num_chains,
        covariate_dims=covariate_dims,
        coords=coords,
    )


@pytest.mark.parametrize(
    ("obs_dims", "match"),
    [
        (["time", "obs_dim"], r"obs_dims has 2 names \['time', 'obs_dim'\] but data has 3"),
        (["origin", "date", "destin"], r"obs_dims must name the time axis \(axis -2\) 'time'"),
        (["obs_dim", "time", "obs_dim"], r"obs_dims repeats a name"),
        (["chain", "time", "obs_dim"], r"obs_dims uses the sample dimension names \['chain'\]"),
    ],
)
def test_to_datatree_rejects_malformed_obs_dims(obs_dims: list[str], match: str) -> None:
    model, posterior, data, covariates = _panel(3, 5, 0)
    with pytest.raises(ValueError, match=match):
        to_datatree(
            random.PRNGKey(1),
            model,
            posterior,
            data,
            covariates,
            covariate_dims=["origin", "time", "covariate_dim"],
            obs_dims=obs_dims,
        )


def test_to_datatree_rejects_obs_draws_with_more_axes_than_data() -> None:
    """A model whose ``obs`` site has more axes than ``data`` raises instead of mislabeling.

    With a batch size equal to the time length, the auto-named extra axis used
    to export without an error, with ``time`` on the batch axis.
    """
    model, posterior, _, covariates = _panel(5, 5, 0)
    with pytest.raises(
        ValueError, match=r"the in-sample predictive draws have shape \(5, 5, 2\) per draw"
    ):
        to_datatree(
            random.PRNGKey(1),
            model,
            posterior,
            jnp.zeros((5, 2)),
            covariates,
            covariate_dims=["batch", "time", "covariate_dim"],
        )


def _shared_level_model(covariates: Array, data: Array | None = None) -> None:
    """A level shared by every series, with a ``(duration, 1)`` predictor and no series plate."""
    h = Horizon.from_data(covariates, data)
    level = numpyro.sample("level", dist.Normal(0.0, 1.0))
    predict(h, dist.Normal(0.0, 1.0), jnp.full((h.duration, 1), level))


def test_to_datatree_rejects_in_sample_draws_narrower_than_data() -> None:
    """Issue #259: one in-sample column for three observed series raises.

    `~~numpyro_forecast.predictive.predict_in_sample()` calls the model with
    ``data=None``, so a predictor shared across series without a series plate
    draws one column. The export wrote it next to the three observed columns
    without an error.
    """
    with pytest.raises(
        ValueError,
        match=r"the in-sample predictive draws have shape \(5, 1\) per draw, but data has "
        r"shape \(5, 3\)",
    ):
        to_datatree(
            random.PRNGKey(1),
            _shared_level_model,
            {"level": jnp.zeros(4)},
            jnp.zeros((5, 3)),
            empty_covariates(5),
        )


def test_to_datatree_drops_an_obs_key_from_the_posterior() -> None:
    """Issue #260: an ``"obs"`` key is neither a posterior variable nor a pin on the draws.

    Merged from a ``Predictive`` call with ``data``, it used to export the data
    once per draw in the ``posterior`` group and as every in-sample draw.
    """
    t = 6
    covariates = empty_covariates(t)
    data = 0.1 * random.normal(random.PRNGKey(0), (t, 1))
    posterior = {"drift_scale": jnp.ones(4), "sigma": jnp.ones(4), "drift": jnp.zeros((4, t, 1))}
    observed = Predictive(rw_model, posterior_samples=posterior)(
        random.PRNGKey(1), covariates, data
    )
    tree = to_datatree(random.PRNGKey(2), rw_model, {**posterior, **observed}, data, covariates)
    assert set(tree["posterior"].data_vars) == set(posterior)
    in_sample = np.asarray(tree["posterior_predictive"]["obs"])
    assert not np.allclose(in_sample, np.asarray(data))


@pytest.mark.parametrize(
    ("obs_dims", "coords"),
    [(None, None), (["origin", "time", "destin"], {"origin": ["SFO", "OAK", "SJC"]})],
    ids=["default-names", "named-and-labeled"],
)
def test_add_forecast_groups_lays_out_batched_forecast_like_to_datatree(
    obs_dims: list[str] | None, coords: dict[str, list[str]] | None
) -> None:
    """A ``(sample, batch, future, obs)`` forecast gets the forecast groups of `to_datatree()`.

    Both forecast groups take the dimension names and labels of their in-sample
    counterparts, so label-based selection works the same whichever route
    attached the forecast.
    """
    model, posterior, data, covariates = _panel(3, 5, 2)
    n = data.shape[-2]
    covariate_dims = ["origin", "time", "covariate_dim"]
    one_call = to_datatree(
        random.PRNGKey(1),
        model,
        posterior,
        data,
        covariates,
        coords=coords,
        covariate_dims=covariate_dims,
        obs_dims=obs_dims,
    )
    tree = to_datatree(
        random.PRNGKey(1),
        model,
        posterior,
        data,
        covariates[:, :n],
        coords=coords,
        covariate_dims=covariate_dims,
        obs_dims=obs_dims,
    )
    fc = forecast(random.PRNGKey(4), model, posterior, data, covariates)
    out = add_forecast_groups(tree, fc, covariates[:, n:])
    for group, name in (("predictions", "obs"), ("predictions_constant_data", "covariates")):
        expected = one_call[group][name]
        actual = out[group][name]
        assert actual.dims == expected.dims
        for dim in expected.dims:
            np.testing.assert_array_equal(actual.coords[dim].values, expected.coords[dim].values)
    np.testing.assert_array_equal(np.asarray(out["predictions"]["obs"])[0], np.asarray(fc))


def test_add_forecast_groups_rejects_forecast_layout_mismatch() -> None:
    """A forecast with other axes than the tree's stored ``obs`` raises by name."""
    model, posterior, data, covariates = _panel(3, 5, 2)
    n = data.shape[-2]
    tree = to_datatree(
        random.PRNGKey(1),
        model,
        posterior,
        data,
        covariates[:, :n],
        covariate_dims=["origin", "time", "covariate_dim"],
    )
    fc = forecast(random.PRNGKey(4), model, posterior, data, covariates)
    with pytest.raises(ValueError, match=r"forecast_samples have shape \(2, 2\) per draw"):
        add_forecast_groups(tree, fc[:, 0], covariates[:, n:])


def test_add_forecast_groups_squeezed_observed_data_takes_default_names() -> None:
    """An ``observed_data`` squeezed to one series does not block the forecast groups.

    The example notebooks select one series with ``isel(obs_dim=0)`` before
    plotting. Its stored ``obs`` has no time axis at -2 to inherit, so the
    forecast takes the default names.
    """
    posterior, data, covariates = _svi_posterior(num_draws=10)
    n = data.shape[-2]
    future_covariates = empty_covariates(n + 3)
    fc = forecast(random.PRNGKey(4), _model(), posterior, data, future_covariates)
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates)
    tree["observed_data"] = tree["observed_data"].dataset.isel(obs_dim=0)
    out = add_forecast_groups(tree, fc, future_covariates[n:])
    assert out["predictions"]["obs"].dims == ("chain", "draw", "time", "obs_dim")


@pytest.mark.parametrize(
    ("covariate_dims", "coords", "width"),
    [
        pytest.param(_LEVEL_COVARIATE_DIMS, _LEVEL_COORDS, 2, id="named-labels"),
        pytest.param(["covariate", "step", "obs_dim"], _LEVEL_COORDS, 2, id="time-named-step"),
        pytest.param(
            _LEVEL_COVARIATE_DIMS, {"covariate": ["sales", "availability"]}, 1, id="broadcast"
        ),
    ],
)
def test_add_forecast_groups_matches_to_datatree_horizon_route(
    covariate_dims: list[str], coords: dict[str, list[str]], width: int
) -> None:
    """Both forecast routes build the same groups: chain split, draw order and labels.

    Regression for #176: ``add_forecast_groups`` stored the draws as one
    pseudo-chain and dropped the user coordinates, so arithmetic with the
    4-chain posterior silently kept 5 of 20 draws and the labels fell back to
    integers.
    """
    posterior = {"level": jnp.arange(20, dtype=jnp.float32)}
    covariates = jnp.ones((2, 6, width))
    one_call = _level_tree(posterior, covariates, covariate_dims, coords)
    fc = forecast(random.PRNGKey(1), _level_model, posterior, jnp.ones((4, 2)), covariates)
    insample = _level_tree(posterior, covariates[:, :4], covariate_dims, coords)
    step_by_step = add_forecast_groups(insample, fc, covariates[:, 4:])
    for group in ("predictions", "predictions_constant_data"):
        expected = one_call[group].dataset
        xarray_testing.assert_allclose(step_by_step[group].dataset, expected, atol=1e-4)
        for name, coord in expected.coords.items():
            assert step_by_step[group].dataset.coords[name].dtype == coord.dtype, name


@pytest.mark.parametrize(
    ("selection", "sizes"),
    [
        pytest.param({"draw": slice(None, None, 2)}, {"chain": 2, "draw": 5}, id="thinned"),
        pytest.param(
            {"chain": 1, "draw": slice(None, None, 2)}, {"chain": 1, "draw": 5}, id="one-chain"
        ),
    ],
)
def test_add_forecast_groups_keeps_the_posterior_draw_labels(
    selection: dict[str, int | slice], sizes: dict[str, int]
) -> None:
    """The forecast draws take the tree's chain and draw labels, so they align with the posterior.

    A tree thinned with ``isel`` keeps the draw labels ``0, 2, 4, ...``, also
    when one selected chain leaves a posterior with no ``chain`` dimension; a
    forecast drawn from that subset must line up with it label by label.
    """
    posterior = {"level": jnp.arange(20, dtype=jnp.float32)}
    covariates = jnp.ones((2, 6, 2))
    subset = _level_tree(posterior, covariates[:, :4], num_chains=2).isel(selection)
    subset_level = np.asarray(subset["posterior"].dataset["level"]).reshape(-1)
    fc = forecast(
        random.PRNGKey(1), _level_model, {"level": subset_level}, jnp.ones((4, 2)), covariates
    )
    out = add_forecast_groups(subset, fc, covariates[:, 4:])
    residual = out["predictions"].dataset["obs"] - out["posterior"].dataset["level"]
    assert residual.sizes == {**sizes, "time": 2, "obs_dim": 2}
    np.testing.assert_allclose(residual.values, 1.0, atol=1e-4)


def _without(tree: xarray.DataTree, *groups: str) -> xarray.DataTree:
    return xarray.DataTree.from_dict(
        {name: node.dataset for name, node in tree.children.items() if name not in groups}
    )


@pytest.mark.parametrize(
    ("dropped", "sizes"),
    [
        pytest.param(("posterior",), {"chain": 2, "draw": 10}, id="posterior-predictive-layout"),
        pytest.param(
            ("posterior", "posterior_predictive"), {"chain": 1, "draw": 20}, id="one-pseudo-chain"
        ),
    ],
)
def test_add_forecast_groups_sample_layout_without_a_posterior(
    dropped: tuple[str, ...], sizes: dict[str, int]
) -> None:
    """Without ``posterior`` the draws take the ``posterior_predictive`` layout; without both, one chain."""
    covariates = jnp.ones((2, 6, 2))
    tree = _level_tree(
        {"level": jnp.arange(20, dtype=jnp.float32)}, covariates[:, :4], num_chains=2
    )
    fc = forecast(
        random.PRNGKey(1),
        _level_model,
        {"level": jnp.arange(20, dtype=jnp.float32)},
        jnp.ones((4, 2)),
        covariates,
    )
    out = add_forecast_groups(_without(tree, *dropped), fc, covariates[:, 4:])
    assert dict(out["predictions"].dataset["obs"].sizes) == {**sizes, "time": 2, "obs_dim": 2}


def test_add_forecast_groups_without_stored_obs_and_covariates_takes_the_given_layout() -> None:
    """The stored ``obs`` and ``covariates`` set the forecast layout only when the tree has them.

    With both, ``covariate_dims`` that disagree with the stored names raise
    and the forecast ``obs`` inherits the stored series labels. Without them,
    the same names are taken as given and the series get default labels.
    """
    from numpyro_forecast.exceptions import CovariateDimsError

    covariates = jnp.ones((2, 6, 2))
    tree = _level_tree(
        {"level": jnp.arange(8, dtype=jnp.float32)}, covariates[:, :4], num_chains=2
    )
    fc = forecast(
        random.PRNGKey(1),
        _level_model,
        {"level": jnp.arange(8, dtype=jnp.float32)},
        jnp.ones((4, 2)),
        covariates,
    )
    names = ["feature", "time", "obs_dim"]
    with pytest.raises(CovariateDimsError):
        add_forecast_groups(tree, fc, covariates[:, 4:], covariate_dims=names)
    assert add_forecast_groups(tree, fc, covariates[:, 4:])["predictions"].coords[
        "obs_dim"
    ].values.tolist() == ["s1", "s2"]

    bare = _without(tree, "constant_data")
    bare["observed_data"] = bare["observed_data"].dataset.drop_vars("obs")
    out = add_forecast_groups(bare, fc, covariates[:, 4:], covariate_dims=names)
    assert out["predictions_constant_data"]["covariates"].dims == tuple(names)
    assert out["predictions"]["obs"].dims == ("chain", "draw", "time", "obs_dim")
    assert out["predictions"].coords["obs_dim"].values.tolist() == [0, 1]


@pytest.mark.parametrize(
    ("forecast_shape", "future_steps", "match"),
    [
        ((10, 2, 2), 2, r"forecast_samples has 10 draws but the tree's posterior group has 20"),
        ((20, 2, 2), 1, r"covariates_future has length 1 along the time axis \(-2\) but"),
        ((20, 2, 3), 2, r"forecast_samples has size 3 along 'obs_dim' but the tree's"),
    ],
)
def test_add_forecast_groups_rejects_draws_off_the_tree_layout(
    forecast_shape: tuple[int, int, int], future_steps: int, match: str
) -> None:
    """Draws that cannot take the tree's sample layout or labels raise by name."""
    covariates = jnp.ones((2, 4 + future_steps, 2))
    tree = _level_tree({"level": jnp.arange(20, dtype=jnp.float32)}, covariates[:, :4])
    with pytest.raises(ValueError, match=match):
        add_forecast_groups(tree, np.zeros(forecast_shape), covariates[:, 4:])


def test_to_datatree_forecast_groups_via_dict_to_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    """The forecast groups also go through arviz_base.dict_to_dataset (normative rule)."""
    calls = {"count": 0}
    real = arviz_base.dict_to_dataset

    def spy(*args: object, **kwargs: object) -> object:
        calls["count"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(arviz_base, "dict_to_dataset", spy)
    posterior, data, _ = _mcmc_posterior()
    n = data.shape[-2]
    to_datatree(
        random.PRNGKey(2), _model(), posterior, data, empty_covariates(n + 2), num_chains=2
    )
    assert calls["count"] == 6


def test_all_groups_via_dict_to_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every group must be built through arviz_base.dict_to_dataset (normative rule)."""
    calls = {"count": 0}
    real = arviz_base.dict_to_dataset

    def spy(*args: object, **kwargs: object) -> object:
        calls["count"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(arviz_base, "dict_to_dataset", spy)
    posterior, data, covariates = _mcmc_posterior()
    to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, num_chains=2)
    assert calls["count"] == 4


def test_posterior_time_site_shares_time_coord() -> None:
    """A per-time posterior site listed in posterior_dims shares the tree time coord."""
    posterior, data, covariates = _mcmc_posterior()
    n = data.shape[-2]
    custom_time = list(range(200, 200 + n))
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        covariates,
        num_chains=2,
        time_coord=custom_time,
        posterior_dims={"drift": ["time", "obs_dim"]},
    )
    drift_time = tree["posterior"]["drift"].coords["time"].values
    np.testing.assert_array_equal(drift_time, custom_time)
    np.testing.assert_array_equal(
        drift_time, tree["posterior_predictive"]["obs"].coords["time"].values
    )


def test_posterior_dims_default_is_backward_compatible() -> None:
    """Without posterior_dims, per-time sites keep ArviZ's auto-named dims."""
    posterior, data, covariates = _mcmc_posterior()
    tree = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, num_chains=2)
    assert "time" not in tree["posterior"]["drift"].dims


def test_to_datatree_rejects_non_divisible_num_chains() -> None:
    """A posterior sample count not evenly divisible by num_chains raises by name."""
    posterior = nuts_samples(18, num_warmup=20, num_samples=20)
    data = _series(18)
    covariates = empty_covariates(18)
    with pytest.raises(
        ValueError, match=r"posterior sample count 20 is not evenly divisible by num_chains 3"
    ):
        to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, num_chains=3)


@pytest.mark.parametrize("num_chains", [0, -1, -2])
def test_to_datatree_rejects_non_positive_num_chains(num_chains: int) -> None:
    """``num_chains < 1`` raises by name instead of a bare ZeroDivisionError or reshape error."""
    posterior = {"level": jnp.zeros(6), "drift": jnp.zeros((6, 18, 1))}
    with pytest.raises(
        ValueError, match=rf"num_chains must be a positive integer, got {num_chains}"
    ):
        to_datatree(
            random.PRNGKey(2),
            _model(),
            posterior,
            _series(18),
            empty_covariates(18),
            num_chains=num_chains,
        )


@pytest.mark.parametrize("num_chains", [0, -3, True, False])
def test_reshape_chains_rejects_non_positive_num_chains(num_chains: int) -> None:
    with pytest.raises(ValueError, match="num_chains must be a positive integer"):
        _reshape_chains(np.zeros((6, 2)), num_chains)


def test_to_datatree_accepts_numpy_posterior() -> None:
    """A NumPy posterior dict (host-offloaded draws) passes straight through."""
    posterior, data, covariates = _mcmc_posterior(num_chains=1)
    numpy_posterior = {name: np.asarray(value) for name, value in posterior.items()}
    tree = to_datatree(random.PRNGKey(2), _model(), numpy_posterior, data, covariates)
    assert tree["posterior"].sizes["chain"] == 1
    assert tree["posterior"].sizes["draw"] == posterior["sigma"].shape[0]


def test_to_datatree_splits_rng_key_for_forecast(monkeypatch: pytest.MonkeyPatch) -> None:
    """The in-sample predictive and forecast draws receive distinct subkeys.

    Spies on the ``predict_in_sample``/``forecast`` names as looked up inside
    ``convert``; a horizon exercises both draws.
    """
    import numpyro_forecast.convert as convert_mod

    captured: dict[str, Array] = {}
    real_pred = convert_mod.predict_in_sample
    real_forecast = convert_mod.forecast

    def spy_pred(
        rng_key: Array,
        model: ForecastModel,
        posterior: dict[str, Array],
        covariates: Array,
        **kwargs: object,
    ) -> object:
        captured["pred"] = rng_key
        return real_pred(rng_key, model, posterior, covariates, **kwargs)  # ty: ignore[invalid-argument-type]

    def spy_forecast(rng_key: Array, *args: object, **kwargs: object) -> object:
        captured["forecast"] = rng_key
        return real_forecast(rng_key, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(convert_mod, "predict_in_sample", spy_pred)
    monkeypatch.setattr(convert_mod, "forecast", spy_forecast)

    posterior, data, _ = _svi_posterior(num_draws=20)
    n = data.shape[-2]
    parent = random.PRNGKey(2)
    to_datatree(parent, _model(), posterior, data, empty_covariates(n + 3))

    assert not jnp.array_equal(captured["pred"], captured["forecast"])
    assert not jnp.array_equal(captured["pred"], parent)
    assert not jnp.array_equal(captured["forecast"], parent)


def test_to_datatree_deterministic_given_key() -> None:
    """Two calls with the same rng_key produce identical trees (derived split)."""
    posterior, data, covariates = _svi_posterior(num_draws=20)
    a = to_datatree(random.PRNGKey(7), _model(), posterior, data, covariates)
    b = to_datatree(random.PRNGKey(7), _model(), posterior, data, covariates)
    np.testing.assert_array_equal(
        np.asarray(a["posterior_predictive"]["obs"]),
        np.asarray(b["posterior_predictive"]["obs"]),
    )
    np.testing.assert_array_equal(
        np.asarray(a["posterior"]["drift"]),
        np.asarray(b["posterior"]["drift"]),
    )


def _svi_posterior_with_horizon(
    num_draws: int, horizon: int = 5
) -> tuple[dict[str, Array], Array, Array]:
    posterior, data, _ = _svi_posterior(num_draws=num_draws)
    n = data.shape[-2]
    return posterior, data, empty_covariates(n + horizon)


def test_to_datatree_batch_size_groups_and_shapes() -> None:
    """Chunked predictive sampling produces the same tree layout as the default."""
    posterior, data, covariates = _svi_posterior_with_horizon(num_draws=10)
    n = data.shape[-2]
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        covariates,
        batch_size=4,
    )
    assert set(tree.children) == {
        "posterior",
        "posterior_predictive",
        "observed_data",
        "constant_data",
        "predictions",
        "predictions_constant_data",
    }
    pp = tree["posterior_predictive"]["obs"]
    assert pp.sizes == {"chain": 1, "draw": 10, "time": n, "obs_dim": 1}
    predictions = tree["predictions"]["obs"]
    assert predictions.sizes == {"chain": 1, "draw": 10, "time": 5, "obs_dim": 1}
    assert bool(np.all(np.isfinite(np.asarray(pp))))
    assert bool(np.all(np.isfinite(np.asarray(predictions))))


def test_to_datatree_batch_size_ge_samples_matches_default() -> None:
    """A batch size at or above the draw count hits the passthrough: identical tree."""
    posterior, data, covariates = _svi_posterior_with_horizon(num_draws=10)
    default = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates)
    batched = to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, batch_size=64)
    for group in default.children:
        xarray_testing.assert_equal(default[group].dataset, batched[group].dataset)


def test_to_datatree_batch_size_deterministic_given_key() -> None:
    posterior, data, covariates = _svi_posterior_with_horizon(num_draws=10)
    trees = [
        to_datatree(random.PRNGKey(7), _model(), posterior, data, covariates, batch_size=4)
        for _ in range(2)
    ]
    for group in trees[0].children:
        xarray_testing.assert_equal(trees[0][group].dataset, trees[1][group].dataset)


def test_to_datatree_rejects_non_positive_batch_size() -> None:
    """The batch-size contract is enforced at the public to_datatree surface."""
    posterior, data, covariates = _svi_posterior_with_horizon(num_draws=10)
    with pytest.raises(ValueError, match="batch_size must be positive"):
        to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, batch_size=0)


@pytest.mark.parametrize("other_device", [None, "host"])
def test_to_datatree_device_matches_cpu(other_device: str | None) -> None:
    """device is a placement knob, never a draws knob: equal trees."""
    posterior, data, covariates = _svi_posterior_with_horizon(num_draws=10)
    trees = [
        to_datatree(
            random.PRNGKey(7),
            _model(),
            posterior,
            data,
            covariates,
            batch_size=4,
            device=device,
        )
        for device in ("cpu", other_device)
    ]
    for group in trees[0].children:
        xarray_testing.assert_equal(trees[0][group].dataset, trees[1][group].dataset)


@pytest.mark.parametrize("device", ["host", None])
def test_to_datatree_forwards_device(monkeypatch: pytest.MonkeyPatch, device: str | None) -> None:
    """Both predictive calls receive the *resolved* device (default ``"host"``).

    ``to_datatree`` resolves the placement once (``"host"`` becomes the CPU
    backend device) and hands the same value to both drivers.
    """
    import numpyro_forecast.convert as convert_mod

    captured: dict[str, object] = {}
    real_pred = convert_mod.predict_in_sample
    real_forecast = convert_mod.forecast

    def spy_pred(*args: object, **kwargs: object) -> object:
        captured["predict_in_sample"] = kwargs["device"]
        return real_pred(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    def spy_forecast(*args: object, **kwargs: object) -> object:
        captured["forecast"] = kwargs["device"]
        return real_forecast(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(convert_mod, "predict_in_sample", spy_pred)
    monkeypatch.setattr(convert_mod, "forecast", spy_forecast)

    posterior, data, covariates = _svi_posterior_with_horizon(num_draws=10)
    if device is None:
        to_datatree(
            random.PRNGKey(2),
            _model(),
            posterior,
            data,
            covariates,
            batch_size=4,
            device=None,
        )
    else:
        to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, batch_size=4)
    expected = None if device is None else jax.devices("cpu")[0]
    assert captured["predict_in_sample"] == expected
    assert captured["forecast"] == expected


def test_to_datatree_forwards_numpy_sentinel_without_cpu_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a CPU backend the default ``"host"`` resolves to ``"numpy"`` for both drivers."""
    import numpyro_forecast.convert as convert_mod

    captured: dict[str, object] = {}
    real_pred = convert_mod.predict_in_sample
    real_forecast = convert_mod.forecast

    def spy_pred(*args: object, **kwargs: object) -> object:
        captured["predict_in_sample"] = kwargs["device"]
        return real_pred(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    def spy_forecast(*args: object, **kwargs: object) -> object:
        captured["forecast"] = kwargs["device"]
        return real_forecast(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(convert_mod, "predict_in_sample", spy_pred)
    monkeypatch.setattr(convert_mod, "forecast", spy_forecast)
    monkeypatch.setattr(jax, "devices", fail_devices_for("cpu"))
    posterior, data, covariates = _svi_posterior_with_horizon(num_draws=10)
    to_datatree(random.PRNGKey(2), _model(), posterior, data, covariates, batch_size=4)
    assert captured == {"predict_in_sample": "numpy", "forecast": "numpy"}


def test_to_datatree_default_works_without_cpu_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for the GPU crash: to_datatree must not need the CPU backend.

    ``numpyro.set_platform("cuda")`` restricts ``jax_platforms`` to cuda only,
    so ``jax.devices("cpu")`` raises. The default ``device="host"``
    then takes the backend-free NumPy path (one ``jax.device_get`` per chunk),
    so the export succeeds with no warning.
    """
    monkeypatch.setattr(jax, "devices", fail_devices_for("cpu"))
    posterior, data, covariates = _svi_posterior_with_horizon(num_draws=10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tree = to_datatree(random.PRNGKey(7), _model(), posterior, data, covariates, batch_size=4)
    assert "posterior_predictive" in tree.children
    assert "predictions" in tree.children


def test_to_datatree_cpu_without_cpu_backend_warns_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit ``device="cpu"`` with no CPU backend warns once per export.

    The device is resolved once and the resolved ``"numpy"`` sentinel is handed
    to both predictive drivers, so the unmet request is reported a single time.
    """
    monkeypatch.setattr(jax, "devices", fail_devices_for("cpu"))
    posterior, data, covariates = _svi_posterior_with_horizon(num_draws=10)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        tree = to_datatree(
            random.PRNGKey(7),
            _model(),
            posterior,
            data,
            covariates,
            batch_size=4,
            device="cpu",
        )
    assert "predictions" in tree.children
    fallback = [r for r in records if "falls back to device='host'" in str(r.message)]
    assert len(fallback) == 1, [str(r.message) for r in records]


def test_to_datatree_batch_size_mcmc_keeps_chain_structure() -> None:
    posterior, data, _covariates = _mcmc_posterior(num_chains=2)
    n = data.shape[-2]
    tree = to_datatree(
        random.PRNGKey(2),
        _model(),
        posterior,
        data,
        empty_covariates(n + 4),
        num_chains=2,
        batch_size=16,
    )
    pp = tree["posterior_predictive"]["obs"]
    assert pp.sizes == {"chain": 2, "draw": 50, "time": n, "obs_dim": 1}
    predictions = tree["predictions"]["obs"]
    assert predictions.sizes == {"chain": 2, "draw": 50, "time": 4, "obs_dim": 1}


def _prediction_draws(
    sample: int = 40, time: int = 12, series: int = 3
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(0)
    predictions = rng.normal(1.0, 0.3, size=(sample, time, series))
    x = np.linspace(0.0, 1.0, time)
    labels = [f"s{i}" for i in range(series)]
    return predictions, x, labels


def test_predictions_to_datatree_groups_and_dims() -> None:
    predictions, x, labels = _prediction_draws()
    tree = predictions_to_datatree(predictions, x, labels)
    assert set(tree.children) == {"posterior_predictive", "observed_data", "constant_data"}
    obs = tree["posterior_predictive"]["obs"]
    assert obs.dims == ("chain", "draw", "time", "series")
    assert tree["constant_data"]["t"].dims == ("time", "series")
    np.testing.assert_array_equal(np.asarray(tree["observed_data"].coords["time"]), x)
    assert list(tree["observed_data"].coords["series"].values) == labels
    assert tree.attrs["creation_library"] == "numpyro_forecast"


def test_predictions_to_datatree_sample_axis_becomes_chain_draw() -> None:
    predictions, x, labels = _prediction_draws()
    tree = predictions_to_datatree(predictions, x, labels)
    obs = tree["posterior_predictive"]["obs"]
    assert obs.sizes["chain"] == 1
    assert obs.sizes["draw"] == predictions.shape[0]
    np.testing.assert_allclose(np.asarray(obs)[0], predictions)


@pytest.mark.parametrize("group", ["prior_predictive", "custom predictions"])
def test_predictions_to_datatree_custom_group(group: str) -> None:
    predictions, x, labels = _prediction_draws()
    tree = predictions_to_datatree(predictions, x, labels, group=group)
    assert set(tree.children) == {group, "observed_data", "constant_data"}
    assert tree[group]["obs"].sizes["draw"] == predictions.shape[0]


def test_predictions_to_datatree_default_observed_is_zeros() -> None:
    predictions, x, labels = _prediction_draws()
    tree = predictions_to_datatree(predictions, x, labels)
    np.testing.assert_array_equal(
        np.asarray(tree["observed_data"]["obs"]), np.zeros(predictions.shape[1:])
    )


def test_predictions_to_datatree_observed_passthrough() -> None:
    predictions, x, labels = _prediction_draws()
    observed = np.arange(predictions[0].size, dtype=float).reshape(predictions.shape[1:])
    tree = predictions_to_datatree(predictions, x, labels, observed=observed)
    np.testing.assert_allclose(np.asarray(tree["observed_data"]["obs"]), observed)


def test_predictions_to_datatree_non_str_labels() -> None:
    predictions, x, _ = _prediction_draws()
    tree = predictions_to_datatree(predictions, x, [0, 1, 2])
    picked = tree["posterior_predictive"]["obs"].sel(series=2)
    np.testing.assert_allclose(np.asarray(picked)[0], predictions[:, :, 2])


def test_predictions_to_datatree_x_grid_broadcast() -> None:
    predictions, x, labels = _prediction_draws()
    tree = predictions_to_datatree(predictions, x, labels)
    grid = np.asarray(tree["constant_data"]["t"])
    for column in range(len(labels)):
        np.testing.assert_array_equal(grid[:, column], x)


@pytest.mark.parametrize("kind", ["ndarray", "named-index"])
def test_predictions_to_datatree_accepts_array_and_index_series(kind: str) -> None:
    """Issue #164: ``series`` labels may be a NumPy array or a named pandas index."""
    predictions, x, labels = _prediction_draws()
    tree = predictions_to_datatree(predictions, x, _labels(kind, labels))
    assert tree["posterior_predictive"]["obs"].dims == ("chain", "draw", "time", "series")
    assert tree["constant_data"]["t"].dims == ("time", "series")
    assert tree["observed_data"].coords["series"].values.tolist() == labels


def test_predictions_to_datatree_label_length_mismatch_raises() -> None:
    predictions, x, labels = _prediction_draws()
    with pytest.raises(ValueError, match="series has length"):
        predictions_to_datatree(predictions, x, labels[:-1])


@pytest.mark.parametrize("group", ["observed_data", "constant_data"])
def test_predictions_to_datatree_rejects_reserved_group(group: str) -> None:
    """A reserved group name raises instead of silently overwriting the draws."""
    predictions, x, labels = _prediction_draws()
    with pytest.raises(ValueError, match=rf"group='{group}' is reserved"):
        predictions_to_datatree(predictions, x, labels, group=group)


@pytest.mark.parametrize("group", ["", "/", "a/b", "/posterior_predictive", ".", ".."])
def test_predictions_to_datatree_rejects_non_child_group(group: str) -> None:
    """A path-like group cannot misplace draws outside the requested direct child."""
    predictions, x, labels = _prediction_draws()
    with pytest.raises(ValueError, match="group must be a non-empty direct-child name"):
        predictions_to_datatree(predictions, x, labels, group=group)


def test_predictions_to_datatree_accepts_jax_arrays() -> None:
    predictions, x, labels = _prediction_draws()
    tree = predictions_to_datatree(jnp.asarray(predictions), jnp.asarray(x), labels)
    np.testing.assert_allclose(
        np.asarray(tree["posterior_predictive"]["obs"])[0], predictions, rtol=1e-6
    )


def test_predictions_to_datatree_via_dict_to_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    """All three groups must be built through arviz_base.dict_to_dataset (normative rule)."""
    calls = {"count": 0}
    real = arviz_base.dict_to_dataset

    def spy(*args: object, **kwargs: object) -> object:
        calls["count"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(arviz_base, "dict_to_dataset", spy)
    predictions, x, labels = _prediction_draws()
    predictions_to_datatree(predictions, x, labels)
    assert calls["count"] == 3


def test_predictions_to_datatree_plot_lm_smoke() -> None:
    """The tree drives az.plot_lm faceting end to end (band artists retrievable)."""
    pytest.importorskip("arviz_plots")
    import matplotlib

    matplotlib.use("Agg")
    import arviz as az

    predictions, x, labels = _prediction_draws()
    tree = predictions_to_datatree(predictions, x, labels)
    pc = az.plot_lm(
        tree,
        y="obs",
        x="t",
        plot_dim="time",
        ci_kind="hdi",
        ci_prob=(0.5, 0.94),
        smooth=False,
        col_wrap=1,
        visuals={"ci_band": {"color": "C0"}, "observed_scatter": False, "pe_line": False},
    )
    band = pc.viz["ci_band"]["t"].sel(series=labels[-1], prob=0.94).item()
    assert band is not None
    assert pc.get_target("t", {"series": labels[0]}) is not None


def test_predictions_to_datatree_keeps_integer_count_draws() -> None:
    """Issue #278: integer draws and observations of a count model export as they are."""
    _, x, labels = _prediction_draws()
    rng = np.random.default_rng(1)
    predictions = rng.poisson(3.0, size=(40, x.shape[0], len(labels))).astype(np.int32)
    observed = rng.poisson(3.0, size=predictions.shape[1:]).astype(np.int32)
    tree = predictions_to_datatree(predictions, x, labels, observed=observed)
    draws = tree["posterior_predictive"]["obs"]
    assert draws.dtype == np.int32
    np.testing.assert_array_equal(np.asarray(draws)[0], predictions)
    assert tree["observed_data"]["obs"].dtype == np.int32
    np.testing.assert_array_equal(np.asarray(tree["observed_data"]["obs"]), observed)


def test_predictions_to_datatree_integer_draws_with_float_observed() -> None:
    _, x, labels = _prediction_draws()
    predictions = np.ones((10, x.shape[0], len(labels)), dtype=np.int32)
    observed = np.full(predictions.shape[1:], 0.5)
    tree = predictions_to_datatree(predictions, x, labels, observed=observed)
    np.testing.assert_array_equal(np.asarray(tree["posterior_predictive"]["obs"])[0], predictions)
    np.testing.assert_array_equal(np.asarray(tree["observed_data"]["obs"]), observed)


def test_predictions_to_datatree_rejects_bool_and_complex_arrays() -> None:
    predictions, x, labels = _prediction_draws()
    with pytest.raises(TypeCheckError):
        predictions_to_datatree(predictions > 1.0, x, labels)
    with pytest.raises(TypeCheckError):
        predictions_to_datatree(predictions, x, labels, observed=predictions[0] > 1.0)
    with pytest.raises(TypeCheckError):
        predictions_to_datatree(predictions + 0j, x, labels)
    with pytest.raises(TypeCheckError):
        predictions_to_datatree(predictions, x, labels, observed=predictions[0] + 0j)


def test_predictions_to_datatree_plot_lm_integer_smoke() -> None:
    """az.plot_lm draws an integer count tree, observation scatter included."""
    pytest.importorskip("arviz_plots")
    import matplotlib

    matplotlib.use("Agg")
    import arviz as az

    _, x, labels = _prediction_draws()
    rng = np.random.default_rng(2)
    predictions = rng.poisson(3.0, size=(40, x.shape[0], len(labels))).astype(np.int32)
    observed = rng.poisson(3.0, size=predictions.shape[1:]).astype(np.int32)
    tree = predictions_to_datatree(predictions, x, labels, observed=observed)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pc = az.plot_lm(
            tree,
            y="obs",
            x="t",
            plot_dim="time",
            ci_kind="hdi",
            ci_prob=(0.5, 0.94),
            smooth=False,
            point_estimate="mean",
            col_wrap=1,
            visuals={"ci_band": {"color": "C0"}, "pe_line": {"color": "C0"}},
        )
    assert pc.viz["ci_band"]["t"].sel(series=labels[-1], prob=0.94).item() is not None


def _partial_rw_posterior() -> dict[str, Array]:
    """A random-walk posterior with the global sites only, so ``drift`` has no key."""
    return {"drift_scale": jnp.ones(4), "sigma": jnp.full(4, 0.1)}


def test_to_datatree_missing_site_warns_and_strict_raises() -> None:
    """Issue #382: the export forwards ``strict`` to the drivers it runs.

    ``strict=True`` raises from the ``predict_in_sample()`` call, which still
    happens before any draw of the export, with the text of the warning.
    """
    data, covariates = _series(6), empty_covariates(9)
    posterior = _partial_rw_posterior()
    with pytest.warns(UserWarning, match=r"\['drift'\]") as records:
        tree = to_datatree(random.PRNGKey(0), rw_model, posterior, data, covariates)
    with pytest.raises(ValueError) as excinfo:
        to_datatree(random.PRNGKey(0), rw_model, posterior, data, covariates, strict=True)
    assert str(excinfo.value) == str(records[0].message)
    assert "predictions" in tree.children


def test_to_datatree_missing_site_is_reported_once_under_the_default_filter() -> None:
    """One export warns once although both drivers report, because both point at its caller."""
    data, covariates = _series(6), empty_covariates(9)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("default")
        to_datatree(random.PRNGKey(0), rw_model, _partial_rw_posterior(), data, covariates)
    assert len([r for r in records if "have no posterior key" in str(r.message)]) == 1
