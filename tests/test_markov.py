"""Tests for `markov_series()` (roadmap §7.5)."""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pytest
from jax import Array, random
from numpyro.handlers import seed, trace
from numpyro.infer import MCMC, NUTS, SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import (
    AutoDelta,
    AutoDiagonalNormal,
    AutoGuide,
    AutoMultivariateNormal,
    AutoNormal,
)
from numpyro.infer.reparam import LocScaleReparam

from numpyro_forecast.models import Horizon, markov_series, predict
from numpyro_forecast.predictive import draw_posterior, forecast
from numpyro_forecast.typing import ForecastModel
from tests.conftest import empty_covariates, plate_frames

PHI = 0.85
DRIFT = 0.08


def _ar1_transition(carry: Array, _: Array | None) -> dist.Distribution:
    return dist.Normal(PHI * carry, DRIFT)


def _ar1_body(h: Horizon, covariates: Array) -> None:
    init = jnp.zeros((1,))
    z = markov_series(h, "z", init, _ar1_transition)
    predict(h, dist.Normal(0.0, 0.05), z)


def _ar1_model(covariates: Array, data: Array | None = None) -> None:
    """Plain-function AR(1) model on `_ar1_body()`."""
    _ar1_body(Horizon.from_data(covariates, data), covariates)


def _plate_model(plates: list[tuple[str, int]], panel_shape: tuple[int, ...]) -> ForecastModel:
    """Return an AR(1) model whose Markov latent uses ``plates``."""

    def model(covariates: Array, data: Array | None = None) -> None:
        h = Horizon.from_data(covariates, data)
        z = markov_series(
            h,
            "z",
            jnp.zeros((*panel_shape, 1)),
            _ar1_transition,
            plates=plates,
        )
        predict(h, dist.Normal(0.0, 0.05), z)

    return model


def _create_item_plate(covariates: Array, data: Array | None = None) -> numpyro.plate:
    """Create the full-size item plate for an autoguide."""
    del covariates, data
    return numpyro.plate("item", 3, dim=-2)


@pytest.mark.parametrize("fitter", ["svi", "mcmc"])
def test_ar1_forecast_matches_closed_form(fitter: str, rng_key: Array) -> None:
    """Posterior-mean forecast decays as ``phi^k * z_last`` under SVI and NUTS."""
    t_obs, future = 20, 8
    duration = t_obs + future
    cov = empty_covariates(duration)
    data = jnp.zeros((t_obs, 1))
    if fitter == "svi":
        key_fit, key_draw = random.split(rng_key)
        guide = AutoNormal(_ar1_model)
        svi = SVI(_ar1_model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
        state = svi.run(key_fit, 400, cov[:t_obs], data, progress_bar=False)
        post = draw_posterior(key_draw, guide, state.params, 200)
    else:
        mcmc = MCMC(
            NUTS(_ar1_model),
            num_warmup=100,
            num_samples=200,
            progress_bar=False,
        )
        mcmc.run(rng_key, cov[:t_obs], data)
        post = mcmc.get_samples()
    z_last = float(post["z"][:, -1, 0].mean())
    preds = forecast(random.PRNGKey(2), _ar1_model, post, data, cov, batch_size=50)
    mean_fc = preds.mean(axis=0)[:, 0]
    closed = jnp.array([PHI ** (k + 1) * z_last for k in range(future)])
    assert jnp.allclose(mean_fc, closed, rtol=0.15, atol=0.15)


def test_carry_threading_extreme_state() -> None:
    """Horizon-1 forecast tracks ``phi * z_last``, not the unconditional mean."""
    t_obs, future = 12, 4
    duration = t_obs + future
    cov = empty_covariates(duration)
    data = jnp.zeros((t_obs, 1))
    z_last = 5.0
    posterior = {"z": jnp.full((3, t_obs, 1), z_last)}
    pred = Predictive(_ar1_model, posterior_samples=posterior, return_sites=["z_future"])
    zf = pred(random.PRNGKey(0), cov, data)["z_future"]
    mean_step0 = float(zf[:, 0, 0].mean())
    assert mean_step0 > 3.0
    assert abs(mean_step0 - PHI * z_last) < 0.5


def test_batched_plates_argument() -> None:
    """A ``(B,)`` plate yields scan storage ``(t, B, obs)``."""
    h = Horizon.from_data(empty_covariates(10), jnp.zeros((6, 1)))

    def trans(carry: Array, _: Array | None) -> dist.Distribution:
        return dist.Normal(PHI * carry, DRIFT)

    def body(h_: Horizon) -> None:
        markov_series(
            h_,
            "z",
            jnp.zeros((3, 1)),
            trans,
            plates=[("series", 3)],
        )

    tr = trace(seed(lambda: body(h), random.PRNGKey(0))).get_trace()
    assert tr["z"]["value"].shape == (6, 3, 1)


def test_nested_plates_open_outermost_first() -> None:
    """Issue #174: each pair gets its own dim, the last one at ``dim=-2``."""
    h = Horizon.from_data(empty_covariates(10), jnp.zeros((2, 3, 6, 1)))

    def body() -> None:
        plates = [("store", 2), ("item", 3)]
        z = markov_series(h, "z", jnp.zeros((2, 3, 1)), _ar1_transition, plates=plates)
        numpyro.deterministic("latent", z)

    tr = trace(seed(body, random.PRNGKey(0))).get_trace()
    assert tr["z"]["value"].shape == (6, 2, 3, 1)
    assert tr["z_future"]["value"].shape == (4, 2, 3, 1)
    assert sorted(plate_frames(tr["z"])) == [("item", -2, 3), ("store", -3, 2)]
    assert tr["latent"]["value"].shape == (2, 3, 10, 1)


def test_nested_plates_forecast_tracks_each_cell() -> None:
    """Issue #174: a store-by-item panel forecasts every cell from its own last state."""
    t_obs, future = 6, 3
    last = jnp.arange(1.0, 7.0).reshape(2, 3, 1)

    def model(covariates: Array, data: Array | None = None) -> None:
        h = Horizon.from_data(covariates, data)
        z = markov_series(
            h,
            "z",
            jnp.zeros((2, 3, 1)),
            lambda carry, _: dist.Normal(PHI * carry, 1e-3),
            plates=[("store", 2), ("item", 3)],
        )
        predict(h, dist.Normal(0.0, 1e-3), z)

    posterior = {"z": jnp.zeros((4, t_obs, 2, 3, 1)).at[:, -1].set(last)}
    data = jnp.zeros((2, 3, t_obs, 1))
    preds = forecast(random.PRNGKey(0), model, posterior, data, empty_covariates(t_obs + future))
    assert preds.shape == (4, 2, 3, future, 1)
    assert jnp.allclose(preds[:, :, :, 0, 0].mean(axis=0), PHI * last[..., 0], atol=0.02)


@pytest.mark.parametrize(
    "guide_cls", [AutoNormal, AutoDelta, AutoDiagonalNormal, AutoMultivariateNormal]
)
@pytest.mark.parametrize(
    ("plates", "panel_shape"),
    [([("item", 3)], (3,)), ([("store", 2), ("item", 3)], (2, 3))],
    ids=["one-plate", "nested-plates"],
)
def test_autoguides_fit_with_plates(
    guide_cls: type[AutoGuide], plates: list[tuple[str, int]], panel_shape: tuple[int, ...]
) -> None:
    """Issue #294: every NumPyro autoguide sees the plates outside ``scan``."""
    model = _plate_model(plates, panel_shape)
    data = jnp.zeros((*panel_shape, 5, 1))
    guide = guide_cls(model)
    result = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO()).run(
        random.PRNGKey(0), 2, empty_covariates(5), data, progress_bar=False
    )
    assert jnp.isfinite(result.losses).all()


def test_autoguide_with_plate_draws_and_forecasts() -> None:
    """The issue reproduction draws the panel latent and forecasts the requested shapes."""
    model = _plate_model([("item", 3)], (3,))
    data = jnp.zeros((3, 12, 1))
    guide = AutoNormal(model)
    result = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO()).run(
        random.PRNGKey(0), 2, empty_covariates(12), data, progress_bar=False
    )
    posterior = draw_posterior(random.PRNGKey(1), guide, result.params, 10)
    predictions = forecast(random.PRNGKey(2), model, posterior, data, empty_covariates(16))
    assert posterior["z"].shape == (10, 12, 3, 1)
    assert predictions.shape == (10, 3, 4, 1)


def test_autoguide_with_scoped_plate_name() -> None:
    """A scope divider is applied equally to the plate and its sample frame."""
    inner_model = _plate_model([("item", 3)], (3,))

    def model(covariates: Array, data: Array | None = None) -> None:
        with numpyro.handlers.scope(prefix="group", divider="_"):
            inner_model(covariates, data)

    guide = AutoNormal(model)
    result = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO()).run(
        random.PRNGKey(0), 2, empty_covariates(5), jnp.zeros((3, 5, 1)), progress_bar=False
    )
    assert jnp.isfinite(result.losses).all()


def test_autoguide_create_plates_at_full_size() -> None:
    """An autoguide ``create_plates`` callback can recreate the full-size plate."""
    model = _plate_model([("item", 3)], (3,))
    guide = AutoNormal(model, create_plates=_create_item_plate)
    result = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO()).run(
        random.PRNGKey(0), 2, empty_covariates(5), jnp.zeros((3, 5, 1)), progress_bar=False
    )
    assert jnp.isfinite(result.losses).all()


def test_plate_name_clashing_with_sample_site_is_rejected() -> None:
    """An outer plate cannot silently replace an earlier sample site."""
    h = Horizon.from_data(empty_covariates(5), jnp.zeros((3, 5, 1)))

    def body() -> None:
        numpyro.sample("item", dist.HalfNormal(1.0))
        markov_series(h, "z", jnp.zeros((3, 1)), _ar1_transition, plates=[("item", 3)])

    with pytest.raises(ValueError, match=r"plate 'item'.*existing sample site"):
        trace(seed(body, random.PRNGKey(0))).get_trace()


def test_scoped_plate_name_clash_uses_trace_name() -> None:
    """The clash check reports the final site name produced by ``scope``."""
    h = Horizon.from_data(empty_covariates(5), jnp.zeros((3, 5, 1)))

    def body() -> None:
        with numpyro.handlers.scope(prefix="group", divider="_"):
            numpyro.sample("item", dist.HalfNormal(1.0))
            markov_series(h, "z", jnp.zeros((3, 1)), _ar1_transition, plates=[("item", 3)])

    with pytest.raises(ValueError, match=r"plate 'item' records site 'group_item'.*sample"):
        trace(seed(body, random.PRNGKey(0))).get_trace()


def test_plate_name_clash_respects_scope_hide_types() -> None:
    """A scope that hides plates leaves the plate name unprefixed for the clash check."""
    h = Horizon.from_data(empty_covariates(5), jnp.zeros((3, 5, 1)))

    def body() -> None:
        numpyro.sample("item", dist.HalfNormal(1.0))
        with numpyro.handlers.scope(prefix="group", divider="_", hide_types=["plate"]):
            markov_series(h, "z", jnp.zeros((3, 1)), _ar1_transition, plates=[("item", 3)])

    with pytest.raises(ValueError, match=r"plate 'item' records site 'item'.*sample"):
        trace(seed(body, random.PRNGKey(0))).get_trace()


def test_plates_without_trace_handler_skip_the_clash_check() -> None:
    """Without a trace there is nothing to compare, so the call only draws the latent."""
    h = Horizon.from_data(empty_covariates(5), jnp.zeros((3, 5, 1)))

    def body() -> Array:
        numpyro.sample("item", dist.HalfNormal(1.0))
        return markov_series(h, "z", jnp.zeros((3, 1)), _ar1_transition, plates=[("item", 3)])

    assert seed(body, random.PRNGKey(0))().shape == (3, 5, 1)


def test_same_plate_is_reused_across_markov_series_calls() -> None:
    """Two Markov latents can share one trace-visible plate site."""
    h = Horizon.from_data(empty_covariates(5), jnp.zeros((3, 5, 1)))

    def body() -> None:
        markov_series(h, "z", jnp.zeros((3, 1)), _ar1_transition, plates=[("item", 3)])
        markov_series(h, "w", jnp.zeros((3, 1)), _ar1_transition, plates=[("item", 3)])

    tr = trace(seed(body, random.PRNGKey(0))).get_trace()
    assert tr["item"]["type"] == "plate"
    assert tr["item"]["args"][0] == 3
    assert tr["z"]["value"].shape == tr["w"]["value"].shape == (5, 3, 1)


def test_same_plate_name_with_different_size_is_rejected() -> None:
    """A second Markov latent cannot reinterpret an existing plate's size."""
    h = Horizon.from_data(empty_covariates(5), jnp.zeros((3, 5, 1)))

    def body() -> None:
        markov_series(h, "z", jnp.zeros((2, 1)), _ar1_transition, plates=[("item", 2)])
        markov_series(h, "w", jnp.zeros((3, 1)), _ar1_transition, plates=[("item", 3)])

    with pytest.raises(ValueError, match=r"plate 'item' has size 3.*has size 2"):
        trace(seed(body, random.PRNGKey(0))).get_trace()


@pytest.mark.parametrize(
    ("plates", "init_shape"),
    [
        ([("series", 2), ("series", 3)], (2, 3, 1)),
        ([("series", 2), ("store", 4), ("series", 3)], (2, 4, 3, 1)),
    ],
    ids=["adjacent", "non-adjacent"],
)
def test_duplicate_plate_names_rejected(
    plates: list[tuple[str, int]], init_shape: tuple[int, ...]
) -> None:
    """Two pairs with one name would give the latent two plate frames with that name."""
    h = Horizon.from_data(empty_covariates(5), jnp.zeros((5, 1)))

    def body() -> None:
        markov_series(h, "z", jnp.zeros(init_shape), _ar1_transition, plates=plates)

    with pytest.raises(ValueError, match="distinct"):
        trace(seed(body, random.PRNGKey(0))).get_trace()


@pytest.mark.parametrize(
    ("plates", "init_shape", "multivariate", "match"),
    [
        ([("item", 3), ("store", 2)], (2, 3, 1), False, r"plate 'item' \(size 3\) at dim -3"),
        ([("store", 2), ("item", 3)], (2, 3), False, r"plate 'item' \(size 3\) at dim -2"),
        ([("store", 2), ("item", 3)], (2, 3, 2), True, r"size-1 batch axis.*shape \(2, 3\)"),
        ([("item", 3)], (3, 2), True, r"size-1 batch axis.*shape \(3,\)"),
    ],
    ids=["innermost-first", "no-obs-axis", "mvn-without-size-1-axis", "mvn-one-plate"],
)
def test_step_that_does_not_fit_the_plates_is_rejected(
    plates: list[tuple[str, int]], init_shape: tuple[int, ...], multivariate: bool, match: str
) -> None:
    """A step layout the plates would break or silently re-shape raises with guidance."""
    h = Horizon.from_data(empty_covariates(5), jnp.zeros((5, 1)))

    def transition(carry: Array, _: Array | None) -> dist.Distribution:
        if multivariate:
            return dist.MultivariateNormal(PHI * carry, DRIFT * jnp.eye(init_shape[-1]))
        return dist.Normal(PHI * carry, DRIFT)

    def body() -> None:
        markov_series(h, "z", jnp.zeros(init_shape), transition, plates=plates)

    with pytest.raises(ValueError, match=match):
        trace(seed(body, random.PRNGKey(0))).get_trace()


@pytest.mark.parametrize(
    ("plates", "init_shape", "store_shared"),
    [([("store", 2), ("item", 3)], (2, 3, 1), True), ([("series", 1)], (4, 1), False)],
    ids=["size-1-batch-axis", "size-1-plate"],
)
def test_step_that_broadcasts_against_the_plates_is_accepted(
    plates: list[tuple[str, int]], init_shape: tuple[int, ...], store_shared: bool
) -> None:
    """A size-1 batch axis under a plate, or any batch size under a size-1 plate, broadcasts."""
    h = Horizon.from_data(empty_covariates(5), jnp.zeros((5, 1)))

    def transition(carry: Array, _: Array | None) -> dist.Distribution:
        loc = carry.mean(axis=-3, keepdims=True) if store_shared else carry
        return dist.Normal(PHI * loc, DRIFT)

    def body() -> None:
        markov_series(h, "z", jnp.zeros(init_shape), transition, plates=plates)

    tr = trace(seed(body, random.PRNGKey(0))).get_trace()
    assert tr["z"]["value"].shape == (5, *init_shape)


def test_reparam_config_with_nested_plates() -> None:
    """The decentered auxiliary site carries the per-step shape and both plate frames."""
    h = Horizon.from_data(empty_covariates(10), jnp.zeros((2, 3, 6, 1)))

    def body() -> None:
        markov_series(
            h,
            "z",
            jnp.zeros((2, 3, 1)),
            _ar1_transition,
            plates=[("store", 2), ("item", 3)],
            reparam_config={"z": LocScaleReparam(0.0)},
        )

    tr = trace(seed(body, random.PRNGKey(0))).get_trace()
    assert tr["z_decentered"]["value"].shape == (6, 2, 3, 1)
    assert sorted(plate_frames(tr["z_decentered"])) == [("item", -2, 3), ("store", -3, 2)]
    assert tr["z"]["type"] == "deterministic"
    assert tr["z"]["value"].shape == (6, 2, 3, 1)


def test_nested_plates_with_a_multivariate_step_keep_the_size_one_axis() -> None:
    """A step with an ``obs`` event needs a trailing size-1 batch axis, which the latent keeps."""
    t_obs, future, obs = 6, 3, 2
    last = jnp.arange(1.0, 13.0).reshape(2, 3, 1, obs)

    def model(covariates: Array, data: Array | None = None) -> None:
        h = Horizon.from_data(covariates, data)
        z = markov_series(
            h,
            "z",
            jnp.zeros((2, 3, 1, obs)),
            lambda carry, _: dist.MultivariateNormal(PHI * carry, 1e-6 * jnp.eye(obs)),
            plates=[("store", 2), ("item", 3)],
        )
        numpyro.deterministic("latent", z)
        predict(h, dist.Normal(0.0, 1e-3), z[..., 0, :, :])

    covariates, data = empty_covariates(t_obs + future), jnp.zeros((2, 3, t_obs, obs))
    tr = trace(seed(model, random.PRNGKey(0))).get_trace(covariates, data)
    assert tr["latent"]["value"].shape == (2, 3, 1, t_obs + future, obs)
    posterior = {"z": jnp.zeros((4, t_obs, 2, 3, 1, obs)).at[:, -1].set(last)}
    preds = forecast(random.PRNGKey(1), model, posterior, data, covariates)
    assert preds.shape == (4, 2, 3, future, obs)
    assert jnp.allclose(preds[:, :, :, 0].mean(axis=0), PHI * last[:, :, 0], atol=0.02)


def test_missing_obs_dim_raises_with_guidance() -> None:
    """C7: a scalar per-step distribution raises with actionable guidance."""

    def bad_trans(carry: Array, _: Array | None) -> dist.Distribution:
        return dist.Normal(PHI * carry, DRIFT)

    h = Horizon.from_data(empty_covariates(5), jnp.zeros((5, 1)))
    with pytest.raises(ValueError, match="observation dimension"):
        markov_series(h, "z", jnp.zeros(()), bad_trans)


def test_forecast_without_data_rejected_for_hand_built_horizon() -> None:
    """A hand-built ``Horizon`` with ``future > 0`` and no data is rejected.

    ``Horizon.from_data`` never produces this combination, so the guard is only
    reachable by constructing ``Horizon`` directly.
    """
    h = Horizon(data=None, t_obs=5, future=3, duration=8)

    def body() -> None:
        markov_series(h, "z", jnp.zeros((1,)), _ar1_transition)

    with pytest.raises(ValueError, match="requires observed data when forecasting"):
        trace(seed(body, random.PRNGKey(0))).get_trace()


def test_enclosing_plate_rejected_with_guidance() -> None:
    """An enclosing user plate is rejected with guidance.

    This is also the canary for ``_reject_enclosing_plates``, which walks
    numpyro's private ``_PYRO_STACK``: if numpyro's internals shift so that the
    enclosing plate is no longer detected, this test fails instead of the
    check silently disabling itself.
    """
    h = Horizon.from_data(empty_covariates(5), jnp.zeros((5, 1)))

    def body() -> None:
        with numpyro.plate("outer", 2):
            markov_series(h, "z", jnp.zeros((1,)), _ar1_transition)

    with pytest.raises(ValueError, match="plates= argument"):
        trace(seed(body, random.PRNGKey(0))).get_trace()


def test_reparam_config_end_to_end() -> None:
    """Decentered reparam inside the scan body exposes ``z_decentered``."""
    h = Horizon.from_data(empty_covariates(10), jnp.zeros((10, 1)))

    def traced() -> None:
        markov_series(
            h,
            "z",
            jnp.zeros((1,)),
            _ar1_transition,
            reparam_config={"z": LocScaleReparam(0.0)},
        )

    tr = trace(seed(traced, random.PRNGKey(0))).get_trace()
    assert "z_decentered" in tr
    assert tr["z"]["type"] == "deterministic"


def test_xs_threading() -> None:
    """Exogenous ``xs`` are sliced and moved into scan layout correctly."""
    h = Horizon.from_data(empty_covariates(8), jnp.zeros((8, 1)))
    xs = jnp.arange(8.0)[:, None]

    def driven(carry: Array, x_t: Array | None) -> dist.Distribution:
        exog = jnp.zeros((1,)) if x_t is None else x_t
        return dist.Normal(PHI * carry + exog, DRIFT)

    tr = trace(
        seed(
            lambda: markov_series(h, "z", jnp.zeros((1,)), driven, xs=xs),
            random.PRNGKey(0),
        )
    ).get_trace()
    assert tr["z"]["value"].shape[0] == 8


@pytest.mark.parametrize(
    ("xs", "match"),
    [
        (
            {"temp": jnp.ones((10, 1))},
            r"span the full horizon \(duration = 13 .*\['temp'\] has 10",
        ),
        (jnp.ones((18, 1)), r"span the full horizon \(duration = 13 .*<root> has 18"),
        (jnp.ones((13,)), r"leaf <root> has shape \(13,\)\. Add the axis"),
    ],
    ids=["observed-window", "too-long", "no-obs-axis"],
)
def test_xs_must_span_the_horizon(xs: Array | dict[str, Array], match: str) -> None:
    """Issue #168: every ``xs`` leaf spans ``h.duration`` rows, as ``ssoe`` requires.

    An ``xs`` of ``t_obs`` rows (sliced to the observed window) used to run a
    zero-step forecast scan, and a longer one a forecast with more steps than
    the covariates ask for, both without an error.
    """
    h = Horizon.from_data(empty_covariates(13), jnp.zeros((10, 1)))

    def body() -> None:
        markov_series(h, "z", jnp.zeros((1,)), _ar1_transition, xs)

    with pytest.raises(ValueError, match=rf"^markov_series expects every xs leaf.*{match}"):
        trace(seed(body, random.PRNGKey(0))).get_trace()


def test_ar1_model_end_to_end_shape() -> None:
    """The plain-function AR(1) model fits and forecasts with the expected shape."""
    data = jnp.zeros((10, 1))
    cov = empty_covariates(14)
    key_fit, key_draw = random.split(random.PRNGKey(0))
    guide = AutoNormal(_ar1_model)
    svi = SVI(_ar1_model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    state = svi.run(key_fit, 50, cov[:10], data, progress_bar=False)
    post = draw_posterior(key_draw, guide, state.params, 20)
    preds = forecast(random.PRNGKey(2), _ar1_model, post, data, cov)
    assert preds.shape == (20, 4, 1)


def test_advance_builds_a_window_carry() -> None:
    """A two-lag carry: the sample enters the window and the oldest row leaves."""

    def transition(window: Array, _: Array | None) -> dist.Distribution:
        return dist.Normal(0.5 * window[0] + 0.25 * window[1], DRIFT)

    def advance(window: Array, z_t: Array, _: Array | None) -> Array:
        return jnp.concatenate([z_t[None], window[:1]], axis=0)

    covariates = empty_covariates(8)
    h = Horizon.from_data(covariates, jnp.zeros((5, 1)))

    def body() -> None:
        markov_series(h, "z", jnp.zeros((2, 1)), transition, advance=advance)

    tr = trace(seed(body, random.PRNGKey(0))).get_trace()
    assert tr["z"]["value"].shape == (5, 1)
    assert tr["z_future"]["value"].shape == (3, 1)


@pytest.mark.parametrize(
    "init_carry", [jnp.zeros((2, 1)), (jnp.zeros((1,)),)], ids=["window", "single_leaf_tuple"]
)
def test_missing_advance_with_structured_carry_is_rejected(init_carry: object) -> None:
    """Without ``advance`` a carry that is not one draw-shaped array raises guided ``ValueError``."""

    def transition(carry: object, _: Array | None) -> dist.Distribution:
        return dist.Normal(jax.tree.leaves(carry)[0][:1], DRIFT)

    covariates = empty_covariates(5)
    h = Horizon.from_data(covariates, jnp.zeros((5, 1)))

    def body() -> None:
        markov_series(h, "z", init_carry, transition)

    with pytest.raises(ValueError, match="pass advance="):
        trace(seed(body, random.PRNGKey(0))).get_trace()
