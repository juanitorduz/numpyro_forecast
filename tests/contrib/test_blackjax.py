"""Tests for the BlackJAX kernel adapters (extras leg).

These are skip-marked when ``blackjax`` is not installed, so the base CI leg
(which must not import optional dependencies, invariant I8) never runs them.
"""

import dataclasses
import inspect
import pickle
import re
import warnings
from collections import namedtuple
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from conftest import assert_host_resident, assert_numpy_host, fail_devices_for, rw_model
from jax import Array, random
from jaxtyping import TypeCheckError
from numpyro.infer import MCMC, NUTS
from numpyro.infer.reparam import LocScaleReparam

from numpyro_forecast.exceptions import KernelConfigError
from numpyro_forecast.metrics import crps_empirical
from numpyro_forecast.models import Horizon, innovations, predict
from numpyro_forecast.optional import _api_canary
from numpyro_forecast.predictive import forecast

pytest.importorskip("blackjax")

from numpyro_forecast.contrib.blackjax import (
    BlackjaxCustomKernel,
    BlackjaxMCLMCKernel,
    BlackjaxNUTSKernel,
    MultiPathfinderFit,
    PathfinderFit,
    fit_multipathfinder,
    fit_pathfinder,
    multipathfinder_samples,
    pathfinder_samples,
)


def mean_model(covariates: Array, data: Array | None = None) -> None:
    """Constant-level model with a conjugate Normal prior on the level.

    Observations are ``Normal(mu, 1)`` with ``mu ~ Normal(0, 10)``, so the
    posterior mean of ``mu`` is close to the sample mean of the data: a cheap
    closed-form recovery target.
    """
    h = Horizon.from_data(covariates, data)
    mu = numpyro.sample("mu", dist.Normal(0.0, 10.0))
    level = jnp.broadcast_to(mu, (h.duration, 1))
    predict(h, dist.Normal(0.0, 1.0), level)


def reparam_model(covariates: Array, data: Array | None = None) -> None:
    """Random-walk model with a ``LocScaleReparam`` drift (adds a ``_decentered`` site)."""
    h = Horizon.from_data(covariates, data)
    drift_scale = numpyro.sample("drift_scale", dist.LogNormal(-1.0, 1.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-1.0, 1.0))
    drift = innovations(h, "drift", dist.Normal(0.0, drift_scale), reparam=LocScaleReparam())
    level = jnp.cumsum(drift, axis=-2)
    predict(h, dist.Normal(0.0, sigma), level)


def exponential_model(covariates: Array, data: Array | None = None) -> None:
    """One positive latent whose target has ``E[log(x)] = -EulerGamma``."""
    numpyro.sample("x", dist.Exponential(1.0))


def _empty_covariates(duration: int) -> Array:
    return jnp.zeros((duration, 0))


def test_blackjax_nuts_recovers_normal_normal_posterior() -> None:
    truth = 3.0
    data = truth + random.normal(random.PRNGKey(0), (200, 1))
    covariates = _empty_covariates(200)
    mcmc = MCMC(
        BlackjaxNUTSKernel(mean_model, num_adaptation_steps=300),
        num_warmup=0,
        num_samples=500,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(random.PRNGKey(1), covariates, data)
    posterior_mean = float(mcmc.get_samples()["mu"].mean())
    assert abs(posterior_mean - float(data.mean())) < 0.1


def test_blackjax_keyset_equals_nuts() -> None:
    """Invariant I2: a blackjax kernel yields the same posterior sites as NUTS."""
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (30, 1)), axis=-2)
    covariates = _empty_covariates(30)

    nuts_mcmc = MCMC(NUTS(reparam_model), num_warmup=100, num_samples=100, progress_bar=False)
    nuts_mcmc.run(random.PRNGKey(1), covariates, data)
    nuts_samples = nuts_mcmc.get_samples()

    bj_mcmc = MCMC(
        BlackjaxNUTSKernel(reparam_model, num_adaptation_steps=100),
        num_warmup=0,
        num_samples=100,
        chain_method="sequential",
        progress_bar=False,
    )
    bj_mcmc.run(random.PRNGKey(1), covariates, data)
    bj_samples = bj_mcmc.get_samples()

    assert "drift_decentered" in nuts_samples
    assert set(nuts_samples) == set(bj_samples)


def test_blackjax_mclmc_forecast_finite_and_competitive() -> None:
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (30, 1)), axis=-2)
    train_covariates = _empty_covariates(30)
    forecast_covariates = _empty_covariates(36)
    model = reparam_model

    nuts_mcmc = MCMC(NUTS(model), num_warmup=200, num_samples=200, progress_bar=False)
    nuts_mcmc.run(random.PRNGKey(1), train_covariates, data)
    nuts_post = nuts_mcmc.get_samples()

    mclmc_mcmc = MCMC(
        BlackjaxMCLMCKernel(model, num_tuning_steps=200),
        num_warmup=0,
        num_samples=200,
        chain_method="sequential",
        progress_bar=False,
    )
    mclmc_mcmc.run(random.PRNGKey(1), train_covariates, data)
    mclmc_post = mclmc_mcmc.get_samples()

    nuts_fc = forecast(random.PRNGKey(3), model, nuts_post, data, forecast_covariates)
    mclmc_fc = forecast(random.PRNGKey(3), model, mclmc_post, data, forecast_covariates)

    assert bool(jnp.all(jnp.isfinite(mclmc_fc)))
    truth = data[-6:]
    nuts_crps = float(crps_empirical(nuts_fc, truth).mean())
    mclmc_crps = float(crps_empirical(mclmc_fc, truth).mean())
    assert mclmc_crps <= 2.0 * nuts_crps


_MAX_NUM_DOUBLINGS = 6


def _nuts_build_fn(rng_key, logdensity_fn, position, num_warmup):  # type: ignore[no-untyped-def]
    """The documented custom build_fn: NUTS window adaptation with a static setting.

    ``window_adaptation`` copies ``max_num_doublings`` into ``result.parameters``; it
    is a static setting, so it is removed from ``params`` and bound in the step.
    """
    import blackjax

    adapt = blackjax.window_adaptation(
        blackjax.nuts, logdensity_fn, max_num_doublings=_MAX_NUM_DOUBLINGS
    )
    result, _info = adapt.run(rng_key, position, num_steps=200)  # ty: ignore[unknown-argument]
    params = {k: v for k, v in result.parameters.items() if k != "max_num_doublings"}
    return result.state, params


def _nuts_step_fn(rng_key, inner_state, logdensity_fn, params):  # type: ignore[no-untyped-def]
    """The matching custom step_fn: one BlackJAX NUTS step with the tuned parameters."""
    import blackjax

    nuts = blackjax.nuts(logdensity_fn, max_num_doublings=_MAX_NUM_DOUBLINGS, **params)
    return nuts.step(rng_key, inner_state)


def test_blackjax_custom_kernel_happy_path() -> None:
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (25, 1)), axis=-2)
    covariates = _empty_covariates(25)
    mcmc = MCMC(
        BlackjaxCustomKernel(rw_model, build_fn=_nuts_build_fn, step_fn=_nuts_step_fn),
        num_warmup=0,
        num_samples=100,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(random.PRNGKey(1), covariates, data)
    samples = mcmc.get_samples()
    assert samples["sigma"].shape == (100,)
    assert bool(jnp.all(jnp.isfinite(samples["sigma"])))


_BadState = namedtuple("_BadState", ["position"])
_State = namedtuple("_State", ["position"])


def _identity_step_fn(rng_key, inner_state, logdensity_fn, params):  # type: ignore[no-untyped-def]
    """A step_fn that leaves the state unchanged."""
    return inner_state, None


def _malformed_build_fn(rng_key, logdensity_fn, position, num_warmup):  # type: ignore[no-untyped-def]
    """Return a state whose position keys do not match the model's sites."""
    return _BadState(position={"not_a_real_site": jnp.zeros(())}), None


def test_blackjax_custom_kernel_malformed_state_raises() -> None:
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (25, 1)), axis=-2)
    covariates = _empty_covariates(25)
    mcmc = MCMC(
        BlackjaxCustomKernel(rw_model, build_fn=_malformed_build_fn, step_fn=_identity_step_fn),
        num_warmup=0,
        num_samples=10,
        chain_method="sequential",
        progress_bar=False,
    )
    with pytest.raises(TypeError, match="differ from the model"):
        mcmc.run(random.PRNGKey(1), covariates, data)


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(lambda key, state: (state, None), id="step-function"),
        pytest.param({"step_size": 0.1, "max_num_doublings": 6}, id="python-int"),
        pytest.param({"max_num_doublings": np.int64(6)}, id="numpy-int"),
        pytest.param({"label": np.asarray(["a"])}, id="string-array"),
    ],
)
def test_blackjax_custom_kernel_untraceable_params_raise(params: object) -> None:
    """``params`` the sampling loop cannot trace fail at init with a clear message.

    A step function in place of the tuned parameters is the old ``build_fn``
    contract; a Python or NumPy integer such as ``max_num_doublings`` is a static
    blackjax setting that would fail as a traced shape deep inside the loop.
    """

    def build_fn(
        rng_key: Array, logdensity_fn: object, position: dict[str, Array], num_warmup: int
    ) -> tuple[_State, object]:
        return _State(position=position), params

    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (25, 1)), axis=-2)
    mcmc = MCMC(
        BlackjaxCustomKernel(rw_model, build_fn=build_fn, step_fn=_identity_step_fn),
        num_warmup=0,
        num_samples=10,
        chain_method="sequential",
        progress_bar=False,
    )
    with pytest.raises(TypeError, match="pytree of numeric arrays"):
        mcmc.run(random.PRNGKey(1), _empty_covariates(25), data)


def test_blackjax_custom_kernel_chains_step_with_their_own_params() -> None:
    """Each sequential chain receives the ``params`` of its own ``build_fn`` call (#170).

    The first ``build_fn`` call tunes an increment of ``1.0`` and the second one of
    ``100.0``; a step adds the increment to every site, so the draws of each chain
    move by the increment of that chain.
    """
    increments = iter([1.0, 100.0])

    def build_fn(
        rng_key: Array,
        logdensity_fn: object,
        position: dict[str, Array],
        num_warmup: int,
    ) -> tuple[_State, dict[str, Array]]:
        return _State(position=position), {"increment": jnp.asarray(next(increments))}

    def step_fn(
        rng_key: Array,
        inner_state: _State,
        logdensity_fn: object,
        params: dict[str, Array],
    ) -> tuple[_State, None]:
        moved = {k: v + params["increment"] for k, v in inner_state.position.items()}
        return _State(position=moved), None

    data = random.normal(random.PRNGKey(0), (20, 1))
    mcmc = MCMC(
        BlackjaxCustomKernel(mean_model, build_fn=build_fn, step_fn=step_fn),
        num_warmup=0,
        num_samples=3,
        num_chains=2,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(random.PRNGKey(1), _empty_covariates(20), data)
    steps = jnp.diff(mcmc.get_samples(group_by_chain=True)["mu"], axis=1)
    np.testing.assert_allclose(steps, [[1.0, 1.0], [100.0, 100.0]], rtol=1e-5)


def mean_scale_model(covariates: Array, data: Array | None = None) -> None:
    """Constant-level model with an unknown noise scale (two sites, as MCLMC needs)."""
    h = Horizon.from_data(covariates, data)
    mu = numpyro.sample("mu", dist.Normal(0.0, 10.0))
    log_sigma = jnp.asarray(numpyro.sample("log_sigma", dist.Normal(0.0, 1.0)))
    predict(h, dist.Normal(0.0, jnp.exp(log_sigma)), jnp.full((h.duration, 1), mu))


_BUILTIN_KERNELS = {
    "nuts": lambda: BlackjaxNUTSKernel(mean_scale_model, num_adaptation_steps=50),
    "mclmc": lambda: BlackjaxMCLMCKernel(mean_scale_model, num_tuning_steps=100),
}


def _count_builds(kernel: Any, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record each call to a kernel's build method.

    Parameters
    ----------
    kernel
        BlackJAX kernel whose build calls to record.
    monkeypatch
        Pytest fixture used to install the counting wrapper.

    Returns
    -------
    list[int]
        One entry for each build call.
    """
    builds: list[int] = []
    original_build = kernel._build

    def counting_build(
        rng_key: Array,
        logdensity_fn: Any,
        position: dict[str, Array],
        num_warmup: int,
    ) -> tuple[Any, Any]:
        builds.append(1)
        return original_build(rng_key, logdensity_fn, position, num_warmup)

    monkeypatch.setattr(kernel, "_build", counting_build)
    return builds


@pytest.mark.parametrize("kernel_name", sorted(_BUILTIN_KERNELS))
def test_blackjax_continuation_skips_builtin_build(
    kernel_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A carried post-warmup state skips built-in adaptation and gives finite draws."""
    kernel = _BUILTIN_KERNELS[kernel_name]()
    builds = _count_builds(kernel, monkeypatch)
    data = random.normal(random.PRNGKey(0), (20, 1))
    mcmc = MCMC(kernel, num_warmup=0, num_samples=5, progress_bar=False)
    mcmc.run(random.PRNGKey(1), _empty_covariates(20), data)
    assert len(builds) == 1

    mcmc.post_warmup_state = mcmc.last_state
    mcmc.run(random.PRNGKey(2), _empty_covariates(20), data)
    assert len(builds) == 1
    for sample in mcmc.get_samples().values():
        assert sample.shape == (5,)
        assert bool(jnp.all(jnp.isfinite(sample)))


def test_blackjax_continuation_skips_custom_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A carried post-warmup state skips the custom build function."""

    def build_fn(
        rng_key: Array,
        logdensity_fn: Any,
        position: dict[str, Array],
        num_warmup: int,
    ) -> tuple[_State, None]:
        return _State(position=position), None

    data = random.normal(random.PRNGKey(0), (20, 1))
    kernel = BlackjaxCustomKernel(mean_model, build_fn=build_fn, step_fn=_identity_step_fn)
    builds = _count_builds(kernel, monkeypatch)
    mcmc = MCMC(
        kernel,
        num_warmup=0,
        num_samples=5,
        progress_bar=False,
    )
    mcmc.run(random.PRNGKey(1), _empty_covariates(20), data)
    assert len(builds) == 1

    mcmc.post_warmup_state = mcmc.last_state
    mcmc.run(random.PRNGKey(2), _empty_covariates(20), data)
    assert len(builds) == 1
    samples = mcmc.get_samples()["mu"]
    assert samples.shape == (5,)
    assert bool(jnp.all(jnp.isfinite(samples)))


@pytest.mark.parametrize("kernel_name", sorted(_BUILTIN_KERNELS))
def test_blackjax_sequential_chain_continuation_skips_builds(
    kernel_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A two-chain continuation keeps both carried states without new adaptation."""
    kernel = _BUILTIN_KERNELS[kernel_name]()
    builds = _count_builds(kernel, monkeypatch)
    data = random.normal(random.PRNGKey(0), (20, 1))
    mcmc = MCMC(
        kernel,
        num_warmup=0,
        num_samples=5,
        num_chains=2,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(random.PRNGKey(1), _empty_covariates(20), data)
    assert len(builds) == 2

    mcmc.post_warmup_state = mcmc.last_state
    mcmc.run(random.PRNGKey(2), _empty_covariates(20), data)
    assert len(builds) == 2
    samples = mcmc.get_samples(group_by_chain=True)["mu"]
    assert samples.shape == (2, 5)
    assert bool(jnp.all(jnp.isfinite(samples)))


def test_blackjax_run_without_post_warmup_state_rebuilds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new run without a carried state still performs adaptation again."""
    kernel = _BUILTIN_KERNELS["nuts"]()
    builds = _count_builds(kernel, monkeypatch)
    data = random.normal(random.PRNGKey(0), (20, 1))
    mcmc = MCMC(kernel, num_warmup=0, num_samples=5, progress_bar=False)
    mcmc.run(random.PRNGKey(1), _empty_covariates(20), data)
    mcmc.run(random.PRNGKey(2), _empty_covariates(20), data)
    assert len(builds) == 2


def test_blackjax_failed_init_leaves_sample_fn_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed custom initialization remains eligible for initialization on retry."""
    kernel = BlackjaxCustomKernel(
        mean_model, build_fn=_malformed_build_fn, step_fn=_identity_step_fn
    )
    builds = _count_builds(kernel, monkeypatch)
    data = random.normal(random.PRNGKey(0), (20, 1))
    mcmc = MCMC(kernel, num_warmup=0, num_samples=5, progress_bar=False)
    for expected_count, key in enumerate((random.PRNGKey(1), random.PRNGKey(2)), start=1):
        with pytest.raises(TypeError, match="differ from the model"):
            mcmc.run(key, _empty_covariates(20), data)
        assert kernel._sample_fn is None
        assert len(builds) == expected_count


def test_blackjax_new_kernel_with_carried_state_builds_then_matches_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new kernel builds once but NumPyro continues from the carried state."""
    data = random.normal(random.PRNGKey(0), (20, 1))
    covariates = _empty_covariates(20)
    kernel = _BUILTIN_KERNELS["nuts"]()
    builds = _count_builds(kernel, monkeypatch)
    mcmc = MCMC(
        kernel,
        num_warmup=0,
        num_samples=5,
        progress_bar=False,
    )
    mcmc.run(random.PRNGKey(1), covariates, data)
    assert len(builds) == 1
    carried_state = mcmc.last_state
    mcmc.post_warmup_state = carried_state
    mcmc.run(random.PRNGKey(2), covariates, data)
    continued_samples = mcmc.get_samples()
    assert len(builds) == 1

    new_kernel = _BUILTIN_KERNELS["nuts"]()
    new_builds = _count_builds(new_kernel, monkeypatch)
    new_mcmc = MCMC(
        new_kernel,
        num_warmup=0,
        num_samples=5,
        progress_bar=False,
    )
    new_mcmc.post_warmup_state = carried_state
    new_mcmc.run(random.PRNGKey(2), covariates, data)
    assert len(new_builds) == 1
    for name, draws in continued_samples.items():
        np.testing.assert_allclose(draws, new_mcmc.get_samples()[name], rtol=1e-5)


@pytest.mark.parametrize("kernel_name", sorted(_BUILTIN_KERNELS))
def test_blackjax_sequential_chains_equal_solo_runs(kernel_name: str) -> None:
    """Each sequential chain samples with its own tuning, not with that of chain 0.

    NumPyro splits the run key into one key per chain, so a two-chain run must
    give, chain by chain, the draws of two one-chain runs with those keys.
    """
    make_kernel = _BUILTIN_KERNELS[kernel_name]
    data = random.normal(random.PRNGKey(0), (20, 1))
    cov = _empty_covariates(20)
    joint = MCMC(
        make_kernel(),
        num_warmup=0,
        num_samples=30,
        num_chains=2,
        chain_method="sequential",
        progress_bar=False,
    )
    joint.run(random.PRNGKey(2), cov, data)
    joint_mu = joint.get_samples(group_by_chain=True)["mu"]
    for chain, chain_key in enumerate(random.split(random.PRNGKey(2), 2)):
        solo = MCMC(make_kernel(), num_warmup=0, num_samples=30, progress_bar=False)
        solo.run(chain_key, cov, data)
        np.testing.assert_allclose(joint_mu[chain], solo.get_samples()["mu"], rtol=1e-5)


@pytest.mark.parametrize("kernel_name", sorted(_BUILTIN_KERNELS))
def test_blackjax_jit_model_args_rerun_samples_new_data(kernel_name: str) -> None:
    """A second ``mcmc.run`` on new data with ``jit_model_args=True`` samples the new posterior.

    The re-run reuses the compiled sampling loop of the first run, so it must give
    the draws of a new ``MCMC`` object run on the new data with the same key.
    """
    make_kernel = _BUILTIN_KERNELS[kernel_name]
    data_a = random.normal(random.PRNGKey(0), (20, 1))
    data_b = 5.0 + data_a
    cov = _empty_covariates(20)
    mcmc = MCMC(
        make_kernel(), num_warmup=0, num_samples=50, progress_bar=False, jit_model_args=True
    )
    mcmc.run(random.PRNGKey(1), cov, data_a)
    mcmc.run(random.PRNGKey(2), cov, data_b)
    fresh = MCMC(
        make_kernel(), num_warmup=0, num_samples=50, progress_bar=False, jit_model_args=True
    )
    fresh.run(random.PRNGKey(2), cov, data_b)
    np.testing.assert_allclose(mcmc.get_samples()["mu"], fresh.get_samples()["mu"], rtol=1e-5)


def test_blackjax_kernel_vectorized_chain_method_raises_under_batched_rng() -> None:
    """A BlackJAX kernel run with chain_method='vectorized' fails on a batched rng_key.

    Determined empirically: with more than one chain, NumPyro's "vectorized" chain
    method hands ``_BlackjaxKernel.init`` a stacked ``rng_key`` of shape
    ``(num_chains, 2)`` instead of tracing a single per-chain call through
    ``jax.vmap``. The base kernel calls ``jax.random.split(rng_key, 3)``
    unconditionally, and JAX's own ``_check_prng_key`` rejects a key array whose
    leading axis is not scalar-shaped, so the failure surfaces as a plain
    ``ValueError`` from ``jax.random.split``, not from this package's own
    validation (there is none left: run-config validation lived in the deleted
    ``fit_mcmc``, not in the kernel itself). With a single chain there is nothing
    to batch, so this needs ``num_chains=2`` to actually manifest.
    """
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (12, 1)), axis=-2)
    cov = _empty_covariates(12)
    mcmc = MCMC(
        BlackjaxNUTSKernel(mean_model, num_adaptation_steps=20),
        num_warmup=0,
        num_samples=5,
        num_chains=2,
        chain_method="vectorized",
        progress_bar=False,
    )
    with pytest.raises(ValueError, match="split accepts a single key"):
        mcmc.run(random.PRNGKey(1), cov, data)


def test_blackjax_kernel_num_warmup_positive_runs_and_wastes_steps() -> None:
    """num_warmup>0 is documented waste, not an error: it still yields num_samples draws.

    Adaptation for BlackJAX kernels happens once inside ``_BlackjaxKernel.init``
    (see the "Run configuration" docstring sections on the kernel classes), so
    NumPyro's own warmup phase runs the model that many extra times for nothing;
    it is neither rejected nor does it change the returned sample count.
    """
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (12, 1)), axis=-2)
    cov = _empty_covariates(12)
    mcmc = MCMC(
        BlackjaxNUTSKernel(mean_model, num_adaptation_steps=20),
        num_warmup=3,
        num_samples=5,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(random.PRNGKey(1), cov, data)
    samples = mcmc.get_samples()
    assert samples["mu"].shape == (5,)
    assert bool(jnp.all(jnp.isfinite(samples["mu"])))


def test_blackjax_kernel_unbound_raises_kernel_config_error() -> None:
    """A kernel constructed without a model raises KernelConfigError from init."""
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (12, 1)), axis=-2)
    cov = _empty_covariates(12)
    mcmc = MCMC(
        BlackjaxNUTSKernel(),
        num_warmup=0,
        num_samples=5,
        chain_method="sequential",
        progress_bar=False,
    )
    with pytest.raises(KernelConfigError, match="no bound model"):
        mcmc.run(random.PRNGKey(1), cov, data)


def test_blackjax_api_canaries() -> None:
    """Pin the exact BlackJAX symbols the adapters rely on (risk K1)."""
    _api_canary("blackjax", ["nuts", "window_adaptation", "mclmc", "mclmc_find_L_and_step_size"])
    _api_canary("blackjax.mcmc.mclmc", ["init", "build_kernel"])
    _api_canary("blackjax.optimizers.lbfgs", ["bfgs_sample", "minimize_lbfgs"])
    _api_canary("blackjax.vi.pathfinder", ["bfgs_sample"])


def test_blackjax_mclmc_tuning_signature_canary() -> None:
    """Pin the blackjax>=1.6 MCLMC tuning contract the adapter targets (risk K1).

    In 1.6 ``build_kernel`` stopped closing over ``logdensity_fn``/
    ``inverse_mass_matrix`` (both moved to the per-step kernel call) and
    ``mclmc_find_L_and_step_size`` grew a required ``logdensity_fn`` parameter
    taking the kernel directly instead of a mass-matrix factory. If upstream
    flips either back, fail here with a precise message rather than deep inside
    ``BlackjaxMCLMCKernel._build``.
    """
    import inspect

    import blackjax

    build_params = inspect.signature(blackjax.mcmc.mclmc.build_kernel).parameters
    assert "integrator" in build_params
    assert "logdensity_fn" not in build_params
    assert "inverse_mass_matrix" not in build_params

    tune_params = inspect.signature(blackjax.mclmc_find_L_and_step_size).parameters
    assert "logdensity_fn" in tune_params
    assert "mclmc_kernel" in tune_params


def test_pathfinder_approximate_return_structure_canary() -> None:
    """Pin the ``approximate`` ELBO path and ``sample`` arity (risk K1)."""
    import blackjax

    _api_canary("blackjax.vi.pathfinder", ["approximate", "sample", "PathfinderState"])
    assert "elbo" in blackjax.vi.pathfinder.PathfinderState._fields

    def logdensity(p: dict[str, Array]) -> Array:
        return -0.5 * (p["x"] ** 2).sum()

    state, _info = blackjax.vi.pathfinder.approximate(
        random.PRNGKey(0), logdensity, {"x": jnp.zeros(2)}, num_samples=50, ftol=1e-4
    )
    out = blackjax.vi.pathfinder.sample(random.PRNGKey(1), state, 5)
    assert isinstance(out, tuple)
    assert len(out) == 2


def test_pathfinder_constrained_support() -> None:
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (24, 1)), axis=-2)
    covariates = _empty_covariates(24)
    fit = fit_pathfinder(
        random.PRNGKey(1),
        rw_model,
        data,
        covariates,
        num_elbo_samples=100,
        ftol=1e-4,
    )
    assert isinstance(fit, PathfinderFit)
    post = pathfinder_samples(random.PRNGKey(2), fit, 200)
    assert bool(jnp.all(post["sigma"] > 0.0))
    assert bool(jnp.all(post["drift_scale"] > 0.0))


def test_pathfinder_samples_chunked_matches_unchunked_shape() -> None:
    """Chunked and unchunked pathfinder draws agree on shape (values differ: distinct subkeys)."""
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (24, 1)), axis=-2)
    covariates = _empty_covariates(24)
    fit = fit_pathfinder(random.PRNGKey(1), rw_model, data, covariates, num_elbo_samples=100)
    unchunked = pathfinder_samples(random.PRNGKey(2), fit, 10)
    chunked = pathfinder_samples(random.PRNGKey(2), fit, 10, batch_size=4)
    assert set(chunked) == set(unchunked)
    for name in unchunked:
        assert chunked[name].shape == unchunked[name].shape
        assert bool(jnp.all(jnp.isfinite(chunked[name])))


def test_pathfinder_samples_device_host_contract() -> None:
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (24, 1)), axis=-2)
    covariates = _empty_covariates(24)
    fit = fit_pathfinder(random.PRNGKey(1), rw_model, data, covariates, num_elbo_samples=100)
    hosted = pathfinder_samples(random.PRNGKey(2), fit, 20, device="host")
    assert_host_resident(hosted)
    assert hosted["sigma"].shape == (20,)


def test_pathfinder_samples_host_without_cpu_backend_is_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a CPU backend the sampler's ``"host"`` path returns NumPy leaves, silently."""
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (24, 1)), axis=-2)
    covariates = _empty_covariates(24)
    fit = fit_pathfinder(random.PRNGKey(1), rw_model, data, covariates, num_elbo_samples=100)
    monkeypatch.setattr(jax, "devices", fail_devices_for("cpu"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hosted = pathfinder_samples(random.PRNGKey(2), fit, 20, device="host", batch_size=8)
    assert_numpy_host(hosted)
    assert hosted["sigma"].shape == (20,)


def test_pathfinder_samples_splits_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pathfinder draw splits rng_key: model init and sampling get distinct subkeys."""
    import blackjax

    import numpyro_forecast.contrib.blackjax as bj

    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (24, 1)), axis=-2)
    covariates = _empty_covariates(24)
    fit = fit_pathfinder(random.PRNGKey(1), rw_model, data, covariates, num_elbo_samples=100)

    captured: dict[str, Array] = {}
    real_init = bj.initialize_model
    real_sample = blackjax.vi.pathfinder.sample

    def spy_init(rng_key: Array, *args: object, **kwargs: object) -> object:
        captured["init"] = rng_key
        return real_init(rng_key, *args, **kwargs)

    def spy_sample(rng_key: Array, *args: object, **kwargs: object) -> object:
        captured["sample"] = rng_key
        return real_sample(rng_key, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(bj, "initialize_model", spy_init)
    monkeypatch.setattr(blackjax.vi.pathfinder, "sample", spy_sample)

    parent = random.PRNGKey(2)
    pathfinder_samples(parent, fit, 50)

    assert not jnp.array_equal(captured["init"], captured["sample"])
    assert not jnp.array_equal(captured["init"], parent)
    assert not jnp.array_equal(captured["sample"], parent)


def test_pathfinder_forecast_composes() -> None:
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (24, 1)), axis=-2)
    covariates = _empty_covariates(24)
    fit = fit_pathfinder(
        random.PRNGKey(1),
        rw_model,
        data,
        covariates,
        num_elbo_samples=100,
        ftol=1e-4,
    )
    posterior = pathfinder_samples(random.PRNGKey(2), fit, 100)
    forecast_samples = forecast(
        random.PRNGKey(3), rw_model, posterior, data, _empty_covariates(30)
    )
    assert forecast_samples.shape == (100, 6, 1)
    assert bool(jnp.all(jnp.isfinite(forecast_samples)))
    assert isinstance(fit.elbo, float)


def test_pathfinder_fit_pickle_round_trip() -> None:
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (24, 1)), axis=-2)
    covariates = _empty_covariates(24)
    fit = fit_pathfinder(random.PRNGKey(1), rw_model, data, covariates, num_elbo_samples=100)
    restored = pickle.loads(pickle.dumps(fit))  # noqa: S301 - round-trip of our own data
    assert isinstance(restored, PathfinderFit)
    assert restored.elbo == fit.elbo
    post = pathfinder_samples(random.PRNGKey(2), restored, 50)
    assert bool(jnp.all(post["sigma"] > 0.0))


def test_stable_bfgs_sample_matches_dense_gaussian_low_dim() -> None:
    """The stable sampler's log density equals the dense MVN logpdf it factorizes.

    The factors ``(alpha, beta, gamma)`` define the approximation's covariance
    ``Sigma = diag(alpha) + beta @ gamma @ beta.T`` (formula II.1 of Zhang et al.),
    so the returned log density must match the explicit multivariate normal.
    """
    from jax.scipy.stats import multivariate_normal

    from numpyro_forecast.contrib.blackjax import _stable_bfgs_sample

    key_factors, key_sample = random.split(random.PRNGKey(0))
    k1, k2, k3, k4 = random.split(key_factors, 4)
    dim, rank = 5, 4
    alpha = random.uniform(k1, (dim,), minval=0.5, maxval=1.5)
    beta = 0.3 * random.normal(k2, (dim, rank))
    core = 0.3 * random.normal(k3, (rank, rank))
    gamma = core @ core.T
    position = random.normal(k4, (dim,))
    grad_position = jnp.zeros(dim)

    phi, logq = _stable_bfgs_sample(key_sample, 100, position, grad_position, alpha, beta, gamma)
    sigma_dense = jnp.diag(alpha) + beta @ gamma @ beta.T
    expected = multivariate_normal.logpdf(phi, position, sigma_dense)
    assert bool(jnp.allclose(logq, expected, rtol=1e-3, atol=1e-3))


def test_stable_bfgs_sample_finite_beyond_float_underflow() -> None:
    """Regression: upstream's ``log(prod(alpha))`` underflows to ``-inf`` in high dim.

    With 600 curvature scales of ``1e-3`` the product underflows in float32 and
    float64 alike, so upstream floors the log density at ``+inf`` and every path
    ELBO at ``-inf``. The sum-of-logs form must stay finite.
    """
    from numpyro_forecast.contrib.blackjax import _stable_bfgs_sample

    dim, rank = 600, 4
    alpha = jnp.full((dim,), 1e-3)
    beta = 1e-3 * random.normal(random.PRNGKey(0), (dim, rank))
    gamma = 0.1 * jnp.eye(rank)
    assert bool(jnp.isneginf(jnp.log(jnp.prod(alpha))))

    _phi, logq = _stable_bfgs_sample(
        random.PRNGKey(1), 20, jnp.zeros(dim), jnp.zeros(dim), alpha, beta, gamma
    )
    assert bool(jnp.all(jnp.isfinite(logq)))


def test_stable_bfgs_sample_patch_applied() -> None:
    import blackjax.optimizers.lbfgs as lbfgs_module
    import blackjax.vi.pathfinder as pathfinder_module

    from numpyro_forecast.contrib.blackjax import (
        _ensure_stable_bfgs_sample,
        _stable_bfgs_sample,
    )

    _ensure_stable_bfgs_sample()
    assert lbfgs_module.bfgs_sample is _stable_bfgs_sample
    assert pathfinder_module.bfgs_sample is _stable_bfgs_sample


def test_fit_pathfinder_high_dim_finite_elbo() -> None:
    """Regression: a 300-step random walk (302 parameters) gets a finite ELBO.

    Without the stable sampler every ELBO on the L-BFGS path is ``-inf`` for a
    model of this size and the returned state is the degenerate first iterate.
    """
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (300, 1)), axis=-2)
    fit = fit_pathfinder(
        random.PRNGKey(1),
        reparam_model,
        data,
        _empty_covariates(300),
        num_elbo_samples=100,
        maxiter=50,
    )
    assert bool(jnp.isfinite(jnp.asarray(fit.elbo)))


def test_fit_pathfinder_maxiter_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    import blackjax

    captured: dict[str, object] = {}
    real_approximate = blackjax.vi.pathfinder.approximate

    def spy_approximate(*args: object, **kwargs: object) -> object:
        captured["maxiter"] = kwargs["maxiter"]
        return real_approximate(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(blackjax.vi.pathfinder, "approximate", spy_approximate)

    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (24, 1)), axis=-2)
    fit_pathfinder(
        random.PRNGKey(1),
        rw_model,
        data,
        _empty_covariates(24),
        num_elbo_samples=50,
        maxiter=17,
    )
    assert captured["maxiter"] == 17


_MULTIPATH_T = 24
_MULTIPATH_NUM_PATHS = 2
_MULTIPATH_NUM_ELBO_SAMPLES = 50
_MULTIPATH_MAXITER = 50


@pytest.fixture(scope="module")
def multipathfinder_fit() -> MultiPathfinderFit:
    """A cheap multipath fit shared by tests that only inspect its outputs.

    Only 2 paths and 50 ELBO samples reliably push ``pareto_k`` above the 0.7
    warning threshold on this toy posterior; that ``UserWarning`` is expected
    here (a byproduct of the cheap settings, not something this fixture tests)
    and is captured so it does not leak into the test-output summary.
    """
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_MULTIPATH_T, 1)), axis=-2)
    covariates = _empty_covariates(_MULTIPATH_T)
    with pytest.warns(UserWarning, match="pareto"):
        fit = fit_multipathfinder(
            random.PRNGKey(1),
            rw_model,
            data,
            covariates,
            num_paths=_MULTIPATH_NUM_PATHS,
            num_elbo_samples=_MULTIPATH_NUM_ELBO_SAMPLES,
            maxiter=_MULTIPATH_MAXITER,
        )
    return fit


def test_multipathfinder_api_canary() -> None:
    """Pin the exact ``blackjax.vi.multipathfinder`` symbols this module relies on."""
    import inspect

    import blackjax.vi.multipathfinder as multipathfinder_module

    _api_canary(
        "blackjax.vi.multipathfinder",
        ["multi_approximate", "psis_weights", "MultipathfinderState", "as_top_level_api"],
    )
    assert multipathfinder_module.MultipathfinderState._fields == (
        "path_states",
        "samples",
        "logp",
        "logq",
    )
    params = inspect.signature(multipathfinder_module.multi_approximate).parameters
    for name in ("maxcor", "maxls", "gtol", "ftol", "maxiter"):
        assert name in params


def test_stable_bfgs_patch_covers_multipath_route() -> None:
    """``_ensure_stable_bfgs_sample`` also covers the multipath route.

    ``multi_approximate`` calls ``approximate``/``sample`` imported from
    ``blackjax.vi.pathfinder``, so those two functions' ``__globals__`` are the
    same dict that `fit_pathfinder()`'s patch already targets.
    """
    import blackjax.vi.multipathfinder as multipathfinder_module

    from numpyro_forecast.contrib.blackjax import (
        _ensure_stable_bfgs_sample,
        _stable_bfgs_sample,
    )

    _ensure_stable_bfgs_sample()
    assert multipathfinder_module.approximate.__globals__["bfgs_sample"] is _stable_bfgs_sample
    assert multipathfinder_module.sample.__globals__["bfgs_sample"] is _stable_bfgs_sample


def test_fit_multipathfinder_basic(multipathfinder_fit: MultiPathfinderFit) -> None:
    from jax.scipy.special import logsumexp

    fit = multipathfinder_fit
    assert len(fit.elbos) == _MULTIPATH_NUM_PATHS
    assert bool(jnp.all(jnp.isfinite(jnp.asarray(fit.elbos))))
    assert isinstance(fit.pareto_k, float)
    assert bool(jnp.isfinite(jnp.asarray(fit.pareto_k)))
    pool_size = _MULTIPATH_NUM_PATHS * _MULTIPATH_NUM_ELBO_SAMPLES
    assert fit.log_weights.shape == (pool_size,)
    assert float(logsumexp(fit.log_weights)) == pytest.approx(0.0, abs=1e-4)


def test_multipathfinder_samples_constrained_support(
    multipathfinder_fit: MultiPathfinderFit,
) -> None:
    post = multipathfinder_samples(random.PRNGKey(2), multipathfinder_fit, 200)
    assert bool(jnp.all(post["sigma"] > 0.0))
    assert bool(jnp.all(post["drift_scale"] > 0.0))
    assert post["sigma"].shape == (200,)


def test_multipathfinder_samples_chunked_matches_unchunked_shape(
    multipathfinder_fit: MultiPathfinderFit,
) -> None:
    """Chunked and unchunked multipath draws agree on shape (values differ: distinct subkeys)."""
    unchunked = multipathfinder_samples(random.PRNGKey(2), multipathfinder_fit, 10)
    chunked = multipathfinder_samples(random.PRNGKey(2), multipathfinder_fit, 10, batch_size=4)
    assert set(chunked) == set(unchunked)
    for name in unchunked:
        assert chunked[name].shape == unchunked[name].shape
        assert bool(jnp.all(jnp.isfinite(chunked[name])))


def test_multipathfinder_samples_device_host_contract(
    multipathfinder_fit: MultiPathfinderFit,
) -> None:
    hosted = multipathfinder_samples(random.PRNGKey(2), multipathfinder_fit, 20, device="host")
    assert_host_resident(hosted)
    assert hosted["sigma"].shape == (20,)


def test_multipathfinder_samples_reproducible_per_key(
    multipathfinder_fit: MultiPathfinderFit,
) -> None:
    """Resampling is deterministic in the key: same key repeats, different key differs."""
    key = random.PRNGKey(7)
    first = multipathfinder_samples(key, multipathfinder_fit, 50)
    second = multipathfinder_samples(key, multipathfinder_fit, 50)
    for name in first:
        assert bool(jnp.array_equal(first[name], second[name]))

    different = multipathfinder_samples(random.PRNGKey(8), multipathfinder_fit, 50)
    assert any(not bool(jnp.array_equal(first[name], different[name])) for name in first)


def test_multipathfinder_samples_elbo_exceeds_pool_size(
    multipathfinder_fit: MultiPathfinderFit,
) -> None:
    """``resample="elbo"`` draws fresh per-path samples, so the fit-time pool is no cap.

    The fixture's stored pool holds only ``num_paths * num_elbo_samples = 100``
    draws; asking for 500 used to duplicate them, and now draws 500 fresh ones
    per path instead.
    """
    pool_size = _MULTIPATH_NUM_PATHS * _MULTIPATH_NUM_ELBO_SAMPLES
    num_samples = 5 * pool_size
    post = multipathfinder_samples(
        random.PRNGKey(2), multipathfinder_fit, num_samples, resample="elbo"
    )
    assert post["sigma"].shape == (num_samples,)
    assert bool(jnp.all(post["sigma"] > 0.0))
    assert bool(jnp.all(post["drift_scale"] > 0.0))
    for leaf in post.values():
        assert bool(jnp.all(jnp.isfinite(leaf)))
    assert len(np.unique(np.asarray(post["drift"]), axis=0)) == num_samples


def test_multipathfinder_samples_psis_reproducible_per_key(
    multipathfinder_fit: MultiPathfinderFit,
) -> None:
    """Explicit PSIS resampling works and is deterministic in the key.

    The cheap fixture's importance weights are degenerate, so the sampling-time
    ``pareto_k`` warning is expected here and captured rather than left to leak.
    """
    key = random.PRNGKey(7)
    with pytest.warns(UserWarning, match="pareto"):
        first = multipathfinder_samples(key, multipathfinder_fit, 50, resample="psis")
    with pytest.warns(UserWarning, match="pareto"):
        second = multipathfinder_samples(key, multipathfinder_fit, 50, resample="psis")
    assert first["sigma"].shape == (50,)
    assert bool(jnp.all(first["sigma"] > 0.0))
    for name in first:
        assert bool(jnp.array_equal(first[name], second[name]))


def test_multipathfinder_samples_chunked_psis_matches_unchunked() -> None:
    """Chunked PSIS resamples the whole pool, as the unchunked draw does (issue #203).

    Over four keys the mean of ``log(x)`` agrees with the unchunked draw within
    0.07; PSIS run once per chunk, as on the base implementation, is 0.18 off.
    The rows come in the order of the index draw: rows grouped by pool row give
    about 500 equal neighbors per key, the index-draw order a few.
    """
    with pytest.warns(UserWarning, match="pareto"):
        fit = fit_multipathfinder(
            random.PRNGKey(0),
            exponential_model,
            jnp.zeros((1, 1)),
            _empty_covariates(1),
            num_paths=2,
            num_elbo_samples=200,
            maxiter=50,
        )
    means_unchunked = []
    means_chunked = []
    for seed in range(1, 5):
        key = random.PRNGKey(seed)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="pareto_k=")
            unchunked = multipathfinder_samples(key, fit, 2_000, resample="psis")
            chunked = multipathfinder_samples(key, fit, 2_000, resample="psis", batch_size=20)
        means_unchunked.append(float(jnp.log(unchunked["x"]).mean()))
        means_chunked.append(float(jnp.log(chunked["x"]).mean()))
        assert np.count_nonzero(np.diff(np.asarray(chunked["x"])) == 0) < 20
    assert np.mean(means_chunked) == pytest.approx(np.mean(means_unchunked), abs=0.07)


def test_multipathfinder_samples_chunked_psis_device_host_contract(
    multipathfinder_fit: MultiPathfinderFit,
) -> None:
    """Chunked PSIS honors host placement while assembling selected rows."""
    with pytest.warns(UserWarning, match="pareto"):
        hosted = multipathfinder_samples(
            random.PRNGKey(2),
            multipathfinder_fit,
            20,
            resample="psis",
            batch_size=7,
            device="host",
        )
    assert_host_resident(hosted)
    assert hosted["sigma"].shape == (20,)


@pytest.mark.parametrize("batch_size", [None, 1])
def test_multipathfinder_samples_psis_warns_once_at_the_caller(
    multipathfinder_fit: MultiPathfinderFit, batch_size: int | None
) -> None:
    """The sampling-time ``pareto_k`` warning fires once per call, at the caller.

    With ``batch_size`` the draw runs in chunks and the warning still fires once.
    """
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        multipathfinder_samples(
            random.PRNGKey(4), multipathfinder_fit, 4, resample="psis", batch_size=batch_size
        )
    pareto = [w for w in record if "pareto_k" in str(w.message)]
    assert len(pareto) == 1
    assert pareto[0].filename == __file__


@pytest.mark.parametrize("batch_size", [None, 7])
def test_multipathfinder_samples_auto_follows_pareto_k(
    multipathfinder_fit: MultiPathfinderFit, batch_size: int | None
) -> None:
    """``resample="auto"`` resolves to ``"elbo"`` above the 0.7 gate and ``"psis"`` below it."""
    assert multipathfinder_fit.pareto_k > 0.7
    key = random.PRNGKey(11)

    auto_high = multipathfinder_samples(key, multipathfinder_fit, 40, batch_size=batch_size)
    elbo = multipathfinder_samples(
        key, multipathfinder_fit, 40, resample="elbo", batch_size=batch_size
    )
    for name in elbo:
        assert bool(jnp.array_equal(auto_high[name], elbo[name]))

    trusted = dataclasses.replace(multipathfinder_fit, pareto_k=0.3)
    with pytest.warns(UserWarning, match="pareto"):
        auto_low = multipathfinder_samples(key, trusted, 40, batch_size=batch_size)
    with pytest.warns(UserWarning, match="pareto"):
        psis = multipathfinder_samples(key, trusted, 40, resample="psis", batch_size=batch_size)
    for name in psis:
        assert bool(jnp.array_equal(auto_low[name], psis[name]))


def test_multipathfinder_samples_invalid_resample_raises(
    multipathfinder_fit: MultiPathfinderFit,
) -> None:
    """An unknown ``resample`` is a type error under the runtime type checks."""
    with pytest.raises(TypeCheckError):
        multipathfinder_samples(
            random.PRNGKey(2),
            multipathfinder_fit,
            10,
            resample="nope",  # ty: ignore[invalid-argument-type]
        )
    unchecked = inspect.unwrap(multipathfinder_samples)
    with pytest.raises(
        ValueError, match=re.escape("resample must be one of 'auto', 'psis', 'elbo', got 'nope'")
    ):
        unchecked(random.PRNGKey(2), multipathfinder_fit, 10, resample="nope")


def test_multipathfinder_forecast_composes(multipathfinder_fit: MultiPathfinderFit) -> None:
    posterior = multipathfinder_samples(random.PRNGKey(3), multipathfinder_fit, 100)
    forecast_samples = forecast(
        random.PRNGKey(4),
        rw_model,
        posterior,
        multipathfinder_fit.data,
        _empty_covariates(30),
    )
    assert forecast_samples.shape == (100, 6, 1)
    assert bool(jnp.all(jnp.isfinite(forecast_samples)))


def test_multipathfinder_fit_pickle_round_trip(multipathfinder_fit: MultiPathfinderFit) -> None:
    restored = pickle.loads(pickle.dumps(multipathfinder_fit))  # noqa: S301 - our own data
    assert isinstance(restored, MultiPathfinderFit)
    post = multipathfinder_samples(random.PRNGKey(5), restored, 50)
    assert bool(jnp.all(post["sigma"] > 0.0))
    assert bool(jnp.all(post["drift_scale"] > 0.0))


def test_fit_multipathfinder_knob_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    """maxcor/maxls/gtol/ftol/maxiter reach ``multi_approximate`` (pareto_k warning expected).

    The real ``multi_approximate``/``psis_weights`` still run behind the spy, so
    the same cheap-settings ``pareto_k > 0.7`` warning as the module fixture
    fires here too; it is captured rather than left to leak into test output.
    """
    import blackjax.vi.multipathfinder as multipathfinder_module

    captured: dict[str, object] = {}
    real_multi_approximate = multipathfinder_module.multi_approximate

    def spy_multi_approximate(*args: object, **kwargs: object) -> object:
        captured["maxcor"] = kwargs["maxcor"]
        captured["maxls"] = kwargs["maxls"]
        captured["gtol"] = kwargs["gtol"]
        captured["ftol"] = kwargs["ftol"]
        captured["maxiter"] = kwargs["maxiter"]
        return real_multi_approximate(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(multipathfinder_module, "multi_approximate", spy_multi_approximate)

    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_MULTIPATH_T, 1)), axis=-2)
    with pytest.warns(UserWarning, match="pareto"):
        fit_multipathfinder(
            random.PRNGKey(1),
            rw_model,
            data,
            _empty_covariates(_MULTIPATH_T),
            num_paths=_MULTIPATH_NUM_PATHS,
            num_elbo_samples=_MULTIPATH_NUM_ELBO_SAMPLES,
            maxiter=41,
            maxcor=6,
            maxls=222,
            gtol=1e-6,
            ftol=1e-4,
        )
    assert captured == {
        "maxcor": 6,
        "maxls": 222,
        "gtol": 1e-6,
        "ftol": 1e-4,
        "maxiter": 41,
    }


def test_fit_pathfinder_maxcor_gtol_maxls_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    """maxcor/maxls/gtol reach ``approximate``, and ``init_params`` is its positional position."""
    import blackjax
    from numpyro.infer.util import initialize_model

    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (24, 1)), axis=-2)
    covariates = _empty_covariates(24)
    param_info, _potential_fn_gen, _postprocess_fn, _ = initialize_model(
        random.PRNGKey(9),
        rw_model,
        dynamic_args=True,
        model_args=(covariates, data),
    )
    init_params = param_info.z

    captured: dict[str, object] = {}
    real_approximate = blackjax.vi.pathfinder.approximate

    def spy_approximate(*args: object, **kwargs: object) -> object:
        captured["position"] = args[2]
        captured["maxcor"] = kwargs["maxcor"]
        captured["maxls"] = kwargs["maxls"]
        captured["gtol"] = kwargs["gtol"]
        return real_approximate(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(blackjax.vi.pathfinder, "approximate", spy_approximate)

    fit_pathfinder(
        random.PRNGKey(1),
        rw_model,
        data,
        covariates,
        num_elbo_samples=50,
        maxiter=50,
        maxcor=6,
        maxls=222,
        gtol=1e-6,
        init_params=init_params,
    )

    assert captured["maxcor"] == 6
    assert captured["maxls"] == 222
    assert captured["gtol"] == 1e-6
    position = captured["position"]
    assert isinstance(position, dict)
    assert set(position) == set(init_params)
    typed_position = cast("dict[str, Array]", position)
    for name, value in init_params.items():
        assert bool(jnp.array_equal(typed_position[name], value))


def test_fit_multipathfinder_num_paths_one() -> None:
    """A single-path multipath fit runs and yields a pool-sized weight vector.

    No equality with the single-path `fit_pathfinder()` API is asserted: the
    PRNG streams differ by construction (per-path init keys vs. a single init
    key), so their draws are not expected to match. A single path with only 50
    ELBO samples reliably trips the ``pareto_k > 0.7`` warning, so it is
    captured here rather than left to leak into test output.
    """
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_MULTIPATH_T, 1)), axis=-2)
    with pytest.warns(UserWarning, match="pareto"):
        fit = fit_multipathfinder(
            random.PRNGKey(1),
            rw_model,
            data,
            _empty_covariates(_MULTIPATH_T),
            num_paths=1,
            num_elbo_samples=_MULTIPATH_NUM_ELBO_SAMPLES,
            maxiter=_MULTIPATH_MAXITER,
        )
    assert fit.log_weights.shape == (_MULTIPATH_NUM_ELBO_SAMPLES,)
    post = multipathfinder_samples(random.PRNGKey(2), fit, 50)
    assert bool(jnp.all(post["sigma"] > 0.0))
    assert bool(jnp.all(post["drift_scale"] > 0.0))


def test_fit_multipathfinder_warns_on_non_finite_path_elbo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A path whose ELBO is non-finite is counted and reported as failed.

    The real ``multi_approximate`` runs behind the spy, which only overwrites
    the first path's ELBO with ``nan`` (``MultipathfinderState``/``PathfinderState``
    are NamedTuples); ``psis_weights`` reads ``logp``/``logq``, so the PSIS
    diagnostics are unaffected. The cheap-settings ``pareto_k`` warning fires
    too and is captured by the same ``pytest.warns`` block. Both are attributed to
    this test file, the caller.
    """
    import blackjax.vi.multipathfinder as multipathfinder_module

    real_multi_approximate = multipathfinder_module.multi_approximate

    def nan_first_path(*args: object, **kwargs: object) -> object:
        state, info = real_multi_approximate(*args, **kwargs)  # ty: ignore[invalid-argument-type]
        elbo = state.path_states.elbo.at[0].set(jnp.nan)
        return state._replace(path_states=state.path_states._replace(elbo=elbo)), info

    monkeypatch.setattr(multipathfinder_module, "multi_approximate", nan_first_path)

    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_MULTIPATH_T, 1)), axis=-2)
    with pytest.warns(UserWarning, match=r"1 of 2 path\(s\) failed \(non-finite ELBO\)") as record:
        fit = fit_multipathfinder(
            random.PRNGKey(1),
            rw_model,
            data,
            _empty_covariates(_MULTIPATH_T),
            num_paths=2,
            num_elbo_samples=_MULTIPATH_NUM_ELBO_SAMPLES,
            maxiter=_MULTIPATH_MAXITER,
        )
    fit_warnings = [
        w
        for w in record
        if issubclass(w.category, UserWarning)
        and ("path(s) failed" in str(w.message) or "pareto_k=" in str(w.message))
    ]
    assert len(fit_warnings) == 2
    assert {w.filename for w in fit_warnings} == {__file__}
    assert len(fit.elbos) == 2
    assert not np.isfinite(fit.elbos[0])
    assert np.isfinite(fit.elbos[1])


def test_multipathfinder_samples_all_paths_failed_falls_back_to_uniform(
    multipathfinder_fit: MultiPathfinderFit, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With every path's ELBO non-finite, ELBO mode picks paths uniformly.

    There is no signal to weight by, so the path choice degrades to
    ``1 / num_paths`` each; the draws themselves still come from the stored
    (finite) path states.
    """
    num_paths = len(multipathfinder_fit.elbos)
    failed = dataclasses.replace(multipathfinder_fit, elbos=(float("nan"),) * num_paths)
    captured: list[np.ndarray] = []
    real_choice = jax.random.choice

    def spy_choice(*args: object, **kwargs: object) -> Array:
        captured.append(np.asarray(kwargs["p"]))
        return real_choice(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(jax.random, "choice", spy_choice)
    post = multipathfinder_samples(random.PRNGKey(2), failed, 40, resample="elbo")

    assert len(captured) == 1
    assert np.allclose(captured[0], np.full((num_paths,), 1.0 / num_paths))
    assert post["sigma"].shape == (40,)
    assert bool(jnp.all(jnp.isfinite(post["sigma"])))
    assert bool(jnp.all(post["sigma"] > 0.0))


def test_fit_multipathfinder_uses_supplied_init_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid ``init_params`` seed the paths as given, skipping the per-path init loop.

    The stacked unconstrained positions must reach ``multi_approximate``
    unchanged (a spy captures its ``position`` argument), and the fit still
    carries one ELBO per path. Warnings are silenced: whether the cheap
    settings trip the ``pareto_k`` threshold depends on the start points.
    """
    import blackjax.vi.multipathfinder as multipathfinder_module
    from numpyro.infer.util import initialize_model

    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_MULTIPATH_T, 1)), axis=-2)
    covariates = _empty_covariates(_MULTIPATH_T)
    positions = [
        initialize_model(key, rw_model, dynamic_args=True, model_args=(covariates, data))[0].z
        for key in random.split(random.PRNGKey(7), 2)
    ]
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *positions)

    captured: list[object] = []
    real_multi_approximate = multipathfinder_module.multi_approximate

    def spy_multi_approximate(*args: object, **kwargs: object) -> object:
        captured.append(args[2])
        return real_multi_approximate(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(multipathfinder_module, "multi_approximate", spy_multi_approximate)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fit = fit_multipathfinder(
            random.PRNGKey(1),
            rw_model,
            data,
            covariates,
            num_paths=2,
            num_elbo_samples=_MULTIPATH_NUM_ELBO_SAMPLES,
            maxiter=_MULTIPATH_MAXITER,
            init_params=stacked,
        )

    assert len(captured) == 1
    assert jax.tree.all(
        jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), captured[0], stacked)
    )
    assert len(fit.elbos) == 2


def test_fits_accept_numpy_init_params() -> None:
    """Both Pathfinder fits accept a NumPy start point, as the host contract allows.

    A start point taken from draws made with ``device="host"`` holds NumPy leaves
    when no CPU backend is initialized, so the runtime type checks must not
    narrow ``init_params`` to jax arrays.
    """
    from numpyro.infer.util import initialize_model

    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_MULTIPATH_T, 1)), axis=-2)
    covariates = _empty_covariates(_MULTIPATH_T)
    positions = [
        initialize_model(key, rw_model, dynamic_args=True, model_args=(covariates, data))[0].z
        for key in random.split(random.PRNGKey(7), 2)
    ]
    single = {name: np.asarray(value) for name, value in positions[0].items()}
    stacked = {name: np.stack([np.asarray(p[name]) for p in positions]) for name in single}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fit = fit_pathfinder(
            random.PRNGKey(1),
            rw_model,
            data,
            covariates,
            num_elbo_samples=_MULTIPATH_NUM_ELBO_SAMPLES,
            maxiter=_MULTIPATH_MAXITER,
            init_params=single,
        )
        multi = fit_multipathfinder(
            random.PRNGKey(1),
            rw_model,
            data,
            covariates,
            num_paths=2,
            num_elbo_samples=_MULTIPATH_NUM_ELBO_SAMPLES,
            maxiter=_MULTIPATH_MAXITER,
            init_params=stacked,
        )
    assert np.isfinite(fit.elbo)
    assert len(multi.elbos) == 2


def test_fit_multipathfinder_empty_init_params_raises() -> None:
    """An empty ``init_params`` pytree has no leading axis to check and is rejected."""
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_MULTIPATH_T, 1)), axis=-2)
    with pytest.raises(ValueError, match="leading axis of size num_paths=2"):
        fit_multipathfinder(
            random.PRNGKey(1),
            rw_model,
            data,
            _empty_covariates(_MULTIPATH_T),
            num_paths=2,
            init_params={},
        )


def test_fit_multipathfinder_invalid_num_paths_raises() -> None:
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_MULTIPATH_T, 1)), axis=-2)
    with pytest.raises(ValueError, match="num_paths must be positive"):
        fit_multipathfinder(
            random.PRNGKey(1),
            rw_model,
            data,
            _empty_covariates(_MULTIPATH_T),
            num_paths=0,
        )


@pytest.mark.parametrize(
    "fit",
    [
        pytest.param(fit_pathfinder, id="fit_pathfinder"),
        pytest.param(fit_multipathfinder, id="fit_multipathfinder"),
    ],
)
def test_fits_reject_full_horizon_covariates(fit: Callable[..., object]) -> None:
    """Covariates longer than ``data`` raise before the fit traces the model in forecast mode."""
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (12, 1)), axis=-2)
    with pytest.raises(ValueError, match="covariates cover 16 time steps but data has 12") as exc:
        fit(random.PRNGKey(1), rw_model, data, _empty_covariates(16))
    assert "covariates[..., :12, :]" in str(exc.value)


def test_fit_multipathfinder_zero_dim_initial_position_raises() -> None:
    """A scalar (0-d) leaf in ``init_params`` raises the documented ``ValueError``.

    Before the ``jnp.ndim`` guard, ``leaf.shape[0]`` on a 0-d leaf raised a bare
    ``IndexError`` instead of the documented "leading axis of size num_paths"
    ``ValueError``. Validation runs before any blackjax call, so this is instant.
    """
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_MULTIPATH_T, 1)), axis=-2)
    with pytest.raises(ValueError, match="leading axis"):
        fit_multipathfinder(
            random.PRNGKey(0),
            rw_model,
            data,
            _empty_covariates(_MULTIPATH_T),
            num_paths=2,
            init_params={"sigma": jnp.asarray(1.0)},
        )


def test_fit_multipathfinder_high_dim_finite_elbos() -> None:
    """Regression: a 300-step random walk gets finite ELBOs on every multipath path.

    Multipath analogue of ``test_fit_pathfinder_high_dim_finite_elbo``: end-to-end
    proof the stable-bfgs patch holds on the multipath route too (upstream floors
    every ELBO at ``-inf`` beyond a few hundred parameters). The high-dimensional
    posterior reliably pushes ``pareto_k`` above the 0.7 warning threshold at
    these cheap settings, so that incidental warning is captured here.
    """
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (300, 1)), axis=-2)
    with pytest.warns(UserWarning, match="pareto"):
        fit = fit_multipathfinder(
            random.PRNGKey(1),
            reparam_model,
            data,
            _empty_covariates(300),
            num_paths=_MULTIPATH_NUM_PATHS,
            num_elbo_samples=_MULTIPATH_NUM_ELBO_SAMPLES,
            maxiter=_MULTIPATH_MAXITER,
        )
    assert bool(jnp.all(jnp.isfinite(jnp.asarray(fit.elbos))))


def test_fit_multipathfinder_warns_on_high_pareto_k(monkeypatch: pytest.MonkeyPatch) -> None:
    """A high ``pareto_k`` from PSIS resampling warns (call-time attribute lookup)."""
    import blackjax.vi.multipathfinder as multipathfinder_module

    pool_size = _MULTIPATH_NUM_PATHS * _MULTIPATH_NUM_ELBO_SAMPLES
    uniform_log_weights = -jnp.log(float(pool_size)) * jnp.ones(pool_size)

    def fake_psis_weights(state: object) -> tuple[Array, Array]:
        return uniform_log_weights, jnp.asarray(0.9)

    monkeypatch.setattr(multipathfinder_module, "psis_weights", fake_psis_weights)

    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (_MULTIPATH_T, 1)), axis=-2)
    with pytest.warns(UserWarning, match="pareto"):
        fit_multipathfinder(
            random.PRNGKey(1),
            rw_model,
            data,
            _empty_covariates(_MULTIPATH_T),
            num_paths=_MULTIPATH_NUM_PATHS,
            num_elbo_samples=_MULTIPATH_NUM_ELBO_SAMPLES,
            maxiter=_MULTIPATH_MAXITER,
        )


def test_backtest_accepts_a_forecast_fn_closure() -> None:
    """``backtest`` runs against a plain closure (canned draws; no real fit needed here).

    Pathfinder-as-a-backtest-fitter is retested properly once ``backtest`` grows a
    real closure-based Pathfinder helper (Task 5); this only exercises the generic
    closure contract from this (BlackJAX-optional) test module.
    """
    from conftest import rw_model_factory

    from numpyro_forecast.evaluate import backtest

    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (24, 1)), axis=-2)
    covariates = _empty_covariates(24)

    def forecast_fn(  # type: ignore[no-untyped-def]
        rng_key,
        model,
        train_data,
        train_covariates,
        test_covariates,
        num_samples,
        *,
        batch_size=None,
    ):
        horizon = test_covariates.shape[-2] - train_data.shape[-2]
        return train_data.mean() + random.normal(
            rng_key, (num_samples, horizon, train_data.shape[-1])
        )

    results = backtest(
        random.PRNGKey(1),
        rw_model_factory,
        data,
        covariates,
        forecast_fn=forecast_fn,
        test_window=4,
        min_train_window=12,
        stride=4,
        num_samples=50,
    )
    assert results
    for r in results:
        assert set(r.metrics)
        assert all(isinstance(v, float) for v in r.metrics.values())
