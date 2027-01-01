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
"""Shared fixtures for numpyro_forecast tests."""

import types
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from jax import Array, random
from numpyro.handlers import seed, substitute, trace
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal

from numpyro_forecast.models import Horizon, innovations, predict
from numpyro_forecast.offload import _host_sharding
from numpyro_forecast.predictive import draw_posterior, forecast, predict_in_sample
from numpyro_forecast.typing import ForecastFn, ForecastModel, InSampleFn

_BACKEND_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"


class _CompileCounter:
    """Process-wide backend-compilation tally."""

    def __init__(self) -> None:
        self.total = 0


_COMPILE_COUNTER = _CompileCounter()
_HARNESS_AVAILABLE = False


def _install_compile_listener() -> None:
    """Register the JAX monitoring listener that feeds `_COMPILE_COUNTER`."""
    global _HARNESS_AVAILABLE

    def _listener(event: str, duration_secs: float, **_: object) -> None:
        if event == _BACKEND_COMPILE_EVENT:
            _COMPILE_COUNTER.total += 1

    try:
        jax.monitoring.register_event_duration_secs_listener(_listener)
    except Exception:
        _HARNESS_AVAILABLE = False
    else:
        _HARNESS_AVAILABLE = True


_install_compile_listener()


@pytest.fixture
def count_compilations() -> Callable[[], AbstractContextManager[types.SimpleNamespace]]:
    """Return a factory of context managers that count backend compilations.

    Usage:

    ```python
    with count_compilations() as tally:
        jax.block_until_ready(jitted(x))
    assert tally.count == 1
    ```

    When the monitoring backend is unavailable the block imperatively xfails
    (non-strict), never a silent skip (roadmap §4.5).
    """

    @contextmanager
    def _tracker() -> Iterator[types.SimpleNamespace]:
        if not _HARNESS_AVAILABLE:  # pragma: no cover - backend-dependent
            pytest.xfail("compile-count harness unavailable on this JAX backend")
        obj = types.SimpleNamespace(count=0)
        start = _COMPILE_COUNTER.total
        try:
            yield obj
        finally:
            obj.count = _COMPILE_COUNTER.total - start

    return _tracker


_HOST_MEMORY_KINDS = ("pinned_host", "unpinned_host")
"""Host memory kinds an explicit ``device="pinned_host"`` result may carry."""


def fail_devices_for(platform: str) -> Callable[[str | None], list[jax.Device]]:
    """Build a ``jax.devices`` stand-in whose ``platform`` backend is missing.

    Simulates ``numpyro.set_platform("cuda")`` (``jax_platforms`` restricted to
    the accelerator), where ``jax.devices("cpu")`` raises ``RuntimeError``.
    """
    real_devices = jax.devices

    def fake_devices(backend: str | None = None) -> list[jax.Device]:
        if backend == platform:
            msg = f"Unknown backend {platform}. Available backends are ['cuda']"
            raise RuntimeError(msg)
        return real_devices(backend)

    return fake_devices


def assert_host_resident(x: object) -> None:
    """Assert every leaf of ``x`` is a jax Array committed to the CPU backend device.

    The host-offload contract: ``device="host"`` keeps results jax-native but
    in pageable host memory, so each leaf must be a `jax.Array` committed
    to ``jax.devices("cpu")[0]`` with the plain ``"device"`` memory kind (the
    pinned fallback has its own check, `assert_pinned_host_resident()`).

    On a CPU-only machine ``committed`` is what separates a host result from a
    ``device=None`` one: both live on the CPU device, but only the offloaded
    result is committed. Committedness propagates through gathers, jitted calls,
    and concatenation, so a stage *fed* a committed posterior returns committed
    arrays even with ``device=None``; for those stages a per-chunk transfer spy
    (see ``test_host_pipeline.py``) is the strong signal, not this helper.
    """
    cpu = jax.devices("cpu")[0]
    leaves = jax.tree_util.tree_leaves(x)
    assert leaves, "expected at least one array leaf"
    for leaf in leaves:
        assert isinstance(leaf, jax.Array), f"expected a jax.Array, got {type(leaf)}"
        assert leaf.committed, "leaf is not committed, so it is not a host-offloaded result"
        assert leaf.devices() == {cpu}, f"leaf lives on {leaf.devices()}, not the CPU device"
        assert leaf.sharding.memory_kind == "device", (
            f"leaf carries memory kind {leaf.sharding.memory_kind!r}, expected pageable 'device'"
        )


def assert_numpy_host(x: object) -> None:
    """Assert every leaf of ``x`` is a NumPy array (pageable host memory).

    The contract of the backend-free ``device="host"`` path taken when the JAX
    CPU backend is not initialized (and of an explicit ``device="numpy"``):
    each chunk is copied with ``jax.device_get``, so nothing is pinned and no
    backend beyond the accelerator's is needed.
    """
    leaves = jax.tree_util.tree_leaves(x)
    assert leaves, "expected at least one array leaf"
    for leaf in leaves:
        assert isinstance(leaf, np.ndarray), f"expected a NumPy array, got {type(leaf)}"


def assert_pinned_host_resident(x: object) -> None:
    """Assert every leaf of ``x`` is a jax Array in a pinned/unpinned host memory kind.

    The contract of an explicit ``device="pinned_host"`` request: results stay
    off the accelerator by living in its host memory kind on the accelerator's
    own device (a pool capped at 64 GB by default on CUDA).
    """
    leaves = jax.tree_util.tree_leaves(x)
    assert leaves, "expected at least one array leaf"
    for leaf in leaves:
        assert isinstance(leaf, jax.Array), f"expected a jax.Array, got {type(leaf)}"
        assert leaf.sharding.memory_kind in _HOST_MEMORY_KINDS, (
            f"leaf lives in memory kind {leaf.sharding.memory_kind!r}, not host memory"
        )


def commit_host(x: Array, kind: str) -> Array:
    """Commit ``x`` the way one of the two ``device="host"`` paths would.

    ``"cpu"`` commits to the CPU backend device (the primary path), ``"pinned"``
    to the host memory kind of ``x``'s own device (explicit ``device="pinned_host"``).
    """
    if kind == "cpu":
        return jax.device_put(x, jax.devices("cpu")[0])
    if kind == "pinned":
        return jax.device_put(x, _host_sharding(x))
    msg = f"unknown host commit kind {kind!r}"
    raise ValueError(msg)


@pytest.fixture
def sample_hierarchical() -> Array:
    """Short synthetic hierarchical series shaped ``(group, time, 1)``.

    Three groups sharing a seasonal shape with per-group level offsets; the
    layout matches the package contract (batch left, time at ``-2``, obs at
    ``-1``).
    """
    time = jnp.linspace(0, 4 * jnp.pi, 40)
    base = jnp.sin(time)
    offsets = jnp.array([-1.0, 0.0, 1.0])[:, None]
    noise = 0.1 * random.normal(random.PRNGKey(7), (3, 40))
    series = offsets + base[None, :] + noise
    return series[..., None]


def empty_covariates(duration: int) -> Array:
    """Return a ``(duration, 0)`` covariate array (no exogenous features)."""
    return jnp.zeros((duration, 0))


def normal_log_pdf(value: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """The normal log density written out, independent of NumPyro."""
    return -0.5 * (value - mean) ** 2 / variance - 0.5 * np.log(2 * np.pi * variance)


def rw_body(h: Horizon, covariates: Array) -> None:
    """Random-walk model body using the model building blocks (shared test helper)."""
    drift_scale = numpyro.sample("drift_scale", dist.LogNormal(-1.0, 1.0))
    sigma = numpyro.sample("sigma", dist.LogNormal(-1.0, 1.0))
    drift = innovations(h, "drift", dist.Normal(0.0, drift_scale))
    predict(h, dist.Normal(0.0, sigma), jnp.cumsum(drift, axis=-2))


def rw_model(covariates: Array, data: Array | None = None) -> None:
    """Plain-function random-walk model on `rw_body()` (shared by tests).

    The functional-only replacement for the former ``RandomWalkModel``
    (a subclass of the former OOP ``ForecastingModel`` base class): derives
    the `Horizon` from the shapes itself via ``Horizon.from_data``, so
    every non-legacy test drives it as a plain ``(covariates, data=None)``
    callable.
    """
    rw_body(Horizon.from_data(covariates, data), covariates)


def level_model(covariates: Array, data: Array | None = None) -> None:
    """Random walk with an explicit deterministic level."""
    h = Horizon.from_data(covariates, data)
    scale = numpyro.sample("scale", dist.LogNormal(-1.0, 1.0))
    drift = innovations(h, "drift", dist.Normal(0.0, scale))
    level = jnp.cumsum(drift, axis=-2)
    numpyro.deterministic("level", level)
    predict(h, dist.Normal(0.0, 0.1), level)


def rw_model_factory() -> ForecastModel:
    """A `~~numpyro_forecast.typing.ModelFactory` returning a fresh ``rw_model`` wrapper.

    ``rw_model`` itself is a plain module-level function: every ``ModelFactory``
    call would return the exact same object, unlike the former ``RandomWalkModel``
    class (a fresh instance per call). Tests that rely on ``model_fn()`` producing
    a distinct object each call (e.g. the ``reuse_model`` call-count check of
    ``evaluate.backtest``) use this instead of ``lambda: rw_model``.
    """

    def model(covariates: Array, data: Array | None = None) -> None:
        rw_model(covariates, data)

    return model


def poisson_model(covariates: Array, data: Array | None = None) -> None:
    """A constant-rate Poisson count model (shared by the count-metric tests, #163).

    ``predict()`` requires integer ``data`` for a discrete observation family,
    so the ``forecast`` and in-sample draws of this model are integers.
    """
    h = Horizon.from_data(covariates, data)
    log_rate = jnp.asarray(numpyro.sample("log_rate", dist.Normal(1.0, 1.0)))
    prediction = jnp.full((h.duration, 1), log_rate)
    predict(h, lambda eta: dist.Poisson(jnp.exp(eta)), prediction)


def poisson_counts(duration: int, rate: float = 3.0) -> tuple[Array, Array]:
    """Integer Poisson counts shaped ``(duration, 1)`` and empty covariates."""
    counts = random.poisson(random.PRNGKey(0), rate, (duration, 1)).astype(jnp.int32)
    return counts, jnp.zeros((duration, 0))


def as_model(body: Callable[[Horizon, Array], None]) -> ForecastModel:
    """Wrap a ``(Horizon, covariates)`` body as a plain ``(covariates, data=None)`` model."""

    def model(covariates: Array, data: Array | None = None) -> None:
        body(Horizon.from_data(covariates, data), covariates)

    return model


def get_trace(
    model: ForecastModel,
    covariates: Array,
    data: Array | None,
    *,
    substitutions: dict[str, Array] | None = None,
) -> dict[str, Any]:
    """Run ``model`` under a fixed seed (and optional substitutions) and return its trace."""
    fn = seed(model, random.PRNGKey(0))
    if substitutions:
        fn = substitute(fn, data=substitutions)
    return trace(fn).get_trace(covariates, data)


def plate_frames(site: dict[str, Any]) -> list[tuple[str, int, int]]:
    """The ``(name, dim, size)`` plate frames a traced site was sampled under."""
    return [(f.name, f.dim, f.size) for f in site["cond_indep_stack"]]


def identity_mean(carry: Array, _: object) -> Array:
    """An ``ssoe`` mean that emits the carry unchanged."""
    return carry


def keep_carry(carry: Array, y_t: Array, eps_t: Array, _: object) -> Array:
    """An ``ssoe`` update that never changes the carry."""
    return carry


def run_horizon_body(
    body: Callable[[Horizon], Any], t_obs: int = 6, future: int = 2, obs: int = 1
) -> dict[str, Any]:
    """Trace a ``(Horizon) -> None`` body on zero data of shape ``(t_obs, obs)``."""

    def model(covariates: Array, data: Array | None = None) -> None:
        body(Horizon.from_data(covariates, data))

    return get_trace(model, empty_covariates(t_obs + future), jnp.zeros((t_obs, obs)))


def svi_guide_params(t: int, num_steps: int = 40) -> tuple[AutoNormal, dict[str, Array]]:
    """Fit the shared random-walk body with raw NumPyro SVI (test helper).

    Deliberately built on plain NumPyro rather than a fit-wrapper, so tests that
    only need a guide/params pair for
    `~~numpyro_forecast.predictive.draw_posterior()` exercise the
    guide-based contract directly.
    """
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (t, 1)), axis=-2)
    guide = AutoNormal(rw_model)
    svi = SVI(rw_model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    result = svi.run(random.PRNGKey(1), num_steps, empty_covariates(t), data, progress_bar=False)
    return guide, result.params


def nuts_samples(
    t: int, num_warmup: int = 20, num_samples: int = 20, num_chains: int = 1
) -> dict[str, Array]:
    """Fit the shared random-walk body with raw NumPyro NUTS (test helper).

    Deliberately built on plain NumPyro rather than a fit-wrapper, returning
    ``mcmc.get_samples()`` directly (flattened, ``group_by_chain=False``): this is
    the posterior dict MCMC users pass straight to
    `~~numpyro_forecast.predictive.forecast()`/``predict_in_sample``/
    `~~numpyro_forecast.convert.to_datatree()`, with no ``draw_posterior`` step
    in between. ``chain_method="sequential"`` keeps ``num_chains > 1`` on a single
    CPU device.
    """
    data = jnp.cumsum(0.1 * random.normal(random.PRNGKey(0), (t, 1)), axis=-2)
    mcmc = MCMC(
        NUTS(rw_model),
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(random.PRNGKey(1), empty_covariates(t), data)
    return mcmc.get_samples()


def svi_forecast_fn(num_steps: int = 30) -> ForecastFn:
    """Build a ``backtest``-compatible `ForecastFn` closure from plain NumPyro.

    Fits ``model`` with ``AutoNormal`` + ``SVI.run`` and forecasts with the
    package's `~~numpyro_forecast.predictive.forecast()`. Deliberately built on
    plain NumPyro rather than a fit-wrapper, so backtest tests exercise the
    closure contract directly.
    """

    def forecast_fn(
        rng_key: Array,
        model: ForecastModel,
        train_data: Array,
        train_covariates: Array,
        test_covariates: Array,
        num_samples: int,
        *,
        batch_size: int | None = None,
    ) -> Array:
        guide = AutoNormal(model)
        svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
        key_fit, key_post, key_pred = random.split(rng_key, 3)
        state = svi.run(key_fit, num_steps, train_covariates, train_data, progress_bar=False)
        posterior = guide.sample_posterior(key_post, state.params, sample_shape=(num_samples,))
        return cast(
            "Array",
            forecast(
                key_pred, model, posterior, train_data, test_covariates, batch_size=batch_size
            ),
        )

    return forecast_fn


def svi_in_sample_fn(num_steps: int = 30) -> InSampleFn:
    """Build a ``backtest``-compatible `InSampleFn` closure from plain NumPyro.

    Mirrors `svi_forecast_fn()` but scores the in-sample fit with the
    package's `~~numpyro_forecast.predictive.predict_in_sample()`.
    """

    def in_sample_fn(
        rng_key: Array,
        model: ForecastModel,
        train_data: Array,
        train_covariates: Array,
        num_samples: int,
        *,
        batch_size: int | None = None,
    ) -> Array:
        guide = AutoNormal(model)
        svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
        key_fit, key_post, key_pred = random.split(rng_key, 3)
        state = svi.run(key_fit, num_steps, train_covariates, train_data, progress_bar=False)
        posterior = guide.sample_posterior(key_post, state.params, sample_shape=(num_samples,))
        return cast(
            "Array",
            predict_in_sample(key_pred, model, posterior, train_covariates, batch_size=batch_size),
        )

    return in_sample_fn


@pytest.fixture
def rng_key() -> Array:
    """A deterministic PRNG key."""
    return random.PRNGKey(42)


@pytest.fixture
def sample_univariate() -> Array:
    """Short synthetic univariate series shaped ``(time, 1)``."""
    t = jnp.linspace(0, 4 * jnp.pi, 60)
    y = jnp.sin(t) + 0.1 * random.normal(random.PRNGKey(0), (60,))
    return y[:, None]


@pytest.fixture
def fast_svi() -> dict[str, int]:
    """Minimal SVI settings for fast tests."""
    return {"num_steps": 50}


@pytest.fixture
def fast_mcmc() -> dict[str, int]:
    """Minimal MCMC settings for fast tests."""
    return {"num_warmup": 50, "num_samples": 50, "num_chains": 1}


@pytest.fixture(params=["svi", "nuts"])
def posterior_factory(
    request: pytest.FixtureRequest,
    fast_svi: dict[str, int],
    fast_mcmc: dict[str, int],
) -> Callable[[Array, ForecastModel, Array, Array], dict[str, Array]]:
    """Build a posterior-sample dict with either SVI or NUTS, using fast settings.

    Parametrized over both inference backends so a single test exercises a model
    under a variational posterior (``AutoNormal`` + ``SVI.run`` + ``draw_posterior``)
    and an MCMC posterior (raw ``MCMC(NUTS(model))`` + ``get_samples()``), with the
    same ``(rng_key, model, data, covariates) -> posterior`` call signature. The
    functional-only replacement for the former ``forecaster_factory`` (which built
    an OOP ``Forecaster``/``HMCForecaster`` instead of a bare posterior dict).
    """
    num_samples = fast_mcmc["num_samples"]

    if request.param == "svi":

        def draw_svi(
            rng_key: Array, model: ForecastModel, data: Array, covariates: Array
        ) -> dict[str, Array]:
            key_fit, key_draw = random.split(rng_key)
            guide = AutoNormal(model)
            svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
            state = svi.run(key_fit, fast_svi["num_steps"], covariates, data, progress_bar=False)
            return cast(
                "dict[str, Array]", draw_posterior(key_draw, guide, state.params, num_samples)
            )

        return draw_svi

    def draw_nuts(
        rng_key: Array, model: ForecastModel, data: Array, covariates: Array
    ) -> dict[str, Array]:
        mcmc = MCMC(
            NUTS(model),
            num_warmup=fast_mcmc["num_warmup"],
            num_samples=num_samples,
            num_chains=fast_mcmc["num_chains"],
            chain_method="sequential",
            progress_bar=False,
        )
        mcmc.run(rng_key, covariates, data)
        return mcmc.get_samples()

    return draw_nuts
