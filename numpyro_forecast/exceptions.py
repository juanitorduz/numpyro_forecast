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
"""Package exception hierarchy and warning categories."""

from typing import ClassVar


class NumpyroForecastError(Exception):
    """Base class for all deliberate ``numpyro_forecast`` errors.

    Subclasses may set `default_message`; instantiating without arguments
    then carries that message, and a positional message overrides it.

    Parameters
    ----------
    message
        Optional explicit message; defaults to the class
        `default_message`.
    """

    default_message: ClassVar[str] = ""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(self.default_message if message is None else message)


class BacktestWindowError(NumpyroForecastError, ValueError):
    """A backtest window configuration is invalid.

    Raised by `~~numpyro_forecast.evaluate.backtest()` and
    `~~numpyro_forecast.evaluate.backtest_vectorized()` when a window size or
    stride is below 1, or when the series has no room for a single window.
    `~~numpyro_forecast.evaluate.backtest()` also raises it when ``window_type``
    and ``train_window`` disagree (``"rolling"`` without a ``train_window``, or
    ``"expanding"`` with one).
    """


class VectorizedMetricError(NumpyroForecastError, TypeError):
    """A metric is not vmappable in the vectorized backtest.

    Raised by `~~numpyro_forecast.evaluate.backtest_vectorized()` when a
    metric forces a host conversion under ``vmap`` (``float(...)``,
    ``int(...)``, ``range(...)``, Python list indexing or ``numpy`` calls on a
    traced value) or builds a value-dependent shape (a boolean mask index such
    as ``x[x > 0]``; use ``jnp.where`` instead). Metrics must be pure JAX
    functions returning a scalar array; see `~~numpyro_forecast.typing.Metric`.
    The scoring is traced on the window shapes before the fit, so this error
    comes before any window is fitted.
    """

    default_message = (
        "backtest_vectorized metrics must be pure JAX functions returning a scalar "
        "array; one forced a host conversion (e.g. float(...), int(...), range(...), "
        "Python list indexing or numpy) or a value-dependent shape (a boolean mask such "
        "as x[x > 0]; use jnp.where instead) under vmap. "
        "Use backtest(), or keep_predictions=True and score on the host."
    )


class CovariateDimsError(NumpyroForecastError, ValueError):
    """Covariate dimension names are inconsistent or malformed.

    Raised by `~~numpyro_forecast.convert.to_datatree()` and
    `~~numpyro_forecast.convert.add_forecast_groups()` when
    ``covariate_dims`` does not name every covariates axis, or when the names
    passed to (or inherited by) `~~numpyro_forecast.convert.add_forecast_groups()`
    disagree with the dimension names already stored on the tree's
    ``constant_data`` covariates.
    """


class MVNLayoutError(NumpyroForecastError, NotImplementedError):
    """A ``MultivariateNormal`` layout is unsupported for time-axis surgery.

    Raised by `~~numpyro_forecast.surgery.shift_loc()`,
    `~~numpyro_forecast.surgery.slice_time()`, and
    `~~numpyro_forecast.surgery.prefix_condition()` on MVN noise whose
    ``loc``/``covariance_matrix`` shapes do not match the supported
    time-leading layout, by `~~numpyro_forecast.surgery.shift_loc()` on a
    predictor that is neither ``(*batch, time, 1)`` (time may be ``1``) nor
    ``(*batch, time)`` with no more axes than the noise location, and by
    `~~numpyro_forecast.models.predict()` when it forecasts a
    ``MultivariateNormal`` across the series (its event is the observation
    axis).
    """

    default_message = (
        "MultivariateNormal time-axis surgery requires obs == 1 with time as the "
        "leading correlation axis: a noise loc of shape ``(*batch, time)`` (for example "
        "``jnp.zeros(h.duration)``) or ``(*batch, time, 1)`` with a matching "
        "``(*batch, time, time)`` covariance, and a predictor of shape "
        "``(*batch, time, 1)``. The series of a panel go in the batch: "
        "``(series, time, 1)``."
    )


class DeviceMemoryError(NumpyroForecastError, RuntimeError):
    """A memory pool ran out during posterior or predictive sampling.

    Raised by `~~numpyro_forecast.predictive.draw_posterior()` and
    the predictive drivers (`~~numpyro_forecast.predictive.forecast()`,
    `~~numpyro_forecast.predictive.predict_in_sample()`, and
    everything built on them, e.g. `~~numpyro_forecast.convert.to_datatree()`)
    when XLA reports ``RESOURCE_EXHAUSTED``. For an accelerator OOM the message
    embeds the device's memory budget and the lever: the per-chunk footprint
    scales linearly with ``batch_size`` times the panel width, so lower (or
    set) ``batch_size``, free large device arrays still referenced elsewhere,
    and keep results off the accelerator with ``device="host"``. For a pinned
    host pool OOM (``Out of host memory``, reached only through an explicit
    ``device="pinned_host"`` or the caller's own pinned arrays) it names the
    pool's cap (``XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB``) and points at
    ``device="host"``, which lands results in pageable host memory, instead.
    The original XLA error is chained as ``__cause__``.
    """


class HostMemoryKindError(NumpyroForecastError, RuntimeError):
    """A device exposes no host memory kind for ``device="pinned_host"``.

    Raised by `~~numpyro_forecast.offload._host_memory_kind()`, reached from
    `~~numpyro_forecast.predictive.draw_posterior()`, the predictive drivers
    and everything built on them, when an explicit ``device="pinned_host"``
    targets a device whose addressable memories include neither
    ``"pinned_host"`` nor ``"unpinned_host"``. The message lists the kinds the
    device does expose; pass a `jax.Device` or a platform name (for example
    ``device="cpu"``), or ``device="host"``, instead.
    """


class DevicePlatformError(NumpyroForecastError, ValueError):
    """A ``device`` platform name has no initialized JAX backend.

    Raised by `~~numpyro_forecast.offload.resolve_device()` (reached from
    every function with a ``device`` parameter) when ``device`` names a platform,
    e.g. ``"tpu"``, whose backend is not initialized in this process. The
    message lists the available platforms and how to initialize the missing one
    via ``jax_platforms``. ``"host"``, ``"cpu"``, ``"numpy"`` and ``"pinned_host"``
    never raise this: they degrade to the NumPy path when the CPU backend is
    missing (see `~~numpyro_forecast.predictive.draw_posterior()`).
    """


class MissingPosteriorSiteWarning(UserWarning):
    """A latent site or a parameter of the model has no value from the fit.

    Issued by `~~numpyro_forecast.predictive.forecast()`,
    `~~numpyro_forecast.predictive.predict_in_sample()`,
    `~~numpyro_forecast.predictive.forecast_log_density()` and
    `~~numpyro_forecast.convert.to_datatree()` with the default
    ``strict=False``: the drivers substitute posterior sites by name, so a
    latent site with no posterior key is drawn from its prior instead of from
    the fit, and a ``numpyro.param`` site keeps its initial value (see
    `~~numpyro_forecast.predictive.forecast()`). Filter this warning
    by its category, because its text can change. A filter hides both cases, so
    first put the fitted parameters into the model. A partial posterior that is
    passed on purpose silences only this warning:

    ```python
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MissingPosteriorSiteWarning)
        draws = predict_in_sample(rng_key, model, posterior, covariates)
    ```
    """
