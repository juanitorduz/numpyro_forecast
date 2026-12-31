"""Shared type aliases used across the package.

Keeping these in a dependency-free module avoids import cycles between
``evaluate`` and the rest of the package.
"""

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple, Protocol, runtime_checkable

import jax
import numpy as np
from jaxtyping import Float, Int

Array = jax.Array
"""A JAX array (alias of `jax.Array`)."""

IntScalar = int | np.integer
"""A concrete integer scalar: a Python ``int`` or a NumPy integer scalar (``np.int64``, ...).

``np.int64`` is not a subclass of ``int``, so a count read from NumPy or a
DataFrame (``df["day"].max()``, ``np.sum(mask)``) fails a plain ``int`` hint.
A package function with a parameter annotated
`~~numpyro_forecast.typing.IntScalar` accepts it and converts it with
``operator.index`` at the function boundary, so the function body works with a
Python ``int`` (arbitrary precision, no NumPy overflow). A ``float`` such as
``10.0`` and a JAX array (also a tracer) are rejected. Two members of the
union are wider than a count: a Python ``bool`` is an ``int`` and is accepted
as ``0`` or ``1``, and ``np.timedelta64`` is an ``np.integer`` (so it passes
the hint) but has no ``__index__``, so ``operator.index`` raises ``TypeError``
for it; convert a time difference to a count yourself (``delta // np.timedelta64(1, "D")``).
"""

RealScalar = IntScalar | float | np.floating
"""A concrete real scalar: a Python ``float`` or ``int``, or a NumPy integer or floating scalar.

A package function with a parameter annotated
`~~numpyro_forecast.typing.RealScalar` accepts an integer value as it is and
converts a NumPy float to a Python ``float`` where it needs one. The alias
spells ``int``, so an integer passes it under any runtime configuration; it
matters for NumPy scalars such as ``np.int64(7)`` or ``np.float32(7.0)``, which
a plain ``float`` hint rejects. A JAX array (also a tracer) is rejected; a
Python ``bool`` passes as ``0`` or ``1``.
"""

Metric = Callable[[Array, Array], Array]
"""A metric maps ``(pred, truth)`` forecast samples and ground truth to a scalar array.

``pred`` has the sample axis first, shape ``(sample, *batch)``; ``truth`` has
shape ``(*batch)``; the result is a 0-d array. Metrics must be pure JAX
functions (jit- and vmap-compatible): host floats appear only at result
boundaries (`~~numpyro_forecast.evaluate.evaluate_forecast()`,
`~~numpyro_forecast.evaluate.BacktestResult`), never inside metrics, so
`~~numpyro_forecast.evaluate.backtest_vectorized()` can vmap any metric over
the window axis. Parametrize by closure: ``functools.partial`` for keywords
(e.g. ``partial(eval_coverage, alpha=0.5)``) or a factory like
`~~numpyro_forecast.metrics.make_mase()`.

Every driver checks each result on its own, so the outcome for one metric
never depends on the other metrics in the mapping: a 0-d bool or integer
result, or a ``float8`` or ``float4`` one, is converted to the default float
dtype (a ``float6`` one keeps its dtype: XLA on CPU cannot convert it), and
any other shape or dtype (for example the per-cell values of
`~~numpyro_forecast.metrics.crps_empirical()`, whose metric counterpart is
`~~numpyro_forecast.evaluate.eval_crps()`) raises ``ValueError`` with the
name, shape and dtype of the metric.
`~~numpyro_forecast.evaluate.evaluate_forecast()` and
`~~numpyro_forecast.evaluate.backtest()` check the value they score;
`~~numpyro_forecast.evaluate.backtest_vectorized()` checks the value of one
window inside its ``vmap``, and traces the scoring on the window shapes
before the fit, so the error comes before any window is fitted.

A `Metric` returns one 0-d value in every driver. The six metric functions
(`~~numpyro_forecast.evaluate.eval_mae()`,
`~~numpyro_forecast.evaluate.eval_rmse()`,
`~~numpyro_forecast.evaluate.eval_crps()`,
`~~numpyro_forecast.evaluate.eval_coverage()`,
`~~numpyro_forecast.metrics.eval_pinball()` and
`~~numpyro_forecast.metrics.eval_interval_score()`) take a keyword-only
``by``: one axis of ``truth`` or a sequence of axes to keep, a negative axis
counted from the end. `~~numpyro_forecast.metrics.make_mase()` binds ``by``
to its metric when it builds it. With ``by`` set they average the per-cell
values over the other axes and return one value per slice, with the ``by``
axes in the order given (for example one score per forecast step for
``by=-2``). Every slice holds the same number of cells, so the plain mean of
the ``by`` scores is the score with ``by=None``; for
`~~numpyro_forecast.evaluate.eval_rmse()` it is the root of the mean of the
squared scores, and for the metric of `~~numpyro_forecast.metrics.make_mase()`
it holds for ``by=-2`` only. ``by`` must be static under ``jax.jit``: bind it
with ``functools.partial`` or pass ``static_argnames="by"``. With ``by`` set
they are not a `Metric`, and the drivers reject them by name:
`~~numpyro_forecast.evaluate.evaluate_forecast()` when it checks the result,
`~~numpyro_forecast.evaluate.backtest()` before the first fit for a
``functools.partial`` that binds ``by`` (after the fit for a ``by`` inside a
``lambda``, in a `~~numpyro_forecast.metrics.make_mase()` metric or from
``per_window_metrics``), and
`~~numpyro_forecast.evaluate.backtest_vectorized()` before the fit. Call
them with ``by`` on the forecasts directly.

The built-in metrics and `~~numpyro_forecast.evaluate.evaluate_forecast()`
check that ``truth.shape`` is ``pred.shape[1:]`` and raise ``ValueError``
otherwise. With the runtime type hook on (the default), the jaxtyping
annotations reject a mismatched array first and raise
``jaxtyping.TypeCheckError``. A Python or NumPy scalar ``truth`` passes the
annotations, so the explicit check raises ``ValueError`` for it. The metric
that `~~numpyro_forecast.metrics.make_mase()` returns is a nested function,
which the hook does not check, so it always raises the ``ValueError``. In every
case a mismatched ``truth`` never broadcasts into a wrong value.

A NaN is a valid result: the built-in metrics return NaN when a ``truth``
value or a forecast draw is NaN (see
`~~numpyro_forecast.evaluate.DEFAULT_METRICS`), and the drivers pass it
through without an error. A custom metric should follow the same rule, so that
a NaN in a backtest table marks a window with missing input for every metric.

``pred`` and ``truth`` may have any real dtype. A count model (a discrete
observation family in `~~numpyro_forecast.models.predict()`) needs integer data
(a Bernoulli also accepts bool data, which must be cast to an integer dtype
before scoring), and its forecast draws are integers. The built-in metrics cast
an integer operand to the default float dtype (``float32``, or ``float64`` with
x64 enabled) before they compute, and keep a floating operand in its own dtype.
``float32`` holds every integer up to $2^{24}$ exactly; larger counts round
unless x64 is enabled.
`~~numpyro_forecast.evaluate.evaluate_forecast()` (and with it
`~~numpyro_forecast.evaluate.backtest()`) and
`~~numpyro_forecast.evaluate.backtest_vectorized()` cast once before they
call the metrics, so every metric receives floating arrays and can compute
``jnp.abs(pred - truth)`` without integer wraparound; a custom metric that
needs the integer draws must read them from the kept predictions
(``keep_predictions=True``) or cast back inside the metric. The built-in
metrics reject boolean and complex arrays.
"""


@runtime_checkable
class ForecastModel(Protocol):
    """A NumPyro forecasting model: a callable ``(covariates, data=None) -> None``.

    Any plain function with this signature satisfies this Protocol structurally
    (for example, one that derives its
    `~~numpyro_forecast.models.Horizon` from the shapes via
    ``Horizon.from_data`` and calls the model building blocks), so nothing
    needs to subclass it. The parameters are positional-only so a user model's
    own parameter names (``cov``, ``y``, ...) stay free instead of being forced
    to match ``covariates``/``data``.

    ``ty`` checks call sites against this signature structurally (duck typing),
    which is the main payoff of the Protocol over a bare ``Callable`` alias.
    At runtime, the beartype import hook's ``isinstance`` check on a
    ``runtime_checkable`` Protocol only verifies that the named methods exist
    (Python runtime protocols never inspect signatures), so it reduces to
    ``callable(model)``: a model missing the ``data=None`` default still
    passes this check and only fails loudly at the first driver call that
    invokes it with ``data=None``.
    """

    def __call__(self, covariates: Array, data: Array | None = None, /) -> None:
        """Run the forecasting model against ``covariates`` and optional ``data``."""


ModelFactory = Callable[[], ForecastModel]
"""A zero-argument callable returning a fresh `ForecastModel` instance."""


@runtime_checkable
class Guide(Protocol):
    """A NumPyro guide for a `ForecastModel`: a callable with the model's signature.

    A guide is called with the same ``(covariates, data=None)`` arguments as the
    model it approximates, so this Protocol has the same shape as
    `ForecastModel`. Both an autoguide instance
    (`numpyro.infer.autoguide.AutoGuide` subclasses are callables) and a
    hand-written guide function satisfy it structurally; nothing needs to
    subclass it. `~~numpyro_forecast.evaluate.backtest_vectorized()` samples an
    autoguide through its ``sample_posterior`` and any other guide through
    ``numpyro.infer.Predictive(guide, params=...)``.

    The same runtime caveat as `ForecastModel` applies: the beartype hook's
    ``isinstance`` check on a ``runtime_checkable`` Protocol reduces to
    ``callable(guide)`` (Python never inspects signatures at runtime), while
    ``ty`` checks the signature structurally at the call site.
    """

    def __call__(self, covariates: Array, data: Array | None = None, /) -> None:
        """Run the guide against ``covariates`` and optional ``data``."""


@runtime_checkable
class ForecastFn(Protocol):
    """A closure that forecasts a model's test horizon and may fit the model first.

    Called by `~~numpyro_forecast.evaluate.backtest()` positionally, with
    ``full_covariates`` spanning the *full* window (train followed by test, i.e.
    ``covariates[..., t0:t2, :]``) and ``batch_size`` forwarded unchanged from
    ``backtest`` so a chunked closure can bound its own device memory. Returns
    forecast samples with the sample axis first, shape
    ``(num_samples, *batch, t2 - t1, obs)``. The draws may stay in host memory
    (e.g. via ``device="host"``): a jax Array committed to the CPU backend
    device or, without a CPU backend, a NumPy array. Every metric in
    `~~numpyro_forecast.evaluate.DEFAULT_METRICS` accepts such a ``pred``
    or ``truth`` (or both), in any mix and regardless of ``batch_size``, moving
    a host-resident operand to device memory first where needed; draws already
    on-device avoid that hop for the metrics scored every window. The
    parameters are positional-only so a closure keeps its own parameter names.
    At runtime the beartype hook only checks that the value is callable
    (Python protocols never inspect signatures). At the ``backtest`` call site
    ``ty`` checks that the closure matches this Protocol or `FitForecastFn`,
    but not that it matches the ``fit_fn`` mode: ``backtest`` checks that
    before the first fit.
    """

    def __call__(
        self,
        rng_key: Array,
        model: ForecastModel,
        train_data: Array,
        train_covariates: Array,
        full_covariates: Array,
        num_samples: int,
        /,
        *,
        batch_size: int | None = None,
    ) -> Array | np.ndarray:
        """Return forecast draws for the test window, fitting the model if needed."""


@runtime_checkable
class FitFn(Protocol):
    """A closure that fits a model on one backtest training window.

    Called once per window by `~~numpyro_forecast.evaluate.backtest()` when its
    ``fit_fn`` argument is set. The returned object is passed unchanged as the
    keyword-only ``fit`` argument of `FitForecastFn` and, when
    ``eval_train=True``, `FitInSampleFn`. It may be any fitted state, such as a
    posterior sample dictionary, an SVI result, or an MCMC object. With
    ``backtest(..., log_density=True)`` it must be the posterior sample
    dictionary, because ``backtest`` scores it. The
    parameters are positional-only so a closure keeps its own parameter names.
    At runtime the beartype hook only checks that the value is callable
    (Python protocols never inspect signatures); ``ty`` checks the signature
    structurally at the ``backtest`` call site. Neither checks that the
    predictive closures accept ``fit``: ``backtest`` checks that before the
    first fit.
    """

    def __call__(
        self,
        rng_key: Array,
        model: ForecastModel,
        train_data: Array,
        train_covariates: Array,
        /,
    ) -> Any:
        """Fit on the training window and return the fitted state."""


@runtime_checkable
class FitForecastFn(Protocol):
    """A closure that forecasts a test horizon from a shared fitted state.

    This is the shared-fit counterpart of `ForecastFn`. It receives the object
    returned by `FitFn` as the keyword-only ``fit`` argument; all other
    arguments, return shapes, host-offload behavior, and ``batch_size``
    forwarding follow the `ForecastFn` contract.
    """

    def __call__(
        self,
        rng_key: Array,
        model: ForecastModel,
        train_data: Array,
        train_covariates: Array,
        full_covariates: Array,
        num_samples: int,
        /,
        *,
        fit: Any,
        batch_size: int | None = None,
    ) -> Array | np.ndarray:
        """Return forecast draws for the test window from ``fit``."""


@runtime_checkable
class InSampleFn(Protocol):
    """A closure that draws in-sample predictions and may fit the model first.

    Called by `~~numpyro_forecast.evaluate.backtest()` (only when
    ``eval_train=True``) positionally. Returns in-sample posterior-predictive
    samples with the sample axis first, shape ``(num_samples, *batch, t1 - t0,
    obs)``. The same ``batch_size``/host-offload notes as `ForecastFn`
    apply.
    """

    def __call__(
        self,
        rng_key: Array,
        model: ForecastModel,
        train_data: Array,
        train_covariates: Array,
        num_samples: int,
        /,
        *,
        batch_size: int | None = None,
    ) -> Array | np.ndarray:
        """Return in-sample predictive draws, fitting the model if needed."""


@runtime_checkable
class FitInSampleFn(Protocol):
    """A closure that draws in-sample predictions from a shared fitted state.

    This is the shared-fit counterpart of `InSampleFn`. It receives the same
    object as `FitForecastFn` through the keyword-only ``fit`` argument; all
    other arguments, return shapes, host-offload behavior, and ``batch_size``
    forwarding follow the `InSampleFn` contract.
    """

    def __call__(
        self,
        rng_key: Array,
        model: ForecastModel,
        train_data: Array,
        train_covariates: Array,
        num_samples: int,
        /,
        *,
        fit: Any,
        batch_size: int | None = None,
    ) -> Array | np.ndarray:
        """Return in-sample predictive draws from ``fit``."""


PosteriorDraws = Mapping[str, Array | np.ndarray]
"""Posterior draws by site name, with the sample axis first.

The mapping that ``mcmc.get_samples()`` and
`~~numpyro_forecast.predictive.draw_posterior()` return. A leaf is a jax array
or, after ``device="host"``, a host-resident jax array or a NumPy array.
"""

ModelTrace = Mapping[str, Mapping[str, Any]]
"""A NumPyro model trace: site name to the message of the site.

The return value of ``numpyro.handlers.trace(model).get_trace(...)``. A message
holds, among others, ``"type"``, ``"fn"``, ``"value"`` and ``"is_observed"``.
"""

LogJointTerms = Callable[[PosteriorDraws, Array, Array], dict[str, Array]]
"""A compiled pass of a model over posterior draws: ``(draws, covariates, data)`` to site terms.

The result maps each sample site, latent and observed, to its log density
times its ``scale``, with the sample axis first. See
`~~numpyro_forecast.evaluate.compile_log_joint_terms()`.
"""


class MixtureCrpsTerms(NamedTuple):
    r"""The two terms of the CRPS of a mixture of forecasts, per cell.

    The result of `~~numpyro_forecast.stacking.mixture_crps_terms()` for array
    inputs. It unpacks as ``a, b``.

    Attributes
    ----------
    a
        $a_k = \mathbb{E}|X_k - y|$ with shape ``(*cells, models)``.
    b
        $B_{kl} = \mathbb{E}|X_k - X_l|$ with shape ``(*cells, models, models)``,
        exactly symmetric.
    """

    a: Float[Array, " *cells models"]
    b: Float[Array, " *cells models models"]


class LogPredictiveDensity(NamedTuple):
    """Estimate of the log predictive density of each cell and how many draws carry it.

    The result of `~~numpyro_forecast.predictive.log_predictive_density()`. It
    unpacks as ``log_density, ess``.

    Attributes
    ----------
    log_density
        Log of the mean density over the draws, with shape ``(*cells)``.
    ess
        Effective sample size of that mean, with the same shape: between zero
        and the number of draws.
    """

    log_density: Float[Array, " *cells"]
    ess: Float[Array, " *cells"]


class ScoreGradient(NamedTuple):
    """The mean log score of a mixture and its gradient in the weights.

    The result of `~~numpyro_forecast.stacking.log_score_and_gradient()`.

    Attributes
    ----------
    score
        Weighted mean log score over the cells, a 0-d array.
    gradient
        Gradient of the score in the weights, with shape ``(models,)``.
    """

    score: Float[Array, ""]
    gradient: Float[Array, " models"]


class PairStepState(NamedTuple):
    """State of the solver of `~~numpyro_forecast.stacking.crps_stacking_weights()`.

    Attributes
    ----------
    weights
        Current weights on the simplex, with shape ``(models,)``.
    gradient
        Gradient of the mixture CRPS at ``weights``.
    gap
        Stopping quantity at ``weights``, a 0-d array.
    iteration
        Number of steps taken, a 0-d integer array.
    """

    weights: Float[Array, " models"]
    gradient: Float[Array, " models"]
    gap: Float[Array, ""]
    iteration: Int[Array, ""]


class SquaremState(NamedTuple):
    """State of the solver of `~~numpyro_forecast.stacking.stacking_weights()`.

    Attributes
    ----------
    weights
        Current weights on the simplex, with shape ``(models,)``.
    score
        Mean log score of the mixture at ``weights``, a 0-d array.
    gradient
        Gradient of the score at ``weights``.
    gap
        Stopping quantity at ``weights``, a 0-d array.
    iteration
        Number of iterations taken, a 0-d integer array.
    """

    weights: Float[Array, " models"]
    score: Float[Array, ""]
    gradient: Float[Array, " models"]
    gap: Float[Array, ""]
    iteration: Int[Array, ""]


class PsisWeights(NamedTuple):
    """Pareto smoothed importance weights of posterior draws and their two diagnostics.

    The result of `~~numpyro_forecast.evaluate.psis_weights()`.

    Attributes
    ----------
    weights
        Normalized weights of the draws, a float64 NumPy array with shape
        ``(sample,)``. NaN when the smoothing has no answer.
    pareto_k
        Estimate of the Pareto shape of the tail of the weights. NaN when the
        smoothing has no answer.
    ess
        Effective sample size of the weights, ``1 / sum(weights ** 2)``.
    """

    weights: Float[np.ndarray, " sample"]
    pareto_k: float
    ess: float


class PsisRecord(NamedTuple):
    """What `~~numpyro_forecast.evaluate.make_psis_fit()` records for one window.

    One entry of its ``history`` list. It unpacks as ``pareto_k, ess, refit``.

    Attributes
    ----------
    pareto_k
        Pareto $k$ of the importance weights of the window, or NaN for a
        window with no weights.
    ess
        Effective sample size of the weights, or NaN for a window with no
        weights.
    refit
        Whether the window was fitted again.
    """

    pareto_k: float
    ess: float
    refit: bool
