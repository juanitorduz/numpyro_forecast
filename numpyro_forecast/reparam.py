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
"""Time-axis reparameterization of in-sample latents (Haar / DCT).

Neighboring steps of a random-walk latent are strongly coupled, so its posterior
is a long thin ellipse that a mean-field guide cannot represent and a diagonal
mass matrix explores slowly. `time_reparam()` rotates the time axis of every
in-sample latent into a wavelet (`numpyro.distributions.transforms.HaarTransform`)
or frequency (`numpyro.distributions.transforms.DiscreteCosineTransform`) basis
where that posterior is closer to diagonal. The rotation ``T`` acts on the
unconstrained value ``u = biject_to(support).inv(x)`` of each site and is
orthonormal, so it has unit Jacobian in the unconstrained space. The posterior
is unchanged, and the potential energy that NUTS and the guides that work in
the unconstrained space see is the same function of the rotated coordinates:
only the coordinates change. The value of `numpyro.infer.util.log_density` is
unchanged only for a site with real support. For a site with a constrained
support (a ``LogNormal`` growth factor, a ``Beta`` share), the wrapped model's
value at the auxiliary value ``T(u)`` is the plain model's value at ``x`` plus
the log absolute Jacobian determinant of ``biject_to(support)`` at ``u``, so
`numpyro.infer.util.log_density` values and ``AutoDelta`` MAP estimates differ
from those of the plain model (see the Notes of `time_reparam()`). Pyro's and
NumPyro's ``UnitJacobianReparam`` behave the same way.

This is the port of the ``time_reparam`` option of Pyro's ``Forecaster`` and
``HMCForecaster``, which wrap the model with ``poutine.reparam`` and a config
that returns a ``HaarReparam`` / ``DiscreteCosineReparam`` for every non-observed
site inside the ``time`` plate
([source](https://github.com/pyro-ppl/pyro/blob/dev/pyro/contrib/forecast/util.py)).
Three differences:

- Pyro's string mapping is swapped relative to its documentation (its ``"haar"``
  runs a DCT and its ``"dct"`` a Haar transform). Here ``"haar"`` applies
  ``HaarTransform`` and ``"dct"`` applies ``DiscreteCosineTransform``.
- Discrete sites under the ``time`` plate are skipped instead of failing inside
  ``biject_to``. The ``smooth`` (DCT) and ``flip`` (Haar) knobs are not exposed:
  on the white increments `~~numpyro_forecast.models.innovations()` samples they
  create the ill-conditioning the transform is meant to remove.
- A time latent under a subsampled plate raises ``ValueError``. The auxiliary
  site is sampled outside every enclosing plate, so it would not get the
  scale of a subsampled plate. Pyro blocks only the ``time`` plate and the
  plates to its right, and keeps the plates to its left live with inserted
  size-1 axes, so a subsampled plate left of time works in Pyro.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpyro
import numpyro.distributions as dist
from numpyro.distributions import biject_to
from numpyro.distributions.transforms import (
    ComposeTransform,
    DiscreteCosineTransform,
    HaarTransform,
    Transform,
)
from numpyro.infer.reparam import Reparam, UnitJacobianReparam
from numpyro.primitives import _PYRO_STACK, Message, Messenger

from numpyro_forecast.names import Plate
from numpyro_forecast.typing import Array, ForecastModel

TimeTransform = Literal["haar", "dct"]
"""The time-axis transform applied by `time_reparam()`: ``"haar"`` or ``"dct"``."""

_AUX_INFER_KEY = "numpyro_forecast_time_reparam_aux"
_NESTING_MSG = (
    "time_reparam cannot be nested: `model` already contains a time_reparam model; "
    "apply time_reparam once, to the innermost model"
)
_NO_OP_MSG = (
    "time_reparam found no in-sample time latent of its own: `model` already contains a "
    "time_reparam model, so the outer transform does nothing; apply time_reparam once, "
    "to the innermost model"
)
_TRANSFORMS: dict[TimeTransform, Callable[[int], Transform]] = {
    "haar": lambda dim: HaarTransform(dim=dim),
    "dct": lambda dim: DiscreteCosineTransform(dim=dim),
}


class _TimeReparam(UnitJacobianReparam):
    """`numpyro.infer.reparam.UnitJacobianReparam` whose auxiliary site ignores its plates.

    `~~numpyro_forecast.models.innovations()` samples the time axis as a batch
    dimension under ``plate("time", t, dim=-2)``, while ``UnitJacobianReparam``
    needs the transformed axis to be an event dimension; applied naively, the
    plate re-expands the auxiliary site to ``(t, 1, t, 1)``. The auxiliary
    sample therefore carries ``infer["block_plates"]`` (the mechanism
    `numpyro.infer.reparam.NeuTraReparam` uses; `numpyro.plate` then neither
    expands the distribution nor pushes its frame), and ``_wrap`` re-expands the
    base distribution to the full plate shape before the time axis and every
    plate axis to its right become event axes. Plate axes to the left of time
    stay batch axes without a plate frame: the batch/event split of Pyro's
    ``experimental_allow_batch=True``, but Pyro keeps those plates live. A
    blocked plate applies no subsampling scale either, so `_TimeReparamConfig`
    rejects a site under a subsampled plate.
    """

    def __init__(self, transform: Transform, suffix: str, plate_names: frozenset[str]) -> None:
        super().__init__(transform, suffix=suffix)
        self.plate_names = plate_names

    def __call__(
        self, name: str, fn: dist.Distribution, obs: Array | None
    ) -> tuple[dist.Distribution | None, Array | None]:
        """Sample ``f"{name}_{suffix}"`` outside the plates and return the inverse image."""
        if obs is not None:
            msg = "time_reparam does not support observed sites"
            raise ValueError(msg)
        fn, expand_shape, event_dim = self._unwrap(fn)
        # Rotate the unconstrained value: unit Jacobian there, but log_density of the wrapped
        # model at T(u) is the plain value at x plus log|det J| of biject_to at u (issue #206).
        transform = ComposeTransform([biject_to(fn.support).inv, self.transform])
        base_event_dim = max(event_dim, self.transform.domain.event_dim)
        x = numpyro.sample(
            f"{name}_{self.suffix}",
            dist.TransformedDistribution(self._wrap(fn, expand_shape, base_event_dim), transform),
            infer={"block_plates": self.plate_names, _AUX_INFER_KEY: True},
        )
        return None, cast(Array, transform.inv(x))


def _is_time_reparam_aux(msg: Mapping[str, Any]) -> bool:
    """Return whether ``msg`` is an auxiliary site emitted by a `time_reparam()` handler."""
    return bool((msg.get("infer") or {}).get(_AUX_INFER_KEY))


@dataclass(frozen=True)
class _TimeReparamConfig:
    """Callable ``config`` for `numpyro.handlers.reparam`, after Pyro's ``time_reparam_haar``.

    Pyro's config inspects ``msg["cond_indep_stack"]`` for a frame named
    ``time`` and returns ``HaarReparam(dim=frame.dim - fn.event_dim,
    experimental_allow_batch=True)``
    ([source](https://github.com/pyro-ppl/pyro/blob/dev/pyro/contrib/forecast/util.py)).
    This port reads the live `numpyro.plate` handlers on NumPyro's stack instead
    (the same private walk as ``models._reject_enclosing_plates``), for two
    reasons: `numpyro.handlers.scope` renames the frames after a plate has pushed
    them while the plate blocks by its own bare name, and the auxiliary site must
    be hidden from every enclosing plate, not only ``time``. The auxiliary sample
    carries an ``infer`` marker so it is never targeted a second time. A targeted
    site under a subsampled plate raises ``ValueError``: blocking that plate would
    drop its ``size / subsample_size`` scale and hide its full size from an
    ``AutoGuide``. Sites the config does not target are not checked.
    """

    transform: TimeTransform

    def __call__(self, msg: Mapping[str, Any]) -> Reparam | None:
        """Return the reparameterizer for a sample site under the ``time`` plate, else ``None``."""
        if msg["type"] != "sample" or msg["is_observed"]:
            return None
        if _is_time_reparam_aux(msg):
            return None
        fn = msg["fn"]
        if getattr(fn.support, "is_discrete", False):
            return None
        plates = [handler for handler in _PYRO_STACK if isinstance(handler, numpyro.plate)]
        time_plate = next((plate for plate in plates if plate.name == Plate.TIME), None)
        if time_plate is None:
            return None
        subsampled = [plate for plate in plates if plate.subsample_size < plate.size]
        if subsampled:
            names = ", ".join(
                f"'{plate.name}' ({plate.subsample_size} of {plate.size})" for plate in subsampled
            )
            raise ValueError(
                "time_reparam does not support a time latent under a subsampled plate: site "
                f"{msg['name']!r} is under {names}. The auxiliary site is sampled outside the "
                "enclosing plates, so it would not get the size / subsample_size scale, and an "
                "AutoGuide would size its parameters to the minibatch. Remove subsample_size "
                "from the plate (also from the plate that create_plates returns), or do not "
                "apply time_reparam to this model"
            )
        dim = cast(int, time_plate.dim) - fn.event_dim
        make_transform = _TRANSFORMS[self.transform]
        return _TimeReparam(
            make_transform(dim), self.transform, frozenset(plate.name for plate in plates)
        )


def _contains_time_reparam(model: object) -> bool:
    """Return whether a `time_reparam()` handler sits in the NumPyro handler chain of ``model``.

    Follows ``.fn`` through every `numpyro.primitives.Messenger` (``scope``,
    ``seed``, ``substitute``, ``condition``, ...). It does not look inside a plain
    function or a `functools.partial()`; `_TimeReparamHandler` catches a nesting
    hidden behind one when the model is traced.
    """
    while isinstance(model, Messenger):
        if isinstance(model, _TimeReparamHandler):
            return True
        model = model.fn
    return False


class _TimeReparamHandler(numpyro.handlers.reparam):
    """`numpyro.handlers.reparam` that raises when a nested model leaves it nothing to do.

    A nesting behind a plain function or a `functools.partial()` is invisible to
    `_contains_time_reparam()`. Each call counts the auxiliary sites this handler
    sees and the sites it turns into a deterministic: auxiliary sites with nothing
    targeted mean the outer transform is a no-op, so the call raises. A composite
    model with time latents of its own next to a `time_reparam()` component is
    accepted.
    """

    num_auxiliary: int = 0
    num_targeted: int = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the model and raise if it gave this handler only auxiliary sites."""
        self.num_auxiliary = 0
        self.num_targeted = 0
        out = super().__call__(*args, **kwargs)
        if self.num_auxiliary and not self.num_targeted:
            raise ValueError(_NO_OP_MSG)
        return out

    def process_message(self, msg: Message) -> None:
        """Reparameterize ``msg`` and count auxiliary and targeted sample sites."""
        if msg["type"] != "sample":
            return
        if _is_time_reparam_aux(msg):
            self.num_auxiliary += 1
        super().process_message(msg)
        if msg["type"] == "deterministic":
            self.num_targeted += 1


def time_reparam(model: ForecastModel, transform: TimeTransform) -> ForecastModel:
    """Reparameterize every in-sample time latent of ``model`` along the time axis.

    Port of the ``time_reparam`` argument of Pyro's ``Forecaster`` and
    ``HMCForecaster``
    ([forecaster.py](https://github.com/pyro-ppl/pyro/blob/dev/pyro/contrib/forecast/forecaster.py)).
    The returned model is ``numpyro.handlers.reparam(model, config)`` with a
    config that targets every non-observed continuous sample site under the
    ``time`` plate opened by `~~numpyro_forecast.models.innovations()`, exactly
    as Pyro's ``time_reparam_haar`` targets every site inside its ``time``
    plate. Each targeted site ``name`` becomes a ``deterministic`` site of the
    same shape, computed from a new sample site ``f"{name}_haar"`` or
    ``f"{name}_dct"`` whose event shape owns the time axis and every plate axis
    to its right (plate axes to the left of time stay batch axes). The
    transform is orthonormal and acts on the unconstrained value of each site,
    so the posterior and the unconstrained potential energy that NUTS and
    ``AutoNormal`` target are the same function of the rotated coordinates;
    only the geometry inference sees changes. For a site with a constrained support
    (positive or bounded), the `numpyro.infer.util.log_density` values and the
    ``AutoDelta`` MAP estimates are not those of the plain model: see the Notes.

    Parameters
    ----------
    model
        A forecasting model ``(covariates, data=None) -> None``.
    transform
        ``"haar"`` for `numpyro.distributions.transforms.HaarTransform` (a
        multi-resolution average/difference basis, suited to blocky or
        multi-scale dynamics) or ``"dct"`` for
        `numpyro.distributions.transforms.DiscreteCosineTransform` (a cosine
        frequency basis, close to the Karhunen-Loeve basis of first-order Markov
        processes). Note that Pyro's own string mapping is swapped: its
        ``"haar"`` runs a DCT and its ``"dct"`` runs a Haar transform.

    Returns
    -------
    ForecastModel
        The wrapped model. It is a `numpyro.handlers.reparam` handler and is
        the single object to hand to the guide, ``SVI`` / ``MCMC``,
        `~~numpyro_forecast.predictive.forecast()`,
        `~~numpyro_forecast.predictive.predict_in_sample()`,
        `~~numpyro_forecast.convert.to_datatree()` and the ``model_fn`` of
        `~~numpyro_forecast.evaluate.backtest()`.

    Raises
    ------
    ValueError
        If ``model`` already contains the result of `time_reparam()`. Nesting is
        not supported: the inner handler would turn the site into a deterministic
        before the outer one sees it, so the outer transform would silently be
        a no-op. The check runs when wrapping and looks through any NumPyro
        handlers around ``model`` (``scope``, ``seed``, ...). A nesting behind a
        plain function or a `functools.partial()` raises when the model is first
        traced (inside ``SVI``, ``MCMC``, `~~numpyro_forecast.predictive.forecast()`,
        ...), if the outer transform finds no in-sample time latent of its own. A
        composite model whose body calls a `time_reparam()` component next to its
        own ``innovations`` time latents is valid: the outer transform applies to
        those latents. A composite whose own time latents are never targeted
        (``markov_series`` or ``ssoe`` sites, observed sites) also raises, because
        the outer transform does nothing there either.

        Also if an in-sample time latent is under a subsampled plate when the
        model is traced: a plate opened with ``subsample_size`` smaller than its
        size, or a full model plate that the guide subsamples through
        ``create_plates``. See the Notes.

    Notes
    -----
    - Hand the wrapped model, not the original, to the guide, the sampler and
      the drivers: only the wrapped model has the auxiliary site that the
      posterior holds. Creating it once is a convenience, not a requirement:
      the drivers key nothing on the model object, so a rewrapped model gives
      the same draws.
    - Apply it innermost. ``scope(time_reparam(model), prefix="a")`` yields
      ``a/drift_haar``; ``time_reparam(scope(model, "a"))`` yields
      ``a/a/drift_haar`` because the auxiliary sample passes through ``scope``
      a second time (generic NumPyro reparam-under-scope behavior).
      To export with `~~numpyro_forecast.convert.to_datatree()`, which
      rejects ``"/"`` in a posterior key, scope a latent component with
      ``divider="_"`` and call ``predict`` outside every scope
      (``scope(time_reparam(trend), prefix="a", divider="_")`` yields
      ``a_drift_haar`` and ``a_drift``); see the ``posterior`` parameter of
      `~~numpyro_forecast.convert.to_datatree()`.
    - It composes with the per-block ``reparam=`` hook: after
      ``innovations(..., reparam=LocScaleReparam(0))`` the site under the plate
      is ``drift_decentered``, so the auxiliary site is
      ``drift_decentered_haar`` and both ``drift_decentered`` and ``drift``
      become deterministic. This matches Pyro, whose config applies to every
      site in the plate.
    - Untouched sites: the ``_future`` suffix sites (they stay prior-drawn under
      ``time_future``, so `~~numpyro_forecast.predictive.forecast()` is
      unaffected), the scan sites of
      `~~numpyro_forecast.models.markov_series()`, the error sites of
      `~~numpyro_forecast.models.ssoe()`, observed sites and discrete sites.
    - Constrained supports. The rotation ``T`` acts on the unconstrained value
      ``u = biject_to(support).inv(x)`` of a targeted site ``x``, so the
      auxiliary site holds ``T(u)``. The potential energy in the unconstrained
      space is the same function of the rotated coordinates for every support:
      NUTS and the guides that work in that space (``AutoNormal``, for example)
      target the same density, only in the rotated basis. A mean-field guide
      such as ``AutoNormal`` is not rotation invariant, so its fit and its ELBO
      can change; that is the point of the feature. For a site with real
      support, ``u`` is ``x`` and the value of `numpyro.infer.util.log_density`
      is unchanged too. For a site with a constrained support, the value of
      `numpyro.infer.util.log_density` of the wrapped model at the auxiliary
      value ``T(u)`` is the value of the plain model at ``x`` plus the log
      absolute Jacobian determinant of ``biject_to(support)`` at ``u``:
      ``sum(log(x))`` for a ``LogNormal`` site and
      ``sum(log(x) + log(1 - x))`` for a ``Beta`` site. Values of
      `numpyro.infer.util.log_density` and ``AutoDelta`` MAP estimates are
      therefore not comparable with those of the plain model (NumPyro's
      ``AutoDelta`` does MAP in constrained space, so the plain model's
      estimate is the mode in ``x``; the wrapped model's auxiliary site is
      real-valued, so its estimate is the mode in ``u``, which is what
      ``AutoLaplaceApproximation`` gives for the plain model). To keep them
      comparable, sample the innovation on the real line, for example
      ``innovations(h, "log_growth", dist.Normal(0.0, 0.5))``, and apply
      ``jnp.exp`` to it (to its cumulative sum for a multiplicative random
      walk); the MAP is then the mode in the log for both models. Pyro's
      ``time_reparam`` and NumPyro's ``UnitJacobianReparam`` behave the same
      way.
    - Time latents under a subsampled plate are not supported. The auxiliary
      site is sampled outside every enclosing plate, so a subsampled plate
      would apply no ``size / subsample_size`` scale to it and an ``AutoGuide``
      would size its parameters to the minibatch. A time latent under such a
      plate therefore raises ``ValueError``, also when the guide subsamples the
      plate through ``create_plates``. Time latents outside the subsampled
      plate (for example one level shared by all series) and a plate with
      ``subsample_size`` equal to its size are accepted.
    - Posterior dictionaries from `~~numpyro_forecast.predictive.draw_posterior()`
      and ``mcmc.get_samples()`` contain both ``drift`` (deterministic) and
      ``drift_haar`` (an ``AutoDelta`` guide's draws from
      `~~numpyro_forecast.predictive.draw_posterior()` hold only ``drift_haar``);
      ``Predictive`` substitutes only the latter and recomputes the former.
      ``init_to_value`` must therefore target ``drift_haar``.
      `~~numpyro_forecast.convert.to_datatree()` raises ``ValueError`` for a
      posterior key that misses its site (``drift_haar`` without ``drift`` with
      the plain model, or ``a_drift_haar`` with a model still scoped with
      ``"/"``), while `~~numpyro_forecast.predictive.forecast()` and
      `~~numpyro_forecast.predictive.predict_in_sample()` ignore such a key,
      draw the site from the prior and report it as a ``UserWarning``
      (``strict=True`` raises ``ValueError``).
    - Measured on random-walk level models: mean-field ``AutoNormal`` reaches a
      better ELBO for both transforms (DCT slightly ahead of Haar), but an
      optimizer schedule tuned for the original coordinates does not transfer
      as is. The rotated posterior is better conditioned, so it tolerates and
      may need a larger learning rate to converge within the same step budget;
      a schedule that is too small stalls with part of the intercept still held
      by the level. NUTS trajectories become cheaper (fewer leapfrog steps per
      iteration) while the effective sample size per draw is model dependent.

    Examples
    --------
    ```python
    model_dct = time_reparam(seasonal_model, "dct")
    guide = AutoNormal(model_dct)
    svi = SVI(model_dct, guide, Adam(0.01), Trace_ELBO())
    svi_result = svi.run(key_fit, 1_500, covariates[:t_obs], data, progress_bar=False)
    posterior = draw_posterior(key_post, guide, svi_result.params, num_samples=100)
    samples = forecast(key_pred, model_dct, posterior, data, covariates)
    ```
    """
    if _contains_time_reparam(model):
        raise ValueError(_NESTING_MSG)
    wrapped = _TimeReparamHandler(model, config=_TimeReparamConfig(transform))
    return cast(ForecastModel, wrapped)
