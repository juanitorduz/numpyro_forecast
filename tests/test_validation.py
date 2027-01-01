#   Copyright 2027 - 2027 Juan Camilo Orduz (juanitorduz)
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
"""Tests of the argument checks in ``numpyro_forecast.validation``."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from jax import random
from numpyro.infer import MCMC, NUTS

from numpyro_forecast.typing import Array
from numpyro_forecast.validation import (
    latent_site_shapes,
    require_latent_draws,
    require_posterior_draws,
    require_simplex_weights,
)

_LATENT_SHAPES: dict[str, tuple[int, ...]] = {"mu": (), "level": (5, 1)}


def _local_level_model(covariates: Array, data: Array | None = None) -> None:
    """One scalar scale and one level per time step."""
    scale = numpyro.sample("scale", dist.HalfNormal(1.0))
    with numpyro.plate("time", covariates.shape[-2], dim=-2):
        level = numpyro.sample("level", dist.Normal(0.0, scale))
        numpyro.sample("obs", dist.Normal(level, 1.0), obs=data)


def _improper_prior_model(covariates: Array, data: Array | None = None) -> None:
    """A mean per covariate column under an improper flat prior."""
    prior = dist.ImproperUniform(dist.constraints.real, (), (covariates.shape[-1],))
    mu = numpyro.sample("mu", prior)
    numpyro.sample("obs", dist.Normal(mu, 1.0), obs=data)


def _raises_or_passes(
    check: Callable[..., None], args: tuple[Any, ...], match: str | None
) -> None:
    if match is None:
        check(*args)
    else:
        with pytest.raises(ValueError, match=match):
            check(*args)


class TestRequireSimplexWeights:
    """`require_simplex_weights()`: finite, not negative, and a sum of one up to rounding."""

    @pytest.mark.parametrize(
        ("weights", "match"),
        [
            (jax.nn.softmax(random.normal(random.PRNGKey(0), (6, 9))), None),
            (np.round(np.random.default_rng(0).dirichlet(np.ones(9)), 6).astype(np.float32), None),
            (np.array([1, 0, 0]), None),
            (np.array([0.5, 0.49]), "divide them by their sum"),
            (np.array([0.5, 0.4995], np.float32), "divide them by their sum"),
            (np.array([[0.5, 0.5], [0.7, 0.7]]), "divide them by their sum"),
            (np.array([1.2, -0.2]), "divide them by their sum"),
            (np.array([np.nan, 1.0]), "divide them by their sum"),
        ],
        ids=[
            "solver",
            "six_decimals",
            "one_hot_int",
            "sum_0.99",
            "float32_sum_0.9995",
            "one_row",
            "negative",
            "nan",
        ],
    )
    def test_accepts_only_weights_on_the_simplex(
        self, weights: Array | np.ndarray, match: str | None
    ) -> None:
        _raises_or_passes(require_simplex_weights, (weights,), match)

    def test_tolerance_follows_the_float_dtype(self) -> None:
        """A sum that is off by ``1e-6`` is rounding in float32 and an error in float64."""
        weights = np.array([0.5, 0.5 - 1e-6])
        require_simplex_weights(weights.astype(np.float32))
        with jax.enable_x64(True), pytest.raises(ValueError, match=r"float64.*divide them"):
            require_simplex_weights(weights)

    def test_traced_weights_are_not_checked(self) -> None:
        weights = jnp.array([0.7, 0.7])

        @jax.jit
        def total(w: Array) -> Array:
            require_simplex_weights(w)
            return w.sum()

        with pytest.raises(ValueError, match="sum to one"):
            require_simplex_weights(weights)
        np.testing.assert_allclose(total(weights), 1.4, rtol=1e-6)


class TestRequireLatentDraws:
    """`require_latent_draws()`: the check of `make_psis_fit()` on a fit."""

    def test_returns_the_latent_sites_only(self) -> None:
        posterior = {
            "forecast": np.zeros((10, 0, 1)),
            "level": jnp.zeros((10, 5, 1)),
            "mu": np.zeros(10),
        }
        draws = require_latent_draws(posterior, _LATENT_SHAPES)
        assert list(draws) == ["mu", "level"]
        assert all(draws[name] is posterior[name] for name in draws)

    @pytest.mark.parametrize(
        "posterior",
        [[jnp.zeros(10)], MCMC(NUTS(_local_level_model), num_warmup=1, num_samples=1)],
        ids=["list", "mcmc"],
    )
    def test_fit_that_is_not_a_mapping_raises(self, posterior: object) -> None:
        match = rf"mcmc\.get_samples\(\), but fit_fn returned a {type(posterior).__name__}"
        with pytest.raises(TypeError, match=match):
            require_latent_draws(posterior, _LATENT_SHAPES)

    @pytest.mark.parametrize(
        ("posterior", "sites"),
        [
            ({"level": jnp.zeros((10, 5, 1))}, r"\['mu'\]"),
            ({"mu": jnp.zeros((2, 5)), "level": jnp.zeros((10, 5, 1))}, r"\['mu'\]"),
            ({"mu": jnp.zeros(10), "level": jnp.zeros((10, 6, 1))}, r"\['level'\]"),
            ({"mu": jnp.zeros(()), "level": jnp.zeros((10, 5, 1))}, r"\['mu'\]"),
        ],
        ids=["missing_site", "chain_axis", "other_window", "no_sample_axis"],
    )
    def test_missing_site_or_wrong_shape_raises_and_names_the_site(
        self, posterior: dict[str, Array], sites: str
    ) -> None:
        match = rf"latent sample sites {sites} of the model.*mcmc\.get_samples\(\)"
        with pytest.raises(ValueError, match=match):
            require_latent_draws(posterior, _LATENT_SHAPES)


class TestRequirePosteriorDraws:
    """`require_posterior_draws()`: the check of `posterior_forecast()` on a fit."""

    def test_returns_the_fit_with_num_samples_draws_of_every_site(self) -> None:
        fit = {"mu": np.zeros(20), "level": jnp.zeros((20, 5, 1))}
        assert require_posterior_draws(fit, 20) is fit

    @pytest.mark.parametrize(
        ("fit", "found"),
        [
            ({}, r"\[\]"),
            ({"mu": jnp.zeros(20), "level": jnp.zeros((10, 5, 1))}, r"\[10, 20\]"),
            ({"mu": jnp.zeros(())}, r"\[None\]"),
        ],
        ids=["empty", "two_counts", "no_sample_axis"],
    )
    def test_other_number_of_draws_raises_and_names_num_samples(
        self, fit: dict[str, Array], found: str
    ) -> None:
        with pytest.raises(ValueError, match=rf"num_samples=20 draws.*but it holds {found}"):
            require_posterior_draws(fit, 20)


class TestLatentSiteShapes:
    """`latent_site_shapes()`: the shape of one draw of each latent sample site."""

    @pytest.mark.parametrize("duration", [12, 16])
    def test_gives_the_scalar_site_and_the_site_per_time_step(self, duration: int) -> None:
        shapes = latent_site_shapes(
            _local_level_model, jnp.zeros((duration, 0)), jnp.zeros((duration, 1))
        )
        assert shapes == {"scale": (), "level": (duration, 1)}

    def test_model_with_an_improper_prior_works(self) -> None:
        shapes = latent_site_shapes(_improper_prior_model, jnp.zeros((12, 3)), jnp.zeros((12, 3)))
        assert shapes == {"mu": (3,)}
