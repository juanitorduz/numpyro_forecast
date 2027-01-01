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
"""Names the package creates in one module and reads back in another.

Each name is a ``Final`` string attribute of a plain class, never a
``StrEnum`` member: NumPyro keeps the member itself as the plate or site name
in the trace (``type(name) is str`` is ``False``, it pickles by class path and
``yaml.safe_dump`` rejects it), while a ``Final`` attribute is a plain ``str``
at runtime and ``ty`` still reports a typo such as ``Site.FORECASTT`` as
``unresolved-attribute``. The values are public API: users spell them in their
model functions and stored notebooks carry them, so they never change. The
values of ``DataLocation`` never change for another reason: a released wheel
downloads its dataset files from them.

Package code imports these constants instead of spelling the literals (also
inside ``==``, ``in``, ``.get``, ``endswith`` and f-strings; enforced by
``tests/test_names.py``). Tests, notebooks, docstrings and the README keep the
literals on purpose: they pin the values. This module imports nothing from the
package, so every module can import it without a cycle.

What stays a literal: a name the user chooses (the ``name`` of a building
block, ``dims``, ``obs_dims``, ``covariate_dims``, ``coords``, the ``group`` of
`~~numpyro_forecast.convert.predictions_to_datatree()`, a scope prefix), a name
another library owns (the dynestyx site suffixes, NumPyro message keys), a
``Literal`` option value (``"haar"`` / ``"dct"`` and their auxiliary suffixes,
``"rolling"`` / ``"expanding"``, the device strings), the metric keys of
``DEFAULT_METRICS``, and the ``"t"`` and ``"series"`` names of
`~~numpyro_forecast.convert.predictions_to_datatree()`.
"""

from typing import Final


class Site:
    """NumPyro site names the building blocks register and the drivers read.

    Attributes
    ----------
    OBS
        ``"obs"``, the observation site. `~~numpyro_forecast.models.predict()`
        and `~~numpyro_forecast.contrib.dynestyx.state_space()` register it;
        `~~numpyro_forecast.predictive.predict_in_sample()` and
        `~~numpyro_forecast.convert.to_datatree()` read it and drop a posterior
        key with this name (issue #260).
    FORECAST
        ``"forecast"``, the forecast deterministic site over the horizon.
        `predict()` and `state_space()` register it;
        `~~numpyro_forecast.predictive.forecast()` and
        `~~numpyro_forecast.evaluate.backtest()` read it, and a posterior key
        with this name and values is rejected (issue #161).
    """

    OBS: Final = "obs"
    FORECAST: Final = "forecast"


class Plate:
    """Names of the plates the building blocks open.

    Attributes
    ----------
    TIME
        ``"time"``, the in-sample plate of
        `~~numpyro_forecast.models.innovations()`;
        `~~numpyro_forecast.reparam.time_reparam()` targets the sites under it by
        this name.
    TIME_FUTURE
        ``"time_future"``, the forecast-horizon plate of `innovations()` and
        `~~numpyro_forecast.models.ssoe()`.
    """

    TIME: Final = "time"
    TIME_FUTURE: Final = "time_future"


class Dim:
    """xarray dimension names of the trees `~~numpyro_forecast.convert.to_datatree()` writes.

    ``TIME`` has the value of ``Plate.TIME`` by convention; it is the tree's
    dimension, not NumPyro's plate, and only this one is compared against the
    stored dimension names.

    Attributes
    ----------
    TIME
        ``"time"``, the time axis (axis ``-2`` of every stored variable).
    OBS_DIM
        ``"obs_dim"``, the default name of the observation axis of ``obs``.
    COVARIATE_DIM
        ``"covariate_dim"``, the default name of the covariate axis of
        ``covariates``.
    CHAIN
        ``"chain"``, the first ArviZ sample dimension.
    DRAW
        ``"draw"``, the second ArviZ sample dimension.
    """

    TIME: Final = "time"
    OBS_DIM: Final = "obs_dim"
    COVARIATE_DIM: Final = "covariate_dim"
    CHAIN: Final = "chain"
    DRAW: Final = "draw"


class Var:
    """Variables of the trees `~~numpyro_forecast.convert.to_datatree()` writes.

    `~~numpyro_forecast.convert.add_forecast_groups()` reads both back to inherit
    the stored dimension names and labels.

    Attributes
    ----------
    OBS
        ``"obs"``, the observed, predicted and forecast values; it has the value
        of ``Site.OBS`` because the tree names the variable after the site.
    COVARIATES
        ``"covariates"``, the in-sample and forecast covariates of the
        constant-data groups.
    """

    OBS: Final = "obs"
    COVARIATES: Final = "covariates"


class Group:
    """DataTree groups that `~~numpyro_forecast.convert.to_datatree()` writes.

    `~~numpyro_forecast.convert.add_forecast_groups()` adds the two forecast
    groups to an existing tree.

    Attributes
    ----------
    POSTERIOR
        ``"posterior"``, the posterior draws.
    POSTERIOR_PREDICTIVE
        ``"posterior_predictive"``, the in-sample predictive draws.
    OBSERVED_DATA
        ``"observed_data"``, the training data.
    CONSTANT_DATA
        ``"constant_data"``, the in-sample covariates.
    PREDICTIONS
        ``"predictions"``, the forecast draws (when the covariates extend past
        the data).
    PREDICTIONS_CONSTANT_DATA
        ``"predictions_constant_data"``, the forecast covariates.
    """

    POSTERIOR: Final = "posterior"
    POSTERIOR_PREDICTIVE: Final = "posterior_predictive"
    OBSERVED_DATA: Final = "observed_data"
    CONSTANT_DATA: Final = "constant_data"
    PREDICTIONS: Final = "predictions"
    PREDICTIONS_CONSTANT_DATA: Final = "predictions_constant_data"


class Stacking:
    """Names of the labeled inputs and results of `numpyro_forecast.stacking`.

    `~~numpyro_forecast.stacking.stacking_cells()` writes the dimensions, the
    coordinates and the first four variables, and the labeled mode of the other
    functions of that module finds the dimensions by these names. One module
    creates and reads them, but the class is here because users type these
    names: they are the dimensions, coordinates and variables of the stacking
    Datasets.

    Attributes
    ----------
    SAMPLE
        ``"sample"``, the dimension of the forecast draws. `stacking_cells()`
        writes it, and `~~numpyro_forecast.stacking.stack_forecasts()` keeps it.
    WINDOW
        ``"window"``, the dimension of the test windows of a backtest, written
        by `stacking_cells()`.
    STEP
        ``"step"``, the dimension of the forecast steps of a test window, from
        zero, written by `stacking_cells()`.
    MODEL
        ``"model"``, the dimension of the models, with their names as
        coordinate, written by `stacking_cells()`.
    MODEL_OTHER
        ``"model_other"``, the second model dimension of the variable ``b``
        that `~~numpyro_forecast.stacking.mixture_crps_terms()` writes.
    BATCH_PREFIX
        ``"batch_"``, the prefix of the batch dimensions of the cells
        (``batch_0``, ``batch_1``, ...), written by `stacking_cells()`.
    T1
        ``"t1"``, the coordinate with the first time index of each test
        window, written by `stacking_cells()`.
    T2
        ``"t2"``, the coordinate with the time index after the end of each
        test window, written by `stacking_cells()`.
    TRUTH
        ``"truth"``, the variable of `stacking_cells()` with the realized
        values.
    DRAWS
        ``"draws"``, the variable of `stacking_cells()` with the forecast
        draws.
    LOG_DENSITY
        ``"log_density"``, the variable of `stacking_cells()` with the
        forecast log densities.
    LOG_DENSITY_ESS
        ``"log_density_ess"``, the variable of `stacking_cells()` with the
        effective sample size of the log densities.
    A
        ``"a"``, the variable of the labeled `mixture_crps_terms()` with the
        first term.
    B
        ``"b"``, the variable of the labeled `mixture_crps_terms()` with the
        second term.
    WEIGHTS
        ``"weights"``, the variable with the weights that the labeled
        `~~numpyro_forecast.stacking.crps_stacking_weights()` and
        `~~numpyro_forecast.stacking.stacking_weights()` write.
    GAP
        ``"gap"``, the variable with the stopping quantity that the same two
        solvers write.
    """

    SAMPLE: Final = "sample"
    WINDOW: Final = "window"
    STEP: Final = "step"
    MODEL: Final = "model"
    MODEL_OTHER: Final = "model_other"
    BATCH_PREFIX: Final = "batch_"
    T1: Final = "t1"
    T2: Final = "t2"
    TRUTH: Final = "truth"
    DRAWS: Final = "draws"
    LOG_DENSITY: Final = "log_density"
    LOG_DENSITY_ESS: Final = "log_density_ess"
    A: Final = "a"
    B: Final = "b"
    WEIGHTS: Final = "weights"
    GAP: Final = "gap"


class DataLocation:
    """Where the dataset files of `numpyro_forecast.datasets` live in the repository.

    The wheel does not contain the files, so
    `~~numpyro_forecast.datasets.load_victoria_electricity()`,
    `~~numpyro_forecast.datasets.load_us_inflation()` and
    `~~numpyro_forecast.datasets.load_state_employment()` download them from the
    repository. A released wheel downloads by these values for as long as it is
    installed.

    Attributes
    ----------
    REPOSITORY
        ``"https://raw.githubusercontent.com/juanitorduz/numpyro_forecast/"``,
        the root of the raw file URLs of the repository; a git ref follows it.
    FOLDER
        ``"numpyro_forecast/data/"``, the folder of the dataset files from the
        root of the repository. A checkout and the sdist have it; the wheel has
        no entry under it.
    URL
        ``REPOSITORY``, ``"{ref}/"``, ``FOLDER`` and ``"{name}"`` joined: the
        ``str.format`` template of the download URL of the file ``name`` at the
        git ref ``ref``.
    """

    REPOSITORY: Final = "https://raw.githubusercontent.com/juanitorduz/numpyro_forecast/"
    FOLDER: Final = "numpyro_forecast/data/"
    URL: Final = REPOSITORY + "{ref}/" + FOLDER + "{name}"


SAMPLE_DIMS: Final[tuple[str, str]] = (Dim.CHAIN, Dim.DRAW)
"""The ArviZ sample dimensions shared by the posterior groups (stored in ``tree.attrs``)."""

DEFAULT_OBS_DIMS: Final[tuple[str, str]] = (Dim.TIME, Dim.OBS_DIM)
"""Default names of the trailing ``(time, obs)`` axes of every stored ``obs`` variable."""

DEFAULT_COVARIATE_DIMS: Final[tuple[str, str]] = (Dim.TIME, Dim.COVARIATE_DIM)
"""Default dimension names for the stored covariates (the 2-D layout)."""

RESERVED_PREDICTION_GROUPS: Final[frozenset[str]] = frozenset(
    {Group.OBSERVED_DATA, Group.CONSTANT_DATA}
)
"""The groups `predictions_to_datatree()` always writes, so its ``group`` cannot name them."""

FUTURE_SUFFIX: Final = "_future"
"""Suffix of a forecast-horizon site, see `future_site()`."""


def future_site(name: str) -> str:
    """Return the name of the forecast-horizon site of the in-sample site ``name``.

    `~~numpyro_forecast.models.innovations()`,
    `~~numpyro_forecast.models.markov_series()` and
    `~~numpyro_forecast.models.ssoe()` sample the horizon steps of ``name`` at
    this site, and `~~numpyro_forecast.models.predict()` samples the forecast
    suffix at ``future_site(Site.OBS)``. The drivers reject a posterior key
    with values that ends in ``FUTURE_SUFFIX`` (issue #161).

    Parameters
    ----------
    name
        Name of the in-sample site.

    Returns
    -------
    str
        ``name`` followed by ``FUTURE_SUFFIX``.

    Examples
    --------
    >>> from numpyro_forecast.names import future_site
    >>> future_site("drift")
    'drift_future'
    """
    return f"{name}{FUTURE_SUFFIX}"
