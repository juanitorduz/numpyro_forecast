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
"""numpyro_forecast: a JAX/NumPyro port of the ideas in Pyro's forecasting module."""

from importlib.metadata import PackageNotFoundError, version

from jaxtyping import install_import_hook

with install_import_hook("numpyro_forecast", "numpyro_forecast.typecheck.typechecker"):
    # First inside the hook: the hook resolves its typechecker lazily, by attribute access
    # on the package when the first decorated function is defined, so the module must be
    # bound before any other package module is imported. It holds only the beartype
    # configuration (see its docstring), so the hook has nothing to wrap in it.
    import numpyro_forecast.typecheck

    # isort: split
    # Bound here so great-docs can resolve the `contrib.dynestyx.*` reference entries by
    # attribute walk (API reference, llms-full.txt); the module imports no optional extra.
    # It stays inside the hook so it is runtime type-checked like the core modules.
    import numpyro_forecast.contrib.dynestyx  # noqa: F401
    from numpyro_forecast import (  # noqa: F401
        acf,
        arrays,
        convert,
        datasets,
        evaluate,
        exceptions,
        features,
        metrics,
        models,
        optional,
        predictive,
        priors,
        reparam,
        stacking,
        surgery,
        var,
    )

from numpyro_forecast.convert import add_forecast_groups, predictions_to_datatree, to_datatree
from numpyro_forecast.evaluate import (
    DEFAULT_METRICS,
    BacktestResult,
    VectorizedBacktestResult,
    backtest,
    backtest_vectorized,
    eval_coverage,
    eval_crps,
    eval_mae,
    eval_rmse,
    evaluate_forecast,
    make_psis_fit,
    results_to_dataframe,
)
from numpyro_forecast.exceptions import (
    BacktestWindowError,
    CovariateDimsError,
    DeviceMemoryError,
    DevicePlatformError,
    HostMemoryKindError,
    MissingPosteriorSiteWarning,
    MVNLayoutError,
    NumpyroForecastError,
    VectorizedMetricError,
)
from numpyro_forecast.models import (
    Advance,
    Horizon,
    SSOEMean,
    SSOEResult,
    SSOEUpdate,
    Transition,
    innovations,
    markov_series,
    predict,
    ssoe,
)
from numpyro_forecast.predictive import (
    draw_posterior,
    forecast,
    forecast_log_density,
    log_predictive_density,
    predict_in_sample,
)
from numpyro_forecast.reparam import time_reparam
from numpyro_forecast.surgery import register_elementwise

try:
    __version__ = version("numpyro_forecast")
except PackageNotFoundError:  # pragma: no cover - package not installed
    __version__ = "0.0.0+unknown"

__all__ = [
    "DEFAULT_METRICS",
    "Advance",
    "BacktestResult",
    "BacktestWindowError",
    "CovariateDimsError",
    "DeviceMemoryError",
    "DevicePlatformError",
    "Horizon",
    "HostMemoryKindError",
    "MVNLayoutError",
    "MissingPosteriorSiteWarning",
    "NumpyroForecastError",
    "SSOEMean",
    "SSOEResult",
    "SSOEUpdate",
    "Transition",
    "VectorizedBacktestResult",
    "VectorizedMetricError",
    "__version__",
    "add_forecast_groups",
    "backtest",
    "backtest_vectorized",
    "draw_posterior",
    "eval_coverage",
    "eval_crps",
    "eval_mae",
    "eval_rmse",
    "evaluate_forecast",
    "forecast",
    "forecast_log_density",
    "innovations",
    "log_predictive_density",
    "make_psis_fit",
    "markov_series",
    "predict",
    "predict_in_sample",
    "predictions_to_datatree",
    "register_elementwise",
    "results_to_dataframe",
    "ssoe",
    "time_reparam",
    "to_datatree",
]
