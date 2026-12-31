"""Tests for the package root, ``numpyro_forecast/__init__.py``."""

import numpyro_forecast


def test_all_matches_exported_names() -> None:
    names = set(numpyro_forecast.__all__)
    assert names == {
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
        "make_psis_fit",
        "markov_series",
        "predict",
        "predict_in_sample",
        "predictions_to_datatree",
        "register_elementwise",
        "results_to_dataframe",
        "innovations",
        "ssoe",
        "time_reparam",
        "to_datatree",
    }
    for name in names:
        assert hasattr(numpyro_forecast, name)
