"""Volatility forecasting and evaluation utilities."""

from quant_platform.volatility.cv import TimeSeriesSplitWindow, time_series_cv_splits
from quant_platform.volatility.metrics import (
    VolatilityModelScore,
    evaluate_forecasts,
    mae,
    qlike_loss,
    rmse,
)
from quant_platform.volatility.models import (
    ForecastResult,
    ewma_volatility_forecast,
    garch_volatility_forecast,
    gradient_boosting_volatility_forecast,
    har_realized_volatility_forecast,
    historical_volatility_forecast,
    random_forest_volatility_forecast,
    realized_volatility,
)
from quant_platform.volatility.runner import (
    VolatilityResearchResult,
    run_volatility_research,
    synthetic_volatility_returns,
)

__all__ = [
    "ForecastResult",
    "TimeSeriesSplitWindow",
    "VolatilityResearchResult",
    "VolatilityModelScore",
    "evaluate_forecasts",
    "ewma_volatility_forecast",
    "garch_volatility_forecast",
    "gradient_boosting_volatility_forecast",
    "har_realized_volatility_forecast",
    "historical_volatility_forecast",
    "mae",
    "qlike_loss",
    "random_forest_volatility_forecast",
    "realized_volatility",
    "rmse",
    "run_volatility_research",
    "synthetic_volatility_returns",
    "time_series_cv_splits",
]
