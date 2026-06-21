"""Runnable volatility forecasting research workflow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_platform.config.models import PlatformConfig
from quant_platform.research.runner import load_cached_price_matrix
from quant_platform.volatility.metrics import evaluate_forecasts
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


@dataclass(frozen=True, slots=True)
class VolatilityResearchResult:
    """Result from a volatility model comparison run."""

    symbol: str
    actual_volatility: pd.Series
    forecasts: dict[str, ForecastResult]
    scores: pd.DataFrame
    returns: pd.Series
    source: str


def run_volatility_research(
    config: PlatformConfig,
    *,
    symbol: str | None = None,
    synthetic: bool = False,
) -> VolatilityResearchResult:
    """Run volatility model comparison from cached or synthetic returns."""

    target_symbol = symbol or config.settings.trading.benchmark_symbol
    source = "cached"
    if synthetic:
        returns = synthetic_volatility_returns(config)
        source = "synthetic"
    else:
        prices = load_cached_price_matrix(config)
        if target_symbol not in prices.columns:
            returns = synthetic_volatility_returns(config)
            source = "synthetic"
        else:
            returns = prices[target_symbol].pct_change(fill_method=None).dropna()

    actual = realized_volatility(returns, lookback=5)
    forecasts = {
        "historical": historical_volatility_forecast(returns, lookback=21),
        "ewma": ewma_volatility_forecast(returns, span=21),
        "garch": garch_volatility_forecast(returns, lookback=126),
        "har_rv": har_realized_volatility_forecast(returns, min_train_size=80),
        "random_forest": random_forest_volatility_forecast(
            returns,
            min_train_size=80,
            refit_every=10,
            random_state=config.settings.random_seed,
        ),
        "gradient_boosting": gradient_boosting_volatility_forecast(
            returns,
            min_train_size=80,
            refit_every=10,
            random_state=config.settings.random_seed,
        ),
    }
    score_frame = evaluate_forecasts(
        actual,
        {name: result.forecast for name, result in forecasts.items()},
    )
    return VolatilityResearchResult(
        symbol=target_symbol,
        actual_volatility=actual,
        forecasts=forecasts,
        scores=score_frame,
        returns=returns,
        source=source,
    )


def synthetic_volatility_returns(config: PlatformConfig) -> pd.Series:
    """Create deterministic returns with volatility clustering."""

    rng = np.random.default_rng(config.settings.random_seed)
    periods = 420
    index = pd.date_range("2020-01-01", periods=periods, freq="B", tz="UTC")
    variance = np.zeros(periods)
    returns = np.zeros(periods)
    variance[0] = 0.0001
    for idx in range(1, periods):
        shock = rng.normal()
        variance[idx] = 0.00002 + 0.08 * returns[idx - 1] ** 2 + 0.90 * variance[idx - 1]
        returns[idx] = np.sqrt(max(variance[idx], 1e-10)) * shock
    return pd.Series(returns, index=index, name=config.settings.trading.benchmark_symbol)

