"""Tests for volatility forecast models."""

from __future__ import annotations

import pandas as pd

from quant_platform.volatility import (
    ewma_volatility_forecast,
    garch_volatility_forecast,
    gradient_boosting_volatility_forecast,
    har_realized_volatility_forecast,
    historical_volatility_forecast,
    random_forest_volatility_forecast,
    realized_volatility,
)


def returns_series(periods: int = 180) -> pd.Series:
    """Create deterministic returns with one volatility spike."""

    index = pd.date_range("2024-01-01", periods=periods, freq="B", tz="UTC")
    values = [0.001 * ((idx % 5) - 2) for idx in range(periods)]
    values[40] = 0.10
    return pd.Series(values, index=index, name="returns")


def test_realized_volatility_positive_after_lookback() -> None:
    """Realized volatility should appear after the configured lookback."""

    realized = realized_volatility(returns_series(), lookback=5)

    assert realized.iloc[:4].isna().all()
    assert realized.dropna().ge(0.0).all()


def test_historical_forecast_is_lagged() -> None:
    """A return spike should affect historical forecast no earlier than the next bar."""

    returns = returns_series()
    forecast = historical_volatility_forecast(returns, lookback=5).forecast

    spike_timestamp = returns.index[40]
    next_timestamp = returns.index[41]
    assert forecast.loc[spike_timestamp] < forecast.loc[next_timestamp]


def test_ewma_and_garch_fallback_return_positive_forecasts() -> None:
    """EWMA and optional GARCH fallback should produce positive forecasts."""

    returns = returns_series()
    ewma = ewma_volatility_forecast(returns, span=10).forecast
    garch = garch_volatility_forecast(returns, lookback=30).forecast

    assert ewma.dropna().gt(0.0).all()
    assert garch.dropna().gt(0.0).all()


def test_har_and_tree_models_produce_expanding_forecasts() -> None:
    """HAR and ML models should produce lag-safe expanding-window predictions."""

    returns = returns_series(170)
    har = har_realized_volatility_forecast(returns, min_train_size=40).forecast
    rf = random_forest_volatility_forecast(
        returns,
        min_train_size=40,
        refit_every=20,
    ).forecast
    gb = gradient_boosting_volatility_forecast(
        returns,
        min_train_size=40,
        refit_every=20,
    ).forecast

    assert har.dropna().gt(0.0).all()
    assert rf.dropna().gt(0.0).all()
    assert gb.dropna().gt(0.0).all()
    assert har.first_valid_index() > returns.index[40]

