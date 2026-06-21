"""Price and volume based factor definitions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def momentum(
    prices: pd.DataFrame,
    *,
    lookback: int = 252,
    skip: int = 21,
) -> pd.DataFrame:
    """Compute time-series momentum with a skip-month convention."""

    _validate_positive_window(lookback, "lookback")
    if skip < 0:
        msg = "skip cannot be negative."
        raise ValueError(msg)
    frame = _price_frame(prices)
    return (frame.shift(skip) / frame.shift(lookback + skip)) - 1.0


def short_term_reversal(
    prices: pd.DataFrame,
    *,
    lookback: int = 5,
) -> pd.DataFrame:
    """Compute short-term reversal as negative recent return."""

    _validate_positive_window(lookback, "lookback")
    frame = _price_frame(prices)
    return -(frame / frame.shift(lookback) - 1.0)


def low_volatility(
    prices: pd.DataFrame,
    *,
    lookback: int = 63,
    annualization_factor: int = 252,
) -> pd.DataFrame:
    """Compute low-volatility factor; higher is lower realized volatility."""

    _validate_positive_window(lookback, "lookback")
    returns = _price_frame(prices).pct_change(fill_method=None)
    realized_vol = returns.rolling(lookback, min_periods=lookback).std(ddof=0)
    return -realized_vol * math.sqrt(annualization_factor)


def volume_surprise(
    volumes: pd.DataFrame,
    *,
    lookback: int = 20,
) -> pd.DataFrame:
    """Compute volume surprise versus trailing average volume."""

    _validate_positive_window(lookback, "lookback")
    frame = _float_frame(volumes)
    trailing_mean = frame.rolling(lookback, min_periods=lookback).mean()
    return (frame / trailing_mean) - 1.0


def rolling_beta(
    returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    *,
    lookback: int = 126,
) -> pd.DataFrame:
    """Estimate rolling beta of each asset to a benchmark return series."""

    _validate_positive_window(lookback, "lookback")
    asset_returns = _float_frame(returns)
    benchmark = benchmark_returns.astype(float).reindex(asset_returns.index)
    benchmark_variance = benchmark.rolling(lookback, min_periods=lookback).var(ddof=0)
    betas = pd.DataFrame(index=asset_returns.index, columns=asset_returns.columns, dtype="float64")
    for column in asset_returns.columns:
        covariance = asset_returns[column].rolling(lookback, min_periods=lookback).cov(
            benchmark,
            ddof=0,
        )
        betas[column] = covariance / benchmark_variance.replace(0.0, np.nan)
    return betas


def residual_momentum(
    prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    *,
    beta_lookback: int = 126,
    momentum_lookback: int = 63,
) -> pd.DataFrame:
    """Compute momentum of returns residualized against a benchmark."""

    _validate_positive_window(beta_lookback, "beta_lookback")
    _validate_positive_window(momentum_lookback, "momentum_lookback")
    frame = _price_frame(prices)
    returns = frame.pct_change(fill_method=None)
    benchmark_returns = benchmark_prices.astype(float).reindex(frame.index).pct_change(
        fill_method=None
    )
    betas = rolling_beta(returns, benchmark_returns, lookback=beta_lookback)
    residuals = returns.sub(betas.mul(benchmark_returns, axis=0), axis=0)
    return residuals.rolling(momentum_lookback, min_periods=momentum_lookback).sum()


def build_price_factors(
    prices: pd.DataFrame,
    *,
    volumes: pd.DataFrame | None = None,
    benchmark_prices: pd.Series | None = None,
) -> dict[str, pd.DataFrame]:
    """Build the default set of price/volume based factors."""

    factors = {
        "momentum": momentum(prices, lookback=63, skip=5),
        "short_term_reversal": short_term_reversal(prices, lookback=5),
        "low_volatility": low_volatility(prices, lookback=21),
    }
    if volumes is not None:
        factors["volume_surprise"] = volume_surprise(volumes, lookback=20)
    if benchmark_prices is not None:
        factors["residual_momentum"] = residual_momentum(
            prices,
            benchmark_prices,
            beta_lookback=63,
            momentum_lookback=21,
        )
    return factors


def _price_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a positive price matrix."""

    frame = _float_frame(prices)
    if (frame <= 0.0).any().any():
        msg = "prices must be strictly positive."
        raise ValueError(msg)
    return frame


def _float_frame(values: pd.DataFrame) -> pd.DataFrame:
    """Return a float dataframe sorted by UTC timestamp when possible."""

    frame = values.astype(float).copy()
    if isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame = frame.sort_index()
    return frame.replace([np.inf, -np.inf], np.nan)


def _validate_positive_window(value: int, label: str) -> None:
    """Validate a positive rolling window length."""

    if value < 1:
        msg = f"{label} must be positive."
        raise ValueError(msg)

