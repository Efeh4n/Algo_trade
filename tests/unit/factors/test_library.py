"""Tests for price-based factor definitions."""

from __future__ import annotations

import pandas as pd
import pytest

from quant_platform.factors import (
    build_price_factors,
    low_volatility,
    momentum,
    residual_momentum,
    short_term_reversal,
    volume_surprise,
)


def price_matrix() -> pd.DataFrame:
    """Create deterministic prices."""

    index = pd.date_range("2024-01-01", periods=90, freq="B", tz="UTC")
    return pd.DataFrame(
        {
            "A": [100.0 + idx for idx in range(90)],
            "B": [100.0 + idx * 0.5 for idx in range(90)],
            "C": [100.0 + (-1) ** idx * 0.2 + idx * 0.1 for idx in range(90)],
        },
        index=index,
    )


def test_momentum_uses_skip_window() -> None:
    """Momentum should compare skipped price to older price."""

    prices = price_matrix()
    factor = momentum(prices, lookback=10, skip=2)

    expected = prices.shift(2) / prices.shift(12) - 1.0
    pd.testing.assert_series_equal(factor["A"], expected["A"], check_names=False)


def test_short_term_reversal_is_negative_recent_return() -> None:
    """Short-term reversal should be negative lookback return."""

    prices = price_matrix()
    factor = short_term_reversal(prices, lookback=5)

    assert factor["A"].dropna().iloc[-1] < 0.0


def test_low_volatility_prefers_stable_assets() -> None:
    """Lower realized volatility should produce a higher factor value."""

    prices = price_matrix()
    factor = low_volatility(prices, lookback=20)

    assert factor["B"].dropna().iloc[-1] > factor["C"].dropna().iloc[-1]


def test_volume_surprise_detects_volume_spike() -> None:
    """Volume surprise should be positive on a volume spike."""

    volumes = pd.DataFrame(
        {"A": [100.0] * 20 + [500.0]},
        index=pd.date_range("2024-01-01", periods=21, tz="UTC"),
    )

    surprise = volume_surprise(volumes, lookback=20)

    assert surprise["A"].iloc[-1] > 0.0


def test_residual_momentum_and_builder_return_expected_factors() -> None:
    """Default builder should return price, volume, and residual factors."""

    prices = price_matrix()
    volumes = pd.DataFrame(1000.0, index=prices.index, columns=prices.columns)
    benchmark = prices.mean(axis=1)

    residual = residual_momentum(
        prices,
        benchmark,
        beta_lookback=20,
        momentum_lookback=10,
    )
    factors = build_price_factors(prices, volumes=volumes, benchmark_prices=benchmark)

    assert residual.shape == prices.shape
    assert {
        "momentum",
        "short_term_reversal",
        "low_volatility",
        "volume_surprise",
        "residual_momentum",
    } == set(factors)


def test_momentum_rejects_non_positive_prices() -> None:
    """Factor functions should reject non-positive prices."""

    prices = price_matrix()
    prices.iloc[0, 0] = 0.0

    with pytest.raises(ValueError, match="strictly positive"):
        momentum(prices, lookback=5, skip=1)

