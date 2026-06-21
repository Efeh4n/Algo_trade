"""Tests for statistical estimators used in pairs research."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_platform.research.spread import (
    compute_spread,
    generate_zscore_positions,
    rolling_zscore,
)
from quant_platform.research.stat_tests import (
    adf_pvalue,
    calculate_hedge_ratio,
    rolling_hedge_ratio,
    spread_half_life,
)


def test_calculate_hedge_ratio_recovers_linear_relationship() -> None:
    """OLS hedge ratio should recover a deterministic linear beta."""

    index = pd.date_range("2024-01-01", periods=50, tz="UTC")
    x = pd.Series(np.linspace(1.0, 2.0, 50), index=index)
    y = 0.2 + 1.5 * x

    beta = calculate_hedge_ratio(y, x)

    assert beta == pytest.approx(1.5)


def test_rolling_hedge_ratio_uses_trailing_window() -> None:
    """Rolling hedge ratio should produce trailing-window estimates."""

    index = pd.date_range("2024-01-01", periods=30, tz="UTC")
    x = pd.Series(np.linspace(1.0, 3.0, 30), index=index)
    y = 2.0 * x

    beta = rolling_hedge_ratio(y, x, lookback=10)

    assert beta.dropna().iloc[-1] == pytest.approx(2.0)
    assert beta.iloc[:9].isna().all()


def test_spread_zscore_and_position_generation() -> None:
    """Spread utilities should emit expected target positions."""

    index = pd.date_range("2024-01-01", periods=8, tz="UTC")
    price_b = pd.Series([100.0] * 8, index=index)
    price_a = pd.Series([100.0] * 7 + [115.0], index=index)

    spread = compute_spread(price_a, price_b, hedge_ratio=1.0)
    zscore = rolling_zscore(spread, lookback=8)
    positions = generate_zscore_positions(
        zscore,
        entry_zscore=2.0,
        exit_zscore=0.5,
        stop_zscore=4.0,
        max_holding_bars=5,
        cooldown_bars_after_stop=2,
    )

    assert zscore.dropna().iloc[-1] > 2.0
    assert positions.iloc[-1] == -1


def test_adf_and_half_life_on_stationary_spread() -> None:
    """Stationary synthetic spreads should have finite half-life and low ADF p-value."""

    rng = np.random.default_rng(42)
    values = np.zeros(240)
    for idx in range(1, len(values)):
        values[idx] = 0.75 * values[idx - 1] + rng.normal(scale=0.01)
    spread = pd.Series(values, index=pd.date_range("2020-01-01", periods=240, tz="UTC"))

    assert adf_pvalue(spread) < 0.05
    assert 0.0 < spread_half_life(spread) < 20.0

