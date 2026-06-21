"""Tests for statistical arbitrage pair selection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_platform.config.models import PairSelectionConfig
from quant_platform.research import PairSelector


def synthetic_price_matrix() -> pd.DataFrame:
    """Create deterministic prices with one cointegrated pair."""

    rng = np.random.default_rng(42)
    periods = 220
    index = pd.date_range("2020-01-01", periods=periods, tz="UTC")
    common_trend = np.cumsum(rng.normal(scale=0.01, size=periods))
    stationary_noise = np.zeros(periods)
    for idx in range(1, periods):
        stationary_noise[idx] = 0.65 * stationary_noise[idx - 1] + rng.normal(scale=0.003)
    independent_trend = np.cumsum(rng.normal(scale=0.02, size=periods))
    log_xlk = 4.5 + common_trend
    log_xly = 0.1 + 1.15 * common_trend + stationary_noise
    log_xle = 4.0 + independent_trend
    return pd.DataFrame(
        {
            "XLK": np.exp(log_xlk),
            "XLY": np.exp(log_xly),
            "XLE": np.exp(log_xle),
        },
        index=index,
    )


def test_pair_selector_finds_cointegrated_pair() -> None:
    """Pair selection should rank the deterministic cointegrated pair first."""

    config = PairSelectionConfig(
        min_history_bars=120,
        lookback_bars=180,
        reselection_frequency="monthly",
        max_pairs=2,
        min_correlation=0.40,
        cointegration_pvalue=0.10,
        adf_pvalue=0.10,
        min_half_life=0.10,
        max_half_life=80.0,
        use_hurst_filter=False,
        max_hurst=0.50,
        hedge_ratio_method="rolling_ols",
        hedge_ratio_lookback=60,
        use_kalman_filter=False,
    )
    selector = PairSelector(config)

    candidates = selector.select_pairs(synthetic_price_matrix())

    assert candidates
    assert {candidates[0].symbol_a, candidates[0].symbol_b} == {"XLK", "XLY"}
    assert candidates[0].cointegration_pvalue <= 0.10
    assert candidates[0].adf_pvalue <= 0.10

