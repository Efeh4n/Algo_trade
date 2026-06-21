"""Runnable factor research workflow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_platform.config.models import PlatformConfig
from quant_platform.factors.analytics import (
    FactorAnalyticsResult,
    analyze_factor,
    factor_correlation,
)
from quant_platform.factors.library import build_price_factors
from quant_platform.factors.portfolio import long_short_factor_weights
from quant_platform.factors.preprocessing import standardize_factor
from quant_platform.research.runner import load_cached_price_matrix


@dataclass(frozen=True, slots=True)
class FactorResearchResult:
    """Result from the factor research workflow."""

    analytics: dict[str, FactorAnalyticsResult]
    factor_correlation: pd.DataFrame
    prices: pd.DataFrame
    volumes: pd.DataFrame
    source: str


def run_factor_research(
    config: PlatformConfig,
    *,
    synthetic: bool = False,
) -> FactorResearchResult:
    """Run cross-sectional factor research from cached or synthetic data."""

    if synthetic:
        prices, volumes = synthetic_factor_data(config)
        source = "synthetic"
    else:
        prices = load_cached_price_matrix(config)
        if prices.shape[1] < 3:
            prices, volumes = synthetic_factor_data(config)
            source = "synthetic"
        else:
            volumes = pd.DataFrame(1_000_000.0, index=prices.index, columns=prices.columns)
            source = "cached"

    benchmark = prices.mean(axis=1)
    raw_factors = build_price_factors(prices, volumes=volumes, benchmark_prices=benchmark)
    standardized = {
        name: standardize_factor(frame)
        for name, frame in raw_factors.items()
    }
    analytics: dict[str, FactorAnalyticsResult] = {}
    for name, factor in standardized.items():
        weights = long_short_factor_weights(factor, quantiles=3)
        analytics[name] = analyze_factor(name, factor, weights, prices)
    return FactorResearchResult(
        analytics=analytics,
        factor_correlation=factor_correlation(standardized),
        prices=prices,
        volumes=volumes,
        source=source,
    )


def synthetic_factor_data(config: PlatformConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create deterministic synthetic price and volume data for factor research."""

    rng = np.random.default_rng(config.settings.random_seed)
    symbols = tuple(config.strategy.universe)
    periods = 320
    index = pd.date_range("2020-01-01", periods=periods, freq="B", tz="UTC")
    market = rng.normal(loc=0.0002, scale=0.008, size=periods)
    prices: dict[str, np.ndarray] = {}
    volumes: dict[str, np.ndarray] = {}
    for idx, symbol in enumerate(symbols):
        style_drift = (idx - len(symbols) / 2) * 0.00003
        idiosyncratic = rng.normal(loc=style_drift, scale=0.010 + idx * 0.0005, size=periods)
        returns = market * (0.8 + idx * 0.03) + idiosyncratic
        price = 100.0 * np.cumprod(1.0 + returns)
        base_volume = 1_000_000 + idx * 75_000
        volume_noise = rng.lognormal(mean=0.0, sigma=0.15, size=periods)
        prices[symbol] = price
        volumes[symbol] = base_volume * volume_noise
    return pd.DataFrame(prices, index=index), pd.DataFrame(volumes, index=index)

