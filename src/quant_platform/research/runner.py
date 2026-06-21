"""Runnable pair-selection research workflow."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_platform.config.models import PlatformConfig
from quant_platform.research.models import PairCandidate
from quant_platform.research.pair_selection import PairSelector
from quant_platform.research.walk_forward import WalkForwardResult, WalkForwardValidator

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PairResearchResult:
    """Result of a pair-selection research run."""

    candidates: list[PairCandidate]
    price_matrix: pd.DataFrame
    source: str


@dataclass(frozen=True, slots=True)
class WalkForwardResearchResult:
    """Result of a walk-forward pair-selection research run."""

    result: WalkForwardResult
    price_matrix: pd.DataFrame
    source: str


def run_pair_selection_research(
    config: PlatformConfig,
    *,
    synthetic: bool = False,
    as_of: pd.Timestamp | str | None = None,
) -> PairResearchResult:
    """Run pair selection using cached data or deterministic synthetic fallback."""

    source = "synthetic"
    if synthetic:
        prices = synthetic_sector_price_matrix(config.strategy.universe, config)
    else:
        prices = load_cached_price_matrix(config)
        source = "cached"
        if prices.shape[1] < 2:
            LOGGER.warning("Falling back to synthetic research data.")
            prices = synthetic_sector_price_matrix(config.strategy.universe, config)
            source = "synthetic"

    selector = PairSelector(config.strategy.pair_selection)
    return PairResearchResult(
        candidates=selector.select_pairs(prices, as_of=as_of),
        price_matrix=prices,
        source=source,
    )


def run_walk_forward_research(
    config: PlatformConfig,
    *,
    synthetic: bool = False,
) -> WalkForwardResearchResult:
    """Run walk-forward pair selection using cached data or synthetic fallback."""

    if synthetic:
        prices = synthetic_sector_price_matrix(config.strategy.universe, config)
        source = "synthetic"
    else:
        prices = load_cached_price_matrix(config)
        source = "cached"
        if prices.shape[1] < 2:
            LOGGER.warning("Falling back to synthetic research data.")
            prices = synthetic_sector_price_matrix(config.strategy.universe, config)
            source = "synthetic"
    validator = WalkForwardValidator(config.strategy)
    return WalkForwardResearchResult(
        result=validator.run_pair_selection(prices),
        price_matrix=prices,
        source=source,
    )


def load_cached_price_matrix(config: PlatformConfig) -> pd.DataFrame:
    """Load adjusted close prices from the configured local Parquet cache."""

    frames: list[pd.Series] = []
    for symbol in config.strategy.universe:
        path = (
            config.settings.paths.processed_data_dir
            / "prices"
            / config.settings.data.default_frequency
            / f"{symbol}.parquet"
        )
        if not path.exists():
            continue
        try:
            frame = pd.read_parquet(path)
        except ImportError:
            LOGGER.warning("Parquet engine unavailable; cannot read cached prices.")
            return pd.DataFrame()
        if "adj_close" not in frame.columns:
            LOGGER.warning("Skipping %s because adj_close is missing.", symbol)
            continue
        series = frame["adj_close"].astype(float).rename(symbol)
        frames.append(series)
    if not frames:
        return pd.DataFrame()
    matrix = pd.concat(frames, axis=1).dropna(how="all")
    matrix.index = pd.to_datetime(matrix.index, utc=True)
    return matrix.sort_index()


def synthetic_sector_price_matrix(
    symbols: tuple[str, ...],
    config: PlatformConfig,
) -> pd.DataFrame:
    """Create deterministic synthetic sector prices with one cointegrated pair."""

    if len(symbols) < 2:
        msg = "At least two symbols are required for pair-selection research."
        raise ValueError(msg)
    periods = max(
        config.strategy.pair_selection.min_history_bars + 80,
        config.strategy.pair_selection.lookback_bars + 80,
        (
            config.strategy.walk_forward.train_years
            + config.strategy.walk_forward.test_years
            + config.strategy.walk_forward.step_years
            + config.strategy.walk_forward.holdout_years
            + 1
        )
        * 252,
    )
    rng = np.random.default_rng(config.settings.random_seed)
    index = pd.date_range("2018-01-01", periods=periods, freq="B", tz="UTC")
    common_trend = np.cumsum(rng.normal(scale=0.008, size=periods))
    spread_noise = np.zeros(periods)
    for idx in range(1, periods):
        spread_noise[idx] = 0.72 * spread_noise[idx - 1] + rng.normal(scale=0.0025)

    data: dict[str, np.ndarray] = {}
    first, second = symbols[0], symbols[1]
    data[first] = np.exp(4.5 + common_trend)
    data[second] = np.exp(0.08 + 1.08 * common_trend + spread_noise)
    for offset, symbol in enumerate(symbols[2:], start=1):
        independent = np.cumsum(rng.normal(scale=0.012 + offset * 0.001, size=periods))
        data[symbol] = np.exp(4.0 + 0.03 * offset + independent)
    return pd.DataFrame(data, index=index)
