"""Walk-forward validation utilities for time-series strategy research."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from quant_platform.config.models import StrategyConfig, WalkForwardConfig
from quant_platform.research.models import PairCandidate
from quant_platform.research.pair_selection import PairSelector


@dataclass(frozen=True, slots=True)
class WalkForwardWindow:
    """One walk-forward train/test split."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass(frozen=True, slots=True)
class WalkForwardFoldResult:
    """Pair-selection result for one walk-forward fold."""

    window: WalkForwardWindow
    candidates: list[PairCandidate]
    train_observations: int
    test_observations: int


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    """Complete walk-forward validation result."""

    folds: list[WalkForwardFoldResult] = field(default_factory=list)
    holdout_start: pd.Timestamp | None = None
    holdout_end: pd.Timestamp | None = None

    @property
    def fold_count(self) -> int:
        """Return the number of generated folds."""

        return len(self.folds)


class WalkForwardValidator:
    """Generate walk-forward windows and run training-only pair selection."""

    def __init__(self, strategy_config: StrategyConfig) -> None:
        self.strategy_config = strategy_config
        self.config = strategy_config.walk_forward
        self.selector = PairSelector(strategy_config.pair_selection)

    def generate_windows(
        self,
        index: pd.Index,
    ) -> tuple[list[WalkForwardWindow], pd.Timestamp | None]:
        """Generate rolling or expanding walk-forward windows from an index."""

        timestamps = _normalize_index(index)
        if len(timestamps) < 2:
            return [], None
        first = timestamps[0]
        last = timestamps[-1]
        holdout_start = (
            _first_timestamp_on_or_after(
                timestamps,
                last - pd.DateOffset(years=self.config.holdout_years),
            )
            if self.config.holdout_years > 0
            else None
        )
        usable_end = holdout_start if holdout_start is not None else last

        windows: list[WalkForwardWindow] = []
        anchor_start = first
        fold = 1
        while True:
            train_start_boundary = first if self.config.mode == "expanding" else anchor_start
            train_start = _first_timestamp_on_or_after(timestamps, train_start_boundary)
            train_boundary = anchor_start + pd.DateOffset(years=self.config.train_years)
            test_boundary = train_boundary + pd.DateOffset(years=self.config.test_years)
            if test_boundary > usable_end:
                break

            train_end = _last_timestamp_before(timestamps, train_boundary)
            test_start = _first_timestamp_on_or_after(timestamps, train_boundary)
            test_end = _last_timestamp_before_or_equal(timestamps, test_boundary)
            if (
                train_start is not None
                and train_end is not None
                and test_start is not None
                and test_end is not None
                and train_start < train_end < test_start <= test_end
            ):
                windows.append(
                    WalkForwardWindow(
                        fold=fold,
                        train_start=train_start,
                        train_end=train_end,
                        test_start=test_start,
                        test_end=test_end,
                    )
                )
                fold += 1

            anchor_start = anchor_start + pd.DateOffset(years=self.config.step_years)
            if anchor_start >= usable_end:
                break
        return windows, holdout_start

    def run_pair_selection(self, prices: pd.DataFrame) -> WalkForwardResult:
        """Run pair selection in each training window only."""

        frame = _prepare_prices(prices)
        windows, holdout_start = self.generate_windows(frame.index)
        fold_results: list[WalkForwardFoldResult] = []
        for window in windows:
            train_prices = frame.loc[window.train_start : window.train_end]
            test_prices = frame.loc[window.test_start : window.test_end]
            candidates = self.selector.select_pairs(
                train_prices,
                as_of=window.train_end,
            )
            fold_results.append(
                WalkForwardFoldResult(
                    window=window,
                    candidates=candidates,
                    train_observations=len(train_prices),
                    test_observations=len(test_prices),
                )
            )
        holdout_end = frame.index[-1] if holdout_start is not None else None
        return WalkForwardResult(
            folds=fold_results,
            holdout_start=holdout_start,
            holdout_end=holdout_end,
        )


def _prepare_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Normalize price matrix index and order."""

    if prices.empty:
        msg = "prices must not be empty."
        raise ValueError(msg)
    frame = prices.copy()
    frame.index = _normalize_index(frame.index)
    return frame.sort_index()


def _normalize_index(index: pd.Index) -> pd.DatetimeIndex:
    """Normalize an index to sorted unique UTC timestamps."""

    timestamps = pd.to_datetime(index, utc=False)
    if timestamps.tz is None:
        timestamps = timestamps.tz_localize("UTC")
    timestamps = timestamps.tz_convert("UTC")
    return pd.DatetimeIndex(sorted(timestamps.unique()))


def _first_timestamp_on_or_after(
    timestamps: pd.DatetimeIndex,
    boundary: pd.Timestamp,
) -> pd.Timestamp | None:
    """Return the first timestamp on or after a boundary."""

    boundary = _normalize_timestamp(boundary)
    matches = timestamps[timestamps >= boundary]
    return pd.Timestamp(matches[0]) if len(matches) else None


def _last_timestamp_before(
    timestamps: pd.DatetimeIndex,
    boundary: pd.Timestamp,
) -> pd.Timestamp | None:
    """Return the last timestamp strictly before a boundary."""

    boundary = _normalize_timestamp(boundary)
    matches = timestamps[timestamps < boundary]
    return pd.Timestamp(matches[-1]) if len(matches) else None


def _last_timestamp_before_or_equal(
    timestamps: pd.DatetimeIndex,
    boundary: pd.Timestamp,
) -> pd.Timestamp | None:
    """Return the last timestamp on or before a boundary."""

    boundary = _normalize_timestamp(boundary)
    matches = timestamps[timestamps <= boundary]
    return pd.Timestamp(matches[-1]) if len(matches) else None


def _normalize_timestamp(timestamp: pd.Timestamp) -> pd.Timestamp:
    """Normalize a timestamp to UTC."""

    normalized = pd.Timestamp(timestamp)
    if normalized.tzinfo is None:
        return normalized.tz_localize("UTC")
    return normalized.tz_convert("UTC")


def years_to_bars(years: int, *, annualization_factor: int = 252) -> int:
    """Convert whole years to an approximate number of trading bars."""

    if years < 0:
        msg = "years cannot be negative."
        raise ValueError(msg)
    return years * annualization_factor
