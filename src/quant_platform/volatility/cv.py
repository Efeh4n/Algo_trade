"""Time-series cross-validation helpers for volatility models."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True, slots=True)
class TimeSeriesSplitWindow:
    """One chronological train/test split."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_size: int
    test_size: int


def time_series_cv_splits(
    index: pd.Index,
    *,
    n_splits: int = 5,
    min_train_size: int = 126,
    test_size: int = 21,
    step_size: int | None = None,
) -> list[TimeSeriesSplitWindow]:
    """Generate chronological expanding-window CV splits."""

    if n_splits < 1:
        msg = "n_splits must be positive."
        raise ValueError(msg)
    if min_train_size < 1 or test_size < 1:
        msg = "min_train_size and test_size must be positive."
        raise ValueError(msg)
    step = test_size if step_size is None else step_size
    if step < 1:
        msg = "step_size must be positive."
        raise ValueError(msg)

    timestamps = _normalize_index(index)
    windows: list[TimeSeriesSplitWindow] = []
    fold = 1
    train_end_position = min_train_size - 1
    while fold <= n_splits:
        test_start_position = train_end_position + 1
        test_end_position = test_start_position + test_size - 1
        if test_end_position >= len(timestamps):
            break
        windows.append(
            TimeSeriesSplitWindow(
                fold=fold,
                train_start=timestamps[0],
                train_end=timestamps[train_end_position],
                test_start=timestamps[test_start_position],
                test_end=timestamps[test_end_position],
                train_size=train_end_position + 1,
                test_size=test_size,
            )
        )
        train_end_position += step
        fold += 1
    return windows


def _normalize_index(index: pd.Index) -> pd.DatetimeIndex:
    """Normalize an index to sorted unique UTC timestamps."""

    timestamps = pd.to_datetime(index, utc=False)
    if timestamps.tz is None:
        timestamps = timestamps.tz_localize("UTC")
    timestamps = timestamps.tz_convert("UTC")
    return pd.DatetimeIndex(sorted(timestamps.unique()))

