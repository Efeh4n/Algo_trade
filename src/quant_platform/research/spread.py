"""Spread, z-score, and target-position utilities for pairs trading."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_spread(
    price_a: pd.Series,
    price_b: pd.Series,
    hedge_ratio: float | pd.Series,
) -> pd.Series:
    """Compute log-price spread: log(A) - beta * log(B)."""

    aligned = pd.concat(
        [price_a.astype(float).rename("a"), price_b.astype(float).rename("b")],
        axis=1,
    ).dropna()
    if aligned.empty:
        return pd.Series(dtype="float64", name="spread")
    log_a = np.log(aligned["a"])
    log_b = np.log(aligned["b"])
    if isinstance(hedge_ratio, pd.Series):
        beta = hedge_ratio.reindex(aligned.index).ffill()
    else:
        beta = float(hedge_ratio)
    spread = log_a - beta * log_b
    spread.name = "spread"
    return spread.replace([np.inf, -np.inf], np.nan).dropna()


def rolling_zscore(spread: pd.Series, lookback: int) -> pd.Series:
    """Calculate trailing rolling z-score for a spread."""

    if lookback < 2:
        msg = "lookback must be at least 2."
        raise ValueError(msg)
    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std(ddof=0)
    zscore = (spread - mean) / std.replace(0.0, np.nan)
    zscore.name = "zscore"
    return zscore.replace([np.inf, -np.inf], np.nan)


def generate_zscore_positions(
    zscore: pd.Series,
    *,
    entry_zscore: float,
    exit_zscore: float,
    stop_zscore: float,
    max_holding_bars: int,
    cooldown_bars_after_stop: int,
) -> pd.Series:
    """Generate target spread positions from z-score thresholds.

    Returns +1 for long spread, -1 for short spread, and 0 for flat.
    """

    if entry_zscore <= exit_zscore:
        msg = "entry_zscore must be greater than exit_zscore."
        raise ValueError(msg)
    if stop_zscore <= entry_zscore:
        msg = "stop_zscore must be greater than entry_zscore."
        raise ValueError(msg)
    if max_holding_bars < 1:
        msg = "max_holding_bars must be positive."
        raise ValueError(msg)

    position = 0
    holding_bars = 0
    cooldown = 0
    targets: list[int] = []
    for value in zscore:
        if pd.isna(value):
            targets.append(position)
            continue
        if cooldown > 0:
            cooldown -= 1
            targets.append(0)
            position = 0
            holding_bars = 0
            continue
        if position != 0:
            holding_bars += 1
            if abs(value) > stop_zscore:
                position = 0
                holding_bars = 0
                cooldown = cooldown_bars_after_stop
            elif abs(value) < exit_zscore or holding_bars >= max_holding_bars:
                position = 0
                holding_bars = 0
        else:
            if value > entry_zscore:
                position = -1
                holding_bars = 0
            elif value < -entry_zscore:
                position = 1
                holding_bars = 0
        targets.append(position)
    return pd.Series(targets, index=zscore.index, dtype="int64", name="target_position")

