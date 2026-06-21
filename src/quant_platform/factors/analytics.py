"""Analytics for cross-sectional factor research."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class FactorAnalyticsResult:
    """Bundle of common factor analytics."""

    factor_name: str
    information_coefficient: pd.Series
    rank_information_coefficient: pd.Series
    factor_returns: pd.Series
    cumulative_returns: pd.Series
    turnover: pd.Series
    transaction_cost_sensitivity: pd.DataFrame


def forward_returns(prices: pd.DataFrame, *, horizon: int = 1) -> pd.DataFrame:
    """Calculate future returns from timestamp t to t + horizon."""

    if horizon < 1:
        msg = "horizon must be positive."
        raise ValueError(msg)
    frame = prices.astype(float).copy()
    if isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame = frame.sort_index()
    return frame.shift(-horizon) / frame - 1.0


def information_coefficient(
    factor: pd.DataFrame,
    future_returns: pd.DataFrame,
    *,
    min_assets: int = 3,
) -> pd.Series:
    """Calculate cross-sectional Pearson IC per timestamp."""

    return _cross_sectional_correlation(
        factor,
        future_returns,
        method="pearson",
        min_assets=min_assets,
    )


def rank_information_coefficient(
    factor: pd.DataFrame,
    future_returns: pd.DataFrame,
    *,
    min_assets: int = 3,
) -> pd.Series:
    """Calculate cross-sectional Spearman Rank IC per timestamp."""

    return _cross_sectional_correlation(
        factor,
        future_returns,
        method="spearman",
        min_assets=min_assets,
    )


def ic_decay(
    factor: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (1, 5, 10, 21),
    min_assets: int = 3,
) -> pd.DataFrame:
    """Calculate mean IC and Rank IC across multiple forward horizons."""

    rows: list[dict[str, float]] = []
    for horizon in horizons:
        future = forward_returns(prices, horizon=horizon)
        ic = information_coefficient(factor, future, min_assets=min_assets)
        rank_ic = rank_information_coefficient(factor, future, min_assets=min_assets)
        rows.append(
            {
                "horizon": float(horizon),
                "mean_ic": float(ic.mean()) if not ic.empty else 0.0,
                "mean_rank_ic": float(rank_ic.mean()) if not rank_ic.empty else 0.0,
                "ic_observations": float(ic.count()),
            }
        )
    return pd.DataFrame(rows).set_index("horizon")


def factor_turnover(weights: pd.DataFrame) -> pd.Series:
    """Calculate one-way turnover from changes in portfolio weights."""

    frame = weights.astype(float).fillna(0.0)
    turnover = frame.diff().abs().sum(axis=1) / 2.0
    turnover.iloc[0] = frame.iloc[0].abs().sum() / 2.0
    turnover.name = "turnover"
    return turnover


def factor_correlation(factors: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Calculate average pairwise cross-sectional factor correlations."""

    names = list(factors)
    result = pd.DataFrame(index=names, columns=names, dtype="float64")
    for left in names:
        for right in names:
            correlations = _cross_sectional_correlation(
                factors[left],
                factors[right],
                method="pearson",
                min_assets=2,
            )
            result.loc[left, right] = correlations.mean()
    return result


def factor_returns(weights: pd.DataFrame, future_returns: pd.DataFrame) -> pd.Series:
    """Calculate long-short factor portfolio returns from weights and returns."""

    aligned_returns = future_returns.reindex(index=weights.index, columns=weights.columns)
    returns = weights.astype(float).mul(aligned_returns.astype(float)).sum(axis=1)
    returns.name = "factor_return"
    return returns.replace([np.inf, -np.inf], np.nan).dropna()


def cumulative_factor_performance(returns: pd.Series) -> pd.Series:
    """Compound factor returns into cumulative performance."""

    cumulative = (1.0 + returns.fillna(0.0)).cumprod() - 1.0
    cumulative.name = "cumulative_return"
    return cumulative


def capacity_approximation(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
    *,
    max_participation_rate: float = 0.05,
) -> pd.Series:
    """Approximate deployable capital from ADV and target weights."""

    if not 0.0 < max_participation_rate <= 1.0:
        msg = "max_participation_rate must be in the interval (0, 1]."
        raise ValueError(msg)
    dollar_volume = prices.astype(float).mul(volumes.astype(float))
    abs_weights = weights.astype(float).abs().replace(0.0, np.nan)
    symbol_capacity = dollar_volume.mul(max_participation_rate).div(abs_weights)
    capacity = symbol_capacity.min(axis=1).replace([np.inf, -np.inf], np.nan)
    capacity.name = "capacity"
    return capacity


def transaction_cost_sensitivity(
    returns: pd.Series,
    turnover: pd.Series,
    *,
    cost_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 25.0),
) -> pd.DataFrame:
    """Evaluate factor returns under simple turnover-proportional costs."""

    aligned_turnover = turnover.reindex(returns.index).fillna(0.0)
    result = pd.DataFrame(index=returns.index)
    for cost in cost_bps:
        cost_return = aligned_turnover * (cost / 10_000.0)
        result[f"cost_{cost:g}bps"] = returns - cost_return
    return result


def analyze_factor(
    factor_name: str,
    factor: pd.DataFrame,
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    cost_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 25.0),
) -> FactorAnalyticsResult:
    """Run core factor analytics for one factor and one weight matrix."""

    future = forward_returns(prices, horizon=1)
    ic = information_coefficient(factor, future)
    rank_ic = rank_information_coefficient(factor, future)
    returns = factor_returns(weights, future)
    turnover = factor_turnover(weights)
    sensitivity = transaction_cost_sensitivity(returns, turnover, cost_bps=cost_bps)
    return FactorAnalyticsResult(
        factor_name=factor_name,
        information_coefficient=ic,
        rank_information_coefficient=rank_ic,
        factor_returns=returns,
        cumulative_returns=cumulative_factor_performance(returns),
        turnover=turnover,
        transaction_cost_sensitivity=sensitivity,
    )


def _cross_sectional_correlation(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    method: str,
    min_assets: int,
) -> pd.Series:
    """Calculate per-timestamp cross-sectional correlation."""

    left_frame = left.astype(float)
    right_frame = right.reindex(index=left_frame.index, columns=left_frame.columns).astype(float)
    values: dict[pd.Timestamp, float] = {}
    for timestamp in left_frame.index:
        aligned = pd.concat(
            [
                left_frame.loc[timestamp].rename("left"),
                right_frame.loc[timestamp].rename("right"),
            ],
            axis=1,
        ).dropna()
        if len(aligned) < min_assets:
            continue
        if aligned["left"].nunique() < 2 or aligned["right"].nunique() < 2:
            continue
        correlation = aligned["left"].corr(aligned["right"], method=method)
        if pd.notna(correlation):
            values[pd.Timestamp(timestamp)] = float(correlation)
    return pd.Series(values, dtype="float64")
