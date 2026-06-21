"""Tests for factor portfolio construction and analytics."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from quant_platform.factors import (
    capacity_approximation,
    cumulative_factor_performance,
    factor_correlation,
    factor_returns,
    factor_turnover,
    forward_returns,
    ic_decay,
    information_coefficient,
    long_short_factor_weights,
    quantile_factor_returns,
    quantile_portfolio_membership,
    rank_information_coefficient,
    transaction_cost_sensitivity,
)


def factor_matrix() -> pd.DataFrame:
    """Create a deterministic factor matrix."""

    index = pd.date_range("2024-01-01", periods=4, tz="UTC")
    return pd.DataFrame(
        {
            "A": [1.0, 1.0, 1.0, 1.0],
            "B": [2.0, 2.0, 2.0, 2.0],
            "C": [3.0, 3.0, 3.0, 3.0],
            "D": [4.0, 4.0, 4.0, 4.0],
            "E": [5.0, 5.0, 5.0, 5.0],
        },
        index=index,
    )


def price_matrix() -> pd.DataFrame:
    """Create prices whose next returns increase with factor rank."""

    index = pd.date_range("2024-01-01", periods=4, tz="UTC")
    returns = pd.DataFrame(
        {
            "A": [0.00, 0.001, 0.001, 0.001],
            "B": [0.00, 0.002, 0.002, 0.002],
            "C": [0.00, 0.003, 0.003, 0.003],
            "D": [0.00, 0.004, 0.004, 0.004],
            "E": [0.00, 0.005, 0.005, 0.005],
        },
        index=index,
    )
    return 100.0 * (1.0 + returns).cumprod()


def test_quantile_membership_and_weights_are_dollar_neutral() -> None:
    """Long-short weights should be net-zero and gross-one."""

    factor = factor_matrix()
    memberships = quantile_portfolio_membership(factor, quantiles=5)
    weights = long_short_factor_weights(factor, quantiles=5)

    assert memberships.iloc[0]["A"] == 1.0
    assert memberships.iloc[0]["E"] == 5.0
    assert weights.sum(axis=1).abs().max() == pytest.approx(0.0)
    assert weights.abs().sum(axis=1).max() == pytest.approx(1.0)


def test_information_coefficient_and_rank_ic_are_positive() -> None:
    """IC should detect a monotonic relationship with future returns."""

    factor = factor_matrix()
    future = forward_returns(price_matrix(), horizon=1)

    ic = information_coefficient(factor, future)
    rank_ic = rank_information_coefficient(factor, future)

    assert ic.dropna().iloc[0] == pytest.approx(1.0)
    assert rank_ic.dropna().iloc[0] == pytest.approx(1.0)


def test_factor_returns_and_quantile_returns() -> None:
    """Long-short factor returns should match top minus bottom exposure."""

    factor = factor_matrix()
    future = forward_returns(price_matrix(), horizon=1)
    weights = long_short_factor_weights(factor, quantiles=5)

    returns = factor_returns(weights, future)
    quantile_returns = quantile_factor_returns(factor, future, quantiles=5)

    assert returns.iloc[0] > 0.0
    assert quantile_returns["long_short"].iloc[0] > 0.0


def test_turnover_cumulative_cost_and_capacity_helpers() -> None:
    """Helper analytics should produce stable deterministic outputs."""

    factor = factor_matrix()
    prices = price_matrix()
    volumes = pd.DataFrame(1_000_000.0, index=prices.index, columns=prices.columns)
    weights = long_short_factor_weights(factor, quantiles=5)
    returns = factor_returns(weights, forward_returns(prices))

    turnover = factor_turnover(weights)
    cumulative = cumulative_factor_performance(returns)
    sensitivity = transaction_cost_sensitivity(returns, turnover, cost_bps=(0.0, 10.0))
    capacity = capacity_approximation(weights, prices, volumes)

    assert turnover.iloc[0] == pytest.approx(0.5)
    assert cumulative.iloc[-1] > 0.0
    assert sensitivity["cost_10bps"].sum() < sensitivity["cost_0bps"].sum()
    assert math.isfinite(capacity.dropna().iloc[0])


def test_ic_decay_and_factor_correlation() -> None:
    """IC decay and factor correlation should summarize multiple factors."""

    factor = factor_matrix()
    prices = price_matrix()

    decay = ic_decay(factor, prices, horizons=(1, 2))
    correlations = factor_correlation({"factor": factor, "double": factor * 2.0})

    assert set(decay.index) == {1.0, 2.0}
    assert correlations.loc["factor", "double"] == pytest.approx(1.0)

