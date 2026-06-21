"""Tests for advanced portfolio risk metrics."""

from __future__ import annotations

import pandas as pd
import pytest

from quant_platform.risk import (
    component_var,
    correlation_stress_test,
    drawdown_metrics,
    historical_expected_shortfall,
    historical_var,
    marginal_component_risk,
    monte_carlo_var,
    parametric_expected_shortfall,
    parametric_var,
    portfolio_volatility,
    volatility_shock_test,
)


def returns_fixture() -> pd.Series:
    """Create deterministic returns with left-tail losses."""

    return pd.Series(
        [-0.05, -0.03, -0.02, 0.00, 0.01, 0.02, 0.03, -0.01, 0.015, -0.04],
        index=pd.date_range("2024-01-01", periods=10, tz="UTC"),
        name="returns",
    )


def covariance_fixture() -> pd.DataFrame:
    """Create a positive covariance matrix."""

    return pd.DataFrame(
        [
            [0.0004, 0.0001, 0.00005],
            [0.0001, 0.0009, 0.00010],
            [0.00005, 0.00010, 0.000625],
        ],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )


def weights_fixture() -> pd.Series:
    """Create long-only portfolio weights."""

    return pd.Series({"A": 0.40, "B": 0.35, "C": 0.25})


def test_historical_var_and_expected_shortfall_are_tail_losses() -> None:
    """Historical VaR and ES should be positive loss values."""

    returns = returns_fixture()

    value_at_risk = historical_var(returns, confidence=0.90)
    expected_shortfall = historical_expected_shortfall(returns, confidence=0.90)

    assert value_at_risk == pytest.approx(0.041)
    assert expected_shortfall == pytest.approx(0.05)
    assert expected_shortfall >= value_at_risk


def test_parametric_var_and_expected_shortfall_are_positive() -> None:
    """Gaussian VaR and ES should be positive and ES should exceed VaR."""

    returns = returns_fixture()

    value_at_risk = parametric_var(returns, confidence=0.95)
    expected_shortfall = parametric_expected_shortfall(returns, confidence=0.95)

    assert value_at_risk > 0.0
    assert expected_shortfall > value_at_risk


def test_monte_carlo_var_is_deterministic_with_seed() -> None:
    """Monte Carlo risk estimates should be reproducible with a fixed seed."""

    returns = returns_fixture()

    left = monte_carlo_var(returns, confidence=0.95, paths=1000, seed=7)
    right = monte_carlo_var(returns, confidence=0.95, paths=1000, seed=7)

    assert left.value_at_risk == pytest.approx(right.value_at_risk)
    assert left.expected_shortfall == pytest.approx(right.expected_shortfall)
    assert len(left.simulated_returns) == 1000


def test_drawdown_metrics_track_severity_and_duration() -> None:
    """Drawdown metrics should report max and current underwater durations."""

    equity = pd.Series(
        [100.0, 110.0, 105.0, 90.0, 95.0, 120.0, 118.0],
        index=pd.date_range("2024-01-01", periods=7, tz="UTC"),
    )

    metrics = drawdown_metrics(equity)

    assert metrics.max_drawdown == pytest.approx(1.0 - 90.0 / 110.0)
    assert metrics.max_duration == 3
    assert metrics.current_drawdown == pytest.approx(1.0 - 118.0 / 120.0)
    assert metrics.current_duration == 1


def test_portfolio_volatility_and_component_risk_add_up() -> None:
    """Component volatility contributions should sum to total volatility."""

    weights = weights_fixture()
    covariance = covariance_fixture()

    volatility = portfolio_volatility(weights, covariance)
    contribution = marginal_component_risk(weights, covariance)

    assert volatility > 0.0
    assert contribution.portfolio_volatility == pytest.approx(volatility)
    assert contribution.component_contribution.sum() == pytest.approx(volatility)
    assert contribution.percent_contribution.sum() == pytest.approx(1.0)


def test_component_var_sums_to_parametric_portfolio_var() -> None:
    """Component VaR should sum to total parametric portfolio VaR."""

    weights = weights_fixture()
    covariance = covariance_fixture()

    component = component_var(weights, covariance, confidence=0.95)
    total = portfolio_volatility(weights, covariance) * 1.6448536269514722

    assert component.sum() == pytest.approx(total)
    assert component.gt(0.0).all()


def test_correlation_and_volatility_stress_increase_long_only_risk() -> None:
    """Stress tests should increase volatility for a long-only portfolio."""

    weights = weights_fixture()
    covariance = covariance_fixture()

    correlation = correlation_stress_test(
        weights,
        covariance,
        correlation_shock=0.25,
    )
    volatility = volatility_shock_test(
        weights,
        covariance,
        volatility_multiplier=2.0,
    )

    assert correlation.scenario == "correlation_shock"
    assert correlation.stressed_volatility > correlation.base_volatility
    assert volatility.scenario == "volatility_shock"
    assert volatility.stressed_volatility == pytest.approx(
        volatility.base_volatility * 2.0
    )
    assert volatility.volatility_change_pct == pytest.approx(1.0)


def test_risk_metric_validation() -> None:
    """Invalid parameters should raise ValueError."""

    returns = returns_fixture()

    with pytest.raises(ValueError, match="confidence"):
        historical_var(returns, confidence=1.0)
    with pytest.raises(ValueError, match="horizon"):
        parametric_var(returns, horizon=0)
    with pytest.raises(ValueError, match="paths"):
        monte_carlo_var(returns, paths=10)
    with pytest.raises(ValueError, match="volatility_multiplier"):
        volatility_shock_test(
            weights_fixture(),
            covariance_fixture(),
            volatility_multiplier=0.0,
        )

