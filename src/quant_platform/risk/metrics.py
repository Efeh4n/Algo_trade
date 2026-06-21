"""Advanced portfolio risk metrics and stress tests."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True, slots=True)
class DrawdownMetrics:
    """Drawdown severity and duration statistics."""

    max_drawdown: float
    max_duration: int
    current_drawdown: float
    current_duration: int


@dataclass(frozen=True, slots=True)
class MonteCarloRiskResult:
    """Monte Carlo VaR and Expected Shortfall result."""

    value_at_risk: float
    expected_shortfall: float
    simulated_returns: pd.Series


@dataclass(frozen=True, slots=True)
class PortfolioRiskContribution:
    """Marginal and component contribution to portfolio volatility."""

    portfolio_volatility: float
    marginal_contribution: pd.Series
    component_contribution: pd.Series
    percent_contribution: pd.Series


@dataclass(frozen=True, slots=True)
class StressTestResult:
    """Base and stressed volatility for one stress scenario."""

    scenario: str
    base_volatility: float
    stressed_volatility: float
    volatility_change: float
    volatility_change_pct: float


def historical_var(returns: pd.Series, *, confidence: float = 0.95) -> float:
    """Calculate historical VaR as a positive loss value."""

    _validate_confidence(confidence)
    losses = _losses(returns)
    if losses.empty:
        return float("nan")
    return float(max(losses.quantile(confidence), 0.0))


def historical_expected_shortfall(
    returns: pd.Series,
    *,
    confidence: float = 0.95,
) -> float:
    """Calculate historical Expected Shortfall as average tail loss."""

    _validate_confidence(confidence)
    losses = _losses(returns)
    if losses.empty:
        return float("nan")
    threshold = historical_var(returns, confidence=confidence)
    tail_losses = losses[losses >= threshold]
    if tail_losses.empty:
        return threshold
    return float(max(tail_losses.mean(), 0.0))


def parametric_var(
    returns: pd.Series,
    *,
    confidence: float = 0.95,
    horizon: int = 1,
) -> float:
    """Calculate Gaussian parametric VaR as a positive loss value."""

    _validate_confidence(confidence)
    _validate_horizon(horizon)
    clean = _returns(returns)
    if clean.empty:
        return float("nan")
    mean = float(clean.mean()) * horizon
    sigma = float(clean.std(ddof=0)) * math.sqrt(horizon)
    return float(max(-(mean + sigma * norm.ppf(1.0 - confidence)), 0.0))


def parametric_expected_shortfall(
    returns: pd.Series,
    *,
    confidence: float = 0.95,
    horizon: int = 1,
) -> float:
    """Calculate Gaussian parametric Expected Shortfall as a positive loss value."""

    _validate_confidence(confidence)
    _validate_horizon(horizon)
    clean = _returns(returns)
    if clean.empty:
        return float("nan")
    mean = float(clean.mean()) * horizon
    sigma = float(clean.std(ddof=0)) * math.sqrt(horizon)
    alpha = 1.0 - confidence
    return float(max(-(mean - sigma * norm.pdf(norm.ppf(alpha)) / alpha), 0.0))


def monte_carlo_var(
    returns: pd.Series,
    *,
    confidence: float = 0.95,
    horizon: int = 1,
    paths: int = 10_000,
    seed: int = 42,
) -> MonteCarloRiskResult:
    """Estimate VaR and Expected Shortfall with Gaussian Monte Carlo simulation."""

    _validate_confidence(confidence)
    _validate_horizon(horizon)
    if paths < 100:
        msg = "paths must be at least 100."
        raise ValueError(msg)
    clean = _returns(returns)
    if clean.empty:
        empty = pd.Series(dtype="float64", name="simulated_return")
        return MonteCarloRiskResult(float("nan"), float("nan"), empty)
    rng = np.random.default_rng(seed)
    mean = float(clean.mean()) * horizon
    sigma = float(clean.std(ddof=0)) * math.sqrt(horizon)
    simulated = pd.Series(
        rng.normal(loc=mean, scale=sigma, size=paths),
        name="simulated_return",
    )
    losses = -simulated
    threshold = float(max(losses.quantile(confidence), 0.0))
    tail_losses = losses[losses >= threshold]
    expected_shortfall = (
        threshold if tail_losses.empty else float(max(tail_losses.mean(), 0.0))
    )
    return MonteCarloRiskResult(
        value_at_risk=threshold,
        expected_shortfall=expected_shortfall,
        simulated_returns=simulated,
    )


def drawdown_metrics(equity_curve: pd.Series) -> DrawdownMetrics:
    """Calculate max/current drawdown and durations from an equity curve."""

    equity = equity_curve.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if equity.empty:
        return DrawdownMetrics(
            max_drawdown=float("nan"),
            max_duration=0,
            current_drawdown=float("nan"),
            current_duration=0,
        )
    running_peak = equity.cummax()
    drawdowns = equity / running_peak - 1.0
    durations: list[int] = []
    current_duration = 0
    for value in drawdowns:
        if value < 0.0:
            current_duration += 1
        else:
            current_duration = 0
        durations.append(current_duration)
    return DrawdownMetrics(
        max_drawdown=abs(float(drawdowns.min())),
        max_duration=int(max(durations)),
        current_drawdown=abs(float(drawdowns.iloc[-1])),
        current_duration=int(durations[-1]),
    )


def portfolio_volatility(
    weights: pd.Series,
    covariance: pd.DataFrame,
    *,
    annualization_factor: int = 252,
) -> float:
    """Calculate annualized portfolio volatility from weights and covariance."""

    weights_aligned, covariance_aligned = _align_weights_covariance(weights, covariance)
    variance = float(weights_aligned.T @ covariance_aligned @ weights_aligned)
    return math.sqrt(max(variance, 0.0)) * math.sqrt(annualization_factor)


def marginal_component_risk(
    weights: pd.Series,
    covariance: pd.DataFrame,
    *,
    annualization_factor: int = 252,
) -> PortfolioRiskContribution:
    """Calculate marginal and component contribution to portfolio volatility."""

    weights_aligned, covariance_aligned = _align_weights_covariance(weights, covariance)
    portfolio_vol = portfolio_volatility(
        pd.Series(weights_aligned, index=covariance_aligned.index),
        covariance_aligned,
        annualization_factor=annualization_factor,
    )
    if portfolio_vol <= 0.0:
        zeros = pd.Series(0.0, index=covariance_aligned.index)
        return PortfolioRiskContribution(
            portfolio_volatility=0.0,
            marginal_contribution=zeros,
            component_contribution=zeros,
            percent_contribution=zeros,
        )
    covariance_matrix = covariance_aligned.to_numpy(dtype=float)
    marginal = covariance_matrix @ weights_aligned
    marginal *= annualization_factor / portfolio_vol
    component = weights_aligned * marginal
    marginal_series = pd.Series(marginal, index=covariance_aligned.index, name="mcr")
    component_series = pd.Series(component, index=covariance_aligned.index, name="cr")
    percent = component_series / portfolio_vol
    percent.name = "pct_cr"
    return PortfolioRiskContribution(
        portfolio_volatility=portfolio_vol,
        marginal_contribution=marginal_series,
        component_contribution=component_series,
        percent_contribution=percent,
    )


def component_var(
    weights: pd.Series,
    covariance: pd.DataFrame,
    *,
    confidence: float = 0.95,
    annualization_factor: int = 252,
) -> pd.Series:
    """Calculate component parametric VaR by scaling risk contributions."""

    _validate_confidence(confidence)
    contribution = marginal_component_risk(
        weights,
        covariance,
        annualization_factor=annualization_factor,
    )
    total_var = contribution.portfolio_volatility * norm.ppf(confidence)
    component = contribution.percent_contribution * total_var
    component.name = "component_var"
    return component


def correlation_stress_test(
    weights: pd.Series,
    covariance: pd.DataFrame,
    *,
    correlation_shock: float = 0.25,
    annualization_factor: int = 252,
) -> StressTestResult:
    """Stress portfolio volatility by increasing pairwise correlations."""

    if not 0.0 <= correlation_shock <= 1.0:
        msg = "correlation_shock must be between 0 and 1."
        raise ValueError(msg)
    weights_aligned, covariance_aligned = _align_weights_covariance(weights, covariance)
    volatilities = np.sqrt(np.clip(np.diag(covariance_aligned), 0.0, None))
    correlation = _covariance_to_correlation(covariance_aligned)
    stressed_correlation = correlation.copy()
    off_diagonal = ~np.eye(len(stressed_correlation), dtype=bool)
    stressed_correlation[off_diagonal] = np.clip(
        stressed_correlation[off_diagonal] + correlation_shock,
        -1.0,
        1.0,
    )
    stressed_covariance = _correlation_to_covariance(
        stressed_correlation,
        volatilities,
        covariance_aligned.index,
    )
    base_vol = portfolio_volatility(
        pd.Series(weights_aligned, index=covariance_aligned.index),
        covariance_aligned,
        annualization_factor=annualization_factor,
    )
    stressed_vol = portfolio_volatility(
        pd.Series(weights_aligned, index=covariance_aligned.index),
        stressed_covariance,
        annualization_factor=annualization_factor,
    )
    return _stress_result("correlation_shock", base_vol, stressed_vol)


def volatility_shock_test(
    weights: pd.Series,
    covariance: pd.DataFrame,
    *,
    volatility_multiplier: float = 2.0,
    annualization_factor: int = 252,
) -> StressTestResult:
    """Stress portfolio volatility by multiplying asset volatilities."""

    if volatility_multiplier <= 0.0:
        msg = "volatility_multiplier must be positive."
        raise ValueError(msg)
    weights_aligned, covariance_aligned = _align_weights_covariance(weights, covariance)
    stressed_covariance = covariance_aligned * (volatility_multiplier**2)
    base_vol = portfolio_volatility(
        pd.Series(weights_aligned, index=covariance_aligned.index),
        covariance_aligned,
        annualization_factor=annualization_factor,
    )
    stressed_vol = portfolio_volatility(
        pd.Series(weights_aligned, index=covariance_aligned.index),
        stressed_covariance,
        annualization_factor=annualization_factor,
    )
    return _stress_result("volatility_shock", base_vol, stressed_vol)


def _losses(returns: pd.Series) -> pd.Series:
    """Return positive losses from returns."""

    return -_returns(returns)


def _returns(returns: pd.Series) -> pd.Series:
    """Return clean numeric returns."""

    return returns.astype(float).replace([np.inf, -np.inf], np.nan).dropna()


def _validate_confidence(confidence: float) -> None:
    """Validate a confidence level."""

    if not 0.0 < confidence < 1.0:
        msg = "confidence must be between 0 and 1."
        raise ValueError(msg)


def _validate_horizon(horizon: int) -> None:
    """Validate a risk horizon."""

    if horizon < 1:
        msg = "horizon must be positive."
        raise ValueError(msg)


def _align_weights_covariance(
    weights: pd.Series,
    covariance: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Align weights and covariance matrix by symbol."""

    if covariance.empty:
        msg = "covariance must not be empty."
        raise ValueError(msg)
    symbols = [symbol for symbol in covariance.index if symbol in covariance.columns]
    if not symbols:
        msg = "covariance index and columns must overlap."
        raise ValueError(msg)
    aligned_covariance = covariance.loc[symbols, symbols].astype(float)
    aligned_weights = weights.reindex(symbols).fillna(0.0).astype(float).to_numpy()
    if aligned_weights.shape[0] != aligned_covariance.shape[0]:
        msg = "weights and covariance dimensions do not align."
        raise ValueError(msg)
    return aligned_weights, aligned_covariance


def _covariance_to_correlation(covariance: pd.DataFrame) -> np.ndarray:
    """Convert covariance matrix to correlation matrix."""

    matrix = covariance.to_numpy(dtype=float)
    volatilities = np.sqrt(np.clip(np.diag(matrix), 0.0, None))
    denominator = np.outer(volatilities, volatilities)
    correlation = np.divide(
        matrix,
        denominator,
        out=np.zeros_like(matrix),
        where=denominator > 0.0,
    )
    np.fill_diagonal(correlation, 1.0)
    return np.clip(correlation, -1.0, 1.0)


def _correlation_to_covariance(
    correlation: np.ndarray,
    volatilities: np.ndarray,
    symbols: pd.Index,
) -> pd.DataFrame:
    """Convert correlation and volatilities back to covariance."""

    covariance = correlation * np.outer(volatilities, volatilities)
    return pd.DataFrame(covariance, index=symbols, columns=symbols)


def _stress_result(
    scenario: str,
    base_volatility: float,
    stressed_volatility: float,
) -> StressTestResult:
    """Build a stress-test result dataclass."""

    change = stressed_volatility - base_volatility
    change_pct = 0.0 if base_volatility <= 0.0 else change / base_volatility
    return StressTestResult(
        scenario=scenario,
        base_volatility=base_volatility,
        stressed_volatility=stressed_volatility,
        volatility_change=change,
        volatility_change_pct=change_pct,
    )
