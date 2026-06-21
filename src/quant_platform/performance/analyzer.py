"""High-level performance analyzer for portfolios and backtest results."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from quant_platform.performance.metrics import (
    PerformanceReport,
    calculate_performance_metrics,
)
from quant_platform.portfolio import Portfolio

if TYPE_CHECKING:
    from quant_platform.backtesting import BacktestResult


class PerformanceAnalyzer:
    """Analyze portfolio snapshots and transactions."""

    def __init__(
        self,
        *,
        annualization_factor: int = 252,
        risk_free_rate: float = 0.0,
        var_confidence: float = 0.95,
    ) -> None:
        if annualization_factor <= 0:
            msg = "annualization_factor must be positive."
            raise ValueError(msg)
        if not 0.0 < var_confidence < 1.0:
            msg = "var_confidence must be between 0 and 1."
            raise ValueError(msg)
        self.annualization_factor = annualization_factor
        self.risk_free_rate = risk_free_rate
        self.var_confidence = var_confidence

    def analyze_portfolio(
        self,
        portfolio: Portfolio,
        *,
        benchmark_returns: pd.Series | None = None,
    ) -> PerformanceReport:
        """Analyze a portfolio's snapshots and transactions."""

        return calculate_performance_metrics(
            snapshots=portfolio.snapshots,
            transactions=portfolio.transactions,
            benchmark_returns=benchmark_returns,
            annualization_factor=self.annualization_factor,
            risk_free_rate=self.risk_free_rate,
            var_confidence=self.var_confidence,
        )

    def analyze_backtest(
        self,
        result: BacktestResult,
        *,
        benchmark_returns: pd.Series | None = None,
    ) -> PerformanceReport:
        """Analyze a backtest result's portfolio snapshots and fill-derived trades."""

        return calculate_performance_metrics(
            snapshots=result.portfolio_snapshots,
            transactions=result.transaction_records,
            benchmark_returns=benchmark_returns,
            annualization_factor=self.annualization_factor,
            risk_free_rate=self.risk_free_rate,
            var_confidence=self.var_confidence,
        )
