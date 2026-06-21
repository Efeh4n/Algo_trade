"""Performance metric calculations for portfolio snapshots and transactions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_platform.events.types import normalize_timestamp
from quant_platform.portfolio import PortfolioSnapshot, TransactionRecord


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Scalar performance metrics for a backtest or portfolio history."""

    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    win_rate: float
    profit_factor: float
    payoff_ratio: float
    average_trade: float
    median_trade: float
    turnover: float
    number_of_trades: int
    average_holding_period_days: float
    average_gross_exposure: float
    average_net_exposure: float
    market_beta: float | None
    alpha: float | None
    value_at_risk: float
    expected_shortfall: float
    transaction_cost_impact: float


@dataclass(frozen=True, slots=True)
class PerformanceReport:
    """Performance metrics plus derived time-series tables."""

    metrics: PerformanceMetrics
    equity_curve: pd.DataFrame
    drawdowns: pd.DataFrame
    trade_pnls: pd.Series


@dataclass(frozen=True, slots=True)
class TradeStatistics:
    """Trade-level performance statistics."""

    win_rate: float
    profit_factor: float
    payoff_ratio: float
    average_trade: float
    median_trade: float
    turnover: float
    number_of_trades: int
    average_holding_period_days: float


def snapshots_to_frame(snapshots: list[PortfolioSnapshot]) -> pd.DataFrame:
    """Convert portfolio snapshots into a sorted equity curve dataframe."""

    if not snapshots:
        msg = "At least one portfolio snapshot is required."
        raise ValueError(msg)
    rows = [
        {
            "timestamp": normalize_timestamp(snapshot.timestamp),
            "cash": snapshot.cash,
            "equity": snapshot.equity,
            "positions_value": snapshot.positions_value,
            "gross_exposure": snapshot.gross_exposure,
            "net_exposure": snapshot.net_exposure,
            "leverage": snapshot.leverage,
            "realized_pnl": snapshot.realized_pnl,
            "unrealized_pnl": snapshot.unrealized_pnl,
            "total_commission": snapshot.total_commission,
            "total_slippage": snapshot.total_slippage,
            "total_market_impact": snapshot.total_market_impact,
            "position_count": snapshot.position_count,
        }
        for snapshot in snapshots
    ]
    frame = pd.DataFrame(rows).set_index("timestamp").sort_index()
    frame = frame.groupby(level=0).last()
    frame["returns"] = frame["equity"].pct_change(fill_method=None).fillna(0.0)
    return frame


def drawdown_frame(equity_curve: pd.DataFrame) -> pd.DataFrame:
    """Calculate running peak and drawdown series from an equity curve."""

    if "equity" not in equity_curve.columns:
        msg = "equity_curve must include an equity column."
        raise ValueError(msg)
    frame = pd.DataFrame(index=equity_curve.index)
    frame["equity"] = equity_curve["equity"]
    frame["running_peak"] = frame["equity"].cummax()
    frame["drawdown"] = (frame["equity"] / frame["running_peak"]) - 1.0
    durations: list[int] = []
    current_duration = 0
    for value in frame["drawdown"]:
        if value < 0.0:
            current_duration += 1
        else:
            current_duration = 0
        durations.append(current_duration)
    frame["drawdown_duration"] = durations
    return frame


def calculate_performance_metrics(
    *,
    snapshots: list[PortfolioSnapshot],
    transactions: list[TransactionRecord],
    benchmark_returns: pd.Series | None = None,
    annualization_factor: int = 252,
    risk_free_rate: float = 0.0,
    var_confidence: float = 0.95,
) -> PerformanceReport:
    """Calculate scalar metrics and derived tables."""

    equity_curve = snapshots_to_frame(snapshots)
    drawdowns = drawdown_frame(equity_curve)
    returns = equity_curve["returns"]
    initial_equity = float(snapshots[0].equity)
    final_equity = float(snapshots[-1].equity)
    total_return = _safe_divide(final_equity - initial_equity, initial_equity)
    cagr = _calculate_cagr(equity_curve, total_return, annualization_factor)
    annualized_volatility = float(returns.std(ddof=0) * math.sqrt(annualization_factor))
    period_risk_free = risk_free_rate / annualization_factor
    excess_returns = returns - period_risk_free
    sharpe_ratio = _safe_divide(
        float(excess_returns.mean() * annualization_factor),
        annualized_volatility,
    )
    downside_returns = excess_returns[excess_returns < 0.0]
    downside_volatility = float(
        downside_returns.std(ddof=0) * math.sqrt(annualization_factor)
    )
    sortino_ratio = _safe_divide(
        float(excess_returns.mean() * annualization_factor),
        downside_volatility,
    )
    max_drawdown = abs(float(drawdowns["drawdown"].min()))
    calmar_ratio = _safe_divide(cagr, max_drawdown)
    max_drawdown_duration = int(drawdowns["drawdown_duration"].max())
    trade_pnls = realized_trade_pnls(transactions)
    trade_stats = _trade_statistics(transactions, trade_pnls, equity_curve)
    beta, alpha = _market_beta_alpha(
        returns=returns,
        benchmark_returns=benchmark_returns,
        annualization_factor=annualization_factor,
    )
    value_at_risk, expected_shortfall = _historical_var_es(
        returns=returns,
        confidence=var_confidence,
    )
    total_costs = sum(
        transaction.commission + transaction.slippage + transaction.market_impact
        for transaction in transactions
    )

    metrics = PerformanceMetrics(
        total_return=total_return,
        cagr=cagr,
        annualized_volatility=annualized_volatility,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        calmar_ratio=calmar_ratio,
        max_drawdown=max_drawdown,
        max_drawdown_duration=max_drawdown_duration,
        win_rate=trade_stats.win_rate,
        profit_factor=trade_stats.profit_factor,
        payoff_ratio=trade_stats.payoff_ratio,
        average_trade=trade_stats.average_trade,
        median_trade=trade_stats.median_trade,
        turnover=trade_stats.turnover,
        number_of_trades=trade_stats.number_of_trades,
        average_holding_period_days=trade_stats.average_holding_period_days,
        average_gross_exposure=float(equity_curve["gross_exposure"].mean()),
        average_net_exposure=float(equity_curve["net_exposure"].mean()),
        market_beta=beta,
        alpha=alpha,
        value_at_risk=value_at_risk,
        expected_shortfall=expected_shortfall,
        transaction_cost_impact=_safe_divide(total_costs, initial_equity),
    )
    return PerformanceReport(
        metrics=metrics,
        equity_curve=equity_curve,
        drawdowns=drawdowns,
        trade_pnls=trade_pnls,
    )


def realized_trade_pnls(transactions: list[TransactionRecord]) -> pd.Series:
    """Return realized PnL values from closing or reducing transactions."""

    values = [record.realized_pnl for record in transactions if record.realized_pnl != 0.0]
    return pd.Series(values, dtype="float64", name="realized_pnl")


def _calculate_cagr(
    equity_curve: pd.DataFrame,
    total_return: float,
    annualization_factor: int,
) -> float:
    """Calculate CAGR using elapsed calendar time with a period fallback."""

    if total_return <= -1.0:
        return -1.0
    elapsed_days = max(
        (equity_curve.index[-1] - equity_curve.index[0]).total_seconds() / 86_400.0,
        0.0,
    )
    elapsed_years = max(
        elapsed_days / 365.25,
        max(len(equity_curve) - 1, 1) / annualization_factor,
    )
    return float((1.0 + total_return) ** (1.0 / elapsed_years) - 1.0)


def _trade_statistics(
    transactions: list[TransactionRecord],
    trade_pnls: pd.Series,
    equity_curve: pd.DataFrame,
) -> TradeStatistics:
    """Calculate trade-level statistics from transaction records."""

    positive = trade_pnls[trade_pnls > 0.0]
    negative = trade_pnls[trade_pnls < 0.0]
    gross_profit = float(positive.sum())
    gross_loss = abs(float(negative.sum()))
    average_win = float(positive.mean()) if not positive.empty else 0.0
    average_loss = abs(float(negative.mean())) if not negative.empty else 0.0
    average_equity = float(equity_curve["equity"].mean())
    total_notional = sum(transaction.gross_value for transaction in transactions)
    holding_periods = _holding_period_days(transactions)
    return TradeStatistics(
        win_rate=_safe_divide(len(positive), len(trade_pnls)),
        profit_factor=_profit_factor(gross_profit, gross_loss),
        payoff_ratio=_profit_factor(average_win, average_loss),
        average_trade=float(trade_pnls.mean()) if not trade_pnls.empty else 0.0,
        median_trade=float(trade_pnls.median()) if not trade_pnls.empty else 0.0,
        turnover=_safe_divide(total_notional, average_equity),
        number_of_trades=int(len(trade_pnls)),
        average_holding_period_days=(
            float(np.mean(holding_periods)) if holding_periods else 0.0
        ),
    )


def _holding_period_days(transactions: list[TransactionRecord]) -> list[float]:
    """Approximate round-trip holding periods from transaction records."""

    open_times: dict[str, pd.Timestamp] = {}
    previous_quantities: dict[str, float] = {}
    holding_periods: list[float] = []
    for record in transactions:
        previous_quantity = previous_quantities.get(record.symbol, 0.0)
        new_quantity = record.position_quantity_after
        timestamp = normalize_timestamp(record.timestamp)

        if previous_quantity == 0.0 and new_quantity != 0.0:
            open_times[record.symbol] = timestamp
        elif previous_quantity != 0.0 and new_quantity == 0.0:
            opened_at = open_times.pop(record.symbol, timestamp)
            holding_periods.append(_days_between(opened_at, timestamp))
        elif previous_quantity != 0.0 and _sign(previous_quantity) != _sign(new_quantity):
            opened_at = open_times.get(record.symbol, timestamp)
            holding_periods.append(_days_between(opened_at, timestamp))
            open_times[record.symbol] = timestamp

        previous_quantities[record.symbol] = new_quantity
    return holding_periods


def _market_beta_alpha(
    *,
    returns: pd.Series,
    benchmark_returns: pd.Series | None,
    annualization_factor: int,
) -> tuple[float | None, float | None]:
    """Calculate market beta and annualized alpha when benchmark returns exist."""

    if benchmark_returns is None or benchmark_returns.empty:
        return None, None
    benchmark = benchmark_returns.copy()
    benchmark.index = pd.to_datetime(benchmark.index, utc=True)
    aligned = pd.concat(
        [returns.rename("strategy"), benchmark.rename("benchmark")],
        axis=1,
        join="inner",
    ).dropna()
    if len(aligned) < 2 or float(aligned["benchmark"].var(ddof=0)) == 0.0:
        return None, None
    covariance = float(aligned["strategy"].cov(aligned["benchmark"], ddof=0))
    beta = covariance / float(aligned["benchmark"].var(ddof=0))
    alpha = float(
        (aligned["strategy"].mean() - beta * aligned["benchmark"].mean())
        * annualization_factor
    )
    return beta, alpha


def _historical_var_es(returns: pd.Series, confidence: float) -> tuple[float, float]:
    """Calculate historical VaR and Expected Shortfall as positive loss values."""

    if returns.empty:
        return 0.0, 0.0
    losses = -returns.to_numpy(dtype=float)
    value_at_risk = float(np.quantile(losses, confidence))
    tail_losses = losses[losses >= value_at_risk]
    expected_shortfall = float(tail_losses.mean()) if len(tail_losses) else value_at_risk
    return max(value_at_risk, 0.0), max(expected_shortfall, 0.0)


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return numerator / denominator, or 0.0 when denominator is zero."""

    if abs(float(denominator)) <= 1e-12:
        return 0.0
    return float(numerator) / float(denominator)


def _profit_factor(numerator: float, denominator: float) -> float:
    """Return a ratio where positive numerator and zero denominator is infinite."""

    if abs(float(denominator)) <= 1e-12:
        return math.inf if numerator > 0.0 else 0.0
    return float(numerator) / float(denominator)


def _sign(value: float) -> int:
    """Return sign as -1, 0, or 1."""

    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def _days_between(start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Return elapsed days between two timestamps."""

    return max((end - start).total_seconds() / 86_400.0, 0.0)
