"""Tests for performance metric calculations."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from quant_platform.events import FillEvent, MarketEvent, OrderSide
from quant_platform.performance import (
    PerformanceAnalyzer,
    calculate_performance_metrics,
    drawdown_frame,
    snapshots_to_frame,
)
from quant_platform.portfolio import Portfolio


def make_market_event(timestamp: str, close: float) -> MarketEvent:
    """Create a deterministic market event."""

    return MarketEvent(
        timestamp=timestamp,
        symbol="SPY",
        open=close,
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        adj_close=close,
        volume=1000.0,
    )


def make_fill(
    *,
    timestamp: str,
    order_id: str,
    side: OrderSide,
    quantity: float,
    price: float,
) -> FillEvent:
    """Create a deterministic fill event."""

    return FillEvent(
        timestamp=timestamp,
        order_id=order_id,
        symbol="SPY",
        side=side,
        quantity=quantity,
        fill_price=price,
        commission=1.0,
        slippage=0.0,
        market_impact=0.0,
    )


def round_trip_portfolio() -> Portfolio:
    """Create a portfolio with one profitable closed trade."""

    portfolio = Portfolio(initial_cash=10_000.0)
    portfolio.update_market_event(make_market_event("2024-01-02T00:00:00Z", 100.0))
    portfolio.snapshot("2024-01-02T00:00:00Z")
    portfolio.process_fill(
        make_fill(
            timestamp="2024-01-02T00:00:00Z",
            order_id="ord_1",
            side=OrderSide.BUY,
            quantity=10.0,
            price=100.0,
        )
    )
    portfolio.snapshot("2024-01-02T00:00:00Z")
    portfolio.update_market_event(make_market_event("2024-01-03T00:00:00Z", 110.0))
    portfolio.snapshot("2024-01-03T00:00:00Z")
    portfolio.process_fill(
        make_fill(
            timestamp="2024-01-03T00:00:00Z",
            order_id="ord_2",
            side=OrderSide.SELL,
            quantity=10.0,
            price=110.0,
        )
    )
    portfolio.snapshot("2024-01-03T00:00:00Z")
    return portfolio


def test_snapshots_to_frame_keeps_last_duplicate_timestamp() -> None:
    """Duplicate timestamps should keep the latest snapshot."""

    portfolio = round_trip_portfolio()

    frame = snapshots_to_frame(portfolio.snapshots)

    assert len(frame) == 2
    assert frame.iloc[-1]["equity"] == 10_098.0
    assert "returns" in frame.columns


def test_drawdown_frame_calculates_duration() -> None:
    """Drawdown duration should count consecutive underwater periods."""

    index = pd.DatetimeIndex(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-02T00:00:00Z",
            "2024-01-03T00:00:00Z",
        ],
        name="timestamp",
    )
    equity_curve = pd.DataFrame({"equity": [100.0, 90.0, 95.0]}, index=index)

    drawdowns = drawdown_frame(equity_curve)

    assert drawdowns["drawdown"].min() == pytest.approx(-0.10)
    assert drawdowns["drawdown_duration"].max() == 2


def test_calculate_performance_metrics_from_portfolio_records() -> None:
    """Metrics should summarize returns, costs, and closed trade PnL."""

    portfolio = round_trip_portfolio()
    report = calculate_performance_metrics(
        snapshots=portfolio.snapshots,
        transactions=portfolio.transactions,
    )

    assert report.metrics.total_return == pytest.approx(0.0098)
    assert report.metrics.number_of_trades == 1
    assert report.metrics.win_rate == 1.0
    assert math.isinf(report.metrics.profit_factor)
    assert report.metrics.average_trade == 100.0
    assert report.metrics.median_trade == 100.0
    assert report.metrics.transaction_cost_impact == pytest.approx(0.0002)
    assert report.metrics.average_holding_period_days == 1.0
    assert report.trade_pnls.iloc[0] == 100.0


def test_performance_analyzer_handles_benchmark_returns() -> None:
    """Analyzer should calculate market beta and alpha when benchmark returns exist."""

    portfolio = round_trip_portfolio()
    benchmark_returns = pd.Series(
        [0.0, 0.005],
        index=pd.DatetimeIndex(
            ["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
            name="timestamp",
        ),
        name="benchmark",
    )

    report = PerformanceAnalyzer().analyze_portfolio(
        portfolio,
        benchmark_returns=benchmark_returns,
    )

    assert report.metrics.market_beta is not None
    assert report.metrics.alpha is not None
