"""Tests for risk manager order checks and kill-switch state."""

from __future__ import annotations

import pandas as pd

from quant_platform.config.loader import load_config
from quant_platform.events import MarketEvent, OrderEvent, OrderSide
from quant_platform.portfolio import Portfolio, PortfolioSnapshot
from quant_platform.risk import RiskManager


def make_market_event(symbol: str = "SPY", close: float = 100.0) -> MarketEvent:
    """Create a deterministic market event for marking a portfolio."""

    return MarketEvent(
        timestamp="2024-01-02T00:00:00Z",
        symbol=symbol,
        open=close,
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        adj_close=close,
        volume=1000.0,
    )


def make_snapshot(timestamp: str, equity: float) -> PortfolioSnapshot:
    """Create a minimal risk snapshot."""

    return PortfolioSnapshot(
        timestamp=pd.Timestamp(timestamp),
        cash=equity,
        equity=equity,
        positions_value=0.0,
        gross_exposure=0.0,
        net_exposure=0.0,
        leverage=0.0,
        realized_pnl=0.0,
        unrealized_pnl=0.0,
        total_commission=0.0,
        total_slippage=0.0,
        total_market_impact=0.0,
        position_count=0,
    )


def test_risk_manager_approves_small_order() -> None:
    """A modest order with a current mark should pass configured limits."""

    config = load_config()
    portfolio = Portfolio(initial_cash=100_000.0)
    portfolio.update_market_event(make_market_event())
    manager = RiskManager(config.risk, portfolio)
    order = OrderEvent(
        timestamp="2024-01-02T00:00:00Z",
        symbol="SPY",
        side=OrderSide.BUY,
        quantity=100.0,
    )

    decision = manager.evaluate_order(order)

    assert decision.approved is True
    assert decision.code == "APPROVED"


def test_risk_manager_rejects_missing_mark_price() -> None:
    """A market order needs a current mark for risk simulation."""

    config = load_config()
    portfolio = Portfolio(initial_cash=100_000.0)
    manager = RiskManager(config.risk, portfolio)
    order = OrderEvent(
        timestamp="2024-01-02T00:00:00Z",
        symbol="SPY",
        side=OrderSide.BUY,
        quantity=100.0,
    )

    decision = manager.evaluate_order(order)

    assert decision.approved is False
    assert decision.code == "MISSING_MARK_PRICE"
    assert len(decision.risk_events) == 1


def test_risk_manager_rejects_net_exposure_breach() -> None:
    """An oversized directional order should breach net exposure."""

    config = load_config()
    portfolio = Portfolio(initial_cash=100_000.0)
    portfolio.update_market_event(make_market_event())
    manager = RiskManager(config.risk, portfolio)
    order = OrderEvent(
        timestamp="2024-01-02T00:00:00Z",
        symbol="SPY",
        side=OrderSide.BUY,
        quantity=200.0,
    )

    decision = manager.evaluate_order(order)

    assert decision.approved is False
    assert decision.code == "MAX_NET_EXPOSURE"


def test_risk_manager_activates_kill_switch_on_drawdown() -> None:
    """A drawdown breach should activate the kill switch and block new orders."""

    config = load_config()
    portfolio = Portfolio(initial_cash=100_000.0)
    portfolio.update_market_event(make_market_event())
    manager = RiskManager(config.risk, portfolio)

    assert manager.update_snapshot(make_snapshot("2024-01-02T00:00:00Z", 100_000.0)) == ()
    events = manager.update_snapshot(make_snapshot("2024-01-03T00:00:00Z", 84_000.0))

    assert len(events) == 1
    assert events[0].code == "MAX_DRAWDOWN_BREACH"
    assert manager.state.kill_switch_active is True

    decision = manager.evaluate_order(
        OrderEvent(
            timestamp="2024-01-03T00:00:00Z",
            symbol="SPY",
            side=OrderSide.BUY,
            quantity=10.0,
        )
    )

    assert decision.approved is False
    assert decision.code == "KILL_SWITCH_ACTIVE"

