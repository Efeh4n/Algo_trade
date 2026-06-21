"""Tests for simulated execution behavior."""

from __future__ import annotations

from quant_platform.events import EventQueue, MarketEvent, OrderEvent, OrderSide, OrderType
from quant_platform.execution import SimulatedExecutionHandler, TransactionCostModel


def make_bar(
    timestamp: str,
    *,
    open_price: float = 100.0,
    high: float = 101.0,
    low: float = 99.0,
    close: float = 100.5,
    volume: float = 1000.0,
) -> MarketEvent:
    """Create a deterministic market event."""

    return MarketEvent(
        timestamp=timestamp,
        symbol="SPY",
        open=open_price,
        high=high,
        low=low,
        close=close,
        adj_close=close,
        volume=volume,
    )


def zero_cost_model() -> TransactionCostModel:
    """Return a cost model that leaves prices unchanged except zero commission."""

    return TransactionCostModel(
        commission_per_share=0.0,
        minimum_commission=0.0,
        bid_ask_spread_bps=0.0,
        slippage_bps=0.0,
        market_impact_coefficient=0.0,
    )


def test_market_order_executes_no_earlier_than_next_bar() -> None:
    """Market orders submitted on a bar should not fill on that same bar."""

    queue = EventQueue()
    execution = SimulatedExecutionHandler(
        queue,
        cost_model=zero_cost_model(),
        allow_same_bar_execution=False,
    )
    order = OrderEvent(
        timestamp="2024-01-02",
        symbol="SPY",
        side=OrderSide.BUY,
        quantity=10,
    )

    execution.submit_order(order)
    same_bar_fills = execution.process_market_event(make_bar("2024-01-02"))
    next_bar_fills = execution.process_market_event(make_bar("2024-01-03", open_price=101.0))

    assert same_bar_fills == []
    assert len(next_bar_fills) == 1
    assert next_bar_fills[0].fill_price == 101.0


def test_partial_fill_respects_volume_limit() -> None:
    """Large orders should fill gradually when partial fills are enabled."""

    queue = EventQueue()
    execution = SimulatedExecutionHandler(
        queue,
        cost_model=zero_cost_model(),
        volume_limit=0.10,
        allow_partial_fills=True,
    )
    order = OrderEvent(
        timestamp="2024-01-02",
        symbol="SPY",
        side=OrderSide.BUY,
        quantity=150,
    )

    execution.submit_order(order)
    fills = execution.process_market_event(make_bar("2024-01-03", volume=1000.0))

    assert len(fills) == 1
    assert fills[0].quantity == 100.0
    assert fills[0].remaining_quantity == 50.0
    assert fills[0].liquidity_flag == "partial"
    assert order.order_id in execution.pending_orders


def test_limit_and_stop_orders_fill_when_bar_crosses_price() -> None:
    """Limit and stop orders should use OHLC ranges to decide fills."""

    queue = EventQueue()
    execution = SimulatedExecutionHandler(queue, cost_model=zero_cost_model())
    limit_order = OrderEvent(
        timestamp="2024-01-02",
        symbol="SPY",
        side=OrderSide.BUY,
        quantity=10,
        order_type=OrderType.LIMIT,
        limit_price=99.5,
    )
    stop_order = OrderEvent(
        timestamp="2024-01-02",
        symbol="SPY",
        side=OrderSide.SELL,
        quantity=5,
        order_type=OrderType.STOP,
        stop_price=98.5,
    )

    execution.submit_order(limit_order)
    execution.submit_order(stop_order)
    fills = execution.process_market_event(
        make_bar("2024-01-03", open_price=100.0, high=101.0, low=98.0)
    )

    assert len(fills) == 2
    assert {fill.order_id for fill in fills} == {
        limit_order.order_id,
        stop_order.order_id,
    }

