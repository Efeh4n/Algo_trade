"""Tests for core events and FIFO queue behavior."""

from __future__ import annotations

import pytest

from quant_platform.events import (
    EventQueue,
    MarketEvent,
    OrderEvent,
    OrderSide,
    OrderType,
    SignalDirection,
    SignalEvent,
)


def test_event_queue_is_fifo() -> None:
    """Events should leave the queue in insertion order."""

    queue = EventQueue()
    signal = SignalEvent(
        timestamp="2024-01-02",
        strategy_name="test",
        symbol="SPY",
        direction=SignalDirection.LONG,
    )
    order = OrderEvent(
        timestamp="2024-01-02",
        symbol="SPY",
        side=OrderSide.BUY,
        quantity=10,
    )

    queue.put(signal)
    queue.put(order)

    assert queue.get() is signal
    assert queue.get() is order
    assert queue.get() is None


def test_order_event_validates_required_prices() -> None:
    """Limit, stop, and stop-limit orders should require their trigger prices."""

    with pytest.raises(ValueError, match="Limit orders require"):
        OrderEvent(
            timestamp="2024-01-02",
            symbol="SPY",
            side=OrderSide.BUY,
            quantity=10,
            order_type=OrderType.LIMIT,
        )

    with pytest.raises(ValueError, match="Stop-limit orders require"):
        OrderEvent(
            timestamp="2024-01-02",
            symbol="SPY",
            side=OrderSide.BUY,
            quantity=10,
            order_type=OrderType.STOP_LIMIT,
            stop_price=101.0,
        )


def test_market_event_validates_price_consistency() -> None:
    """MarketEvent should reject impossible OHLC values."""

    with pytest.raises(ValueError, match="high cannot be below low"):
        MarketEvent(
            timestamp="2024-01-02",
            symbol="SPY",
            open=100.0,
            high=99.0,
            low=101.0,
            close=100.0,
            adj_close=100.0,
            volume=1000,
        )

