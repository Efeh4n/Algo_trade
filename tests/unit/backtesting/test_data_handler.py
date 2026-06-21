"""Tests for historical data handler."""

from __future__ import annotations

import pandas as pd

from quant_platform.backtesting import HistoricalDataHandler
from quant_platform.events import EventQueue, EventType


def make_price_frame() -> pd.DataFrame:
    """Create a normalized price fixture."""

    index = pd.DatetimeIndex(
        ["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
        name="timestamp",
    )
    return pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.5, 101.5],
            "adj_close": [100.5, 101.5],
            "volume": [1000.0, 1100.0],
            "returns": [0.0, 0.01],
        },
        index=index,
    )


def test_historical_data_handler_emits_market_events() -> None:
    """Each update should enqueue market events for available symbols."""

    queue = EventQueue()
    handler = HistoricalDataHandler({"SPY": make_price_frame()}, queue)

    assert handler.update_bars() is True
    event = queue.get()

    assert event is not None
    assert event.event_type is EventType.MARKET
    assert handler.latest_bar("SPY") is event

