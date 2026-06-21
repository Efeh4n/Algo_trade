"""Tests for event-driven backtest engine dispatch."""

from __future__ import annotations

import pandas as pd

from quant_platform.backtesting import BacktestEngine, HistoricalDataHandler
from quant_platform.events import EventQueue, MarketEvent, OrderEvent, OrderSide
from quant_platform.execution import SimulatedExecutionHandler, TransactionCostModel


class BuyFirstBarStrategy:
    """Submit a single market order on the first observed market event."""

    name = "buy_first_bar"

    def __init__(self) -> None:
        self.submitted = False

    def on_market_event(self, event: MarketEvent, queue: EventQueue) -> None:
        if self.submitted:
            return
        self.submitted = True
        queue.put(
            OrderEvent(
                timestamp=event.timestamp,
                symbol=event.symbol,
                side=OrderSide.BUY,
                quantity=10,
                strategy_name=self.name,
            )
        )


def make_price_frame() -> pd.DataFrame:
    """Create a three-bar normalized price fixture."""

    index = pd.DatetimeIndex(
        [
            "2024-01-02T00:00:00Z",
            "2024-01-03T00:00:00Z",
            "2024-01-04T00:00:00Z",
        ],
        name="timestamp",
    )
    return pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "adj_close": [100.5, 101.5, 102.5],
            "volume": [1000.0, 1000.0, 1000.0],
            "returns": [0.0, 0.01, 0.01],
        },
        index=index,
    )


def test_backtest_engine_prevents_same_bar_execution() -> None:
    """Orders created from one market event should fill on the next bar."""

    queue = EventQueue()
    data_handler = HistoricalDataHandler({"SPY": make_price_frame()}, queue)
    execution = SimulatedExecutionHandler(
        queue,
        cost_model=TransactionCostModel(
            commission_per_share=0.0,
            minimum_commission=0.0,
            bid_ask_spread_bps=0.0,
            slippage_bps=0.0,
            market_impact_coefficient=0.0,
        ),
        allow_same_bar_execution=False,
    )
    engine = BacktestEngine(
        data_handler=data_handler,
        event_queue=queue,
        execution_handler=execution,
        strategies=[BuyFirstBarStrategy()],
    )

    result = engine.run()

    assert len(result.market_events) == 3
    assert len(result.order_events) == 1
    assert len(result.fill_events) == 1
    assert result.fill_events[0].timestamp > result.order_events[0].timestamp
    assert result.fill_events[0].fill_price == 101.0

