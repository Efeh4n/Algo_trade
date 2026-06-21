"""Tests for portfolio integration in the backtest engine."""

from __future__ import annotations

import pandas as pd

from quant_platform.backtesting import BacktestEngine, HistoricalDataHandler
from quant_platform.events import EventQueue, MarketEvent, OrderEvent, OrderSide
from quant_platform.execution import SimulatedExecutionHandler, TransactionCostModel
from quant_platform.portfolio import Portfolio


class BuyOnceStrategy:
    """Submit one market buy order on the first market event."""

    name = "buy_once"

    def __init__(self) -> None:
        self.sent = False

    def on_market_event(self, event: MarketEvent, queue: EventQueue) -> None:
        if self.sent:
            return
        self.sent = True
        queue.put(
            OrderEvent(
                timestamp=event.timestamp,
                symbol=event.symbol,
                side=OrderSide.BUY,
                quantity=10.0,
                strategy_name=self.name,
            )
        )


def price_frame() -> pd.DataFrame:
    """Create normalized price data for the integration test."""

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


def zero_cost_model() -> TransactionCostModel:
    """Return a zero-cost execution model."""

    return TransactionCostModel(
        commission_per_share=0.0,
        minimum_commission=0.0,
        bid_ask_spread_bps=0.0,
        slippage_bps=0.0,
        market_impact_coefficient=0.0,
    )


def test_backtest_engine_updates_portfolio_from_fills() -> None:
    """Engine should route fill events into portfolio accounting."""

    queue = EventQueue()
    portfolio = Portfolio(initial_cash=100_000.0)
    engine = BacktestEngine(
        data_handler=HistoricalDataHandler({"SPY": price_frame()}, queue),
        event_queue=queue,
        execution_handler=SimulatedExecutionHandler(
            queue,
            cost_model=zero_cost_model(),
            allow_same_bar_execution=False,
        ),
        strategies=[BuyOnceStrategy()],
        portfolio=portfolio,
    )

    result = engine.run()

    position = portfolio.position("SPY")
    assert position is not None
    assert position.quantity == 10.0
    assert position.avg_price == 101.0
    assert len(portfolio.transactions) == 1
    assert result.fill_events[0].timestamp > result.order_events[0].timestamp
    assert result.portfolio_snapshots[-1].equity == 100_015.0

