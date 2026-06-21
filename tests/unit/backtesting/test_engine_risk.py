"""Tests for risk manager integration in the backtest engine."""

from __future__ import annotations

import pandas as pd

from quant_platform.backtesting import BacktestEngine, HistoricalDataHandler
from quant_platform.config.loader import load_config
from quant_platform.events import EventQueue, MarketEvent, OrderEvent, OrderSide
from quant_platform.execution import SimulatedExecutionHandler, TransactionCostModel
from quant_platform.portfolio import Portfolio
from quant_platform.risk import RiskManager


class OversizedOrderStrategy:
    """Submit an order that should breach configured net exposure."""

    name = "oversized_order"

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
                quantity=500.0,
                strategy_name=self.name,
            )
        )


def price_frame() -> pd.DataFrame:
    """Create normalized price data for risk integration tests."""

    index = pd.DatetimeIndex(
        [
            "2024-01-02T00:00:00Z",
            "2024-01-03T00:00:00Z",
        ],
        name="timestamp",
    )
    return pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.0, 101.0],
            "adj_close": [100.0, 101.0],
            "volume": [1000.0, 1000.0],
            "returns": [0.0, 0.01],
        },
        index=index,
    )


def zero_cost_model() -> TransactionCostModel:
    """Return a zero-cost transaction model."""

    return TransactionCostModel(
        commission_per_share=0.0,
        minimum_commission=0.0,
        bid_ask_spread_bps=0.0,
        slippage_bps=0.0,
        market_impact_coefficient=0.0,
    )


def test_backtest_engine_blocks_order_rejected_by_risk() -> None:
    """Risk-rejected orders should not reach the execution handler."""

    config = load_config()
    queue = EventQueue()
    portfolio = Portfolio(initial_cash=100_000.0)
    risk_manager = RiskManager(config.risk, portfolio)
    execution = SimulatedExecutionHandler(queue, cost_model=zero_cost_model())
    engine = BacktestEngine(
        data_handler=HistoricalDataHandler({"SPY": price_frame()}, queue),
        event_queue=queue,
        execution_handler=execution,
        strategies=[OversizedOrderStrategy()],
        portfolio=portfolio,
        risk_manager=risk_manager,
    )

    result = engine.run()

    assert len(result.order_events) == 1
    assert result.fill_events == []
    assert len(result.risk_events) == 1
    assert result.risk_events[0].code == "MAX_NET_EXPOSURE"
    assert execution.pending_orders == {}

