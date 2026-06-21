"""Run a deterministic smoke backtest for the event-driven engine."""

from __future__ import annotations

import argparse

import pandas as pd

from quant_platform.backtesting import BacktestEngine, HistoricalDataHandler
from quant_platform.events import EventQueue, MarketEvent, OrderEvent, OrderSide
from quant_platform.execution import SimulatedExecutionHandler, TransactionCostModel
from quant_platform.performance import PerformanceAnalyzer
from quant_platform.portfolio import Portfolio


class BuyFirstBarSmokeStrategy:
    """Submit one market order to verify event flow and next-bar execution."""

    name = "buy_first_bar_smoke"

    def __init__(self, quantity: float) -> None:
        self.quantity = quantity
        self.submitted = False

    def on_market_event(self, event: MarketEvent, queue: EventQueue) -> None:
        """Submit one order on the first observed bar."""

        if self.submitted:
            return
        self.submitted = True
        queue.put(
            OrderEvent(
                timestamp=event.timestamp,
                symbol=event.symbol,
                side=OrderSide.BUY,
                quantity=self.quantity,
                strategy_name=self.name,
            )
        )


def make_synthetic_price_frame() -> pd.DataFrame:
    """Create a small normalized OHLCV fixture for local smoke runs."""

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
    """Return a cost model with no explicit or implicit costs."""

    return TransactionCostModel(
        commission_per_share=0.0,
        minimum_commission=0.0,
        bid_ask_spread_bps=0.0,
        slippage_bps=0.0,
        market_impact_coefficient=0.0,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the smoke backtest parser."""

    parser = argparse.ArgumentParser(description="Run event-engine smoke backtest.")
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--quantity", type=float, default=10.0)
    return parser


def main() -> int:
    """Run the smoke backtest and print event counts."""

    args = build_parser().parse_args()
    queue = EventQueue()
    data_handler = HistoricalDataHandler(
        {args.symbol.upper(): make_synthetic_price_frame()},
        queue,
    )
    execution = SimulatedExecutionHandler(
        queue,
        cost_model=zero_cost_model(),
        allow_same_bar_execution=False,
    )
    portfolio = Portfolio(initial_cash=100_000.0)
    engine = BacktestEngine(
        data_handler=data_handler,
        event_queue=queue,
        execution_handler=execution,
        strategies=[BuyFirstBarSmokeStrategy(args.quantity)],
        portfolio=portfolio,
    )
    result = engine.run()
    first_fill = result.fill_events[0] if result.fill_events else None
    final_snapshot = result.portfolio_snapshots[-1] if result.portfolio_snapshots else None
    report = PerformanceAnalyzer().analyze_backtest(result)
    print("Backtest smoke run complete")
    print(f"Market events: {len(result.market_events)}")
    print(f"Order events: {len(result.order_events)}")
    print(f"Fill events: {len(result.fill_events)}")
    if first_fill is not None:
        print(
            "First fill: "
            f"{first_fill.side.value} {first_fill.quantity:g} "
            f"{first_fill.symbol} @ {first_fill.fill_price:.2f} "
            f"on {first_fill.timestamp.date()}"
        )
    if final_snapshot is not None:
        print(f"Final cash: {final_snapshot.cash:.2f}")
        print(f"Final equity: {final_snapshot.equity:.2f}")
    print(f"Total return: {report.metrics.total_return:.4%}")
    print(f"Max drawdown: {report.metrics.max_drawdown:.4%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
