"""Synchronous event-driven backtest engine skeleton."""

from __future__ import annotations

from dataclasses import dataclass, field

from quant_platform.backtesting.data_handler import HistoricalDataHandler
from quant_platform.backtesting.interfaces import SignalHandler, Strategy
from quant_platform.events.queue import EventQueue
from quant_platform.events.types import (
    Event,
    FillEvent,
    MarketEvent,
    OrderEvent,
    RiskEvent,
    SignalEvent,
)
from quant_platform.execution.simulator import ExecutionHandler
from quant_platform.portfolio import Portfolio, PortfolioSnapshot, TransactionRecord
from quant_platform.risk import RiskManager


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Events collected during an event-driven backtest run."""

    market_events: list[MarketEvent] = field(default_factory=list)
    signal_events: list[SignalEvent] = field(default_factory=list)
    order_events: list[OrderEvent] = field(default_factory=list)
    fill_events: list[FillEvent] = field(default_factory=list)
    risk_events: list[RiskEvent] = field(default_factory=list)
    portfolio_snapshots: list[PortfolioSnapshot] = field(default_factory=list)
    transaction_records: list[TransactionRecord] = field(default_factory=list)

    @property
    def event_count(self) -> int:
        """Return the total number of collected events."""

        return (
            len(self.market_events)
            + len(self.signal_events)
            + len(self.order_events)
            + len(self.fill_events)
            + len(self.risk_events)
        )


class BacktestEngine:
    """Coordinate market data, strategy logic, execution, and event collection."""

    def __init__(
        self,
        *,
        data_handler: HistoricalDataHandler,
        event_queue: EventQueue,
        execution_handler: ExecutionHandler,
        strategies: list[Strategy] | tuple[Strategy, ...],
        signal_handler: SignalHandler | None = None,
        portfolio: Portfolio | None = None,
        risk_manager: RiskManager | None = None,
    ) -> None:
        self.data_handler = data_handler
        self.event_queue = event_queue
        self.execution_handler = execution_handler
        self.strategies = tuple(strategies)
        self.signal_handler = signal_handler
        self.portfolio = portfolio
        self.risk_manager = risk_manager
        self.result = BacktestResult()

    def run(self) -> BacktestResult:
        """Run the event loop until historical data is exhausted."""

        while self.data_handler.continue_backtest:
            self.data_handler.update_bars()
            self._process_event_queue()
        self._process_event_queue()
        return self.result

    def _process_event_queue(self) -> None:
        """Process all events currently waiting in FIFO order."""

        while not self.event_queue.empty():
            event = self.event_queue.get()
            if event is None:
                return
            self._dispatch_event(event)

    def _dispatch_event(self, event: Event) -> None:
        """Route one event to the appropriate component."""

        if isinstance(event, MarketEvent):
            self.result.market_events.append(event)
            if self.portfolio is not None:
                self.portfolio.update_market_event(event)
                snapshot = self.portfolio.snapshot(event.timestamp)
                self.result.portfolio_snapshots.append(snapshot)
                self._queue_risk_events(snapshot)
            self.execution_handler.process_market_event(event)
            for strategy in self.strategies:
                strategy.on_market_event(event, self.event_queue)
            return

        if isinstance(event, SignalEvent):
            self.result.signal_events.append(event)
            if self.signal_handler is not None:
                self.signal_handler.on_signal_event(event, self.event_queue)
            return

        if isinstance(event, OrderEvent):
            self.result.order_events.append(event)
            if self.risk_manager is not None:
                decision = self.risk_manager.evaluate_order(event)
                if not decision.approved:
                    for risk_event in decision.risk_events:
                        self.event_queue.put(risk_event)
                    return
            self.execution_handler.submit_order(event)
            return

        if isinstance(event, FillEvent):
            self.result.fill_events.append(event)
            if self.portfolio is not None:
                transaction = self.portfolio.process_fill(event)
                self.result.transaction_records.append(transaction)
                snapshot = self.portfolio.snapshot(event.timestamp)
                self.result.portfolio_snapshots.append(snapshot)
                self._queue_risk_events(snapshot)
            return

        if isinstance(event, RiskEvent):
            self.result.risk_events.append(event)

    def _queue_risk_events(self, snapshot: PortfolioSnapshot) -> None:
        """Update risk state from a snapshot and enqueue emitted events."""

        if self.risk_manager is None:
            return
        for risk_event in self.risk_manager.update_snapshot(snapshot):
            self.event_queue.put(risk_event)
