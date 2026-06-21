"""Portfolio accounting for fills, positions, cash, and exposures."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from quant_platform.events.types import FillEvent, MarketEvent, OrderSide, normalize_timestamp
from quant_platform.portfolio.models import PortfolioSnapshot, Position, TransactionRecord


class Portfolio:
    """Average-cost portfolio accounting for long and short positions."""

    def __init__(self, initial_cash: float, *, base_currency: str = "USD") -> None:
        if initial_cash <= 0.0:
            msg = "initial_cash must be positive."
            raise ValueError(msg)
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.base_currency = base_currency
        self.positions: dict[str, Position] = {}
        self.latest_prices: dict[str, float] = {}
        self.transactions: list[TransactionRecord] = []
        self.snapshots: list[PortfolioSnapshot] = []

    def update_market_event(self, event: MarketEvent) -> None:
        """Update the latest mark price from a market event."""

        self.latest_prices[event.symbol] = event.close

    def update_market_events(self, events: Iterable[MarketEvent]) -> None:
        """Update latest mark prices from multiple market events."""

        for event in events:
            self.update_market_event(event)

    def process_fill(self, fill: FillEvent) -> TransactionRecord:
        """Apply a fill to cash and positions, returning a transaction record."""

        position = self.positions.setdefault(fill.symbol, Position(symbol=fill.symbol))
        self._apply_cash_movement(fill)
        realized = position.apply_fill(fill)
        if fill.symbol not in self.latest_prices:
            self.latest_prices[fill.symbol] = fill.fill_price
        record = TransactionRecord.from_fill(
            fill,
            realized_pnl=realized,
            cash_after=self.cash,
            position_quantity_after=position.quantity,
        )
        self.transactions.append(record)
        return record

    def snapshot(
        self,
        timestamp: pd.Timestamp | str,
        *,
        append: bool = True,
    ) -> PortfolioSnapshot:
        """Create a point-in-time portfolio snapshot."""

        normalized_timestamp = normalize_timestamp(timestamp)
        positions_value = self.positions_value()
        gross_exposure = self.gross_exposure()
        net_exposure = self.net_exposure()
        equity = self.equity()
        snapshot = PortfolioSnapshot(
            timestamp=normalized_timestamp,
            cash=self.cash,
            equity=equity,
            positions_value=positions_value,
            gross_exposure=gross_exposure,
            net_exposure=net_exposure,
            leverage=0.0 if equity <= 0.0 else gross_exposure / equity,
            realized_pnl=self.realized_pnl(),
            unrealized_pnl=self.unrealized_pnl(),
            total_commission=self.total_commission(),
            total_slippage=self.total_slippage(),
            total_market_impact=self.total_market_impact(),
            position_count=self.open_position_count(),
            metadata={"initial_cash": self.initial_cash},
        )
        if append:
            self.snapshots.append(snapshot)
        return snapshot

    def equity(self) -> float:
        """Return cash plus signed market value of open positions."""

        return self.cash + self.positions_value()

    def positions_value(self) -> float:
        """Return signed value of all open positions."""

        return sum(
            position.market_value(self._mark_price(position))
            for position in self.positions.values()
            if not position.is_flat
        )

    def gross_exposure(self) -> float:
        """Return absolute market exposure."""

        return sum(
            position.gross_market_value(self._mark_price(position))
            for position in self.positions.values()
            if not position.is_flat
        )

    def net_exposure(self) -> float:
        """Return signed market exposure."""

        return self.positions_value()

    def realized_pnl(self) -> float:
        """Return gross realized PnL from position reductions."""

        return sum(position.realized_pnl for position in self.positions.values())

    def unrealized_pnl(self) -> float:
        """Return gross unrealized PnL from open positions."""

        return sum(
            position.unrealized_pnl(self._mark_price(position))
            for position in self.positions.values()
            if not position.is_flat
        )

    def total_commission(self) -> float:
        """Return total explicit commissions paid."""

        return sum(position.total_commission for position in self.positions.values())

    def total_slippage(self) -> float:
        """Return total recorded slippage cost."""

        return sum(position.total_slippage for position in self.positions.values())

    def total_market_impact(self) -> float:
        """Return total recorded market-impact cost."""

        return sum(position.total_market_impact for position in self.positions.values())

    def open_position_count(self) -> int:
        """Return the number of non-flat positions."""

        return sum(1 for position in self.positions.values() if not position.is_flat)

    def position(self, symbol: str) -> Position | None:
        """Return a position by symbol if it exists."""

        return self.positions.get(symbol.upper())

    def _apply_cash_movement(self, fill: FillEvent) -> None:
        """Update cash for trade proceeds and explicit commission."""

        if fill.side is OrderSide.BUY:
            self.cash -= fill.gross_value + fill.commission
        else:
            self.cash += fill.gross_value - fill.commission

    def _mark_price(self, position: Position) -> float:
        """Return latest mark price or fall back to average cost."""

        return self.latest_prices.get(position.symbol, position.avg_price)

