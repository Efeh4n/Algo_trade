"""Portfolio accounting domain models."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from quant_platform.events.types import FillEvent, OrderSide, normalize_timestamp


@dataclass(slots=True)
class Position:
    """Signed position with average-cost PnL accounting."""

    symbol: str
    quantity: float = 0.0
    avg_price: float = 0.0
    realized_pnl: float = 0.0
    total_commission: float = 0.0
    total_slippage: float = 0.0
    total_market_impact: float = 0.0

    def apply_fill(self, fill: FillEvent) -> float:
        """Apply a fill and return gross realized PnL from closed quantity."""

        if fill.symbol != self.symbol:
            msg = f"Fill symbol {fill.symbol} does not match position {self.symbol}."
            raise ValueError(msg)

        old_quantity = self.quantity
        signed_quantity = fill.signed_quantity
        realized = 0.0

        if old_quantity == 0.0 or _same_direction(old_quantity, signed_quantity):
            self._increase_position(signed_quantity, fill.fill_price)
        else:
            realized = self._reduce_or_reverse_position(signed_quantity, fill.fill_price)

        self.realized_pnl += realized
        self.total_commission += fill.commission
        self.total_slippage += fill.slippage
        self.total_market_impact += fill.market_impact
        return realized

    @property
    def is_flat(self) -> bool:
        """Return True when no quantity is open."""

        return self.quantity == 0.0

    @property
    def is_long(self) -> bool:
        """Return True when the position is net long."""

        return self.quantity > 0.0

    @property
    def is_short(self) -> bool:
        """Return True when the position is net short."""

        return self.quantity < 0.0

    def market_value(self, mark_price: float) -> float:
        """Return signed market value at the supplied mark price."""

        return self.quantity * mark_price

    def gross_market_value(self, mark_price: float) -> float:
        """Return absolute market value at the supplied mark price."""

        return abs(self.market_value(mark_price))

    def unrealized_pnl(self, mark_price: float) -> float:
        """Return gross unrealized PnL at the supplied mark price."""

        if self.quantity > 0.0:
            return (mark_price - self.avg_price) * self.quantity
        if self.quantity < 0.0:
            return (self.avg_price - mark_price) * abs(self.quantity)
        return 0.0

    def _increase_position(self, signed_quantity: float, fill_price: float) -> None:
        """Increase an existing same-direction position."""

        new_quantity = self.quantity + signed_quantity
        if new_quantity == 0.0:
            self.quantity = 0.0
            self.avg_price = 0.0
            return
        current_notional = abs(self.quantity) * self.avg_price
        fill_notional = abs(signed_quantity) * fill_price
        self.quantity = new_quantity
        self.avg_price = (current_notional + fill_notional) / abs(new_quantity)

    def _reduce_or_reverse_position(
        self,
        signed_quantity: float,
        fill_price: float,
    ) -> float:
        """Reduce or reverse a position and return gross realized PnL."""

        old_quantity = self.quantity
        closing_quantity = min(abs(old_quantity), abs(signed_quantity))
        if old_quantity > 0.0:
            realized = (fill_price - self.avg_price) * closing_quantity
        else:
            realized = (self.avg_price - fill_price) * closing_quantity

        new_quantity = old_quantity + signed_quantity
        if new_quantity == 0.0:
            self.quantity = 0.0
            self.avg_price = 0.0
        elif _same_direction(old_quantity, new_quantity):
            self.quantity = new_quantity
        else:
            self.quantity = new_quantity
            self.avg_price = fill_price
        return realized


@dataclass(frozen=True, slots=True)
class TransactionRecord:
    """Auditable accounting record created from a fill."""

    timestamp: pd.Timestamp
    fill_id: str
    order_id: str
    symbol: str
    side: OrderSide
    quantity: float
    fill_price: float
    gross_value: float
    commission: float
    slippage: float
    market_impact: float
    realized_pnl: float
    cash_after: float
    position_quantity_after: float

    @classmethod
    def from_fill(
        cls,
        fill: FillEvent,
        *,
        realized_pnl: float,
        cash_after: float,
        position_quantity_after: float,
    ) -> TransactionRecord:
        """Build a transaction record from a fill and accounting state."""

        return cls(
            timestamp=normalize_timestamp(fill.timestamp),
            fill_id=fill.fill_id,
            order_id=fill.order_id,
            symbol=fill.symbol,
            side=fill.side,
            quantity=fill.quantity,
            fill_price=fill.fill_price,
            gross_value=fill.gross_value,
            commission=fill.commission,
            slippage=fill.slippage,
            market_impact=fill.market_impact,
            realized_pnl=realized_pnl,
            cash_after=cash_after,
            position_quantity_after=position_quantity_after,
        )


@dataclass(frozen=True, slots=True)
class PortfolioSnapshot:
    """Point-in-time view of portfolio state."""

    timestamp: pd.Timestamp
    cash: float
    equity: float
    positions_value: float
    gross_exposure: float
    net_exposure: float
    leverage: float
    realized_pnl: float
    unrealized_pnl: float
    total_commission: float
    total_slippage: float
    total_market_impact: float
    position_count: int
    metadata: dict[str, float] = field(default_factory=dict)


def _same_direction(left: float, right: float) -> bool:
    """Return True when two signed quantities have the same direction."""

    return (left > 0.0 and right > 0.0) or (left < 0.0 and right < 0.0)

