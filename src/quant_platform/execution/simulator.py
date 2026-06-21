"""Simulated execution handler for event-driven backtests."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from quant_platform.events.queue import EventQueue
from quant_platform.events.types import (
    FillEvent,
    MarketEvent,
    OrderEvent,
    OrderSide,
    OrderStatus,
    OrderType,
)
from quant_platform.execution.costs import TransactionCostModel


@dataclass(slots=True)
class PendingOrder:
    """Mutable execution state for an accepted order."""

    order: OrderEvent
    remaining_quantity: float
    status: OrderStatus = OrderStatus.SUBMITTED
    stop_triggered: bool = False


class ExecutionHandler(ABC):
    """Interface for components that turn orders into fills."""

    @abstractmethod
    def submit_order(self, order: OrderEvent) -> None:
        """Accept an order for future execution."""

    @abstractmethod
    def process_market_event(self, event: MarketEvent) -> list[FillEvent]:
        """Process a bar and emit any fills caused by pending orders."""


class SimulatedExecutionHandler(ExecutionHandler):
    """Execution simulator supporting market, limit, stop, and stop-limit orders."""

    def __init__(
        self,
        event_queue: EventQueue,
        *,
        cost_model: TransactionCostModel | None = None,
        volume_limit: float = 0.10,
        allow_partial_fills: bool = True,
        allow_same_bar_execution: bool = False,
    ) -> None:
        if not 0.0 < volume_limit <= 1.0:
            msg = "volume_limit must be in the interval (0, 1]."
            raise ValueError(msg)
        self.event_queue = event_queue
        self.cost_model = cost_model or TransactionCostModel()
        self.volume_limit = volume_limit
        self.allow_partial_fills = allow_partial_fills
        self.allow_same_bar_execution = allow_same_bar_execution
        self.pending_orders: dict[str, PendingOrder] = {}
        self.all_orders: dict[str, OrderEvent] = {}

    def submit_order(self, order: OrderEvent) -> None:
        """Submit an order unless the id has already been seen."""

        if order.order_id in self.all_orders:
            return
        self.all_orders[order.order_id] = order
        self.pending_orders[order.order_id] = PendingOrder(
            order=order,
            remaining_quantity=order.quantity,
        )

    def process_market_event(self, event: MarketEvent) -> list[FillEvent]:
        """Evaluate pending orders against the latest market bar."""

        fills: list[FillEvent] = []
        for order_id, pending in list(self.pending_orders.items()):
            order = pending.order
            if order.symbol != event.symbol:
                continue
            if not self.allow_same_bar_execution and event.timestamp <= order.timestamp:
                continue
            base_price = self._determine_base_fill_price(pending, event)
            if base_price is None:
                continue
            quantity = self._fillable_quantity(pending, event)
            if quantity <= 0.0:
                continue

            remaining = max(pending.remaining_quantity - quantity, 0.0)
            costs = self.cost_model.calculate(
                side=order.side,
                base_price=base_price,
                quantity=quantity,
                bar_volume=event.volume,
            )
            fill = FillEvent(
                timestamp=event.timestamp,
                order_id=order.order_id,
                symbol=order.symbol,
                side=order.side,
                quantity=quantity,
                fill_price=costs.execution_price,
                commission=costs.commission,
                slippage=costs.slippage,
                market_impact=costs.market_impact,
                remaining_quantity=remaining,
                liquidity_flag="partial" if remaining > 0.0 else "full",
                metadata={"order_type": order.order_type.value},
            )
            fills.append(fill)
            self.event_queue.put(fill)

            if remaining <= 0.0:
                del self.pending_orders[order_id]
            else:
                pending.remaining_quantity = remaining
                pending.status = OrderStatus.PARTIALLY_FILLED
        return fills

    def _fillable_quantity(self, pending: PendingOrder, event: MarketEvent) -> float:
        """Calculate quantity available on this bar."""

        if event.volume <= 0.0:
            return 0.0
        available_volume = event.volume * self.volume_limit
        if self.allow_partial_fills:
            return min(pending.remaining_quantity, available_volume)
        if pending.remaining_quantity <= available_volume:
            return pending.remaining_quantity
        return 0.0

    def _determine_base_fill_price(
        self,
        pending: PendingOrder,
        event: MarketEvent,
    ) -> float | None:
        """Return the pre-cost fill price when an order is executable."""

        order = pending.order
        if order.order_type is OrderType.MARKET:
            return event.open
        if order.order_type is OrderType.LIMIT:
            return self._limit_fill_price(order, event)
        if order.order_type is OrderType.STOP:
            return self._stop_fill_price(order, event)
        if order.order_type is OrderType.STOP_LIMIT:
            return self._stop_limit_fill_price(pending, event)
        return None

    @staticmethod
    def _limit_fill_price(order: OrderEvent, event: MarketEvent) -> float | None:
        """Determine whether a limit order fills on a bar."""

        if order.limit_price is None:
            return None
        if order.side is OrderSide.BUY and event.low <= order.limit_price:
            return min(event.open, order.limit_price)
        if order.side is OrderSide.SELL and event.high >= order.limit_price:
            return max(event.open, order.limit_price)
        return None

    @staticmethod
    def _stop_fill_price(order: OrderEvent, event: MarketEvent) -> float | None:
        """Determine whether a stop order triggers and fills on a bar."""

        if order.stop_price is None:
            return None
        if order.side is OrderSide.BUY and event.high >= order.stop_price:
            return max(event.open, order.stop_price)
        if order.side is OrderSide.SELL and event.low <= order.stop_price:
            return min(event.open, order.stop_price)
        return None

    def _stop_limit_fill_price(
        self,
        pending: PendingOrder,
        event: MarketEvent,
    ) -> float | None:
        """Determine whether a stop-limit order triggers and fills."""

        order = pending.order
        if order.stop_price is None or order.limit_price is None:
            return None
        if not pending.stop_triggered:
            if order.side is OrderSide.BUY and event.high >= order.stop_price:
                pending.stop_triggered = True
            elif order.side is OrderSide.SELL and event.low <= order.stop_price:
                pending.stop_triggered = True
        if not pending.stop_triggered:
            return None
        return self._limit_fill_price(order, event)

