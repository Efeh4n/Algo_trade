"""Portfolio-level risk checks and kill-switch enforcement."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from quant_platform.config.models import RiskConfig
from quant_platform.events.types import OrderEvent, OrderSide, RiskEvent, normalize_timestamp
from quant_platform.portfolio import Portfolio, PortfolioSnapshot
from quant_platform.risk.models import RiskDecision, RiskState


class RiskManager:
    """Evaluate orders against exposure, leverage, and kill-switch limits."""

    def __init__(self, config: RiskConfig, portfolio: Portfolio) -> None:
        self.config = config
        self.portfolio = portfolio
        self.state = RiskState(
            peak_equity=portfolio.initial_cash,
            current_equity=portfolio.initial_cash,
        )

    def update_snapshot(self, snapshot: PortfolioSnapshot) -> tuple[RiskEvent, ...]:
        """Update risk state and emit kill-switch events when limits are breached."""

        timestamp = normalize_timestamp(snapshot.timestamp)
        was_active = self.state.kill_switch_active
        self.state.update_equity(timestamp, snapshot.equity)
        if not self.config.kill_switch.enabled:
            return ()

        reason: str | None = None
        code: str | None = None
        if self.state.current_drawdown_pct >= self.config.limits.max_drawdown_pct:
            reason = (
                "Maximum drawdown breached: "
                f"{self.state.current_drawdown_pct:.2%}"
            )
            code = "MAX_DRAWDOWN_BREACH"
        elif self.state.daily_loss_pct >= self.config.limits.max_daily_loss_pct:
            reason = f"Daily loss limit breached: {self.state.daily_loss_pct:.2%}"
            code = "DAILY_LOSS_BREACH"

        if reason is None or code is None:
            return ()
        self.state.activate_kill_switch(reason)
        if was_active:
            return ()
        return (
            RiskEvent(
                timestamp=timestamp,
                severity="CRITICAL",
                message=reason,
                code=code,
            ),
        )

    def evaluate_order(self, order: OrderEvent) -> RiskDecision:
        """Approve or reject a proposed order using current portfolio marks."""

        timestamp = normalize_timestamp(order.timestamp)
        if self.state.kill_switch_active and self.config.kill_switch.block_new_orders_on_breach:
            reason = self.state.kill_switch_reason or "Kill switch is active."
            return self._reject(
                order,
                timestamp=timestamp,
                code="KILL_SWITCH_ACTIVE",
                reason=reason,
                severity="CRITICAL",
            )

        mark_price = self._mark_price(order)
        if mark_price is None:
            return self._reject(
                order,
                timestamp=timestamp,
                code="MISSING_MARK_PRICE",
                reason=f"No mark price is available for {order.symbol}.",
            )

        state = self._simulate_post_order_state(order, mark_price)
        equity = state["equity"]
        if equity <= 0.0:
            return self._reject(
                order,
                timestamp=timestamp,
                code="NON_POSITIVE_EQUITY",
                reason="Order would leave portfolio equity non-positive.",
            )

        checks = (
            (
                state["gross_exposure"] / equity,
                self.config.limits.max_gross_exposure,
                "MAX_GROSS_EXPOSURE",
                "gross exposure",
            ),
            (
                abs(state["net_exposure"]) / equity,
                self.config.limits.max_net_exposure,
                "MAX_NET_EXPOSURE",
                "net exposure",
            ),
            (
                state["gross_exposure"] / equity,
                self.config.limits.max_leverage,
                "MAX_LEVERAGE",
                "leverage",
            ),
            (
                abs(state["symbol_value"]) / equity,
                self.config.limits.max_symbol_weight,
                "MAX_SYMBOL_WEIGHT",
                "symbol weight",
            ),
            (
                state["sector_exposure"] / equity,
                self.config.limits.max_sector_weight,
                "MAX_SECTOR_WEIGHT",
                "sector weight",
            ),
        )
        for actual, limit, code, label in checks:
            if actual > limit:
                return self._reject(
                    order,
                    timestamp=timestamp,
                    code=code,
                    reason=f"Order would breach {label}: {actual:.2%} > {limit:.2%}.",
                )

        if state["cash"] / equity < self.config.limits.min_cash_pct:
            return self._reject(
                order,
                timestamp=timestamp,
                code="MIN_CASH_BREACH",
                reason=(
                    "Order would breach minimum cash: "
                    f"{state['cash'] / equity:.2%} < {self.config.limits.min_cash_pct:.2%}."
                ),
            )

        return RiskDecision(
            approved=True,
            reason="Order approved.",
            code="APPROVED",
        )

    def _simulate_post_order_state(
        self,
        order: OrderEvent,
        mark_price: float,
    ) -> dict[str, float]:
        """Simulate cash and exposures after applying an order at mark price."""

        signed_quantity = order.signed_quantity
        gross_value = order.quantity * mark_price
        cash_after = (
            self.portfolio.cash - gross_value
            if order.side is OrderSide.BUY
            else self.portfolio.cash + gross_value
        )

        values_by_symbol: dict[str, float] = {}
        for symbol, position in self.portfolio.positions.items():
            if position.is_flat:
                continue
            price = self.portfolio.latest_prices.get(symbol, position.avg_price)
            values_by_symbol[symbol] = position.quantity * price

        current_position = self.portfolio.position(order.symbol)
        current_quantity = 0.0 if current_position is None else current_position.quantity
        values_by_symbol[order.symbol] = (current_quantity + signed_quantity) * mark_price
        if values_by_symbol[order.symbol] == 0.0:
            values_by_symbol.pop(order.symbol)

        positions_value = sum(values_by_symbol.values())
        gross_exposure = sum(abs(value) for value in values_by_symbol.values())
        equity = cash_after + positions_value
        sector_exposure = self._sector_exposure(order.symbol, values_by_symbol)
        return {
            "cash": cash_after,
            "positions_value": positions_value,
            "gross_exposure": gross_exposure,
            "net_exposure": positions_value,
            "equity": equity,
            "symbol_value": values_by_symbol.get(order.symbol, 0.0),
            "sector_exposure": sector_exposure,
        }

    def _sector_exposure(self, symbol: str, values_by_symbol: dict[str, float]) -> float:
        """Return absolute exposure for the proposed order's sector."""

        sector = self.config.sector_map.get(symbol, "Unknown")
        exposures: defaultdict[str, float] = defaultdict(float)
        for position_symbol, value in values_by_symbol.items():
            position_sector = self.config.sector_map.get(position_symbol, "Unknown")
            exposures[position_sector] += abs(value)
        return exposures[sector]

    def _mark_price(self, order: OrderEvent) -> float | None:
        """Return the best available mark price for an order."""

        if order.symbol in self.portfolio.latest_prices:
            return self.portfolio.latest_prices[order.symbol]
        if order.limit_price is not None:
            return order.limit_price
        if order.stop_price is not None:
            return order.stop_price
        return None

    @staticmethod
    def _reject(
        order: OrderEvent,
        *,
        timestamp: pd.Timestamp,
        code: str,
        reason: str,
        severity: str = "ERROR",
    ) -> RiskDecision:
        """Build a rejected decision and its RiskEvent."""

        event = RiskEvent(
            timestamp=timestamp,
            severity=severity,
            message=reason,
            code=code,
            order_id=order.order_id,
            symbol=order.symbol,
        )
        return RiskDecision(
            approved=False,
            reason=reason,
            code=code,
            risk_events=(event,),
        )

