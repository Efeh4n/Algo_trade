"""Autonomous local guardrails for Alpaca crypto paper positions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from quant_platform.broker import BrokerOrder, BrokerPosition
from quant_platform.config.models import DatabaseSettings
from quant_platform.database import DatabaseManager, EventRepository
from quant_platform.events import (
    OrderEvent,
    OrderSide,
    OrderStatus,
    OrderType,
    TimeInForce,
    new_event_id,
)
from quant_platform.exceptions import ConfigurationError
from quant_platform.paper.runner import normalize_crypto_symbol


class PaperGuardClient(Protocol):
    """Subset of broker methods required by the paper guard."""

    def submit_crypto_order(
        self,
        *,
        symbol: str,
        side: OrderSide,
        quantity: float | None = None,
        notional: float | None = None,
        order_type: OrderType = OrderType.MARKET,
        time_in_force: TimeInForce = TimeInForce.GTC,
        limit_price: float | None = None,
        stop_price: float | None = None,
        client_order_id: str | None = None,
    ) -> BrokerOrder:
        """Submit a crypto order by quantity or notional."""


@dataclass(frozen=True, slots=True)
class PaperGuardConfig:
    """Exit rules for one locally managed paper position."""

    symbol: str = "BTC/USD"
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    trailing_stop_pct: float | None = None
    price_source: str = "quote"
    location: str = "auto"
    strategy_name: str = "paper_guard"
    submit: bool = False
    persist: bool = True


@dataclass(slots=True)
class GuardState:
    """Rolling state used by trailing stop evaluation."""

    high_water_price: float | None = None
    low_water_price: float | None = None


@dataclass(frozen=True, slots=True)
class GuardDecision:
    """One paper-guard evaluation result."""

    action: str
    reason: str
    symbol: str
    side: str
    quantity: float
    entry_price: float
    current_price: float
    market_value: float
    unrealized_pl: float
    pnl_pct: float
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    trailing_stop_price: float | None = None
    high_water_price: float | None = None
    low_water_price: float | None = None
    metadata: dict[str, float | str | bool | None] = field(default_factory=dict)


def validate_guard_config(config: PaperGuardConfig) -> None:
    """Validate a guard config before a broker-backed loop starts."""

    if not config.symbol.strip():
        msg = "Paper guard symbol cannot be empty."
        raise ConfigurationError(msg)
    if config.price_source not in {"quote", "trade"}:
        msg = "Paper guard price_source must be quote or trade."
        raise ConfigurationError(msg)
    thresholds = (
        config.stop_loss_pct,
        config.take_profit_pct,
        config.trailing_stop_pct,
    )
    if all(value is None for value in thresholds):
        msg = (
            "Paper guard requires at least one exit rule: "
            "stop_loss_pct, take_profit_pct, or trailing_stop_pct."
        )
        raise ConfigurationError(msg)
    for label, value in (
        ("stop_loss_pct", config.stop_loss_pct),
        ("take_profit_pct", config.take_profit_pct),
        ("trailing_stop_pct", config.trailing_stop_pct),
    ):
        if value is not None and value <= 0.0:
            msg = f"{label} must be positive."
            raise ConfigurationError(msg)


def select_guard_position(
    positions: list[BrokerPosition],
    symbol: str,
) -> BrokerPosition | None:
    """Return the open position matching a requested crypto symbol."""

    requested = _symbol_key(symbol)
    for position in positions:
        if _symbol_key(position.symbol) == requested:
            return position
    return None


def evaluate_guard(
    position: BrokerPosition,
    current_price: float,
    config: PaperGuardConfig,
    state: GuardState,
) -> GuardDecision:
    """Evaluate local stop-loss, take-profit, and trailing-stop exits."""

    validate_guard_config(config)
    if current_price <= 0.0:
        msg = "Paper guard current price must be positive."
        raise ConfigurationError(msg)
    if position.avg_entry_price <= 0.0:
        msg = "Paper guard position entry price must be positive."
        raise ConfigurationError(msg)
    if position.quantity == 0.0:
        msg = "Paper guard cannot evaluate a zero-quantity position."
        raise ConfigurationError(msg)

    quantity = abs(position.quantity)
    entry_price = position.avg_entry_price
    is_short = _is_short(position)
    side = "short" if is_short else "long"

    if is_short:
        state.low_water_price = _next_low_water(state, entry_price, current_price)
        high_water_price = state.high_water_price
        low_water_price = state.low_water_price
        unrealized_pl = (entry_price - current_price) * quantity
        pnl_pct = ((entry_price - current_price) / entry_price) * 100.0
        stop_loss_price = _pct_level(entry_price, config.stop_loss_pct, above=True)
        take_profit_price = _pct_level(entry_price, config.take_profit_pct, above=False)
        trailing_stop_price = _pct_level(low_water_price, config.trailing_stop_pct, above=True)
        action, reason = _short_action(
            current_price=current_price,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            trailing_stop_price=trailing_stop_price,
        )
    else:
        state.high_water_price = _next_high_water(state, entry_price, current_price)
        high_water_price = state.high_water_price
        low_water_price = state.low_water_price
        unrealized_pl = (current_price - entry_price) * quantity
        pnl_pct = ((current_price - entry_price) / entry_price) * 100.0
        stop_loss_price = _pct_level(entry_price, config.stop_loss_pct, above=False)
        take_profit_price = _pct_level(entry_price, config.take_profit_pct, above=True)
        trailing_stop_price = _pct_level(high_water_price, config.trailing_stop_pct, above=False)
        action, reason = _long_action(
            current_price=current_price,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            trailing_stop_price=trailing_stop_price,
        )

    return GuardDecision(
        action=action,
        reason=reason,
        symbol=normalize_crypto_symbol(position.symbol),
        side=side,
        quantity=quantity,
        entry_price=entry_price,
        current_price=current_price,
        market_value=quantity * current_price,
        unrealized_pl=unrealized_pl,
        pnl_pct=pnl_pct,
        stop_loss_price=stop_loss_price,
        take_profit_price=take_profit_price,
        trailing_stop_price=trailing_stop_price,
        high_water_price=high_water_price,
        low_water_price=low_water_price,
        metadata={
            "submit": config.submit,
            "price_source": config.price_source,
            "location": config.location,
        },
    )


def close_side_for_position(position: BrokerPosition) -> OrderSide:
    """Return the order side required to flatten a position."""

    return OrderSide.BUY if _is_short(position) else OrderSide.SELL


def submit_guard_close(
    client: PaperGuardClient,
    position: BrokerPosition,
    decision: GuardDecision,
) -> BrokerOrder:
    """Submit a market order that closes the guarded paper position."""

    if decision.action != "close":
        msg = "Paper guard close can only be submitted for a close decision."
        raise ConfigurationError(msg)
    return client.submit_crypto_order(
        symbol=normalize_crypto_symbol(position.symbol),
        side=close_side_for_position(position),
        quantity=abs(position.quantity),
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        client_order_id=new_event_id("guard"),
    )


def persist_guard_close(
    database_settings: DatabaseSettings,
    position: BrokerPosition,
    broker_order: BrokerOrder,
    decision: GuardDecision,
    config: PaperGuardConfig,
) -> bool:
    """Persist a submitted guard close order to the configured database."""

    quantity = broker_order.quantity if broker_order.quantity > 0.0 else abs(position.quantity)
    if quantity <= 0.0:
        return False
    order = OrderEvent(
        timestamp=datetime.now(UTC),
        symbol=normalize_crypto_symbol(position.symbol),
        side=close_side_for_position(position),
        quantity=quantity,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        strategy_name=config.strategy_name,
        order_id=broker_order.client_order_id or new_event_id("guard"),
        status=OrderStatus.SUBMITTED,
        metadata={
            "source": "paper_guard_cli",
            "broker": "alpaca",
            "broker_order_id": broker_order.order_id,
            "broker_status": broker_order.status,
            "exit_reason": decision.reason,
            "entry_price": decision.entry_price,
            "trigger_price": decision.current_price,
            "pnl_pct": decision.pnl_pct,
            "unrealized_pl": decision.unrealized_pl,
            "stop_loss_pct": config.stop_loss_pct,
            "take_profit_pct": config.take_profit_pct,
            "trailing_stop_pct": config.trailing_stop_pct,
            "price_source": config.price_source,
            "location": config.location,
        },
    )
    manager = DatabaseManager(database_settings)
    manager.create_all()
    with manager.session() as session:
        EventRepository(session).add_order(order)
    return True


def _long_action(
    *,
    current_price: float,
    stop_loss_price: float | None,
    take_profit_price: float | None,
    trailing_stop_price: float | None,
) -> tuple[str, str]:
    """Return action and reason for a long position."""

    if stop_loss_price is not None and current_price <= stop_loss_price:
        return "close", "stop_loss"
    if take_profit_price is not None and current_price >= take_profit_price:
        return "close", "take_profit"
    if trailing_stop_price is not None and current_price <= trailing_stop_price:
        return "close", "trailing_stop"
    return "hold", "inside_guardrails"


def _short_action(
    *,
    current_price: float,
    stop_loss_price: float | None,
    take_profit_price: float | None,
    trailing_stop_price: float | None,
) -> tuple[str, str]:
    """Return action and reason for a short position."""

    if stop_loss_price is not None and current_price >= stop_loss_price:
        return "close", "stop_loss"
    if take_profit_price is not None and current_price <= take_profit_price:
        return "close", "take_profit"
    if trailing_stop_price is not None and current_price >= trailing_stop_price:
        return "close", "trailing_stop"
    return "hold", "inside_guardrails"


def _next_high_water(
    state: GuardState,
    entry_price: float,
    current_price: float,
) -> float:
    """Update and return long-side high-water mark."""

    baseline = state.high_water_price if state.high_water_price is not None else entry_price
    return max(baseline, current_price)


def _next_low_water(
    state: GuardState,
    entry_price: float,
    current_price: float,
) -> float:
    """Update and return short-side low-water mark."""

    baseline = state.low_water_price if state.low_water_price is not None else entry_price
    return min(baseline, current_price)


def _pct_level(
    base_price: float | None,
    pct: float | None,
    *,
    above: bool,
) -> float | None:
    """Return a percentage level above or below a base price."""

    if base_price is None or pct is None:
        return None
    multiplier = 1.0 + pct / 100.0 if above else 1.0 - pct / 100.0
    return base_price * multiplier


def _is_short(position: BrokerPosition) -> bool:
    """Return whether a broker position is short."""

    return position.side.lower() == "short" or position.quantity < 0.0


def _symbol_key(symbol: str) -> str:
    """Normalize symbol text for robust comparisons."""

    return symbol.strip().upper().replace("/", "").replace("-", "")
