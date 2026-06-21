"""Tests for autonomous paper-position guardrails."""

from __future__ import annotations

import pytest

from quant_platform.broker import BrokerOrder, BrokerPosition
from quant_platform.events import OrderSide, OrderType, TimeInForce
from quant_platform.exceptions import ConfigurationError
from quant_platform.paper import (
    GuardState,
    PaperGuardConfig,
    close_side_for_position,
    evaluate_guard,
    select_guard_position,
    submit_guard_close,
    validate_guard_config,
)


def test_guard_requires_at_least_one_exit_rule() -> None:
    """A guard without any exit rule would be an infinite watcher."""

    with pytest.raises(ConfigurationError, match="at least one exit rule"):
        validate_guard_config(PaperGuardConfig())


def test_select_guard_position_matches_symbol_variants() -> None:
    """The guard should tolerate BTCUSD and BTC/USD symbol forms."""

    position = _position(symbol="BTCUSD")

    selected = select_guard_position([position], "BTC/USD")

    assert selected is position


def test_long_stop_loss_triggers_close_decision() -> None:
    """Long positions should close when price falls through the stop."""

    decision = evaluate_guard(
        _position(avg_entry_price=100.0),
        current_price=94.0,
        config=PaperGuardConfig(stop_loss_pct=5.0),
        state=GuardState(),
    )

    assert decision.action == "close"
    assert decision.reason == "stop_loss"
    assert decision.stop_loss_price == 95.0
    assert decision.pnl_pct == -6.0


def test_long_take_profit_triggers_close_decision() -> None:
    """Long positions should close when price reaches the target."""

    decision = evaluate_guard(
        _position(avg_entry_price=100.0),
        current_price=111.0,
        config=PaperGuardConfig(take_profit_pct=10.0),
        state=GuardState(),
    )

    assert decision.action == "close"
    assert decision.reason == "take_profit"
    assert decision.take_profit_price == pytest.approx(110.0)


def test_long_trailing_stop_uses_high_water_mark() -> None:
    """Trailing stops should follow the best observed price, then close on a pullback."""

    state = GuardState(high_water_price=120.0)

    decision = evaluate_guard(
        _position(avg_entry_price=100.0),
        current_price=113.0,
        config=PaperGuardConfig(trailing_stop_pct=5.0),
        state=state,
    )

    assert decision.action == "close"
    assert decision.reason == "trailing_stop"
    assert decision.high_water_price == 120.0
    assert decision.trailing_stop_price == 114.0


def test_long_guard_holds_inside_levels() -> None:
    """The guard should hold while price remains inside configured guardrails."""

    decision = evaluate_guard(
        _position(avg_entry_price=100.0),
        current_price=103.0,
        config=PaperGuardConfig(stop_loss_pct=5.0, take_profit_pct=10.0),
        state=GuardState(),
    )

    assert decision.action == "hold"
    assert decision.reason == "inside_guardrails"


def test_close_side_flattens_long_and_short_positions() -> None:
    """Close side should be sell for long positions and buy for short positions."""

    assert close_side_for_position(_position(side="long")) is OrderSide.SELL
    assert close_side_for_position(_position(side="short")) is OrderSide.BUY


def test_submit_guard_close_sends_market_order_for_full_quantity() -> None:
    """A close decision should submit a market order for the full position size."""

    client = FakeGuardClient()
    position = _position(quantity=2.5)
    decision = evaluate_guard(
        position,
        current_price=94.0,
        config=PaperGuardConfig(stop_loss_pct=5.0),
        state=GuardState(),
    )

    order = submit_guard_close(client, position, decision)

    assert order.status == "accepted"
    assert client.submitted["symbol"] == "BTC/USD"
    assert client.submitted["side"] is OrderSide.SELL
    assert client.submitted["quantity"] == 2.5
    assert client.submitted["order_type"] is OrderType.MARKET
    assert client.submitted["time_in_force"] is TimeInForce.GTC


class FakeGuardClient:
    """Small fake broker client for guard close tests."""

    def __init__(self) -> None:
        self.submitted = {}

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
        """Record a close order and return a fake broker order."""

        self.submitted = {
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "notional": notional,
            "order_type": order_type,
            "time_in_force": time_in_force,
            "limit_price": limit_price,
            "stop_price": stop_price,
        }
        return BrokerOrder(
            order_id="broker-close-1",
            client_order_id=client_order_id or "client-close-1",
            symbol=symbol,
            side=side.value.lower(),
            quantity=quantity or 0.0,
            filled_quantity=0.0,
            order_type=order_type.value.lower(),
            time_in_force=time_in_force.value.lower(),
            status="accepted",
        )


def _position(
    *,
    symbol: str = "BTC/USD",
    quantity: float = 1.0,
    side: str = "long",
    avg_entry_price: float = 100.0,
) -> BrokerPosition:
    """Create a broker position for guard tests."""

    return BrokerPosition(
        symbol=symbol,
        quantity=quantity,
        side=side,
        market_value=quantity * avg_entry_price,
        avg_entry_price=avg_entry_price,
        current_price=avg_entry_price,
        unrealized_pl=0.0,
        cost_basis=quantity * avg_entry_price,
    )
