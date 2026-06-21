"""Tests for guarded paper-trading runner behavior."""

from __future__ import annotations

import pytest

from quant_platform.broker import BrokerAccount, BrokerAsset, BrokerOrder
from quant_platform.events import OrderSide, OrderType, TimeInForce
from quant_platform.exceptions import ConfigurationError
from quant_platform.paper import (
    PaperTradeRequest,
    build_crypto_order,
    normalize_crypto_symbol,
    run_crypto_paper_trade,
)


def test_normalize_crypto_symbol_accepts_common_formats() -> None:
    """Crypto symbols should normalize to Alpaca slash symbology."""

    assert normalize_crypto_symbol("btcusd") == "BTC/USD"
    assert normalize_crypto_symbol("eth-usd") == "ETH/USD"
    assert normalize_crypto_symbol("BTC/USD") == "BTC/USD"


def test_build_crypto_order_defaults_to_gtc_market_order() -> None:
    """The default smoke-test order should be a tiny BTC/USD GTC market order."""

    order = build_crypto_order(PaperTradeRequest())

    assert order.symbol == "BTC/USD"
    assert order.side is OrderSide.BUY
    assert order.quantity == 0.0002
    assert order.notional is None
    assert order.order_type is OrderType.MARKET
    assert order.time_in_force is TimeInForce.GTC
    assert order.metadata["dry_run"] is True


def test_build_crypto_order_uses_risk_based_notional_sizing() -> None:
    """Risk sizing should convert account risk and stop distance into notional."""

    order = build_crypto_order(
        PaperTradeRequest(risk_pct=1.0, stop_loss_pct=5.0),
        account=BrokerAccount(
            account_id="acct-1",
            status="ACTIVE",
            currency="USD",
            cash=100_000,
            buying_power=400_000,
            portfolio_value=100_000,
        ),
    )

    assert order.quantity is None
    assert order.notional == 20_000
    assert order.metadata["risk_dollars"] == 1_000
    assert order.metadata["sizing_method"] == "risk_pct"


def test_crypto_request_rejects_unsupported_stop_order() -> None:
    """Crypto runner should enforce Alpaca's supported crypto order types."""

    with pytest.raises(ConfigurationError, match="market, limit, and stop_limit"):
        run_crypto_paper_trade(
            PaperTradeRequest(order_type=OrderType.STOP, stop_price=90_000),
            client=FakePaperClient(),
        )


def test_crypto_request_rejects_day_time_in_force() -> None:
    """Crypto runner should enforce Alpaca's crypto time-in-force values."""

    with pytest.raises(ConfigurationError, match="gtc and ioc"):
        run_crypto_paper_trade(
            PaperTradeRequest(time_in_force=TimeInForce.DAY),
            client=FakePaperClient(),
        )


def test_crypto_request_rejects_incomplete_risk_sizing() -> None:
    """Risk sizing should require both risk and stop percentages."""

    with pytest.raises(ConfigurationError, match="both risk_pct and stop_loss_pct"):
        run_crypto_paper_trade(
            PaperTradeRequest(risk_pct=1.0),
            client=FakePaperClient(),
        )


def test_dry_run_checks_account_and_asset_without_submitting() -> None:
    """Dry-run mode should validate broker state but not submit orders."""

    client = FakePaperClient()

    result = run_crypto_paper_trade(PaperTradeRequest(), client=client)

    assert result.submitted is False
    assert result.broker_order is None
    assert result.persisted is False
    assert result.asset.symbol == "BTC/USD"
    assert client.submit_count == 0


def test_submit_calls_broker_and_returns_broker_order() -> None:
    """Submit mode should send exactly one paper order to the broker client."""

    client = FakePaperClient()

    result = run_crypto_paper_trade(PaperTradeRequest(submit=True), client=client)

    assert result.submitted is True
    assert result.broker_order is not None
    assert result.broker_order.status == "accepted"
    assert result.broker_order.client_order_id == result.order.client_order_id
    assert result.persisted is False
    assert client.submit_count == 1


class FakePaperClient:
    """Small fake broker client for paper-runner unit tests."""

    def __init__(self) -> None:
        self.submit_count = 0

    def get_account(self) -> BrokerAccount:
        """Return a healthy fake paper account."""

        return BrokerAccount(
            account_id="acct-1",
            status="ACTIVE",
            currency="USD",
            cash=100_000,
            buying_power=400_000,
            portfolio_value=100_000,
        )

    def list_assets(self, *, asset_class: str | None = None) -> list[BrokerAsset]:
        """Return a tradable BTC/USD crypto asset."""

        assert asset_class == "crypto"
        return [
            BrokerAsset(
                asset_id="asset-1",
                symbol="BTC/USD",
                asset_class="crypto",
                exchange="ALPACA",
                status="active",
                tradable=True,
                fractionable=True,
                min_order_size=0.0001,
                min_trade_increment=0.0001,
            )
        ]

    def submit_order(self, order) -> BrokerOrder:
        """Record the order submission and return a broker order."""

        return self.submit_crypto_order(
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            order_type=order.order_type,
            time_in_force=order.time_in_force,
            client_order_id=order.order_id,
        )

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
        """Record the order submission and return a broker order."""

        self.submit_count += 1
        return BrokerOrder(
            order_id="broker-order-1",
            client_order_id=client_order_id or "client-order-1",
            symbol=symbol,
            side=side.value.lower(),
            quantity=quantity or 0.0,
            filled_quantity=0.0,
            notional=notional,
            order_type=order_type.value.lower(),
            time_in_force=time_in_force.value.lower(),
            status="accepted",
        )
