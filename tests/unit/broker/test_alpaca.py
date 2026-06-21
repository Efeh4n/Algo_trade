"""Tests for the Alpaca paper-trading client."""

from __future__ import annotations

import json

import httpx
import pytest

from quant_platform.broker import AlpacaCredentials, AlpacaTradingClient
from quant_platform.broker.alpaca import (
    DATA_BASE_URL,
    KEY_ID_HEADER,
    PAPER_BASE_URL,
    SECRET_KEY_HEADER,
)
from quant_platform.events import OrderEvent, OrderSide, OrderType, TimeInForce
from quant_platform.exceptions import BrokerError, ConfigurationError


def test_credentials_load_from_environment_mapping() -> None:
    """Credentials should load from supported local environment names."""

    credentials = AlpacaCredentials.from_env(
        environ={
            "ALPACA_API_KEY": "key-id",
            "ALPACA_SECRET_KEY": "secret-key",
            "ALPACA_BASE_URL": PAPER_BASE_URL,
        }
    )

    assert credentials.key_id == "key-id"
    assert credentials.secret_key == "secret-key"
    assert credentials.base_url == PAPER_BASE_URL


def test_credentials_require_paper_base_url() -> None:
    """The paper client should refuse live Alpaca URLs."""

    with pytest.raises(ConfigurationError, match="non-paper"):
        AlpacaCredentials.from_env(
            environ={
                "ALPACA_API_KEY": "key-id",
                "ALPACA_SECRET_KEY": "secret-key",
                "ALPACA_BASE_URL": "https://api.alpaca.markets",
            }
        )


def test_credentials_error_when_missing() -> None:
    """Missing credentials should fail before any HTTP request is attempted."""

    with pytest.raises(ConfigurationError, match="credentials are missing"):
        AlpacaCredentials.from_env(environ={})


def test_get_account_sends_auth_headers_and_parses_account() -> None:
    """Account lookup should use Alpaca auth headers and normalize response data."""

    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["key"] = request.headers[KEY_ID_HEADER]
        captured["secret"] = request.headers[SECRET_KEY_HEADER]
        return httpx.Response(
            200,
            json={
                "id": "acct-1",
                "status": "ACTIVE",
                "currency": "USD",
                "cash": "100000",
                "buying_power": "400000",
                "portfolio_value": "100000",
            },
        )

    client = _client_for_handler(handler)

    account = client.get_account()

    assert captured == {
        "url": f"{PAPER_BASE_URL}/v2/account",
        "key": "key-id",
        "secret": "secret-key",
    }
    assert account.account_id == "acct-1"
    assert account.cash == 100_000.0
    assert account.buying_power == 400_000.0


def test_list_assets_filters_and_parses_crypto_assets() -> None:
    """Asset lookup should pass Alpaca's asset_class filter and normalize assets."""

    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json=[
                {
                    "id": "asset-1",
                    "class": "crypto",
                    "exchange": "ALPACA",
                    "symbol": "BTC/USD",
                    "status": "active",
                    "tradable": True,
                    "fractionable": True,
                    "min_order_size": "0.0001",
                    "min_trade_increment": "0.0001",
                    "price_increment": "1",
                }
            ],
        )

    client = _client_for_handler(handler)

    assets = client.list_assets(asset_class="crypto")

    assert captured["url"] == f"{PAPER_BASE_URL}/v2/assets?asset_class=crypto"
    assert len(assets) == 1
    assert assets[0].symbol == "BTC/USD"
    assert assets[0].asset_class == "crypto"
    assert assets[0].tradable is True
    assert assets[0].min_order_size == 0.0001


def test_position_parses_profit_and_loss_fields() -> None:
    """Position normalization should include cost basis and P/L percent."""

    from quant_platform.broker import BrokerPosition

    position = BrokerPosition.from_alpaca(
        {
            "symbol": "BTC/USD",
            "qty": "0.0002",
            "side": "long",
            "market_value": "12.71",
            "avg_entry_price": "63550",
            "current_price": "63570",
            "unrealized_pl": "0.004",
            "cost_basis": "12.71",
            "unrealized_plpc": "0.000314",
        }
    )

    assert position.symbol == "BTC/USD"
    assert position.quantity == 0.0002
    assert position.cost_basis == 12.71
    assert position.unrealized_plpc == 0.000314


def test_latest_crypto_quotes_uses_market_data_endpoint() -> None:
    """Latest crypto quotes should call Alpaca's data endpoint and parse bid/ask."""

    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "quotes": {
                    "BTC/USD": {
                        "t": "2026-06-20T10:00:00Z",
                        "bp": 63_500.0,
                        "bs": 0.4,
                        "ap": 63_510.0,
                        "as": 0.5,
                    }
                }
            },
        )

    client = _client_for_handler(handler)

    quotes = client.latest_crypto_quotes(["BTC/USD"])

    assert captured["url"] == (
        f"{DATA_BASE_URL}/v1beta3/crypto/us/latest/quotes?symbols=BTC%2FUSD"
    )
    assert quotes["BTC/USD"].bid_price == 63_500.0
    assert quotes["BTC/USD"].ask_price == 63_510.0
    assert quotes["BTC/USD"].mid_price == 63_505.0


def test_latest_crypto_trades_uses_market_data_endpoint() -> None:
    """Latest crypto trades should call Alpaca's data endpoint and parse price."""

    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "trades": {
                    "BTC/USD": {
                        "i": 123,
                        "p": 63_512.5,
                        "s": 0.001,
                        "t": "2026-06-20T10:00:01Z",
                        "tks": "B",
                    }
                }
            },
        )

    client = _client_for_handler(handler)

    trades = client.latest_crypto_trades(["BTC/USD"], location="us-1")

    assert captured["url"] == (
        f"{DATA_BASE_URL}/v1beta3/crypto/us-1/latest/trades?symbols=BTC%2FUSD"
    )
    assert trades["BTC/USD"].price == 63_512.5
    assert trades["BTC/USD"].size == 0.001
    assert trades["BTC/USD"].taker_side == "B"


def test_submit_order_maps_order_event_to_alpaca_payload() -> None:
    """Platform orders should map to Alpaca's /v2/orders request schema."""

    captured_payload: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "broker-order-1",
                "client_order_id": captured_payload["client_order_id"],
                "symbol": captured_payload["symbol"],
                "side": captured_payload["side"],
                "qty": captured_payload["qty"],
                "filled_qty": "0",
                "type": captured_payload["type"],
                "time_in_force": captured_payload["time_in_force"],
                "status": "accepted",
                "limit_price": captured_payload["limit_price"],
            },
        )

    client = _client_for_handler(handler)
    order = OrderEvent(
        timestamp="2024-01-02T14:30:00Z",
        symbol="spy",
        side=OrderSide.BUY,
        quantity=10,
        order_type=OrderType.LIMIT,
        limit_price=101.25,
    )

    saved = client.submit_order(order)

    assert captured_payload == {
        "symbol": "SPY",
        "qty": "10",
        "side": "buy",
        "type": "limit",
        "time_in_force": "day",
        "client_order_id": order.order_id,
        "limit_price": "101.25",
    }
    assert saved.order_id == "broker-order-1"
    assert saved.client_order_id == order.order_id
    assert saved.status == "accepted"


def test_submit_crypto_order_can_use_notional_payload() -> None:
    """Crypto orders should support Alpaca's notional request field."""

    captured_payload: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "broker-order-2",
                "client_order_id": captured_payload["client_order_id"],
                "symbol": captured_payload["symbol"],
                "side": captured_payload["side"],
                "qty": "",
                "notional": captured_payload["notional"],
                "filled_qty": "0",
                "type": captured_payload["type"],
                "time_in_force": captured_payload["time_in_force"],
                "status": "accepted",
            },
        )

    client = _client_for_handler(handler)

    saved = client.submit_crypto_order(
        symbol="BTC/USD",
        side=OrderSide.BUY,
        notional=20_000,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        client_order_id="ord-risk",
    )

    assert captured_payload == {
        "symbol": "BTC/USD",
        "side": "buy",
        "type": "market",
        "time_in_force": "gtc",
        "client_order_id": "ord-risk",
        "notional": "20000",
    }
    assert saved.notional == 20_000
    assert saved.quantity == 0.0


def test_broker_errors_include_request_id_without_request_headers() -> None:
    """HTTP failures should expose broker diagnostics without leaking credentials."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            headers={"x-request-id": "req-123"},
            json={"message": "forbidden"},
        )

    client = _client_for_handler(handler)

    with pytest.raises(BrokerError, match="req-123") as exc_info:
        client.get_account()

    message = str(exc_info.value)
    assert "forbidden" in message
    assert "secret-key" not in message
    assert "key-id" not in message


def _client_for_handler(handler) -> AlpacaTradingClient:
    """Build a client backed by an httpx mock transport."""

    credentials = AlpacaCredentials(
        key_id="key-id",
        secret_key="secret-key",
        base_url=PAPER_BASE_URL,
    )
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return AlpacaTradingClient(credentials, http_client=http_client)
