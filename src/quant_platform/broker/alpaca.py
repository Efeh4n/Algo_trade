"""Alpaca paper-trading REST client."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from quant_platform.broker.models import (
    BrokerAccount,
    BrokerAsset,
    BrokerCryptoQuote,
    BrokerCryptoTrade,
    BrokerOrder,
    BrokerPosition,
)
from quant_platform.config.loader import load_environment_file
from quant_platform.events import OrderEvent, OrderSide, OrderType, TimeInForce, new_event_id
from quant_platform.exceptions import BrokerError, ConfigurationError

PAPER_BASE_URL = "https://paper-api.alpaca.markets"
DATA_BASE_URL = "https://data.alpaca.markets"
KEY_ID_HEADER = "APCA-API-KEY-ID"
SECRET_KEY_HEADER = "APCA-API-SECRET-KEY"


@dataclass(frozen=True, slots=True)
class AlpacaCredentials:
    """Alpaca paper credentials loaded from environment variables."""

    key_id: str
    secret_key: str
    base_url: str = PAPER_BASE_URL

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> AlpacaCredentials:
        """Load paper credentials from .env/os.environ without exposing secrets."""

        if environ is None:
            load_environment_file()
            source = os.environ
        else:
            source = environ

        key_id = source.get("ALPACA_API_KEY") or source.get("APCA_API_KEY_ID")
        secret_key = source.get("ALPACA_SECRET_KEY") or source.get("APCA_API_SECRET_KEY")
        resolved_base_url = (
            base_url
            or source.get("ALPACA_BASE_URL")
            or source.get("APCA_API_BASE_URL")
            or PAPER_BASE_URL
        )
        if not key_id or not secret_key:
            msg = (
                "Alpaca paper credentials are missing. Set ALPACA_API_KEY and "
                "ALPACA_SECRET_KEY in your local .env file."
            )
            raise ConfigurationError(msg)
        if _normalize_base_url(resolved_base_url) != PAPER_BASE_URL:
            msg = (
                "Refusing to initialize the Alpaca paper client with a non-paper "
                f"base URL: {resolved_base_url}"
            )
            raise ConfigurationError(msg)
        return cls(
            key_id=key_id,
            secret_key=secret_key,
            base_url=_normalize_base_url(resolved_base_url),
        )

    @property
    def headers(self) -> dict[str, str]:
        """Return Alpaca authentication headers."""

        return {
            KEY_ID_HEADER: self.key_id,
            SECRET_KEY_HEADER: self.secret_key,
            "Accept": "application/json",
        }


class AlpacaTradingClient:
    """Minimal Alpaca Trading API client for paper-trading workflows."""

    def __init__(
        self,
        credentials: AlpacaCredentials,
        *,
        timeout_seconds: float = 10.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.credentials = credentials
        self._client = http_client or httpx.Client(timeout=timeout_seconds)
        self._owns_client = http_client is None

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        timeout_seconds: float = 10.0,
    ) -> AlpacaTradingClient:
        """Create a client from local .env/os.environ credentials."""

        credentials = AlpacaCredentials.from_env(base_url=base_url)
        return cls(credentials, timeout_seconds=timeout_seconds)

    def close(self) -> None:
        """Close the underlying HTTP client when owned by this instance."""

        if self._owns_client:
            self._client.close()

    def __enter__(self) -> AlpacaTradingClient:
        """Enter a context-managed client."""

        return self

    def __exit__(self, *_exc_info: object) -> None:
        """Close a context-managed client."""

        self.close()

    def get_account(self) -> BrokerAccount:
        """Fetch the Alpaca paper account summary."""

        return BrokerAccount.from_alpaca(self._request("GET", "/v2/account"))

    def list_positions(self) -> list[BrokerPosition]:
        """Fetch open Alpaca paper positions."""

        payload = self._request("GET", "/v2/positions")
        return [BrokerPosition.from_alpaca(item) for item in payload]

    def list_orders(
        self,
        *,
        status: str = "open",
        limit: int = 100,
    ) -> list[BrokerOrder]:
        """Fetch Alpaca paper orders."""

        payload = self._request(
            "GET",
            "/v2/orders",
            params={"status": status, "limit": str(limit)},
        )
        return [BrokerOrder.from_alpaca(item) for item in payload]

    def list_assets(self, *, asset_class: str | None = None) -> list[BrokerAsset]:
        """Fetch Alpaca assets, optionally filtered by asset class."""

        params = {"asset_class": asset_class} if asset_class is not None else None
        payload = self._request("GET", "/v2/assets", params=params)
        return [BrokerAsset.from_alpaca(item) for item in payload]

    def latest_crypto_quotes(
        self,
        symbols: list[str],
        *,
        location: str = "us",
    ) -> dict[str, BrokerCryptoQuote]:
        """Fetch latest crypto bid/ask quotes from Alpaca market data."""

        normalized_symbols = [symbol.strip().upper() for symbol in symbols if symbol.strip()]
        if not normalized_symbols:
            return {}
        payload = self._data_request(
            "GET",
            f"/v1beta3/crypto/{location}/latest/quotes",
            params={"symbols": ",".join(normalized_symbols)},
        )
        quotes = payload.get("quotes", {}) if isinstance(payload, dict) else {}
        return {
            symbol.upper(): BrokerCryptoQuote.from_alpaca(symbol, quote_payload)
            for symbol, quote_payload in quotes.items()
        }

    def latest_crypto_trades(
        self,
        symbols: list[str],
        *,
        location: str = "us-1",
    ) -> dict[str, BrokerCryptoTrade]:
        """Fetch latest crypto trades from Alpaca market data."""

        normalized_symbols = [symbol.strip().upper() for symbol in symbols if symbol.strip()]
        if not normalized_symbols:
            return {}
        payload = self._data_request(
            "GET",
            f"/v1beta3/crypto/{location}/latest/trades",
            params={"symbols": ",".join(normalized_symbols)},
        )
        trades = payload.get("trades", {}) if isinstance(payload, dict) else {}
        return {
            symbol.upper(): BrokerCryptoTrade.from_alpaca(symbol, trade_payload)
            for symbol, trade_payload in trades.items()
        }

    def submit_order(
        self,
        order: OrderEvent,
        *,
        extended_hours: bool = False,
    ) -> BrokerOrder:
        """Submit a platform order event to Alpaca paper trading."""

        payload = self._order_payload(order, extended_hours=extended_hours)
        response = self._request("POST", "/v2/orders", json_payload=payload)
        return BrokerOrder.from_alpaca(response)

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
        """Submit a crypto paper order by quantity or notional amount."""

        payload = self._generic_order_payload(
            symbol=symbol,
            side=side,
            quantity=quantity,
            notional=notional,
            order_type=order_type,
            time_in_force=time_in_force,
            limit_price=limit_price,
            stop_price=stop_price,
            client_order_id=client_order_id or new_event_id("ord"),
        )
        response = self._request("POST", "/v2/orders", json_payload=payload)
        return BrokerOrder.from_alpaca(response)

    def cancel_order(self, order_id: str) -> None:
        """Cancel one Alpaca order by broker order id."""

        self._request("DELETE", f"/v2/orders/{order_id}")

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_payload: Mapping[str, Any] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> Any:
        """Execute an authenticated Alpaca request."""

        try:
            response = self._client.request(
                method,
                f"{self.credentials.base_url}{path}",
                headers=self.credentials.headers,
                json=json_payload,
                params=params,
            )
        except httpx.HTTPError as exc:
            msg = f"Alpaca request failed before a response was received: {exc}"
            raise BrokerError(msg) from exc

        if response.status_code >= 400:
            request_id = response.headers.get("x-request-id")
            detail = _safe_error_detail(response)
            msg = (
                f"Alpaca API {method} {path} failed with "
                f"{response.status_code}: {detail}"
            )
            if request_id:
                msg = f"{msg} (request_id={request_id})"
            raise BrokerError(msg)
        if response.status_code == 204 or not response.content:
            return {}
        return response.json()

    def _data_request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
    ) -> Any:
        """Execute an authenticated Alpaca market-data request."""

        try:
            response = self._client.request(
                method,
                f"{DATA_BASE_URL}{path}",
                headers=self.credentials.headers,
                params=params,
            )
        except httpx.HTTPError as exc:
            msg = f"Alpaca data request failed before a response was received: {exc}"
            raise BrokerError(msg) from exc

        if response.status_code >= 400:
            request_id = response.headers.get("x-request-id")
            detail = _safe_error_detail(response)
            msg = (
                f"Alpaca Data API {method} {path} failed with "
                f"{response.status_code}: {detail}"
            )
            if request_id:
                msg = f"{msg} (request_id={request_id})"
            raise BrokerError(msg)
        if response.status_code == 204 or not response.content:
            return {}
        return response.json()

    @staticmethod
    def _order_payload(
        order: OrderEvent,
        *,
        extended_hours: bool,
    ) -> dict[str, str | bool]:
        """Map an internal order event to Alpaca's order request payload."""

        payload = AlpacaTradingClient._generic_order_payload(
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            notional=None,
            order_type=order.order_type,
            time_in_force=order.time_in_force,
            limit_price=order.limit_price,
            stop_price=order.stop_price,
            client_order_id=order.order_id,
        )
        if extended_hours:
            payload["extended_hours"] = True
        return payload

    @staticmethod
    def _generic_order_payload(
        *,
        symbol: str,
        side: OrderSide,
        quantity: float | None,
        notional: float | None,
        order_type: OrderType,
        time_in_force: TimeInForce,
        limit_price: float | None,
        stop_price: float | None,
        client_order_id: str,
    ) -> dict[str, str | bool]:
        """Map a generic order intent to Alpaca's order request payload."""

        if (quantity is None) == (notional is None):
            msg = "Exactly one of quantity or notional is required."
            raise ConfigurationError(msg)
        if quantity is not None and quantity <= 0.0:
            msg = "Order quantity must be positive."
            raise ConfigurationError(msg)
        if notional is not None and notional <= 0.0:
            msg = "Order notional must be positive."
            raise ConfigurationError(msg)

        payload: dict[str, str | bool] = {
            "symbol": symbol,
            "side": side.value.lower(),
            "type": _alpaca_order_type(order_type),
            "time_in_force": time_in_force.value.lower(),
            "client_order_id": client_order_id,
        }
        if quantity is not None:
            payload["qty"] = _format_number(quantity)
        if notional is not None:
            payload["notional"] = _format_number(notional)
        if limit_price is not None:
            payload["limit_price"] = _format_number(limit_price)
        if stop_price is not None:
            payload["stop_price"] = _format_number(stop_price)
        return payload


def _alpaca_order_type(order_type: OrderType) -> str:
    """Map internal order types to Alpaca order type strings."""

    return order_type.value.lower()


def _format_number(value: float) -> str:
    """Format floats compactly for Alpaca's string-friendly request fields."""

    return f"{value:g}"


def _normalize_base_url(value: str) -> str:
    """Normalize a configured API base URL."""

    return value.rstrip("/")


def _safe_error_detail(response: httpx.Response) -> str:
    """Extract a short broker error message without leaking request headers."""

    try:
        payload = response.json()
    except json.JSONDecodeError:
        return response.text[:300]
    if isinstance(payload, dict):
        for key in ("message", "error", "detail"):
            value = payload.get(key)
            if value:
                return str(value)
    return str(payload)[:300]
