"""Normalized broker-side account, position, and order models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class BrokerAsset:
    """Tradable asset metadata returned by a broker."""

    asset_id: str
    symbol: str
    asset_class: str
    exchange: str
    status: str
    tradable: bool
    fractionable: bool = False
    min_order_size: float | None = None
    min_trade_increment: float | None = None
    price_increment: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_alpaca(cls, payload: dict[str, Any]) -> BrokerAsset:
        """Build a normalized asset from Alpaca asset JSON."""

        return cls(
            asset_id=str(payload.get("id", "")),
            symbol=str(payload.get("symbol", "")).upper(),
            asset_class=str(payload.get("class", "")),
            exchange=str(payload.get("exchange", "")),
            status=str(payload.get("status", "")),
            tradable=bool(payload.get("tradable", False)),
            fractionable=bool(payload.get("fractionable", False)),
            min_order_size=_optional_float(payload.get("min_order_size")),
            min_trade_increment=_optional_float(payload.get("min_trade_increment")),
            price_increment=_optional_float(payload.get("price_increment")),
            metadata=dict(payload),
        )


@dataclass(frozen=True, slots=True)
class BrokerAccount:
    """Read-only trading account summary returned by a broker."""

    account_id: str
    status: str
    currency: str
    cash: float
    buying_power: float
    portfolio_value: float
    pattern_day_trader: bool = False
    trading_blocked: bool = False
    transfers_blocked: bool = False
    account_blocked: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_alpaca(cls, payload: dict[str, Any]) -> BrokerAccount:
        """Build a normalized account from Alpaca account JSON."""

        return cls(
            account_id=str(payload.get("id", "")),
            status=str(payload.get("status", "")),
            currency=str(payload.get("currency", "USD")),
            cash=_float_value(payload.get("cash")),
            buying_power=_float_value(payload.get("buying_power")),
            portfolio_value=_float_value(payload.get("portfolio_value")),
            pattern_day_trader=bool(payload.get("pattern_day_trader", False)),
            trading_blocked=bool(payload.get("trading_blocked", False)),
            transfers_blocked=bool(payload.get("transfers_blocked", False)),
            account_blocked=bool(payload.get("account_blocked", False)),
            metadata=dict(payload),
        )


@dataclass(frozen=True, slots=True)
class BrokerPosition:
    """Read-only open position returned by a broker."""

    symbol: str
    quantity: float
    side: str
    market_value: float
    avg_entry_price: float
    current_price: float
    unrealized_pl: float
    cost_basis: float = 0.0
    unrealized_plpc: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_alpaca(cls, payload: dict[str, Any]) -> BrokerPosition:
        """Build a normalized position from Alpaca position JSON."""

        return cls(
            symbol=str(payload.get("symbol", "")).upper(),
            quantity=_float_value(payload.get("qty")),
            side=str(payload.get("side", "")),
            market_value=_float_value(payload.get("market_value")),
            avg_entry_price=_float_value(payload.get("avg_entry_price")),
            current_price=_float_value(payload.get("current_price")),
            unrealized_pl=_float_value(payload.get("unrealized_pl")),
            cost_basis=_float_value(payload.get("cost_basis")),
            unrealized_plpc=_float_value(payload.get("unrealized_plpc")),
            metadata=dict(payload),
        )


@dataclass(frozen=True, slots=True)
class BrokerCryptoQuote:
    """Latest crypto bid/ask quote returned by Alpaca market data."""

    symbol: str
    timestamp: str
    bid_price: float
    bid_size: float
    ask_price: float
    ask_size: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_alpaca(cls, symbol: str, payload: dict[str, Any]) -> BrokerCryptoQuote:
        """Build a normalized latest crypto quote from Alpaca quote JSON."""

        return cls(
            symbol=symbol.upper(),
            timestamp=str(payload.get("t", "")),
            bid_price=_float_value(payload.get("bp")),
            bid_size=_float_value(payload.get("bs")),
            ask_price=_float_value(payload.get("ap")),
            ask_size=_float_value(payload.get("as")),
            metadata=dict(payload),
        )

    @property
    def mid_price(self) -> float:
        """Return bid/ask midpoint when both sides are available."""

        if self.bid_price > 0.0 and self.ask_price > 0.0:
            return (self.bid_price + self.ask_price) / 2.0
        return max(self.bid_price, self.ask_price)


@dataclass(frozen=True, slots=True)
class BrokerCryptoTrade:
    """Latest crypto trade returned by Alpaca market data."""

    symbol: str
    trade_id: str
    timestamp: str
    price: float
    size: float
    taker_side: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_alpaca(cls, symbol: str, payload: dict[str, Any]) -> BrokerCryptoTrade:
        """Build a normalized latest crypto trade from Alpaca trade JSON."""

        return cls(
            symbol=symbol.upper(),
            trade_id=str(payload.get("i", "")),
            timestamp=str(payload.get("t", "")),
            price=_float_value(payload.get("p")),
            size=_float_value(payload.get("s")),
            taker_side=str(payload.get("tks", "")),
            metadata=dict(payload),
        )


@dataclass(frozen=True, slots=True)
class BrokerOrder:
    """Read-only order summary returned by a broker."""

    order_id: str
    client_order_id: str
    symbol: str
    side: str
    quantity: float
    filled_quantity: float
    order_type: str
    time_in_force: str
    status: str
    submitted_at: str | None = None
    notional: float | None = None
    limit_price: float | None = None
    stop_price: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_alpaca(cls, payload: dict[str, Any]) -> BrokerOrder:
        """Build a normalized order from Alpaca order JSON."""

        return cls(
            order_id=str(payload.get("id", "")),
            client_order_id=str(payload.get("client_order_id", "")),
            symbol=str(payload.get("symbol", "")).upper(),
            side=str(payload.get("side", "")),
            quantity=_float_value(payload.get("qty")),
            filled_quantity=_float_value(payload.get("filled_qty")),
            order_type=str(payload.get("type", "")),
            time_in_force=str(payload.get("time_in_force", "")),
            status=str(payload.get("status", "")),
            submitted_at=payload.get("submitted_at"),
            notional=_optional_float(payload.get("notional")),
            limit_price=_optional_float(payload.get("limit_price")),
            stop_price=_optional_float(payload.get("stop_price")),
            metadata=dict(payload),
        )


def _optional_float(value: Any) -> float | None:
    """Convert nullable broker number fields to floats."""

    if value is None or value == "":
        return None
    return _float_value(value)


def _float_value(value: Any) -> float:
    """Convert broker number fields, which often arrive as strings."""

    if value is None or value == "":
        return 0.0
    return float(value)
