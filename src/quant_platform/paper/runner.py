"""Safe paper-trading runners for broker-backed smoke tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from quant_platform.broker import BrokerAccount, BrokerAsset, BrokerOrder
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
from quant_platform.exceptions import BrokerError, ConfigurationError

CRYPTO_QUOTE_SUFFIXES = ("USDT", "USDC", "USD", "BTC")


class PaperTradingClient(Protocol):
    """Subset of broker methods required by the paper-trading runner."""

    def get_account(self) -> BrokerAccount:
        """Return account state."""

    def list_assets(self, *, asset_class: str | None = None) -> list[BrokerAsset]:
        """Return assets available through the broker."""

    def submit_order(self, order: OrderEvent) -> BrokerOrder:
        """Submit an order to the broker."""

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
class PaperTradeRequest:
    """User-facing request for one guarded paper-trading order."""

    symbol: str = "BTC/USD"
    side: OrderSide = OrderSide.BUY
    quantity: float = 0.0002
    notional: float | None = None
    risk_pct: float | None = None
    stop_loss_pct: float | None = None
    order_type: OrderType = OrderType.MARKET
    time_in_force: TimeInForce = TimeInForce.GTC
    limit_price: float | None = None
    stop_price: float | None = None
    strategy_name: str = "manual_crypto_smoke"
    submit: bool = False
    persist: bool = True


@dataclass(frozen=True, slots=True)
class PaperOrderIntent:
    """Sized paper order intent before broker submission."""

    timestamp: datetime
    symbol: str
    side: OrderSide
    quantity: float | None
    notional: float | None
    order_type: OrderType
    time_in_force: TimeInForce
    limit_price: float | None
    stop_price: float | None
    client_order_id: str = field(default_factory=lambda: new_event_id("ord"))
    strategy_name: str = "manual_crypto_smoke"
    metadata: dict[str, float | str | bool] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PaperTradeResult:
    """Result of a guarded paper-trading run."""

    account: BrokerAccount
    asset: BrokerAsset
    order: PaperOrderIntent
    submitted: bool
    broker_order: BrokerOrder | None = None
    persisted: bool = False


def run_crypto_paper_trade(
    request: PaperTradeRequest,
    *,
    client: PaperTradingClient,
    database_settings: DatabaseSettings | None = None,
) -> PaperTradeResult:
    """Validate and optionally submit one Alpaca crypto paper order."""

    _validate_crypto_request(request)
    account = client.get_account()
    asset = _find_crypto_asset(client, request.symbol)
    order = build_crypto_order(request, account=account)
    broker_order: BrokerOrder | None = None
    persisted = False

    if request.submit:
        broker_order = client.submit_crypto_order(
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            notional=order.notional,
            order_type=order.order_type,
            time_in_force=order.time_in_force,
            limit_price=order.limit_price,
            stop_price=order.stop_price,
            client_order_id=order.client_order_id,
        )
        if request.persist and database_settings is not None:
            persisted = _persist_order(database_settings, order, broker_order)

    return PaperTradeResult(
        account=account,
        asset=asset,
        order=order,
        submitted=request.submit,
        broker_order=broker_order,
        persisted=persisted,
    )


def build_crypto_order(
    request: PaperTradeRequest,
    *,
    account: BrokerAccount | None = None,
) -> PaperOrderIntent:
    """Build a sized paper order intent for one crypto order."""

    quantity, notional, sizing_metadata = _resolve_order_size(request, account)
    return PaperOrderIntent(
        timestamp=datetime.now(UTC),
        symbol=normalize_crypto_symbol(request.symbol),
        side=request.side,
        quantity=quantity,
        notional=notional,
        order_type=request.order_type,
        limit_price=request.limit_price,
        stop_price=request.stop_price,
        time_in_force=request.time_in_force,
        strategy_name=request.strategy_name,
        metadata={
            "asset_class": "crypto",
            "dry_run": not request.submit,
            "source": "paper_trade_cli",
            **sizing_metadata,
        },
    )


def normalize_crypto_symbol(symbol: str) -> str:
    """Normalize common crypto-pair formats to Alpaca slash symbology."""

    normalized = symbol.strip().upper().replace("-", "/")
    if "/" in normalized:
        return normalized
    for suffix in CRYPTO_QUOTE_SUFFIXES:
        if normalized.endswith(suffix) and len(normalized) > len(suffix):
            return f"{normalized[: -len(suffix)]}/{suffix}"
    return normalized


def _validate_crypto_request(request: PaperTradeRequest) -> None:
    """Validate crypto order constraints before any broker submission."""

    if request.quantity <= 0.0:
        msg = "Crypto paper order quantity must be positive."
        raise ConfigurationError(msg)
    if request.notional is not None and request.notional <= 0.0:
        msg = "Crypto paper order notional must be positive."
        raise ConfigurationError(msg)
    if (request.risk_pct is None) != (request.stop_loss_pct is None):
        msg = "Risk-based sizing requires both risk_pct and stop_loss_pct."
        raise ConfigurationError(msg)
    if request.risk_pct is not None and request.notional is not None:
        msg = "Use either explicit notional or risk-based sizing, not both."
        raise ConfigurationError(msg)
    if request.risk_pct is not None and request.risk_pct <= 0.0:
        msg = "Risk percentage must be positive."
        raise ConfigurationError(msg)
    if request.stop_loss_pct is not None and request.stop_loss_pct <= 0.0:
        msg = "Stop-loss percentage must be positive."
        raise ConfigurationError(msg)
    if request.order_type is OrderType.STOP:
        msg = "Alpaca crypto orders support market, limit, and stop_limit only."
        raise ConfigurationError(msg)
    if request.time_in_force not in {TimeInForce.GTC, TimeInForce.IOC}:
        msg = "Alpaca crypto orders support gtc and ioc time-in-force only."
        raise ConfigurationError(msg)


def _find_crypto_asset(client: PaperTradingClient, symbol: str) -> BrokerAsset:
    """Find and validate a tradable crypto asset."""

    normalized_symbol = normalize_crypto_symbol(symbol)
    assets = client.list_assets(asset_class="crypto")
    for asset in assets:
        if normalize_crypto_symbol(asset.symbol) == normalized_symbol:
            if not asset.tradable:
                msg = f"Crypto asset {normalized_symbol} is not tradable."
                raise BrokerError(msg)
            return asset
    msg = f"Crypto asset {normalized_symbol} was not found in Alpaca assets."
    raise BrokerError(msg)


def _resolve_order_size(
    request: PaperTradeRequest,
    account: BrokerAccount | None,
) -> tuple[float | None, float | None, dict[str, float | str]]:
    """Resolve quantity or notional sizing from explicit or risk inputs."""

    if request.risk_pct is not None and request.stop_loss_pct is not None:
        if account is None:
            msg = "Risk-based sizing requires account equity."
            raise ConfigurationError(msg)
        risk_fraction = request.risk_pct / 100.0
        stop_fraction = request.stop_loss_pct / 100.0
        risk_dollars = account.portfolio_value * risk_fraction
        notional = risk_dollars / stop_fraction
        return (
            None,
            notional,
            {
                "sizing_method": "risk_pct",
                "risk_pct": request.risk_pct,
                "stop_loss_pct": request.stop_loss_pct,
                "risk_dollars": risk_dollars,
                "notional": notional,
            },
        )
    if request.notional is not None:
        return None, request.notional, {"sizing_method": "notional"}
    return request.quantity, None, {"sizing_method": "quantity"}


def _persist_order(
    database_settings: DatabaseSettings,
    intent: PaperOrderIntent,
    broker_order: BrokerOrder,
) -> bool:
    """Persist a submitted paper order to the configured database."""

    quantity = broker_order.quantity if broker_order.quantity > 0.0 else intent.quantity
    if quantity is None or quantity <= 0.0:
        return False
    order = OrderEvent(
        timestamp=intent.timestamp,
        symbol=intent.symbol,
        side=intent.side,
        quantity=quantity,
        order_type=intent.order_type,
        limit_price=intent.limit_price,
        stop_price=intent.stop_price,
        time_in_force=intent.time_in_force,
        strategy_name=intent.strategy_name,
        order_id=intent.client_order_id,
        status=OrderStatus.SUBMITTED,
        metadata={
            **intent.metadata,
            "broker": "alpaca",
            "broker_order_id": broker_order.order_id,
            "broker_status": broker_order.status,
            "broker_notional": broker_order.notional or intent.notional,
        },
    )
    manager = DatabaseManager(database_settings)
    manager.create_all()
    with manager.session() as session:
        EventRepository(session).add_order(order)
    return True
