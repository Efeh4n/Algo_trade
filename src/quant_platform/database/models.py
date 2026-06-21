"""SQLAlchemy ORM models for persisted trading-platform state."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all database models."""


class MarketBarModel(Base):
    """Normalized OHLCV market bar."""

    __tablename__ = "market_bars"
    __table_args__ = (
        UniqueConstraint(
            "symbol",
            "timestamp",
            "frequency",
            name="uq_market_bars_symbol_timestamp_frequency",
        ),
        Index("ix_market_bars_symbol_timestamp", "symbol", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    frequency: Mapped[str] = mapped_column(String(16), nullable=False, default="1d")
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    adj_close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[float] = mapped_column(Float, nullable=False)
    returns: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    dividends: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    stock_splits: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)


class SignalModel(Base):
    """Strategy signal event."""

    __tablename__ = "signals"
    __table_args__ = (Index("ix_signals_timestamp_symbol", "timestamp", "symbol"),)

    signal_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    strategy_name: Mapped[str] = mapped_column(String(128), nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    direction: Mapped[str] = mapped_column(String(16), nullable=False)
    strength: Mapped[float] = mapped_column(Float, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)


class OrderModel(Base):
    """Order event and lifecycle state."""

    __tablename__ = "orders"
    __table_args__ = (Index("ix_orders_timestamp_symbol", "timestamp", "symbol"),)

    order_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    quantity: Mapped[float] = mapped_column(Float, nullable=False)
    order_type: Mapped[str] = mapped_column(String(32), nullable=False)
    limit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    stop_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    time_in_force: Mapped[str] = mapped_column(String(16), nullable=False)
    strategy_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    signal_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("signals.signal_id"),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)

    signal: Mapped[SignalModel | None] = relationship("SignalModel")
    fills: Mapped[list[FillModel]] = relationship(
        "FillModel",
        back_populates="order",
        cascade="all, delete-orphan",
    )


class FillModel(Base):
    """Executed fill event."""

    __tablename__ = "fills"
    __table_args__ = (Index("ix_fills_timestamp_symbol", "timestamp", "symbol"),)

    fill_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    order_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("orders.order_id"),
        nullable=True,
    )
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    quantity: Mapped[float] = mapped_column(Float, nullable=False)
    fill_price: Mapped[float] = mapped_column(Float, nullable=False)
    commission: Mapped[float] = mapped_column(Float, nullable=False)
    slippage: Mapped[float] = mapped_column(Float, nullable=False)
    market_impact: Mapped[float] = mapped_column(Float, nullable=False)
    remaining_quantity: Mapped[float] = mapped_column(Float, nullable=False)
    liquidity_flag: Mapped[str] = mapped_column(String(32), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)

    order: Mapped[OrderModel | None] = relationship("OrderModel", back_populates="fills")


class PositionModel(Base):
    """Point-in-time position state."""

    __tablename__ = "positions"
    __table_args__ = (
        UniqueConstraint("timestamp", "symbol", name="uq_positions_timestamp_symbol"),
        Index("ix_positions_symbol_timestamp", "symbol", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    quantity: Mapped[float] = mapped_column(Float, nullable=False)
    avg_price: Mapped[float] = mapped_column(Float, nullable=False)
    realized_pnl: Mapped[float] = mapped_column(Float, nullable=False)
    total_commission: Mapped[float] = mapped_column(Float, nullable=False)
    total_slippage: Mapped[float] = mapped_column(Float, nullable=False)
    total_market_impact: Mapped[float] = mapped_column(Float, nullable=False)


class PortfolioSnapshotModel(Base):
    """Point-in-time portfolio-level accounting snapshot."""

    __tablename__ = "portfolio_snapshots"
    __table_args__ = (Index("ix_portfolio_snapshots_timestamp", "timestamp"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    cash: Mapped[float] = mapped_column(Float, nullable=False)
    equity: Mapped[float] = mapped_column(Float, nullable=False)
    positions_value: Mapped[float] = mapped_column(Float, nullable=False)
    gross_exposure: Mapped[float] = mapped_column(Float, nullable=False)
    net_exposure: Mapped[float] = mapped_column(Float, nullable=False)
    leverage: Mapped[float] = mapped_column(Float, nullable=False)
    realized_pnl: Mapped[float] = mapped_column(Float, nullable=False)
    unrealized_pnl: Mapped[float] = mapped_column(Float, nullable=False)
    total_commission: Mapped[float] = mapped_column(Float, nullable=False)
    total_slippage: Mapped[float] = mapped_column(Float, nullable=False)
    total_market_impact: Mapped[float] = mapped_column(Float, nullable=False)
    position_count: Mapped[int] = mapped_column(Integer, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)


class StrategyStateModel(Base):
    """Serialized strategy runtime state."""

    __tablename__ = "strategy_state"
    __table_args__ = (Index("ix_strategy_state_name_timestamp", "strategy_name", "timestamp"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    strategy_name: Mapped[str] = mapped_column(String(128), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    state: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class RiskEventModel(Base):
    """Risk warning, rejection, or kill-switch event."""

    __tablename__ = "risk_events"
    __table_args__ = (Index("ix_risk_events_timestamp_code", "timestamp", "code"),)

    risk_event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    message: Mapped[str] = mapped_column(String(512), nullable=False)
    code: Mapped[str] = mapped_column(String(64), nullable=False)
    order_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    symbol: Mapped[str | None] = mapped_column(String(32), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)


class RiskStateModel(Base):
    """Serialized risk-manager state."""

    __tablename__ = "risk_state"
    __table_args__ = (Index("ix_risk_state_timestamp", "timestamp"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    state: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class PerformanceMetricModel(Base):
    """Named scalar performance or risk metric."""

    __tablename__ = "performance_metrics"
    __table_args__ = (
        UniqueConstraint(
            "timestamp",
            "scope",
            "metric_name",
            name="uq_performance_metrics_timestamp_scope_metric",
        ),
        Index("ix_performance_metrics_scope_timestamp", "scope", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    scope: Mapped[str] = mapped_column(String(128), nullable=False, default="portfolio")
    metric_name: Mapped[str] = mapped_column(String(128), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)

