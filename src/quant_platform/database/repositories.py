"""Repository classes for database persistence."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from quant_platform.database.models import (
    FillModel,
    MarketBarModel,
    OrderModel,
    PerformanceMetricModel,
    PortfolioSnapshotModel,
    PositionModel,
    RiskEventModel,
    RiskStateModel,
    SignalModel,
    StrategyStateModel,
)
from quant_platform.events import FillEvent, OrderEvent, RiskEvent, SignalEvent
from quant_platform.portfolio import PortfolioSnapshot, Position


class MarketDataRepository:
    """Repository for normalized market bars."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_market_bars(
        self,
        *,
        symbol: str,
        frequency: str,
        frame: pd.DataFrame,
    ) -> int:
        """Insert or update market bars from a normalized dataframe."""

        count = 0
        for timestamp, row in frame.iterrows():
            normalized_timestamp = _to_datetime(timestamp)
            model = self.session.scalar(
                select(MarketBarModel).where(
                    MarketBarModel.symbol == symbol.upper(),
                    MarketBarModel.timestamp == normalized_timestamp,
                    MarketBarModel.frequency == frequency,
                )
            )
            values = {
                "symbol": symbol.upper(),
                "timestamp": normalized_timestamp,
                "frequency": frequency,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "adj_close": float(row["adj_close"]),
                "volume": float(row["volume"]),
                "returns": float(row.get("returns", 0.0)),
                "dividends": float(row.get("dividends", 0.0)),
                "stock_splits": float(row.get("stock_splits", 0.0)),
            }
            if model is None:
                self.session.add(MarketBarModel(**values))
            else:
                for key, value in values.items():
                    setattr(model, key, value)
            count += 1
        return count

    def get_market_bars(self, *, symbol: str, frequency: str) -> pd.DataFrame:
        """Return market bars as a timestamp-indexed dataframe."""

        rows = self.session.scalars(
            select(MarketBarModel)
            .where(
                MarketBarModel.symbol == symbol.upper(),
                MarketBarModel.frequency == frequency,
            )
            .order_by(MarketBarModel.timestamp)
        ).all()
        records = [
            {
                "timestamp": row.timestamp,
                "open": row.open,
                "high": row.high,
                "low": row.low,
                "close": row.close,
                "adj_close": row.adj_close,
                "volume": row.volume,
                "returns": row.returns,
                "dividends": row.dividends,
                "stock_splits": row.stock_splits,
            }
            for row in rows
        ]
        if not records:
            return pd.DataFrame()
        frame = pd.DataFrame(records).set_index("timestamp").sort_index()
        frame.index = pd.to_datetime(frame.index, utc=True)
        return frame


class EventRepository:
    """Repository for signal, order, fill, and risk events."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add_signal(self, event: SignalEvent) -> SignalModel:
        """Persist a signal event."""

        model = SignalModel(
            signal_id=event.signal_id,
            timestamp=_to_datetime(event.timestamp),
            strategy_name=event.strategy_name,
            symbol=event.symbol,
            direction=event.direction.value,
            strength=event.strength,
            metadata_json=dict(event.metadata),
        )
        return self._merge(model)

    def add_order(self, event: OrderEvent) -> OrderModel:
        """Persist an order event."""

        model = OrderModel(
            order_id=event.order_id,
            timestamp=_to_datetime(event.timestamp),
            symbol=event.symbol,
            side=event.side.value,
            quantity=event.quantity,
            order_type=event.order_type.value,
            limit_price=event.limit_price,
            stop_price=event.stop_price,
            time_in_force=event.time_in_force.value,
            strategy_name=event.strategy_name,
            signal_id=event.signal_id,
            status=event.status.value,
            metadata_json=dict(event.metadata),
        )
        return self._merge(model)

    def add_fill(self, event: FillEvent) -> FillModel:
        """Persist a fill event."""

        model = FillModel(
            fill_id=event.fill_id,
            timestamp=_to_datetime(event.timestamp),
            order_id=event.order_id,
            symbol=event.symbol,
            side=event.side.value,
            quantity=event.quantity,
            fill_price=event.fill_price,
            commission=event.commission,
            slippage=event.slippage,
            market_impact=event.market_impact,
            remaining_quantity=event.remaining_quantity,
            liquidity_flag=event.liquidity_flag,
            metadata_json=dict(event.metadata),
        )
        return self._merge(model)

    def add_risk_event(self, event: RiskEvent) -> RiskEventModel:
        """Persist a risk event."""

        model = RiskEventModel(
            risk_event_id=event.risk_event_id,
            timestamp=_to_datetime(event.timestamp),
            severity=event.severity,
            message=event.message,
            code=event.code,
            order_id=event.order_id,
            symbol=event.symbol,
            metadata_json=dict(event.metadata),
        )
        return self._merge(model)

    def list_orders(self) -> list[OrderModel]:
        """Return orders ordered by timestamp."""

        return list(
            self.session.scalars(select(OrderModel).order_by(OrderModel.timestamp)).all()
        )

    def list_fills(self) -> list[FillModel]:
        """Return fills ordered by timestamp."""

        return list(
            self.session.scalars(select(FillModel).order_by(FillModel.timestamp)).all()
        )

    def _merge(self, model: Any) -> Any:
        """Merge a primary-keyed ORM model into the session."""

        merged = self.session.merge(model)
        self.session.flush()
        return merged


class PortfolioRepository:
    """Repository for positions and portfolio snapshots."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add_position(
        self,
        timestamp: pd.Timestamp | datetime | str,
        position: Position,
    ) -> PositionModel:
        """Persist a point-in-time position state."""

        normalized_timestamp = _to_datetime(timestamp)
        model = self.session.scalar(
            select(PositionModel).where(
                PositionModel.timestamp == normalized_timestamp,
                PositionModel.symbol == position.symbol,
            )
        )
        values = {
            "timestamp": normalized_timestamp,
            "symbol": position.symbol,
            "quantity": position.quantity,
            "avg_price": position.avg_price,
            "realized_pnl": position.realized_pnl,
            "total_commission": position.total_commission,
            "total_slippage": position.total_slippage,
            "total_market_impact": position.total_market_impact,
        }
        if model is None:
            model = PositionModel(**values)
            self.session.add(model)
        else:
            for key, value in values.items():
                setattr(model, key, value)
        self.session.flush()
        return model

    def add_snapshot(self, snapshot: PortfolioSnapshot) -> PortfolioSnapshotModel:
        """Persist a portfolio snapshot."""

        model = PortfolioSnapshotModel(
            timestamp=_to_datetime(snapshot.timestamp),
            cash=snapshot.cash,
            equity=snapshot.equity,
            positions_value=snapshot.positions_value,
            gross_exposure=snapshot.gross_exposure,
            net_exposure=snapshot.net_exposure,
            leverage=snapshot.leverage,
            realized_pnl=snapshot.realized_pnl,
            unrealized_pnl=snapshot.unrealized_pnl,
            total_commission=snapshot.total_commission,
            total_slippage=snapshot.total_slippage,
            total_market_impact=snapshot.total_market_impact,
            position_count=snapshot.position_count,
            metadata_json=dict(snapshot.metadata),
        )
        self.session.add(model)
        self.session.flush()
        return model

    def latest_snapshot(self) -> PortfolioSnapshotModel | None:
        """Return the latest portfolio snapshot."""

        return self.session.scalar(
            select(PortfolioSnapshotModel)
            .order_by(
                PortfolioSnapshotModel.timestamp.desc(),
                PortfolioSnapshotModel.id.desc(),
            )
            .limit(1)
        )


class StateRepository:
    """Repository for serialized strategy and risk state."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add_strategy_state(
        self,
        *,
        strategy_name: str,
        timestamp: pd.Timestamp | datetime | str,
        state: Mapping[str, Any],
    ) -> StrategyStateModel:
        """Persist serialized strategy state."""

        model = StrategyStateModel(
            strategy_name=strategy_name,
            timestamp=_to_datetime(timestamp),
            state=dict(state),
        )
        self.session.add(model)
        self.session.flush()
        return model

    def add_risk_state(
        self,
        *,
        timestamp: pd.Timestamp | datetime | str,
        state: Mapping[str, Any],
    ) -> RiskStateModel:
        """Persist serialized risk state."""

        model = RiskStateModel(timestamp=_to_datetime(timestamp), state=dict(state))
        self.session.add(model)
        self.session.flush()
        return model


class PerformanceRepository:
    """Repository for scalar performance metrics."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_metric(
        self,
        *,
        timestamp: pd.Timestamp | datetime | str,
        metric_name: str,
        metric_value: float,
        scope: str = "portfolio",
        metadata: Mapping[str, Any] | None = None,
    ) -> PerformanceMetricModel:
        """Insert or update a scalar performance metric."""

        normalized_timestamp = _to_datetime(timestamp)
        model = self.session.scalar(
            select(PerformanceMetricModel).where(
                PerformanceMetricModel.timestamp == normalized_timestamp,
                PerformanceMetricModel.scope == scope,
                PerformanceMetricModel.metric_name == metric_name,
            )
        )
        values = {
            "timestamp": normalized_timestamp,
            "scope": scope,
            "metric_name": metric_name,
            "metric_value": float(metric_value),
            "metadata_json": dict(metadata or {}),
        }
        if model is None:
            model = PerformanceMetricModel(**values)
            self.session.add(model)
        else:
            for key, value in values.items():
                setattr(model, key, value)
        self.session.flush()
        return model

    def list_metrics(self, *, scope: str = "portfolio") -> list[PerformanceMetricModel]:
        """Return metrics for a scope ordered by timestamp and name."""

        return list(
            self.session.scalars(
                select(PerformanceMetricModel)
                .where(PerformanceMetricModel.scope == scope)
                .order_by(
                    PerformanceMetricModel.timestamp,
                    PerformanceMetricModel.metric_name,
                )
            ).all()
        )


def _to_datetime(value: pd.Timestamp | datetime | str) -> datetime:
    """Normalize a timestamp-like value to a UTC-aware datetime."""

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC").to_pydatetime()
