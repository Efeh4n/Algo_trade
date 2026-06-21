"""Integration tests for the SQL database layer."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import inspect, select

from quant_platform.config.models import DatabaseSettings
from quant_platform.database import (
    DatabaseManager,
    EventRepository,
    MarketDataRepository,
    PerformanceRepository,
    PortfolioRepository,
    StateRepository,
)
from quant_platform.database.models import RiskStateModel, StrategyStateModel
from quant_platform.events import (
    FillEvent,
    OrderEvent,
    OrderSide,
    RiskEvent,
    SignalDirection,
    SignalEvent,
)
from quant_platform.portfolio import PortfolioSnapshot, Position


def _db_manager(tmp_path) -> DatabaseManager:
    settings = DatabaseSettings(sqlite_path=tmp_path / "nested" / "quant.db")
    manager = DatabaseManager(settings)
    manager.create_all()
    return manager


def test_database_manager_creates_expected_tables(tmp_path) -> None:
    """Schema creation should materialize all ORM tables."""

    manager = _db_manager(tmp_path)

    table_names = set(inspect(manager.engine).get_table_names())

    assert {
        "fills",
        "market_bars",
        "orders",
        "performance_metrics",
        "portfolio_snapshots",
        "positions",
        "risk_events",
        "risk_state",
        "signals",
        "strategy_state",
    } <= table_names


def test_market_data_repository_upserts_and_reads_bars(tmp_path) -> None:
    """Market bars should round-trip as a UTC timestamp-indexed dataframe."""

    manager = _db_manager(tmp_path)
    frame = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "adj_close": [101.0, 102.0],
            "volume": [1_000_000.0, 1_100_000.0],
            "returns": [0.0, 0.0099],
            "dividends": [0.0, 0.0],
            "stock_splits": [0.0, 0.0],
        },
        index=pd.to_datetime(["2024-01-02", "2024-01-03"], utc=True),
    )

    with manager.session() as session:
        repo = MarketDataRepository(session)
        assert repo.upsert_market_bars(symbol="spy", frequency="1d", frame=frame) == 2

    updated = frame.iloc[[0]].copy()
    updated.loc[:, "close"] = 101.5
    updated.loc[:, "adj_close"] = 101.5
    with manager.session() as session:
        repo = MarketDataRepository(session)
        assert repo.upsert_market_bars(symbol="SPY", frequency="1d", frame=updated) == 1

    with manager.session() as session:
        loaded = MarketDataRepository(session).get_market_bars(symbol="SPY", frequency="1d")

    assert list(loaded["close"]) == [101.5, 102.0]
    assert loaded.index.tz is not None


def test_event_repository_persists_signal_order_fill_and_risk_event(tmp_path) -> None:
    """Event repositories should preserve event IDs and order/fill links."""

    manager = _db_manager(tmp_path)
    signal = SignalEvent(
        timestamp="2024-01-02T14:30:00Z",
        strategy_name="pairs",
        symbol="spy",
        direction=SignalDirection.LONG,
        strength=0.75,
        metadata={"zscore": -2.1},
    )
    order = OrderEvent(
        timestamp="2024-01-02T14:31:00Z",
        symbol="SPY",
        side=OrderSide.BUY,
        quantity=10,
        signal_id=signal.signal_id,
        strategy_name="pairs",
        metadata={"route": "paper"},
    )
    fill = FillEvent(
        timestamp="2024-01-02T14:31:01Z",
        order_id=order.order_id,
        symbol="SPY",
        side=OrderSide.BUY,
        quantity=10,
        fill_price=101.25,
        commission=1.0,
        slippage=0.25,
        market_impact=0.1,
    )
    risk_event = RiskEvent(
        timestamp="2024-01-02T14:32:00Z",
        severity="warning",
        message="Gross exposure approaching limit.",
        code="GROSS_EXPOSURE",
        order_id=order.order_id,
        symbol="SPY",
    )

    with manager.session() as session:
        repo = EventRepository(session)
        repo.add_signal(signal)
        repo.add_order(order)
        repo.add_fill(fill)
        repo.add_risk_event(risk_event)

    with manager.session() as session:
        repo = EventRepository(session)
        orders = repo.list_orders()
        fills = repo.list_fills()

    assert [saved.order_id for saved in orders] == [order.order_id]
    assert fills[0].order_id == order.order_id
    assert fills[0].fill_id == fill.fill_id


def test_portfolio_repository_persists_positions_and_latest_snapshot(tmp_path) -> None:
    """Portfolio state should persist positions and retrieve the latest snapshot."""

    manager = _db_manager(tmp_path)
    timestamp = pd.Timestamp("2024-01-02T21:00:00Z")
    position = Position(
        symbol="SPY",
        quantity=10,
        avg_price=100.0,
        realized_pnl=25.0,
        total_commission=1.0,
        total_slippage=0.25,
        total_market_impact=0.1,
    )
    snapshot = PortfolioSnapshot(
        timestamp=timestamp,
        cash=9_000.0,
        equity=10_050.0,
        positions_value=1_050.0,
        gross_exposure=1_050.0,
        net_exposure=1_050.0,
        leverage=0.1045,
        realized_pnl=25.0,
        unrealized_pnl=25.0,
        total_commission=1.0,
        total_slippage=0.25,
        total_market_impact=0.1,
        position_count=1,
        metadata={"drawdown": 0.0},
    )

    with manager.session() as session:
        repo = PortfolioRepository(session)
        repo.add_position(timestamp, position)
        repo.add_snapshot(snapshot)

    with manager.session() as session:
        latest = PortfolioRepository(session).latest_snapshot()

    assert latest is not None
    assert latest.equity == 10_050.0
    assert latest.position_count == 1


def test_state_and_performance_repositories_persist_runtime_data(tmp_path) -> None:
    """State blobs should insert and metrics should upsert on their natural key."""

    manager = _db_manager(tmp_path)
    timestamp = pd.Timestamp("2024-01-02T21:00:00Z")

    with manager.session() as session:
        StateRepository(session).add_strategy_state(
            strategy_name="pairs",
            timestamp=timestamp,
            state={"lookback": 60, "open_pairs": ["SPY:QQQ"]},
        )
        StateRepository(session).add_risk_state(
            timestamp=timestamp,
            state={"kill_switch": False, "gross_exposure": 0.5},
        )
        performance = PerformanceRepository(session)
        performance.upsert_metric(
            timestamp=timestamp,
            metric_name="sharpe",
            metric_value=1.2,
            metadata={"window": 252},
        )
        performance.upsert_metric(
            timestamp=timestamp,
            metric_name="sharpe",
            metric_value=1.5,
            metadata={"window": 126},
        )

    with manager.session() as session:
        strategy_state = session.scalar(select(StrategyStateModel))
        risk_state = session.scalar(select(RiskStateModel))
        metrics = PerformanceRepository(session).list_metrics()

    assert strategy_state is not None
    assert strategy_state.state["lookback"] == 60
    assert risk_state is not None
    assert risk_state.state["kill_switch"] is False
    assert len(metrics) == 1
    assert metrics[0].metric_value == 1.5
    assert metrics[0].metadata_json == {"window": 126}
