"""Tests for portfolio accounting and position PnL."""

from __future__ import annotations

from quant_platform.events import FillEvent, MarketEvent, OrderSide
from quant_platform.portfolio import Portfolio, Position


def make_fill(
    *,
    timestamp: str = "2024-01-02",
    order_id: str = "ord_1",
    side: OrderSide = OrderSide.BUY,
    quantity: float = 10.0,
    price: float = 100.0,
    commission: float = 1.0,
) -> FillEvent:
    """Create a deterministic fill event."""

    return FillEvent(
        timestamp=timestamp,
        order_id=order_id,
        symbol="SPY",
        side=side,
        quantity=quantity,
        fill_price=price,
        commission=commission,
        slippage=0.0,
        market_impact=0.0,
    )


def make_market_event(timestamp: str, close: float) -> MarketEvent:
    """Create a deterministic market event."""

    return MarketEvent(
        timestamp=timestamp,
        symbol="SPY",
        open=close,
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        adj_close=close,
        volume=1000.0,
    )


def test_long_position_cash_equity_and_pnl() -> None:
    """Buying and partially selling a long should update cash and PnL."""

    portfolio = Portfolio(initial_cash=10_000.0)
    portfolio.process_fill(make_fill(side=OrderSide.BUY, quantity=10, price=100))
    portfolio.update_market_event(make_market_event("2024-01-03", close=110))

    assert portfolio.cash == 8_999.0
    assert portfolio.equity() == 10_099.0
    assert portfolio.unrealized_pnl() == 100.0

    record = portfolio.process_fill(
        make_fill(
            timestamp="2024-01-04",
            order_id="ord_2",
            side=OrderSide.SELL,
            quantity=5,
            price=110,
        )
    )

    position = portfolio.position("SPY")
    assert position is not None
    assert position.quantity == 5.0
    assert position.avg_price == 100.0
    assert record.realized_pnl == 50.0
    assert portfolio.realized_pnl() == 50.0
    assert portfolio.cash == 9_548.0
    assert portfolio.equity() == 10_098.0
    assert portfolio.total_commission() == 2.0


def test_short_position_cash_equity_and_cover() -> None:
    """Selling short and covering lower should realize positive PnL."""

    portfolio = Portfolio(initial_cash=10_000.0)
    portfolio.process_fill(make_fill(side=OrderSide.SELL, quantity=10, price=100))
    portfolio.update_market_event(make_market_event("2024-01-03", close=90))

    assert portfolio.cash == 10_999.0
    assert portfolio.equity() == 10_099.0
    assert portfolio.unrealized_pnl() == 100.0

    record = portfolio.process_fill(
        make_fill(
            timestamp="2024-01-04",
            order_id="ord_2",
            side=OrderSide.BUY,
            quantity=10,
            price=90,
        )
    )

    position = portfolio.position("SPY")
    assert position is not None
    assert position.is_flat
    assert record.realized_pnl == 100.0
    assert portfolio.cash == 10_098.0
    assert portfolio.equity() == 10_098.0


def test_position_reversal_sets_new_average_price() -> None:
    """A fill larger than the open quantity should close and reverse."""

    position = Position(symbol="SPY")
    position.apply_fill(make_fill(side=OrderSide.BUY, quantity=10, price=100))
    realized = position.apply_fill(
        make_fill(
            timestamp="2024-01-03",
            order_id="ord_2",
            side=OrderSide.SELL,
            quantity=15,
            price=110,
        )
    )

    assert realized == 100.0
    assert position.quantity == -5.0
    assert position.avg_price == 110.0
    assert position.realized_pnl == 100.0


def test_portfolio_snapshot_exposure_and_leverage() -> None:
    """Snapshot should include signed and gross exposure metrics."""

    portfolio = Portfolio(initial_cash=10_000.0)
    portfolio.process_fill(make_fill(side=OrderSide.BUY, quantity=10, price=100))
    portfolio.update_market_event(make_market_event("2024-01-03", close=110))

    snapshot = portfolio.snapshot("2024-01-03")

    assert snapshot.cash == 8_999.0
    assert snapshot.equity == 10_099.0
    assert snapshot.positions_value == 1_100.0
    assert snapshot.gross_exposure == 1_100.0
    assert snapshot.net_exposure == 1_100.0
    assert round(snapshot.leverage, 6) == round(1_100.0 / 10_099.0, 6)
    assert snapshot.position_count == 1

