"""Tests for paper-position CLI formatting helpers."""

from __future__ import annotations

from quant_platform.broker import (
    BrokerAccount,
    BrokerCryptoQuote,
    BrokerCryptoTrade,
    BrokerPosition,
)
from quant_platform.cli import (
    _filter_positions,
    _latest_crypto_trades,
    _positions_report,
    _quotes_report,
    _trades_report,
)


def test_filter_positions_matches_crypto_symbol_variants() -> None:
    """Symbol filtering should accept both BTCUSD and BTC/USD forms."""

    positions = [
        _position(symbol="BTC/USD"),
        _position(symbol="ETH/USD"),
    ]

    filtered = _filter_positions(positions, "btcusd")

    assert [position.symbol for position in filtered] == ["BTC/USD"]


def test_positions_report_includes_position_table_and_totals() -> None:
    """Position reports should include the key values needed for terminal watch."""

    report = _positions_report(
        BrokerAccount(
            account_id="acct-1",
            status="ACTIVE",
            currency="USD",
            cash=99_987.29,
            buying_power=399_949.16,
            portfolio_value=99_999.97,
        ),
        [
            _position(
                symbol="BTC/USD",
                quantity=0.0002,
                market_value=12.71,
                avg_entry_price=63_550,
                current_price=63_570,
                unrealized_pl=0.004,
                unrealized_plpc=0.000314,
            )
        ],
    )

    assert "BTC/USD" in report
    assert "0.0002" in report
    assert "$12.71" in report
    assert "$63,550.00" in report
    assert "0.03%" in report
    assert "Total unrealized P/L" in report


def test_positions_report_can_use_live_quote_midpoint() -> None:
    """Live quotes should update displayed market value and P/L."""

    report = _positions_report(
        BrokerAccount(
            account_id="acct-1",
            status="ACTIVE",
            currency="USD",
            cash=99_987.29,
            buying_power=399_949.16,
            portfolio_value=99_999.97,
        ),
        [
            _position(
                symbol="BTCUSD",
                quantity=0.0002,
                market_value=12.0,
                avg_entry_price=60_000,
                current_price=60_000,
                unrealized_pl=0.0,
                cost_basis=12.0,
            )
        ],
        quotes={
            "BTC/USD": BrokerCryptoQuote(
                symbol="BTC/USD",
                timestamp="2026-06-20T10:00:00Z",
                bid_price=63_500,
                bid_size=0.4,
                ask_price=63_510,
                ask_size=0.5,
            )
        },
    )

    assert "$12.70" in report
    assert "$63,505.00" in report
    assert "$0.70" in report


def test_positions_report_can_use_latest_trade_price() -> None:
    """Latest trades should update displayed market value and P/L."""

    report = _positions_report(
        BrokerAccount(
            account_id="acct-1",
            status="ACTIVE",
            currency="USD",
            cash=99_987.29,
            buying_power=399_949.16,
            portfolio_value=99_999.97,
        ),
        [
            _position(
                symbol="BTCUSD",
                quantity=0.0002,
                market_value=12.0,
                avg_entry_price=60_000,
                current_price=60_000,
                unrealized_pl=0.0,
                cost_basis=12.0,
            )
        ],
        trades={
            "BTC/USD": BrokerCryptoTrade(
                symbol="BTC/USD",
                trade_id="123",
                timestamp="2026-06-20T10:00:01Z",
                price=63_512.5,
                size=0.001,
                taker_side="B",
            )
        },
        price_source="trade",
        location="us-1",
    )

    assert "Live price source: trade (us-1)" in report
    assert "$12.70" in report
    assert "$63,512.50" in report
    assert "$0.70" in report


def test_quotes_report_formats_bid_ask_mid() -> None:
    """Quote reports should expose bid/ask/mid values for terminal watching."""

    report = _quotes_report(
        {
            "BTC/USD": BrokerCryptoQuote(
                symbol="BTC/USD",
                timestamp="2026-06-20T10:00:00Z",
                bid_price=63_500,
                bid_size=0.4,
                ask_price=63_510,
                ask_size=0.5,
            )
        },
        location="us-1",
    )

    assert "BTC/USD" in report
    assert "(us-1)" in report
    assert "$63,500.00" in report
    assert "$63,510.00" in report
    assert "$63,505.00" in report


def test_trades_report_formats_latest_trade_price() -> None:
    """Trade reports should expose latest trade price for terminal watching."""

    report = _trades_report(
        {
            "BTC/USD": BrokerCryptoTrade(
                symbol="BTC/USD",
                trade_id="123",
                timestamp="2026-06-20T10:00:01Z",
                price=63_512.5,
                size=0.001,
                taker_side="B",
            )
        },
        location="us-1",
    )

    assert "BTC/USD" in report
    assert "(us-1)" in report
    assert "$63,512.50" in report
    assert "0.001" in report


def test_latest_crypto_trades_auto_selects_freshest_location() -> None:
    """Auto location should keep the newest trade per symbol."""

    client = FakeCryptoDataClient()

    trades = _latest_crypto_trades(client, ["BTC/USD"], location="auto")

    assert trades["BTC/USD"].price == 101.0


class FakeCryptoDataClient:
    """Fake market-data client for auto-location helper tests."""

    def latest_crypto_trades(self, symbols: list[str], *, location: str):
        """Return location-specific fake trades."""

        assert symbols == ["BTC/USD"]
        timestamps = {
            "us": ("2026-06-21T06:00:00Z", 99.0),
            "us-1": ("2026-06-21T06:01:00Z", 100.0),
            "eu-1": ("2026-06-21T06:02:00Z", 101.0),
        }
        timestamp, price = timestamps[location]
        return {
            "BTC/USD": BrokerCryptoTrade(
                symbol="BTC/USD",
                trade_id=location,
                timestamp=timestamp,
                price=price,
                size=0.001,
            )
        }


def _position(
    *,
    symbol: str = "BTC/USD",
    quantity: float = 0.0002,
    market_value: float = 12.0,
    avg_entry_price: float = 60_000.0,
    current_price: float = 60_000.0,
    unrealized_pl: float = 0.0,
    unrealized_plpc: float = 0.0,
    cost_basis: float = 0.0,
) -> BrokerPosition:
    """Create a broker position for CLI helper tests."""

    return BrokerPosition(
        symbol=symbol,
        quantity=quantity,
        side="long",
        market_value=market_value,
        avg_entry_price=avg_entry_price,
        current_price=current_price,
        unrealized_pl=unrealized_pl,
        unrealized_plpc=unrealized_plpc,
        cost_basis=cost_basis,
    )
