"""Tests for CLI error formatting."""

from __future__ import annotations

from quant_platform.cli import _format_cli_error
from quant_platform.exceptions import BrokerError


def test_minimum_crypto_notional_error_adds_actionable_hint() -> None:
    """Alpaca's minimum-notional rejection should get a clear CLI hint."""

    message = _format_cli_error(
        BrokerError(
            "Alpaca API POST /v2/orders failed with 403: "
            "cost basis must be >= minimal amount of order 10"
        )
    )

    assert "No paper order was placed" in message
    assert "--qty 0.0002" in message
