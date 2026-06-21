"""Tests for volatility-targeted position sizing."""

from __future__ import annotations

import pytest

from quant_platform.config.loader import load_config
from quant_platform.risk import PositionSizer


def test_position_sizer_applies_volatility_target() -> None:
    """Target size should scale by target volatility divided by forecast volatility."""

    config = load_config()
    sizer = PositionSizer(config.risk)

    result = sizer.target_quantity(
        equity=100_000.0,
        price=100.0,
        base_weight=0.20,
        forecast_volatility=0.20,
    )

    assert result.volatility_multiplier == 0.5
    assert result.target_notional == 10_000.0
    assert result.quantity == 100.0
    assert result.capped_by_limit is False


def test_position_sizer_caps_at_symbol_weight() -> None:
    """Sizing should honor the configured maximum symbol weight."""

    config = load_config()
    sizer = PositionSizer(config.risk)

    result = sizer.target_quantity(
        equity=100_000.0,
        price=100.0,
        base_weight=1.0,
        forecast_volatility=0.05,
    )

    assert result.target_notional == 25_000.0
    assert result.quantity == 250.0
    assert result.capped_by_limit is True


def test_position_sizer_rejects_invalid_forecast_volatility() -> None:
    """Forecast volatility must be positive."""

    config = load_config()
    sizer = PositionSizer(config.risk)

    with pytest.raises(ValueError, match="forecast_volatility"):
        sizer.volatility_multiplier(0.0)

