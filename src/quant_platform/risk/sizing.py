"""Volatility-targeted position sizing utilities."""

from __future__ import annotations

from dataclasses import dataclass

from quant_platform.config.models import RiskConfig


@dataclass(frozen=True, slots=True)
class PositionSizingResult:
    """Position sizing output for one proposed trade."""

    target_notional: float
    quantity: float
    volatility_multiplier: float
    capped_by_limit: bool


class PositionSizer:
    """Volatility-targeted position sizer with configurable caps."""

    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    def volatility_multiplier(self, forecast_volatility: float) -> float:
        """Return target_volatility / forecast_volatility with configured bounds."""

        if forecast_volatility <= 0.0:
            msg = "forecast_volatility must be positive."
            raise ValueError(msg)
        settings = self.config.volatility_targeting
        clipped_forecast = min(
            max(forecast_volatility, settings.forecast_floor),
            settings.forecast_ceiling,
        )
        raw_multiplier = settings.annualized_target_volatility / clipped_forecast
        return min(
            max(raw_multiplier, settings.min_scaling_multiplier),
            settings.max_scaling_multiplier,
        )

    def target_quantity(
        self,
        *,
        equity: float,
        price: float,
        base_weight: float,
        forecast_volatility: float,
    ) -> PositionSizingResult:
        """Calculate target quantity from equity, price, weight, and forecast vol."""

        if equity <= 0.0:
            msg = "equity must be positive."
            raise ValueError(msg)
        if price <= 0.0:
            msg = "price must be positive."
            raise ValueError(msg)
        if base_weight < 0.0:
            msg = "base_weight must be non-negative."
            raise ValueError(msg)

        multiplier = (
            self.volatility_multiplier(forecast_volatility)
            if self.config.volatility_targeting.enabled
            else 1.0
        )
        desired_notional = equity * base_weight * multiplier
        max_notional = equity * self.config.limits.max_symbol_weight
        target_notional = min(desired_notional, max_notional)
        return PositionSizingResult(
            target_notional=target_notional,
            quantity=target_notional / price,
            volatility_multiplier=multiplier,
            capped_by_limit=target_notional < desired_notional,
        )

