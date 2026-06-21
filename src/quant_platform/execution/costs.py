"""Transaction cost and execution-price calculations."""

from __future__ import annotations

from dataclasses import dataclass

from quant_platform.config.models import CostConfig
from quant_platform.events.types import OrderSide


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Explicit and implicit costs for a simulated fill."""

    execution_price: float
    commission: float
    slippage: float
    market_impact: float


@dataclass(frozen=True, slots=True)
class TransactionCostModel:
    """Simple transaction-cost model using spread, slippage, and impact."""

    commission_per_share: float = 0.005
    minimum_commission: float = 1.0
    bid_ask_spread_bps: float = 1.0
    slippage_bps: float = 1.0
    market_impact_coefficient: float = 0.10

    @classmethod
    def from_config(cls, config: CostConfig) -> TransactionCostModel:
        """Build a transaction-cost model from risk config."""

        return cls(
            commission_per_share=config.commission_per_share,
            minimum_commission=config.minimum_commission,
            bid_ask_spread_bps=config.bid_ask_spread_bps,
            slippage_bps=config.slippage_bps,
            market_impact_coefficient=config.market_impact_coefficient,
        )

    def calculate(
        self,
        *,
        side: OrderSide,
        base_price: float,
        quantity: float,
        bar_volume: float,
    ) -> CostBreakdown:
        """Calculate execution price and cost components."""

        if base_price <= 0.0:
            msg = "base_price must be positive."
            raise ValueError(msg)
        if quantity <= 0.0:
            msg = "quantity must be positive."
            raise ValueError(msg)
        if bar_volume < 0.0:
            msg = "bar_volume cannot be negative."
            raise ValueError(msg)

        spread_component = base_price * (self.bid_ask_spread_bps / 20_000.0)
        slippage_component = base_price * (self.slippage_bps / 10_000.0)
        participation = 0.0 if bar_volume == 0.0 else min(quantity / bar_volume, 1.0)
        impact_component = (
            base_price * self.market_impact_coefficient * participation * 0.0001
        )
        price_adjustment = side.sign * (
            spread_component + slippage_component + impact_component
        )
        execution_price = max(base_price + price_adjustment, 0.01)
        commission = max(quantity * self.commission_per_share, self.minimum_commission)
        return CostBreakdown(
            execution_price=execution_price,
            commission=commission,
            slippage=slippage_component * quantity,
            market_impact=impact_component * quantity,
        )

