"""Research model objects for statistical arbitrage."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PairCandidate:
    """Diagnostics for a selected statistical arbitrage pair."""

    symbol_a: str
    symbol_b: str
    correlation: float
    cointegration_pvalue: float
    adf_pvalue: float
    hedge_ratio: float
    half_life: float
    observations: int
    score: float
    hurst_exponent: float | None = None

    @property
    def pair_id(self) -> str:
        """Return a stable pair identifier."""

        return f"{self.symbol_a}/{self.symbol_b}"

