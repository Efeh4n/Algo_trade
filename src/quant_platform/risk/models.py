"""Risk-management data models."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from quant_platform.events.types import RiskEvent


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """Decision returned by risk checks for a proposed order."""

    approved: bool
    reason: str
    code: str
    risk_events: tuple[RiskEvent, ...] = field(default_factory=tuple)


@dataclass(slots=True)
class RiskState:
    """Mutable risk state used by kill-switch checks."""

    peak_equity: float
    current_equity: float
    current_drawdown_pct: float = 0.0
    daily_start_equity: float | None = None
    daily_start_date: pd.Timestamp | None = None
    daily_loss_pct: float = 0.0
    kill_switch_active: bool = False
    kill_switch_reason: str | None = None

    def update_equity(self, timestamp: pd.Timestamp, equity: float) -> None:
        """Update peak, drawdown, and daily-loss state from an equity mark."""

        normalized_date = timestamp.normalize()
        self.current_equity = equity
        if self.daily_start_date is None or normalized_date != self.daily_start_date:
            self.daily_start_date = normalized_date
            self.daily_start_equity = equity
            self.daily_loss_pct = 0.0
        if equity > self.peak_equity:
            self.peak_equity = equity
        self.current_drawdown_pct = (
            0.0 if self.peak_equity <= 0.0 else 1.0 - (equity / self.peak_equity)
        )
        if self.daily_start_equity and self.daily_start_equity > 0.0:
            self.daily_loss_pct = max(0.0, 1.0 - (equity / self.daily_start_equity))

    def activate_kill_switch(self, reason: str) -> None:
        """Activate the kill switch with a human-readable reason."""

        self.kill_switch_active = True
        self.kill_switch_reason = reason

    def reset_kill_switch(self) -> None:
        """Clear the kill-switch state."""

        self.kill_switch_active = False
        self.kill_switch_reason = None

