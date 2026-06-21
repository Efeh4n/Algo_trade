"""Regime classification model objects."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True, slots=True)
class RegimeState:
    """Point-in-time stress-regime classification."""

    timestamp: pd.Timestamp
    is_stress: bool
    stress_score: int
    reasons: tuple[str, ...] = field(default_factory=tuple)

