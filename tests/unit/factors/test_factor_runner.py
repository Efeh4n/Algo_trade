"""Tests for runnable factor research workflow."""

from __future__ import annotations

from quant_platform.config.loader import load_config
from quant_platform.factors.runner import run_factor_research


def test_synthetic_factor_research_runs() -> None:
    """Synthetic factor research should produce analytics for default factors."""

    config = load_config()

    result = run_factor_research(config, synthetic=True)

    assert result.source == "synthetic"
    assert result.prices.shape[1] == len(config.strategy.universe)
    assert "momentum" in result.analytics
    assert not result.factor_correlation.empty

