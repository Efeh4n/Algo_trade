"""Tests for runnable research workflows."""

from __future__ import annotations

from quant_platform.config.loader import load_config
from quant_platform.research import run_pair_selection_research


def test_synthetic_pair_research_runs_with_default_config() -> None:
    """Synthetic fallback should produce at least one candidate with default filters."""

    config = load_config()

    result = run_pair_selection_research(config, synthetic=True)

    assert result.source == "synthetic"
    assert result.price_matrix.shape[1] == len(config.strategy.universe)
    assert result.candidates

