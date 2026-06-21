"""Tests for runnable volatility research workflow."""

from __future__ import annotations

from quant_platform.config.loader import load_config
from quant_platform.volatility import run_volatility_research, synthetic_volatility_returns


def test_synthetic_volatility_returns_are_deterministic() -> None:
    """Synthetic volatility data should be reproducible from config seed."""

    config = load_config()

    left = synthetic_volatility_returns(config)
    right = synthetic_volatility_returns(config)

    assert left.equals(right)
    assert len(left) == 420


def test_synthetic_volatility_research_runs() -> None:
    """Synthetic volatility research should score all configured models."""

    config = load_config()

    result = run_volatility_research(config, synthetic=True)

    assert result.source == "synthetic"
    assert set(result.forecasts) == {
        "historical",
        "ewma",
        "garch",
        "har_rv",
        "random_forest",
        "gradient_boosting",
    }
    assert not result.scores.empty
    assert result.scores["observations"].gt(0).all()

