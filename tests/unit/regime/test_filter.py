"""Tests for lagged stress-regime classification."""

from __future__ import annotations

import pandas as pd

from quant_platform.config.loader import load_config
from quant_platform.regime import RegimeFilter


def test_regime_filter_lags_vix_stress_signal() -> None:
    """A current VIX spike should only affect later regime labels."""

    config = load_config().strategy.regime_filter.model_copy(
        update={
            "vix_lookback": 3,
            "vix_percentile_threshold": 0.80,
            "lag_regime_by_bars": 1,
        }
    )
    macro = pd.DataFrame(
        {"VIXCLS": [10.0, 10.0, 9.0, 100.0, 10.0]},
        index=pd.date_range("2024-01-01", periods=5, tz="UTC"),
    )

    regimes = RegimeFilter(config).classify(macro=macro)

    assert bool(regimes.loc["2024-01-04", "vix_stress"]) is False
    assert bool(regimes.loc["2024-01-05", "vix_stress"]) is True
    assert bool(regimes.loc["2024-01-05", "is_stress"]) is True


def test_regime_filter_detects_lagged_yield_curve_inversion() -> None:
    """Yield-curve inversion should be lagged before classification."""

    config = load_config().strategy.regime_filter.model_copy(
        update={"lag_regime_by_bars": 1}
    )
    macro = pd.DataFrame(
        {"T10Y2Y": [0.10, -0.20]},
        index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
    )

    regimes = RegimeFilter(config).classify(macro=macro)

    assert bool(regimes.loc["2024-01-01", "yield_curve_inverted"]) is False
    assert bool(regimes.loc["2024-01-02", "yield_curve_inverted"]) is False


def test_regime_state_at_returns_latest_state() -> None:
    """state_at should return the latest regime at or before the requested timestamp."""

    config = load_config().strategy.regime_filter.model_copy(
        update={
            "vix_lookback": 3,
            "vix_percentile_threshold": 0.80,
            "lag_regime_by_bars": 1,
        }
    )
    macro = pd.DataFrame(
        {"VIXCLS": [10.0, 10.0, 9.0, 100.0, 10.0]},
        index=pd.date_range("2024-01-01", periods=5, tz="UTC"),
    )

    state = RegimeFilter(config).state_at("2024-01-05T12:00:00Z", macro=macro)

    assert state.is_stress is True
    assert state.stress_score == 1
    assert state.reasons == ("vix",)
