"""Tests for cross-sectional factor preprocessing."""

from __future__ import annotations

import pandas as pd
import pytest

from quant_platform.factors import (
    beta_neutralize,
    fill_missing_cross_section,
    neutralize_by_group,
    winsorize_cross_section,
    zscore_cross_section,
)


def factor_frame() -> pd.DataFrame:
    """Create a small factor matrix."""

    return pd.DataFrame(
        {
            "A": [1.0, 2.0],
            "B": [2.0, None],
            "C": [100.0, 4.0],
            "D": [4.0, 5.0],
        },
        index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
    )


def test_winsorize_cross_section_clips_outlier() -> None:
    """Winsorization should clip row-level outliers."""

    winsorized = winsorize_cross_section(
        factor_frame(),
        lower_quantile=0.0,
        upper_quantile=0.75,
    )

    assert winsorized.loc["2024-01-01", "C"] < 100.0


def test_fill_missing_cross_section_uses_row_median() -> None:
    """Missing values should be filled with same-date cross-sectional medians."""

    filled = fill_missing_cross_section(factor_frame(), method="median")

    assert filled.loc["2024-01-02", "B"] == 4.0


def test_zscore_cross_section_has_zero_row_mean() -> None:
    """Z-scored rows should have approximately zero mean."""

    zscores = zscore_cross_section(fill_missing_cross_section(factor_frame()))

    assert zscores.mean(axis=1).abs().max() == pytest.approx(0.0)


def test_neutralize_by_group_demeans_within_sector() -> None:
    """Sector neutralization should remove group means per date."""

    values = pd.DataFrame(
        {"A": [1.0], "B": [3.0], "C": [10.0], "D": [14.0]},
        index=pd.DatetimeIndex(["2024-01-01T00:00:00Z"]),
    )
    neutralized = neutralize_by_group(
        values,
        {"A": "Tech", "B": "Tech", "C": "Energy", "D": "Energy"},
    )

    assert neutralized.loc["2024-01-01", ["A", "B"]].sum() == pytest.approx(0.0)
    assert neutralized.loc["2024-01-01", ["C", "D"]].sum() == pytest.approx(0.0)


def test_beta_neutralize_removes_linear_beta_exposure() -> None:
    """Beta neutralization should leave residuals uncorrelated with beta."""

    values = pd.DataFrame(
        {"A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0]},
        index=pd.DatetimeIndex(["2024-01-01T00:00:00Z"]),
    )
    betas = pd.Series({"A": 0.5, "B": 1.0, "C": 1.5, "D": 2.0})

    residuals = beta_neutralize(values, betas)

    assert residuals.loc["2024-01-01"].abs().max() == pytest.approx(0.0)

