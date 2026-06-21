"""Tests for market data cleaning and validation."""

from __future__ import annotations

import pandas as pd

from quant_platform.data.cleaning import clean_macro_frame, clean_price_frame
from quant_platform.data.validation import validate_macro_frame, validate_price_frame


def test_clean_price_frame_normalizes_and_deduplicates() -> None:
    """Price cleaning should normalize schema, timezone, duplicates, and returns."""

    index = pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"])
    raw = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [101.0, 102.0, 103.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [100.5, 101.5, 102.5],
            "Adj Close": [100.5, 101.5, 102.5],
            "Volume": [1000, 1100, 1200],
        },
        index=index,
    )

    result = clean_price_frame(raw, symbol="SPY", frequency="1d")

    assert len(result.frame) == 2
    assert result.report.duplicate_rows_removed == 1
    assert result.frame.index.tz is not None
    assert "returns" in result.frame.columns
    validate_price_frame(result.frame, "SPY")


def test_clean_macro_frame_normalizes_value_series() -> None:
    """Macro cleaning should produce a timestamp-indexed value dataframe."""

    raw = pd.Series(
        [1.0, 1.1],
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        name="DGS10",
    )

    result = clean_macro_frame(raw, "DGS10")

    assert list(result.frame.columns) == ["value"]
    assert result.frame.index.tz is not None
    validate_macro_frame(result.frame, "DGS10")

