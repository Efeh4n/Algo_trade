"""Tests for data storage helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from quant_platform.data.storage import ParquetDataStore, merge_incremental_data


def test_parquet_store_roundtrip(tmp_path) -> None:
    """Parquet cache should preserve dataframe contents and index."""

    pytest.importorskip("pyarrow")
    store = ParquetDataStore(tmp_path)
    frame = pd.DataFrame(
        {"value": [1.0, 2.0]},
        index=pd.DatetimeIndex(
            ["2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z"],
            name="timestamp",
        ),
    )

    path = store.macro_path("DGS10")
    store.save_frame(frame, path)
    loaded = store.load_frame(path)

    assert loaded is not None
    pd.testing.assert_frame_equal(loaded, frame)


def test_merge_incremental_data_keeps_latest_duplicate() -> None:
    """Incremental merge should replace overlapping rows with new values."""

    index = pd.DatetimeIndex(
        ["2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z"],
        name="timestamp",
    )
    existing = pd.DataFrame({"value": [1.0, 2.0]}, index=index)
    new = pd.DataFrame({"value": [3.0]}, index=index[-1:])

    merged = merge_incremental_data(existing, new)

    assert len(merged) == 2
    assert merged.iloc[-1]["value"] == 3.0
