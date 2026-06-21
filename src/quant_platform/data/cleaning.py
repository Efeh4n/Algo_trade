"""Cleaning and normalization routines for downloaded data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import tzinfo
from zoneinfo import ZoneInfo

import pandas as pd

from quant_platform.data.schema import DataQualityReport


@dataclass(frozen=True)
class CleaningResult:
    """Dataframe plus a compact report describing cleaning actions."""

    frame: pd.DataFrame
    report: DataQualityReport


def normalize_datetime_index(
    frame: pd.DataFrame,
    source_timezone: str | tzinfo = "UTC",
) -> pd.DataFrame:
    """Return a copy with a UTC timezone-aware DatetimeIndex."""

    normalized = frame.copy()
    if not isinstance(normalized.index, pd.DatetimeIndex):
        normalized.index = pd.to_datetime(normalized.index, utc=False)
    if normalized.index.tz is None:
        timezone = (
            ZoneInfo(source_timezone)
            if isinstance(source_timezone, str)
            else source_timezone
        )
        normalized.index = normalized.index.tz_localize(timezone)
    normalized.index = normalized.index.tz_convert("UTC")
    normalized.index.name = "timestamp"
    return normalized.sort_index()


def remove_duplicate_timestamps(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove duplicate timestamps, keeping the latest observed row."""

    duplicate_count = int(frame.index.duplicated(keep="last").sum())
    if duplicate_count == 0:
        return frame, 0
    return frame.loc[~frame.index.duplicated(keep="last")].sort_index(), duplicate_count


def _standardize_price_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Map source-specific price column names to canonical names."""

    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Adj_Close": "adj_close",
        "Volume": "volume",
        "Dividends": "dividends",
        "Stock Splits": "stock_splits",
        "Stock_Splits": "stock_splits",
    }
    standardized = frame.rename(columns=rename_map)
    standardized.columns = [
        str(column).strip().lower().replace(" ", "_") for column in standardized.columns
    ]
    if "adj_close" not in standardized.columns and "close" in standardized.columns:
        standardized["adj_close"] = standardized["close"]
    if "dividends" not in standardized.columns:
        standardized["dividends"] = 0.0
    if "stock_splits" not in standardized.columns:
        standardized["stock_splits"] = 0.0
    return standardized


def clean_price_frame(
    raw_frame: pd.DataFrame,
    symbol: str,
    frequency: str,
    source_timezone: str = "UTC",
    forward_fill_limit: int = 5,
) -> CleaningResult:
    """Normalize OHLCV data, repair small gaps, and compute returns."""

    missing_before = int(raw_frame.isna().sum().sum())
    frame = _standardize_price_columns(raw_frame)
    frame = normalize_datetime_index(frame, source_timezone)
    frame, duplicates_removed = remove_duplicate_timestamps(frame)

    required_source_columns = ["open", "high", "low", "close", "adj_close", "volume"]
    for column in required_source_columns:
        if column not in frame.columns:
            frame[column] = pd.NA
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in ("dividends", "stock_splits"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)

    frame = frame.dropna(how="all", subset=["open", "high", "low", "close", "adj_close"])
    price_columns = ["open", "high", "low", "close", "adj_close"]
    frame[price_columns] = frame[price_columns].ffill(limit=forward_fill_limit)
    frame["close"] = frame["close"].fillna(frame["adj_close"])
    frame["adj_close"] = frame["adj_close"].fillna(frame["close"])
    frame["open"] = frame["open"].fillna(frame["close"])
    frame["high"] = frame["high"].fillna(frame[["open", "close"]].max(axis=1))
    frame["low"] = frame["low"].fillna(frame[["open", "close"]].min(axis=1))
    frame["volume"] = frame["volume"].fillna(0.0)

    frame["returns"] = frame["adj_close"].pct_change(fill_method=None).fillna(0.0)
    ordered_columns = [
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "returns",
        "dividends",
        "stock_splits",
    ]
    frame = frame[ordered_columns]
    missing_after = int(frame.isna().sum().sum())

    report = DataQualityReport(
        symbol=symbol,
        rows=len(frame),
        duplicate_rows_removed=duplicates_removed,
        missing_values_before=missing_before,
        missing_values_after=missing_after,
        start_timestamp=frame.index.min().isoformat() if not frame.empty else None,
        end_timestamp=frame.index.max().isoformat() if not frame.empty else None,
        frequency="1h" if frequency == "1h" else "1d",
    )
    return CleaningResult(frame=frame, report=report)


def clean_macro_frame(
    raw_frame: pd.DataFrame | pd.Series,
    symbol: str,
    source_timezone: str = "UTC",
) -> CleaningResult:
    """Normalize a macro time series to a timestamp-indexed value dataframe."""

    frame = raw_frame.to_frame(name="value") if isinstance(raw_frame, pd.Series) else raw_frame
    if symbol in frame.columns and "value" not in frame.columns:
        frame = frame.rename(columns={symbol: "value"})
    if len(frame.columns) == 1 and "value" not in frame.columns:
        frame = frame.rename(columns={frame.columns[0]: "value"})

    missing_before = int(frame.isna().sum().sum())
    frame = normalize_datetime_index(frame, source_timezone)
    frame, duplicates_removed = remove_duplicate_timestamps(frame)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame[["value"]].sort_index()
    missing_after = int(frame.isna().sum().sum())

    report = DataQualityReport(
        symbol=symbol,
        rows=len(frame),
        duplicate_rows_removed=duplicates_removed,
        missing_values_before=missing_before,
        missing_values_after=missing_after,
        start_timestamp=frame.index.min().isoformat() if not frame.empty else None,
        end_timestamp=frame.index.max().isoformat() if not frame.empty else None,
        frequency="macro",
    )
    return CleaningResult(frame=frame, report=report)

