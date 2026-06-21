"""Validation helpers for normalized market and macro dataframes."""

from __future__ import annotations

import pandas as pd

from quant_platform.data.schema import MACRO_COLUMNS, PRICE_COLUMNS
from quant_platform.exceptions import DataValidationError


def require_datetime_index(frame: pd.DataFrame, context: str) -> None:
    """Validate that a dataframe has a timezone-aware DatetimeIndex."""

    if not isinstance(frame.index, pd.DatetimeIndex):
        msg = f"{context} must use a pandas DatetimeIndex."
        raise DataValidationError(msg)
    if frame.index.tz is None:
        msg = f"{context} index must be timezone-aware."
        raise DataValidationError(msg)


def require_columns(
    frame: pd.DataFrame,
    required_columns: tuple[str, ...],
    context: str,
) -> None:
    """Validate that required columns exist."""

    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        msg = f"{context} is missing required columns: {missing}"
        raise DataValidationError(msg)


def require_unique_monotonic_index(frame: pd.DataFrame, context: str) -> None:
    """Validate that index timestamps are unique and sorted."""

    if frame.index.has_duplicates:
        msg = f"{context} contains duplicate timestamps."
        raise DataValidationError(msg)
    if not frame.index.is_monotonic_increasing:
        msg = f"{context} index must be sorted ascending."
        raise DataValidationError(msg)


def validate_price_frame(frame: pd.DataFrame, symbol: str) -> None:
    """Validate a normalized OHLCV dataframe."""

    context = f"Price data for {symbol}"
    if frame.empty:
        msg = f"{context} is empty."
        raise DataValidationError(msg)
    require_datetime_index(frame, context)
    require_unique_monotonic_index(frame, context)
    require_columns(frame, PRICE_COLUMNS, context)

    numeric_columns = [*PRICE_COLUMNS, "dividends", "stock_splits"]
    existing_numeric_columns = [
        column for column in numeric_columns if column in frame.columns
    ]
    non_numeric = [
        column
        for column in existing_numeric_columns
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        msg = f"{context} contains non-numeric columns: {non_numeric}"
        raise DataValidationError(msg)

    price_columns = ["open", "high", "low", "close", "adj_close"]
    if frame[price_columns].isna().any().any():
        msg = f"{context} contains missing prices after cleaning."
        raise DataValidationError(msg)
    if (frame[price_columns] <= 0).any().any():
        msg = f"{context} contains non-positive prices."
        raise DataValidationError(msg)
    if (frame["volume"] < 0).any():
        msg = f"{context} contains negative volume."
        raise DataValidationError(msg)
    if (frame["high"] < frame["low"]).any():
        msg = f"{context} contains high values below low values."
        raise DataValidationError(msg)


def validate_macro_frame(frame: pd.DataFrame, symbol: str) -> None:
    """Validate a normalized macro time series dataframe."""

    context = f"Macro data for {symbol}"
    if frame.empty:
        msg = f"{context} is empty."
        raise DataValidationError(msg)
    require_datetime_index(frame, context)
    require_unique_monotonic_index(frame, context)
    require_columns(frame, MACRO_COLUMNS, context)
    if not pd.api.types.is_numeric_dtype(frame["value"]):
        msg = f"{context} value column must be numeric."
        raise DataValidationError(msg)
    if frame["value"].isna().all():
        msg = f"{context} value column is entirely missing."
        raise DataValidationError(msg)

