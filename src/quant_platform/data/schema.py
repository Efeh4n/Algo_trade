"""Shared data schemas and request models."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PRICE_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "returns",
)
OPTIONAL_PRICE_COLUMNS: tuple[str, ...] = ("dividends", "stock_splits")
MACRO_COLUMNS: tuple[str, ...] = ("value",)


class DataFrequency(StrEnum):
    """Supported bar frequencies."""

    DAILY = "1d"
    HOURLY = "1h"


class MarketDataRequest(BaseModel):
    """Request for market or macro data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbols: tuple[str, ...]
    start_date: date
    end_date: date | None = None
    frequency: DataFrequency = DataFrequency.DAILY
    adjusted_prices: bool = True

    @field_validator("symbols")
    @classmethod
    def normalize_symbols(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Clean and de-duplicate symbols while preserving order."""

        normalized = tuple(symbol.strip().upper() for symbol in value if symbol.strip())
        if not normalized:
            msg = "At least one symbol is required."
            raise ValueError(msg)
        if len(set(normalized)) != len(normalized):
            msg = "Symbols must be unique."
            raise ValueError(msg)
        return normalized

    @model_validator(mode="after")
    def validate_date_order(self) -> MarketDataRequest:
        """Ensure the requested date interval is valid."""

        if self.end_date is not None and self.end_date < self.start_date:
            msg = "end_date must be greater than or equal to start_date."
            raise ValueError(msg)
        return self


class DataQualityReport(BaseModel):
    """Summary of validation and cleaning performed on a dataframe."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    rows: int = Field(ge=0)
    duplicate_rows_removed: int = Field(ge=0)
    missing_values_before: int = Field(ge=0)
    missing_values_after: int = Field(ge=0)
    start_timestamp: str | None
    end_timestamp: str | None
    frequency: Literal["1d", "1h", "macro"]

