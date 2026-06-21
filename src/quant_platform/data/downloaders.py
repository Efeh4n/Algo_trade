"""Downloaders for free market and macro data sources."""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import timedelta
from typing import TypeVar

import pandas as pd

from quant_platform.data.schema import MarketDataRequest
from quant_platform.exceptions import DataValidationError

LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


def retry_call(
    operation: Callable[[], T],
    *,
    max_retries: int,
    backoff_seconds: float,
    logger: logging.Logger,
    description: str,
) -> T:
    """Run an operation with simple exponential backoff retry logic."""

    attempt = 0
    while True:
        try:
            return operation()
        except Exception as exc:
            if attempt >= max_retries:
                logger.exception("%s failed after %s retries", description, attempt)
                raise
            sleep_seconds = backoff_seconds * (2**attempt)
            logger.warning(
                "%s failed on attempt %s/%s: %s; retrying in %.1fs",
                description,
                attempt + 1,
                max_retries + 1,
                exc,
                sleep_seconds,
            )
            time.sleep(sleep_seconds)
            attempt += 1


class PriceDownloader(ABC):
    """Interface for downloading OHLCV data."""

    @abstractmethod
    def download(self, request: MarketDataRequest) -> dict[str, pd.DataFrame]:
        """Download raw OHLCV data keyed by symbol."""


class MacroDownloader(ABC):
    """Interface for downloading macroeconomic time series."""

    @abstractmethod
    def download(self, request: MarketDataRequest) -> dict[str, pd.DataFrame]:
        """Download raw macro data keyed by symbol."""


class YFinancePriceDownloader(PriceDownloader):
    """Download OHLCV bars from yfinance."""

    def __init__(
        self,
        *,
        max_retries: int = 3,
        backoff_seconds: float = 2.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.logger = logger or LOGGER

    def download(self, request: MarketDataRequest) -> dict[str, pd.DataFrame]:
        """Download raw OHLCV bars for all requested symbols."""

        import yfinance as yf

        end_date = (
            request.end_date + timedelta(days=1)
            if request.end_date is not None
            else None
        )

        def operation() -> pd.DataFrame:
            return yf.download(
                tickers=list(request.symbols),
                start=request.start_date.isoformat(),
                end=end_date.isoformat() if end_date is not None else None,
                interval=request.frequency.value,
                group_by="ticker",
                auto_adjust=False,
                actions=True,
                progress=False,
                threads=True,
            )

        raw = retry_call(
            operation,
            max_retries=self.max_retries,
            backoff_seconds=self.backoff_seconds,
            logger=self.logger,
            description=f"yfinance download for {request.symbols}",
        )
        if raw.empty:
            msg = f"yfinance returned no rows for symbols: {request.symbols}"
            raise DataValidationError(msg)
        return {
            symbol: self._extract_symbol_frame(raw, symbol)
            for symbol in request.symbols
        }

    def _extract_symbol_frame(self, raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Extract one symbol from yfinance's single or multi-index output."""

        if isinstance(raw.columns, pd.MultiIndex):
            if symbol in raw.columns.get_level_values(0):
                return raw[symbol].dropna(how="all")
            if symbol in raw.columns.get_level_values(-1):
                return raw.xs(symbol, axis=1, level=-1).dropna(how="all")
            msg = f"Symbol {symbol} was not present in yfinance response."
            raise DataValidationError(msg)
        return raw.dropna(how="all")


class FredMacroDownloader(MacroDownloader):
    """Download macroeconomic time series from FRED-compatible sources."""

    def __init__(
        self,
        *,
        max_retries: int = 3,
        backoff_seconds: float = 2.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.logger = logger or LOGGER

    def download(self, request: MarketDataRequest) -> dict[str, pd.DataFrame]:
        """Download macro data, returning available symbols only."""

        results: dict[str, pd.DataFrame] = {}
        for symbol in request.symbols:
            try:
                frame = retry_call(
                    lambda symbol=symbol: self._download_symbol(symbol, request),
                    max_retries=self.max_retries,
                    backoff_seconds=self.backoff_seconds,
                    logger=self.logger,
                    description=f"FRED download for {symbol}",
                )
            except Exception as exc:
                self.logger.warning("Skipping macro symbol %s: %s", symbol, exc)
                continue
            if not frame.empty:
                results[symbol] = frame
        return results

    def _download_symbol(
        self,
        symbol: str,
        request: MarketDataRequest,
    ) -> pd.DataFrame:
        """Download one macro series using fredapi when available."""

        fred_api_key = os.getenv("FRED_API_KEY")
        if fred_api_key:
            from fredapi import Fred

            fred = Fred(api_key=fred_api_key)
            series = fred.get_series(
                symbol,
                observation_start=request.start_date,
                observation_end=request.end_date,
            )
            return series.to_frame(name="value")

        from pandas_datareader import data as web

        return web.DataReader(
            symbol,
            "fred",
            request.start_date,
            request.end_date,
        ).rename(columns={symbol: "value"})

