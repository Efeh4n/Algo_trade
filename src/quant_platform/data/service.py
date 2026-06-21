"""High-level market data service that coordinates download, cleaning, and cache."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from quant_platform.config.models import AppSettings, PlatformConfig
from quant_platform.data.cleaning import CleaningResult, clean_macro_frame, clean_price_frame
from quant_platform.data.downloaders import (
    FredMacroDownloader,
    MacroDownloader,
    PriceDownloader,
    YFinancePriceDownloader,
)
from quant_platform.data.schema import DataFrequency, DataQualityReport, MarketDataRequest
from quant_platform.data.storage import (
    ParquetDataStore,
    SQLDataStore,
    latest_timestamp,
    merge_incremental_data,
)
from quant_platform.data.validation import validate_macro_frame, validate_price_frame

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MarketDataBundle:
    """Downloaded and cached market data plus quality reports."""

    prices: dict[str, pd.DataFrame] = field(default_factory=dict)
    macro: dict[str, pd.DataFrame] = field(default_factory=dict)
    reports: list[DataQualityReport] = field(default_factory=list)


class MarketDataService:
    """Reusable data engine for prices, macro series, and local persistence."""

    def __init__(
        self,
        settings: AppSettings,
        price_downloader: PriceDownloader,
        macro_downloader: MacroDownloader,
        parquet_store: ParquetDataStore,
        sql_store: SQLDataStore | None = None,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.price_downloader = price_downloader
        self.macro_downloader = macro_downloader
        self.parquet_store = parquet_store
        self.sql_store = sql_store
        self.logger = logger or LOGGER

    @classmethod
    def from_config(cls, config: PlatformConfig) -> MarketDataService:
        """Construct a default service from validated platform configuration."""

        data_settings = config.settings.data
        price_downloader = YFinancePriceDownloader(
            max_retries=data_settings.max_retries,
            backoff_seconds=data_settings.retry_backoff_seconds,
        )
        macro_downloader = FredMacroDownloader(
            max_retries=data_settings.max_retries,
            backoff_seconds=data_settings.retry_backoff_seconds,
        )
        parquet_store = ParquetDataStore(config.settings.paths.processed_data_dir)
        sql_store = SQLDataStore(config.settings.database)
        return cls(
            settings=config.settings,
            price_downloader=price_downloader,
            macro_downloader=macro_downloader,
            parquet_store=parquet_store,
            sql_store=sql_store,
        )

    def update_prices(
        self,
        *,
        symbols: tuple[str, ...] | None = None,
        frequency: DataFrequency | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        export_csv: bool | None = None,
        persist_sql: bool = False,
    ) -> MarketDataBundle:
        """Download, clean, validate, and cache price data."""

        requested_symbols = symbols or self.settings.data.price_symbols
        requested_frequency = frequency or DataFrequency(self.settings.data.default_frequency)
        request_start = start_date or self.settings.data.start_date
        request_end = end_date if end_date is not None else self.settings.data.end_date

        if self.settings.data.incremental_updates:
            request_start = self._incremental_price_start(
                requested_symbols,
                requested_frequency,
                request_start,
            )

        request = MarketDataRequest(
            symbols=requested_symbols,
            start_date=request_start,
            end_date=request_end,
            frequency=requested_frequency,
            adjusted_prices=self.settings.data.adjusted_prices,
        )
        raw_frames = self.price_downloader.download(request)

        prices: dict[str, pd.DataFrame] = {}
        reports: list[DataQualityReport] = []
        for symbol, raw_frame in raw_frames.items():
            result = self._prepare_price_frame(
                raw_frame,
                symbol=symbol,
                frequency=requested_frequency,
            )
            cache_path = self.parquet_store.price_path(symbol, requested_frequency.value)
            existing = self.parquet_store.load_frame(cache_path)
            merged = merge_incremental_data(existing, result.frame)
            validate_price_frame(merged, symbol)
            self.parquet_store.save_frame(
                merged,
                cache_path,
                compression=self.settings.data.parquet_compression,
            )
            if export_csv if export_csv is not None else self.settings.data.csv_export:
                self.parquet_store.export_csv(merged, cache_path)
            if persist_sql:
                self._persist_sql(
                    merged,
                    f"market_bars_{requested_frequency.value}",
                    symbol=symbol,
                )
            prices[symbol] = merged
            reports.append(result.report)
            self.logger.info("Cached %s price rows for %s", len(merged), symbol)

        return MarketDataBundle(prices=prices, reports=reports)

    def update_macro(
        self,
        *,
        symbols: tuple[str, ...] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        export_csv: bool | None = None,
        persist_sql: bool = False,
    ) -> MarketDataBundle:
        """Download, clean, validate, and cache macro data."""

        requested_symbols = symbols or self.settings.data.macro_symbols
        if not requested_symbols:
            self.logger.info("No macro symbols configured; skipping macro download.")
            return MarketDataBundle()

        request_start = start_date or self.settings.data.start_date
        if self.settings.data.incremental_updates:
            request_start = self._incremental_macro_start(requested_symbols, request_start)

        request = MarketDataRequest(
            symbols=requested_symbols,
            start_date=request_start,
            end_date=end_date if end_date is not None else self.settings.data.end_date,
            frequency=DataFrequency.DAILY,
            adjusted_prices=False,
        )
        raw_frames = self.macro_downloader.download(request)

        macro: dict[str, pd.DataFrame] = {}
        reports: list[DataQualityReport] = []
        for symbol, raw_frame in raw_frames.items():
            result = clean_macro_frame(raw_frame, symbol, self.settings.timezone)
            validate_macro_frame(result.frame, symbol)
            cache_path = self.parquet_store.macro_path(symbol)
            existing = self.parquet_store.load_frame(cache_path)
            merged = merge_incremental_data(existing, result.frame)
            validate_macro_frame(merged, symbol)
            self.parquet_store.save_frame(
                merged,
                cache_path,
                compression=self.settings.data.parquet_compression,
            )
            if export_csv if export_csv is not None else self.settings.data.csv_export:
                self.parquet_store.export_csv(merged, cache_path)
            if persist_sql:
                self._persist_sql(merged, "macro_series", symbol=symbol)
            macro[symbol] = merged
            reports.append(result.report)
            self.logger.info("Cached %s macro rows for %s", len(merged), symbol)

        return MarketDataBundle(macro=macro, reports=reports)

    def update_all(
        self,
        *,
        symbols: tuple[str, ...] | None = None,
        macro_symbols: tuple[str, ...] | None = None,
        frequency: DataFrequency | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        export_csv: bool | None = None,
        persist_sql: bool = False,
        include_macro: bool = True,
    ) -> MarketDataBundle:
        """Update both price and macro datasets."""

        price_bundle = self.update_prices(
            symbols=symbols,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            export_csv=export_csv,
            persist_sql=persist_sql,
        )
        macro_bundle = (
            self.update_macro(
                symbols=macro_symbols,
                start_date=start_date,
                end_date=end_date,
                export_csv=export_csv,
                persist_sql=persist_sql,
            )
            if include_macro
            else MarketDataBundle()
        )
        return MarketDataBundle(
            prices=price_bundle.prices,
            macro=macro_bundle.macro,
            reports=[*price_bundle.reports, *macro_bundle.reports],
        )

    def _prepare_price_frame(
        self,
        raw_frame: pd.DataFrame,
        *,
        symbol: str,
        frequency: DataFrequency,
    ) -> CleaningResult:
        """Clean and validate one symbol's raw price dataframe."""

        result = clean_price_frame(
            raw_frame,
            symbol=symbol,
            frequency=frequency.value,
            source_timezone=self.settings.timezone,
        )
        validate_price_frame(result.frame, symbol)
        return result

    def _incremental_price_start(
        self,
        symbols: tuple[str, ...],
        frequency: DataFrequency,
        fallback_start: date,
    ) -> date:
        """Choose an incremental start date with overlap for de-duplication."""

        latest_dates: list[date] = []
        for symbol in symbols:
            existing = self.parquet_store.load_frame(
                self.parquet_store.price_path(symbol, frequency.value)
            )
            timestamp = latest_timestamp(existing)
            if timestamp is None:
                return fallback_start
            latest_dates.append(timestamp.date())
        if not latest_dates:
            return fallback_start
        return max(fallback_start, min(latest_dates))

    def _incremental_macro_start(
        self,
        symbols: tuple[str, ...],
        fallback_start: date,
    ) -> date:
        """Choose an incremental macro start date with overlap."""

        latest_dates: list[date] = []
        for symbol in symbols:
            existing = self.parquet_store.load_frame(self.parquet_store.macro_path(symbol))
            timestamp = latest_timestamp(existing)
            if timestamp is None:
                return fallback_start
            latest_dates.append(timestamp.date())
        if not latest_dates:
            return fallback_start
        return max(fallback_start, min(latest_dates))

    def _persist_sql(self, frame: pd.DataFrame, table_name: str, *, symbol: str) -> None:
        """Persist a frame to SQL when a store is configured."""

        if self.sql_store is None:
            self.logger.warning("SQL persistence requested but no SQL store configured.")
            return
        sql_frame = frame.copy()
        sql_frame.insert(0, "symbol", symbol)
        self.sql_store.save_frame(sql_frame, table_name, if_exists="append")
