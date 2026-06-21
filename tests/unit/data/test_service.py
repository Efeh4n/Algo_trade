"""Tests for the market data service orchestration."""

from __future__ import annotations

import pandas as pd

from quant_platform.config.loader import load_config
from quant_platform.data.downloaders import MacroDownloader, PriceDownloader
from quant_platform.data.schema import DataFrequency, MarketDataRequest
from quant_platform.data.service import MarketDataService
from quant_platform.data.storage import ParquetDataStore


class MemoryDataStore(ParquetDataStore):
    """ParquetDataStore test double that avoids requiring a Parquet engine."""

    def __init__(self, base_dir) -> None:
        super().__init__(base_dir)
        self.frames: dict[str, pd.DataFrame] = {}

    def save_frame(
        self,
        frame: pd.DataFrame,
        path,
        *,
        compression: str = "zstd",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        self.frames[str(path)] = frame.copy()
        return path

    def load_frame(self, path):
        stored = self.frames.get(str(path))
        return stored.copy() if stored is not None else None


class FakePriceDownloader(PriceDownloader):
    """Deterministic price downloader for unit tests."""

    def download(self, request: MarketDataRequest) -> dict[str, pd.DataFrame]:
        index = pd.date_range(request.start_date, periods=3, freq="D")
        frame = pd.DataFrame(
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
        return {symbol: frame.copy() for symbol in request.symbols}


class FakeMacroDownloader(MacroDownloader):
    """Deterministic macro downloader for unit tests."""

    def download(self, request: MarketDataRequest) -> dict[str, pd.DataFrame]:
        index = pd.date_range(request.start_date, periods=2, freq="D")
        frame = pd.DataFrame({"value": [1.0, 1.1]}, index=index)
        return {symbol: frame.copy() for symbol in request.symbols}


def test_market_data_service_updates_prices_and_macro(tmp_path) -> None:
    """Service should download, validate, and cache deterministic fixtures."""

    config = load_config()
    service = MarketDataService(
        settings=config.settings,
        price_downloader=FakePriceDownloader(),
        macro_downloader=FakeMacroDownloader(),
        parquet_store=MemoryDataStore(tmp_path),
        sql_store=None,
    )

    bundle = service.update_all(
        symbols=("SPY",),
        macro_symbols=("DGS10",),
        include_macro=True,
    )

    assert set(bundle.prices) == {"SPY"}
    assert set(bundle.macro) == {"DGS10"}
    assert (tmp_path / "prices" / "1d" / "SPY.parquet").exists()
    assert (tmp_path / "macro" / "DGS10.parquet").exists()


def test_incremental_start_uses_fallback_when_symbol_cache_missing(tmp_path) -> None:
    """Incremental logic should not truncate uncached symbols."""

    config = load_config()
    service = MarketDataService(
        settings=config.settings,
        price_downloader=FakePriceDownloader(),
        macro_downloader=FakeMacroDownloader(),
        parquet_store=MemoryDataStore(tmp_path),
        sql_store=None,
    )

    start = service._incremental_price_start(
        symbols=("SPY", "QQQ"),
        frequency=DataFrequency(config.settings.data.default_frequency),
        fallback_start=config.settings.data.start_date,
    )

    assert start == config.settings.data.start_date
