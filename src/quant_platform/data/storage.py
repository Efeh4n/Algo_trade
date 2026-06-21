"""Local and database storage utilities for normalized dataframes."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from quant_platform.config.models import DatabaseSettings
from quant_platform.exceptions import ConfigurationError

TABLE_NAME_PATTERN = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


class ParquetDataStore:
    """Filesystem-backed Parquet cache with optional CSV exports."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir

    def price_path(self, symbol: str, frequency: str) -> Path:
        """Return the Parquet path for a price series."""

        return self.base_dir / "prices" / frequency / f"{_safe_symbol(symbol)}.parquet"

    def macro_path(self, symbol: str) -> Path:
        """Return the Parquet path for a macro series."""

        return self.base_dir / "macro" / f"{_safe_symbol(symbol)}.parquet"

    def save_frame(
        self,
        frame: pd.DataFrame,
        path: Path,
        *,
        compression: str = "zstd",
    ) -> Path:
        """Persist a dataframe to Parquet using an atomic replace."""

        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(".tmp.parquet")
        try:
            frame.to_parquet(temp_path, compression=compression)
        except ImportError as exc:
            msg = (
                "Parquet support requires pyarrow or fastparquet. "
                "Install project dependencies with `pip install -e .`."
            )
            raise ConfigurationError(msg) from exc
        temp_path.replace(path)
        return path

    def load_frame(self, path: Path) -> pd.DataFrame | None:
        """Load a dataframe if the cache file exists."""

        if not path.exists():
            return None
        try:
            return pd.read_parquet(path)
        except ImportError as exc:
            msg = (
                "Parquet support requires pyarrow or fastparquet. "
                "Install project dependencies with `pip install -e .`."
            )
            raise ConfigurationError(msg) from exc

    def export_csv(self, frame: pd.DataFrame, path: Path) -> Path:
        """Export a dataframe as CSV alongside cached Parquet data."""

        csv_path = path.with_suffix(".csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(csv_path)
        return csv_path


class SQLDataStore:
    """Simple SQL persistence for normalized dataframes.

    Full repository models and migrations are introduced later; this helper
    provides early reproducibility for users who want SQL exports immediately.
    """

    def __init__(self, settings: DatabaseSettings) -> None:
        self.settings = settings
        self._engine: Engine | None = None

    @property
    def engine(self) -> Engine:
        """Create and memoize the SQLAlchemy engine."""

        if self._engine is None:
            if self.settings.backend == "sqlite":
                self.settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_engine(
                self.settings.sqlalchemy_url,
                echo=self.settings.echo_sql,
                future=True,
            )
        return self._engine

    def save_frame(
        self,
        frame: pd.DataFrame,
        table_name: str,
        *,
        if_exists: str = "append",
    ) -> None:
        """Write a dataframe to SQL after validating the table name."""

        if not TABLE_NAME_PATTERN.match(table_name):
            msg = f"Unsafe SQL table name: {table_name}"
            raise ConfigurationError(msg)
        sql_frame = frame.reset_index()
        sql_frame.to_sql(table_name, self.engine, if_exists=if_exists, index=False)


def merge_incremental_data(
    existing: pd.DataFrame | None,
    new: pd.DataFrame,
) -> pd.DataFrame:
    """Merge cached and newly downloaded data, keeping newest duplicates."""

    if existing is None or existing.empty:
        return new.sort_index()
    merged = pd.concat([existing, new]).sort_index()
    return merged.loc[~merged.index.duplicated(keep="last")]


def latest_timestamp(frame: pd.DataFrame | None) -> pd.Timestamp | None:
    """Return the latest timestamp in a cached dataframe."""

    if frame is None or frame.empty:
        return None
    return pd.Timestamp(frame.index.max())


def _safe_symbol(symbol: str) -> str:
    """Convert ticker symbols to filesystem-safe names."""

    return symbol.upper().replace("/", "_").replace(".", "_")
