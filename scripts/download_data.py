"""Download reproducible market and macro datasets using the configured data engine."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from quant_platform.config.loader import load_config
from quant_platform.data.schema import DataFrequency
from quant_platform.data.service import MarketDataService
from quant_platform.utils.logging import setup_logging


def parse_date(value: str | None) -> date | None:
    """Parse an ISO date string."""

    return date.fromisoformat(value) if value else None


def parse_symbols(value: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated symbol list."""

    if not value:
        return None
    return tuple(symbol.strip().upper() for symbol in value.split(",") if symbol.strip())


def build_parser() -> argparse.ArgumentParser:
    """Build the data-download script parser."""

    parser = argparse.ArgumentParser(description="Download market and macro data.")
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--symbols", type=str, default=None)
    parser.add_argument("--macro-symbols", type=str, default=None)
    parser.add_argument("--frequency", choices=("1d", "1h"), default=None)
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--csv", action="store_true", help="Export CSV alongside Parquet.")
    parser.add_argument("--sql", action="store_true", help="Also persist to configured SQL database.")
    parser.add_argument("--skip-macro", action="store_true", help="Only download price data.")
    return parser


def main() -> int:
    """Run the market data download workflow."""

    args = build_parser().parse_args()
    config = load_config(args.config_dir)
    setup_logging(config.logging)
    service = MarketDataService.from_config(config)
    bundle = service.update_all(
        symbols=parse_symbols(args.symbols),
        macro_symbols=parse_symbols(args.macro_symbols),
        frequency=DataFrequency(args.frequency) if args.frequency else None,
        start_date=parse_date(args.start_date),
        end_date=parse_date(args.end_date),
        export_csv=args.csv,
        persist_sql=args.sql,
        include_macro=not args.skip_macro,
    )
    print(
        "Download complete: "
        f"{len(bundle.prices)} price series, "
        f"{len(bundle.macro)} macro series, "
        f"{len(bundle.reports)} quality reports"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

