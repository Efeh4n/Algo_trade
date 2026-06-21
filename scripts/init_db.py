"""Initialize the configured SQL database schema."""

from __future__ import annotations

import argparse
from pathlib import Path

from quant_platform.config.loader import load_config
from quant_platform.database import DatabaseManager
from quant_platform.utils.logging import setup_logging


def build_parser() -> argparse.ArgumentParser:
    """Build the database initialization parser."""

    parser = argparse.ArgumentParser(description="Initialize database schema.")
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument(
        "--drop-existing",
        action="store_true",
        help="Drop all existing tables before creating the schema.",
    )
    return parser


def main() -> int:
    """Create database tables for the configured backend."""

    args = build_parser().parse_args()
    config = load_config(args.config_dir)
    setup_logging(config.logging)
    manager = DatabaseManager(config.settings.database)
    if args.drop_existing:
        manager.drop_all()
    manager.create_all()
    print(f"Database initialized: {config.settings.database.backend}")
    print(f"URL: {config.settings.database.sqlalchemy_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

