"""Tests for YAML configuration loading and environment overrides."""

from __future__ import annotations

import os

from quant_platform.config.loader import (
    collect_environment_overrides,
    load_config,
    load_environment_file,
)


def test_load_default_config() -> None:
    """Default YAML files should produce a validated platform config."""

    config = load_config(environ={})

    assert config.settings.project_name == "quant-trading-platform"
    assert config.settings.database.backend == "sqlite"
    assert "SPY" in config.settings.data.price_symbols
    assert config.strategy.signals.lag_signals_by_bars == 1
    assert config.risk.kill_switch.enabled is True


def test_environment_overrides_are_nested_and_typed() -> None:
    """Environment overrides should map to nested config values."""

    overrides = collect_environment_overrides(
        {
            "QUANT_PLATFORM__SETTINGS__DATABASE__BACKEND": "postgresql",
            "QUANT_PLATFORM__SETTINGS__DATABASE__POSTGRES_PORT": "5433",
            "QUANT_PLATFORM__SETTINGS__DATABASE__POSTGRES_PASSWORD": "",
            "IGNORED_VALUE": "1",
        }
    )

    assert overrides == {
        "settings": {
            "database": {
                "backend": "postgresql",
                "postgres_port": 5433,
                "postgres_password": "",
            }
        }
    }


def test_load_config_applies_environment_overrides() -> None:
    """Validated config should include typed environment overrides."""

    config = load_config(
        environ={
            "QUANT_PLATFORM__SETTINGS__ENVIRONMENT": "test",
            "QUANT_PLATFORM__SETTINGS__DATABASE__ECHO_SQL": "true",
        }
    )

    assert config.settings.environment == "test"
    assert config.settings.database.echo_sql is True


def test_load_environment_file_sets_missing_values(tmp_path, monkeypatch) -> None:
    """Local .env files should populate environment values."""

    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "FRED_API_KEY=test-key\n"
        "QUANT_PLATFORM__SETTINGS__DATABASE__SQLITE_PATH=data/test.db\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.delenv(
        "QUANT_PLATFORM__SETTINGS__DATABASE__SQLITE_PATH",
        raising=False,
    )

    assert load_environment_file(dotenv_path) is True

    assert os.environ["FRED_API_KEY"] == "test-key"
    assert os.environ["QUANT_PLATFORM__SETTINGS__DATABASE__SQLITE_PATH"] == "data/test.db"


def test_load_environment_file_preserves_exported_values(tmp_path, monkeypatch) -> None:
    """Explicitly exported values should take priority over .env values."""

    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("FRED_API_KEY=from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv("FRED_API_KEY", "from-shell")

    assert load_environment_file(dotenv_path) is True

    assert os.environ["FRED_API_KEY"] == "from-shell"
