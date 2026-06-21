"""Typed Pydantic models for platform configuration."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, field_validator


class StrictBaseModel(BaseModel):
    """Base model that rejects unknown configuration keys."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class PathSettings(StrictBaseModel):
    """Filesystem locations used by the platform."""

    data_dir: Path = Path("data")
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    sample_data_dir: Path = Path("data/sample")
    results_dir: Path = Path("results")
    figures_dir: Path = Path("results/figures")
    reports_dir: Path = Path("results/reports")
    logs_dir: Path = Path("results/logs")


class DataSettings(StrictBaseModel):
    """Market and macro data acquisition settings."""

    provider: Literal["yfinance"] = "yfinance"
    price_symbols: tuple[str, ...]
    macro_symbols: tuple[str, ...] = ()
    start_date: date
    end_date: date | None = None
    default_frequency: Literal["1d"] = "1d"
    intraday_frequency: Literal["1h"] = "1h"
    adjusted_prices: bool = True
    cache_enabled: bool = True
    incremental_updates: bool = True
    parquet_compression: Literal["snappy", "gzip", "brotli", "zstd"] = "zstd"
    csv_export: bool = False
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_backoff_seconds: PositiveFloat = 2.0

    @field_validator("price_symbols", "macro_symbols")
    @classmethod
    def normalize_symbols(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Normalize symbol strings while preserving order."""

        normalized = tuple(symbol.strip().upper() for symbol in value if symbol.strip())
        if not normalized:
            msg = "At least one symbol is required."
            raise ValueError(msg)
        if len(set(normalized)) != len(normalized):
            msg = "Symbols must be unique."
            raise ValueError(msg)
        return normalized


class DatabaseSettings(StrictBaseModel):
    """Database connection settings with SQLite fallback."""

    backend: Literal["sqlite", "postgresql"] = "sqlite"
    sqlite_path: Path = Path("data/processed/quant_platform.db")
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = "quant_platform"
    postgres_user: str = "quant_user"
    postgres_password: str = ""
    echo_sql: bool = False

    @property
    def sqlalchemy_url(self) -> str:
        """Build a SQLAlchemy URL from the selected backend."""

        if self.backend == "sqlite":
            return f"sqlite:///{self.sqlite_path}"
        return (
            "postgresql+psycopg://"
            f"{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


class TradingSettings(StrictBaseModel):
    """Portfolio-level trading defaults."""

    initial_capital: PositiveFloat = 1_000_000.0
    base_currency: str = "USD"
    benchmark_symbol: str = "SPY"
    calendar: str = "NYSE"
    allow_fractional_shares: bool = True
    allow_same_bar_execution: bool = False


class BrokerSettings(StrictBaseModel):
    """Broker and paper-trading settings."""

    mode: Literal["mock", "alpaca"] = "mock"
    paper_trading: bool = True
    base_url: str = "https://paper-api.alpaca.markets"
    request_timeout_seconds: PositiveFloat = 10.0
    max_retries: int = Field(default=3, ge=0, le=10)
    rate_limit_per_minute: int = Field(default=180, ge=1)


class ApiSettings(StrictBaseModel):
    """FastAPI service settings."""

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    reload: bool = False


class DashboardSettings(StrictBaseModel):
    """Dashboard service settings."""

    framework: Literal["streamlit"] = "streamlit"
    host: str = "0.0.0.0"
    port: int = Field(default=8501, ge=1, le=65535)
    refresh_seconds: int = Field(default=5, ge=1)


class AppSettings(StrictBaseModel):
    """Top-level application settings."""

    project_name: str = "quant-trading-platform"
    environment: Literal["local", "test", "paper", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    random_seed: int = 42
    timezone: str = "UTC"
    paths: PathSettings
    data: DataSettings
    database: DatabaseSettings
    trading: TradingSettings
    broker: BrokerSettings
    api: ApiSettings
    dashboard: DashboardSettings


class PairSelectionConfig(StrictBaseModel):
    """Parameters for ETF pair selection."""

    min_history_bars: int = Field(default=756, ge=2)
    lookback_bars: int = Field(default=504, ge=2)
    reselection_frequency: Literal["monthly", "quarterly"] = "monthly"
    max_pairs: int = Field(default=6, ge=1)
    min_correlation: float = Field(default=0.65, ge=-1.0, le=1.0)
    cointegration_pvalue: float = Field(default=0.05, gt=0.0, lt=1.0)
    adf_pvalue: float = Field(default=0.05, gt=0.0, lt=1.0)
    min_half_life: PositiveFloat = 2.0
    max_half_life: PositiveFloat = 60.0
    use_hurst_filter: bool = True
    max_hurst: float = Field(default=0.50, ge=0.0, le=1.0)
    hedge_ratio_method: Literal["rolling_ols", "kalman"] = "rolling_ols"
    hedge_ratio_lookback: int = Field(default=126, ge=2)
    use_kalman_filter: bool = False


class SignalConfig(StrictBaseModel):
    """Spread signal thresholds and lifecycle controls."""

    zscore_lookback: int = Field(default=60, ge=2)
    entry_zscore: PositiveFloat = 2.0
    exit_zscore: PositiveFloat = 0.5
    stop_zscore: PositiveFloat = 4.0
    max_holding_bars: int = Field(default=30, ge=1)
    cooldown_bars_after_stop: int = Field(default=10, ge=0)
    lag_signals_by_bars: int = Field(default=1, ge=1)


class PortfolioConstraintConfig(StrictBaseModel):
    """Strategy-level exposure constraints."""

    max_gross_exposure: PositiveFloat = 1.5
    max_net_exposure: float = Field(default=0.15, ge=0.0)
    max_pair_exposure: PositiveFloat = 0.25
    max_sector_exposure: PositiveFloat = 0.40
    target_portfolio_volatility: PositiveFloat = 0.10
    correlation_allocation_penalty: float = Field(default=0.50, ge=0.0)


class RegimeFilterConfig(StrictBaseModel):
    """Lagged stress-regime filter settings."""

    enabled: bool = True
    vix_symbol: str = "VIXCLS"
    vix_lookback: int = Field(default=252, ge=2)
    vix_percentile_threshold: float = Field(default=0.80, gt=0.0, lt=1.0)
    realized_vol_lookback: int = Field(default=21, ge=2)
    realized_vol_percentile_threshold: float = Field(default=0.80, gt=0.0, lt=1.0)
    credit_spread_symbol: str = "BAA10YM"
    credit_spread_lookback: int = Field(default=252, ge=2)
    credit_spread_percentile_threshold: float = Field(default=0.80, gt=0.0, lt=1.0)
    yield_curve_symbol: str = "T10Y2Y"
    block_new_trades_in_stress: bool = True
    stress_size_multiplier: float = Field(default=0.50, ge=0.0, le=1.0)
    lag_regime_by_bars: int = Field(default=1, ge=1)


class WalkForwardConfig(StrictBaseModel):
    """Walk-forward validation window settings."""

    mode: Literal["rolling", "expanding"] = "rolling"
    train_years: int = Field(default=3, ge=1)
    test_years: int = Field(default=1, ge=1)
    step_years: int = Field(default=1, ge=1)
    holdout_years: int = Field(default=1, ge=0)
    optimize_on_training_only: bool = True


class StrategyConfig(StrictBaseModel):
    """Statistical arbitrage strategy configuration."""

    name: str
    universe: tuple[str, ...]
    benchmark: str = "SPY"
    pair_selection: PairSelectionConfig
    signals: SignalConfig
    portfolio_constraints: PortfolioConstraintConfig
    regime_filter: RegimeFilterConfig
    walk_forward: WalkForwardConfig
    comparison_variants: tuple[str, ...]


class CostConfig(StrictBaseModel):
    """Transaction-cost model settings."""

    commission_per_share: float = Field(default=0.005, ge=0.0)
    minimum_commission: float = Field(default=1.0, ge=0.0)
    bid_ask_spread_bps: float = Field(default=1.0, ge=0.0)
    slippage_bps: float = Field(default=1.0, ge=0.0)
    market_impact_coefficient: float = Field(default=0.10, ge=0.0)


class RiskLimitConfig(StrictBaseModel):
    """Portfolio risk limits."""

    max_gross_exposure: PositiveFloat = 1.5
    max_net_exposure: float = Field(default=0.15, ge=0.0)
    max_leverage: PositiveFloat = 2.0
    max_symbol_weight: PositiveFloat = 0.25
    max_sector_weight: PositiveFloat = 0.40
    max_daily_loss_pct: PositiveFloat = 0.03
    max_drawdown_pct: PositiveFloat = 0.15
    min_cash_pct: float = Field(default=0.02, ge=0.0)


class VolatilityTargetConfig(StrictBaseModel):
    """Volatility-targeting settings."""

    enabled: bool = True
    annualized_target_volatility: PositiveFloat = 0.10
    forecast_floor: PositiveFloat = 0.05
    forecast_ceiling: PositiveFloat = 0.40
    max_scaling_multiplier: PositiveFloat = 1.50
    min_scaling_multiplier: PositiveFloat = 0.25


class VarConfig(StrictBaseModel):
    """Value-at-Risk model settings."""

    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    lookback_bars: int = Field(default=252, ge=2)
    monte_carlo_paths: int = Field(default=5000, ge=100)
    monte_carlo_seed: int = 42


class KillSwitchConfig(StrictBaseModel):
    """Drawdown and loss kill-switch settings."""

    enabled: bool = True
    flatten_on_breach: bool = True
    block_new_orders_on_breach: bool = True
    require_manual_reset: bool = True


class StressTestConfig(StrictBaseModel):
    """Risk stress-test shock settings."""

    correlation_shock: float = Field(default=0.25, ge=0.0, le=1.0)
    volatility_shock_multiplier: PositiveFloat = 2.0
    price_gap_pct: PositiveFloat = 0.05


class RiskConfig(StrictBaseModel):
    """Complete risk-management configuration."""

    costs: CostConfig
    limits: RiskLimitConfig
    volatility_targeting: VolatilityTargetConfig
    var: VarConfig
    kill_switch: KillSwitchConfig
    stress_tests: StressTestConfig
    sector_map: dict[str, str]


class LoggingFileConfig(StrictBaseModel):
    """Rotating file logging settings."""

    enabled: bool = True
    path: Path = Path("results/logs/quant_platform.log")
    max_bytes: int = Field(default=10_485_760, ge=1)
    backup_count: int = Field(default=5, ge=0)


class LoggingConfig(StrictBaseModel):
    """Structured logging configuration."""

    version: int = 1
    disable_existing_loggers: bool = False
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    date_format: str = "%Y-%m-%dT%H:%M:%S%z"
    json_enabled: bool = Field(default=False, alias="json")
    file: LoggingFileConfig
    loggers: dict[str, str] = Field(default_factory=dict)


class PlatformConfig(StrictBaseModel):
    """All configuration documents merged into a single object."""

    settings: AppSettings
    strategy: StrategyConfig
    risk: RiskConfig
    logging: LoggingConfig
