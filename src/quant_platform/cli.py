"""Command-line interface for the quant trading platform."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from quant_platform.broker import (
    AlpacaTradingClient,
    BrokerAccount,
    BrokerCryptoQuote,
    BrokerCryptoTrade,
    BrokerPosition,
)
from quant_platform.config.loader import load_config
from quant_platform.data.schema import DataFrequency
from quant_platform.data.service import MarketDataService
from quant_platform.database import DatabaseManager
from quant_platform.events import OrderSide, OrderType, TimeInForce
from quant_platform.exceptions import BrokerError, ConfigurationError
from quant_platform.factors.runner import run_factor_research
from quant_platform.paper import (
    GuardDecision,
    GuardState,
    PaperGuardConfig,
    PaperTradeRequest,
    PaperTradeResult,
    evaluate_guard,
    persist_guard_close,
    run_crypto_paper_trade,
    select_guard_position,
    submit_guard_close,
    validate_guard_config,
)
from quant_platform.research.runner import (
    run_pair_selection_research,
    run_walk_forward_research,
)
from quant_platform.utils.logging import setup_logging
from quant_platform.utils.paths import ensure_directories
from quant_platform.volatility.runner import run_volatility_research


def _json_default(value: Any) -> str:
    """Serialize values that the standard JSON encoder does not handle."""

    return str(value)


def _print_model(model: BaseModel) -> None:
    """Print a Pydantic model as formatted JSON."""

    print(
        json.dumps(
            model.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            default=_json_default,
        )
    )


def config_check(args: argparse.Namespace) -> int:
    """Validate configuration files and create configured output directories."""

    config = load_config(args.config_dir)
    setup_logging(config.logging)
    ensure_directories(
        (
            config.settings.paths.raw_data_dir,
            config.settings.paths.processed_data_dir,
            config.settings.paths.sample_data_dir,
            config.settings.paths.figures_dir,
            config.settings.paths.reports_dir,
            config.settings.paths.logs_dir,
        )
    )
    print("Configuration OK")
    print(f"Project: {config.settings.project_name}")
    print(f"Environment: {config.settings.environment}")
    print(f"Database: {config.settings.database.backend}")
    print(f"Symbols: {len(config.settings.data.price_symbols)} price assets")
    return 0


def show_config(args: argparse.Namespace) -> int:
    """Print a validated configuration section."""

    config = load_config(args.config_dir)
    section = getattr(config, args.section)
    _print_model(section)
    return 0


def _parse_symbols(value: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated symbol list."""

    if not value:
        return None
    return tuple(symbol.strip().upper() for symbol in value.split(",") if symbol.strip())


def download_data(args: argparse.Namespace) -> int:
    """Download configured market and macro data."""

    config = load_config(args.config_dir)
    setup_logging(config.logging)
    service = MarketDataService.from_config(config)
    bundle = service.update_all(
        symbols=_parse_symbols(args.symbols),
        macro_symbols=_parse_symbols(args.macro_symbols),
        frequency=DataFrequency(args.frequency) if args.frequency else None,
        start_date=args.start_date,
        end_date=args.end_date,
        export_csv=args.csv,
        persist_sql=args.sql,
        include_macro=not args.skip_macro,
    )
    print(
        "Download complete: "
        f"{len(bundle.prices)} price series, "
        f"{len(bundle.macro)} macro series"
    )
    return 0


def run_research(args: argparse.Namespace) -> int:
    """Run pair-selection research."""

    config = load_config(args.config_dir)
    setup_logging(config.logging)
    if args.factors:
        result = run_factor_research(config, synthetic=args.synthetic)
        print(f"Factor research source: {result.source}")
        print(f"Price matrix: {result.prices.shape[0]} rows x {result.prices.shape[1]} symbols")
        for name, analytics in result.analytics.items():
            cost_column = "cost_10bps"
            cost_adjusted = (
                analytics.transaction_cost_sensitivity[cost_column].sum()
                if cost_column in analytics.transaction_cost_sensitivity
                else analytics.factor_returns.sum()
            )
            print(
                f"{name}: "
                f"mean_ic={analytics.information_coefficient.mean():.4f} "
                f"mean_rank_ic={analytics.rank_information_coefficient.mean():.4f} "
                f"total_return={analytics.factor_returns.sum():.4f} "
                f"avg_turnover={analytics.turnover.mean():.4f} "
                f"cost10_return={cost_adjusted:.4f}"
            )
        return 0

    if args.volatility:
        result = run_volatility_research(
            config,
            symbol=args.symbol,
            synthetic=args.synthetic,
        )
        print(f"Volatility research source: {result.source}")
        print(f"Symbol: {result.symbol}")
        print(f"Return observations: {len(result.returns)}")
        for model_name, row in result.scores.iterrows():
            print(
                f"{model_name}: "
                f"obs={int(row['observations'])} "
                f"mae={row['mae']:.6f} "
                f"rmse={row['rmse']:.6f} "
                f"qlike={row['qlike']:.6f}"
            )
        return 0

    if args.walk_forward:
        result = run_walk_forward_research(config, synthetic=args.synthetic)
        print(f"Research source: {result.source}")
        print(
            "Price matrix: "
            f"{result.price_matrix.shape[0]} rows x "
            f"{result.price_matrix.shape[1]} symbols"
        )
        print(f"Walk-forward folds: {result.result.fold_count}")
        if result.result.holdout_start is not None:
            print(
                "Holdout: "
                f"{result.result.holdout_start.date()} to "
                f"{result.result.holdout_end.date() if result.result.holdout_end else 'n/a'}"
            )
        for fold in result.result.folds[: args.max_pairs]:
            top_pair = fold.candidates[0].pair_id if fold.candidates else "none"
            print(
                f"Fold {fold.window.fold}: "
                f"train={fold.train_observations} "
                f"test={fold.test_observations} "
                f"top_pair={top_pair}"
            )
        return 0

    result = run_pair_selection_research(
        config,
        synthetic=args.synthetic,
        as_of=args.as_of,
    )
    candidates = result.candidates[: args.max_pairs]
    print(f"Research source: {result.source}")
    print(f"Price matrix: {result.price_matrix.shape[0]} rows x {result.price_matrix.shape[1]} symbols")
    if not candidates:
        print("No pair candidates passed the configured filters.")
        return 0
    for rank, candidate in enumerate(candidates, start=1):
        print(
            f"{rank}. {candidate.pair_id} "
            f"score={candidate.score:.4f} "
            f"corr={candidate.correlation:.3f} "
            f"coint_p={candidate.cointegration_pvalue:.4f} "
            f"adf_p={candidate.adf_pvalue:.4f} "
            f"beta={candidate.hedge_ratio:.3f} "
            f"half_life={candidate.half_life:.2f}"
        )
    return 0


def init_database(args: argparse.Namespace) -> int:
    """Initialize configured database tables."""

    config = load_config(args.config_dir)
    setup_logging(config.logging)
    manager = DatabaseManager(config.settings.database)
    if args.drop_existing:
        manager.drop_all()
    manager.create_all()
    print(f"Database initialized: {config.settings.database.backend}")
    print(f"URL: {config.settings.database.sqlalchemy_url}")
    return 0


def paper_account(args: argparse.Namespace) -> int:
    """Print a read-only Alpaca paper account summary."""

    config = load_config(args.config_dir)
    setup_logging(config.logging)
    with AlpacaTradingClient.from_env(
        base_url=config.settings.broker.base_url,
        timeout_seconds=config.settings.broker.request_timeout_seconds,
    ) as client:
        account = client.get_account()
        positions = client.list_positions()
        orders = client.list_orders(status=args.order_status, limit=args.limit)

    print("Alpaca paper account OK")
    print(f"Status: {account.status}")
    print(f"Currency: {account.currency}")
    print(f"Cash: {_format_money(account.cash)}")
    print(f"Buying power: {_format_money(account.buying_power)}")
    print(f"Portfolio value: {_format_money(account.portfolio_value)}")
    print(f"Open positions: {len(positions)}")
    print(f"{args.order_status.title()} orders: {len(orders)}")
    if account.trading_blocked or account.account_blocked:
        print("Warning: account has a broker-side trading/account block.")
    return 0


def paper_positions(args: argparse.Namespace) -> int:
    """Print or watch open Alpaca paper positions."""

    if args.interval <= 0.0:
        msg = "--interval must be positive."
        raise ConfigurationError(msg)

    config = load_config(args.config_dir)
    setup_logging(config.logging)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    with AlpacaTradingClient.from_env(
        base_url=config.settings.broker.base_url,
        timeout_seconds=config.settings.broker.request_timeout_seconds,
    ) as client:
        while True:
            account = client.get_account()
            positions = _filter_positions(client.list_positions(), args.symbol)
            symbols = [_slash_symbol(position.symbol) for position in positions]
            quotes: dict[str, BrokerCryptoQuote] = {}
            trades: dict[str, BrokerCryptoTrade] = {}
            if args.live_quote and positions:
                if args.price_source == "trade":
                    trades = _latest_crypto_trades(client, symbols, location=args.loc)
                else:
                    quotes = _latest_crypto_quotes(client, symbols, location=args.loc)
            print(
                _positions_report(
                    account,
                    positions,
                    quotes=quotes,
                    trades=trades,
                    price_source=args.price_source if args.live_quote else None,
                    location=args.loc if args.live_quote else None,
                )
            )
            if not args.watch:
                break
            time.sleep(args.interval)
            print()
    return 0


def crypto_quote(args: argparse.Namespace) -> int:
    """Print the latest Alpaca crypto quote for one or more symbols."""

    config = load_config(args.config_dir)
    setup_logging(config.logging)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    with AlpacaTradingClient.from_env(
        base_url=config.settings.broker.base_url,
        timeout_seconds=config.settings.broker.request_timeout_seconds,
    ) as client:
        while True:
            symbols = [_slash_symbol(symbol) for symbol in (_parse_symbols(args.symbols) or ["BTC/USD"])]
            if args.source == "trade":
                trades = _latest_crypto_trades(client, symbols, location=args.loc)
                print(_trades_report(trades, location=args.loc))
            else:
                quotes = _latest_crypto_quotes(client, symbols, location=args.loc)
                print(_quotes_report(quotes, location=args.loc))
            if not args.watch:
                break
            time.sleep(args.interval)
            print()
    return 0


def paper_trade(args: argparse.Namespace) -> int:
    """Run one guarded Alpaca crypto paper-trade smoke test."""

    config = load_config(args.config_dir)
    setup_logging(config.logging)
    request = PaperTradeRequest(
        symbol=args.symbol,
        side=OrderSide(args.side.upper()),
        quantity=args.qty,
        notional=args.notional,
        risk_pct=args.risk_pct,
        stop_loss_pct=args.stop_loss_pct,
        order_type=_parse_order_type(args.order_type),
        time_in_force=TimeInForce(args.time_in_force.upper()),
        limit_price=args.limit_price,
        stop_price=args.stop_price,
        submit=args.submit,
        persist=not args.no_persist,
    )
    with AlpacaTradingClient.from_env(
        base_url=config.settings.broker.base_url,
        timeout_seconds=config.settings.broker.request_timeout_seconds,
    ) as client:
        result = run_crypto_paper_trade(
            request,
            client=client,
            database_settings=config.settings.database,
        )
    _print_paper_trade_result(result)
    return 0


def paper_guard(args: argparse.Namespace) -> int:
    """Run a local autonomous exit guard for one Alpaca crypto paper position."""

    if args.interval <= 0.0:
        msg = "--interval must be positive."
        raise ConfigurationError(msg)

    guard_config = PaperGuardConfig(
        symbol=args.symbol,
        stop_loss_pct=args.stop_loss_pct,
        take_profit_pct=args.take_profit_pct,
        trailing_stop_pct=args.trailing_stop_pct,
        price_source=args.price_source,
        location=args.loc,
        submit=args.submit,
        persist=not args.no_persist,
    )
    validate_guard_config(guard_config)

    config = load_config(args.config_dir)
    setup_logging(config.logging)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    state = GuardState()
    normalized_symbol = _slash_symbol(args.symbol)

    with AlpacaTradingClient.from_env(
        base_url=config.settings.broker.base_url,
        timeout_seconds=config.settings.broker.request_timeout_seconds,
    ) as client:
        while True:
            positions = client.list_positions()
            position = select_guard_position(positions, normalized_symbol)
            if position is None:
                print(_guard_no_position_report(normalized_symbol, guard_config))
                if args.once:
                    break
                time.sleep(args.interval)
                print()
                continue

            price, market_timestamp = _guard_live_price(
                client,
                normalized_symbol,
                source=args.price_source,
                location=args.loc,
            )
            decision = evaluate_guard(position, price, guard_config, state)
            print(
                _guard_report(
                    decision,
                    guard_config,
                    market_timestamp=market_timestamp,
                )
            )
            if decision.action == "close":
                if not args.submit:
                    print(
                        "DRY RUN: exit trigger hit, but no close order was sent. "
                        "Re-run with --submit to let the guard close paper positions."
                    )
                    break
                broker_order = submit_guard_close(client, position, decision)
                persisted = False
                if guard_config.persist:
                    persisted = persist_guard_close(
                        config.settings.database,
                        position,
                        broker_order,
                        decision,
                        guard_config,
                    )
                print(f"Close order submitted: {broker_order.order_id}")
                print(f"Broker status: {broker_order.status}")
                print(f"Persisted locally: {persisted}")
                break
            if args.once:
                break
            time.sleep(args.interval)
            print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser."""

    parser = argparse.ArgumentParser(
        prog="quant-platform",
        description="Quant trading research and paper-trading platform.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Directory containing settings.yaml, strategy.yaml, risk.yaml, and logging.yaml.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    config_parser = subparsers.add_parser(
        "config-check",
        help="Validate YAML configuration and prepare local output directories.",
    )
    config_parser.set_defaults(func=config_check)

    show_parser = subparsers.add_parser(
        "show-config",
        help="Print a validated configuration section as JSON.",
    )
    show_parser.add_argument(
        "--section",
        choices=("settings", "strategy", "risk", "logging"),
        default="settings",
    )
    show_parser.set_defaults(func=show_config)

    download_parser = subparsers.add_parser(
        "download-data",
        help="Download price and macro data using the configured data engine.",
    )
    download_parser.add_argument("--symbols", type=str, default=None)
    download_parser.add_argument("--macro-symbols", type=str, default=None)
    download_parser.add_argument("--frequency", choices=("1d", "1h"), default=None)
    download_parser.add_argument("--start-date", type=_date_from_iso, default=None)
    download_parser.add_argument("--end-date", type=_date_from_iso, default=None)
    download_parser.add_argument("--csv", action="store_true")
    download_parser.add_argument("--sql", action="store_true")
    download_parser.add_argument("--skip-macro", action="store_true")
    download_parser.set_defaults(func=download_data)

    research_parser = subparsers.add_parser(
        "research",
        help="Run statistical-arbitrage pair-selection research.",
    )
    research_parser.add_argument("--synthetic", action="store_true")
    research_parser.add_argument("--walk-forward", action="store_true")
    research_parser.add_argument("--factors", action="store_true")
    research_parser.add_argument("--volatility", action="store_true")
    research_parser.add_argument("--symbol", type=str, default=None)
    research_parser.add_argument("--as-of", type=_date_from_iso, default=None)
    research_parser.add_argument("--max-pairs", type=int, default=5)
    research_parser.set_defaults(func=run_research)

    db_parser = subparsers.add_parser(
        "init-db",
        help="Initialize the configured SQL database schema.",
    )
    db_parser.add_argument("--drop-existing", action="store_true")
    db_parser.set_defaults(func=init_database)

    paper_account_parser = subparsers.add_parser(
        "paper-account",
        help="Check Alpaca paper account connectivity without placing orders.",
    )
    paper_account_parser.add_argument(
        "--order-status",
        choices=("open", "closed", "all"),
        default="open",
        help="Order status filter to include in the read-only account check.",
    )
    paper_account_parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of orders to request from Alpaca.",
    )
    paper_account_parser.set_defaults(func=paper_account)

    paper_positions_parser = subparsers.add_parser(
        "paper-positions",
        help="Print or watch Alpaca paper open positions.",
    )
    paper_positions_parser.add_argument(
        "--symbol",
        default=None,
        help="Optional symbol filter, for example BTC/USD or BTCUSD.",
    )
    paper_positions_parser.add_argument(
        "--watch",
        action="store_true",
        help="Refresh positions until interrupted with Ctrl+C.",
    )
    paper_positions_parser.add_argument(
        "--live-quote",
        action="store_true",
        help="Use latest crypto market data to estimate live position value.",
    )
    paper_positions_parser.add_argument(
        "--price-source",
        choices=("trade", "quote"),
        default="trade",
        help="Use latest trade price or quote midpoint when --live-quote is enabled.",
    )
    paper_positions_parser.add_argument(
        "--loc",
        choices=("auto", "us", "us-1", "us-2", "eu-1", "bs-1"),
        default="auto",
        help="Crypto market-data location. auto selects the freshest available location.",
    )
    paper_positions_parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Refresh interval in seconds when --watch is enabled.",
    )
    paper_positions_parser.set_defaults(func=paper_positions)

    crypto_quote_parser = subparsers.add_parser(
        "crypto-quote",
        help="Print or watch latest Alpaca crypto bid/ask quotes.",
    )
    crypto_quote_parser.add_argument(
        "--symbols",
        default="BTC/USD",
        help="Comma-separated crypto pairs, for example BTC/USD,ETH/USD.",
    )
    crypto_quote_parser.add_argument(
        "--watch",
        action="store_true",
        help="Refresh quotes until interrupted with Ctrl+C.",
    )
    crypto_quote_parser.add_argument(
        "--source",
        choices=("trade", "quote"),
        default="trade",
        help="Show latest trade price or latest bid/ask quote.",
    )
    crypto_quote_parser.add_argument(
        "--loc",
        choices=("auto", "us", "us-1", "us-2", "eu-1", "bs-1"),
        default="auto",
        help="Crypto market-data location. auto selects the freshest available location.",
    )
    crypto_quote_parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Refresh interval in seconds when --watch is enabled.",
    )
    crypto_quote_parser.set_defaults(func=crypto_quote)

    paper_trade_parser = subparsers.add_parser(
        "paper-trade",
        help="Prepare or submit one guarded Alpaca crypto paper order.",
    )
    paper_trade_parser.add_argument(
        "--symbol",
        default="BTC/USD",
        help="Crypto pair to trade, for example BTC/USD or ETH/USD.",
    )
    paper_trade_parser.add_argument(
        "--side",
        choices=("buy", "sell"),
        default="buy",
    )
    paper_trade_parser.add_argument(
        "--qty",
        type=float,
        default=0.0002,
        help=(
            "Crypto quantity. Default is a tiny BTC/USD smoke-test size intended "
            "to clear Alpaca's $10 minimum notional requirement."
        ),
    )
    paper_trade_parser.add_argument(
        "--notional",
        type=float,
        default=None,
        help="Dollar notional to trade. Cannot be combined with risk-based sizing.",
    )
    paper_trade_parser.add_argument(
        "--risk-pct",
        type=float,
        default=None,
        help="Percent of portfolio value to risk if the stop is hit, for example 1.",
    )
    paper_trade_parser.add_argument(
        "--stop-loss-pct",
        type=float,
        default=None,
        help="Assumed stop distance from entry in percent, for example 5.",
    )
    paper_trade_parser.add_argument(
        "--order-type",
        choices=("market", "limit", "stop_limit", "stop-limit"),
        default="market",
    )
    paper_trade_parser.add_argument("--limit-price", type=float, default=None)
    paper_trade_parser.add_argument("--stop-price", type=float, default=None)
    paper_trade_parser.add_argument(
        "--time-in-force",
        choices=("gtc", "ioc"),
        default="gtc",
        help="Crypto orders support gtc and ioc on Alpaca.",
    )
    paper_trade_parser.add_argument(
        "--submit",
        action="store_true",
        help="Actually send the paper order. Omit this for dry-run validation.",
    )
    paper_trade_parser.add_argument(
        "--no-persist",
        action="store_true",
        help="Do not persist submitted paper orders to the local database.",
    )
    paper_trade_parser.set_defaults(func=paper_trade)

    paper_guard_parser = subparsers.add_parser(
        "paper-guard",
        help="Watch one crypto paper position and close it on stop/target/trailing rules.",
    )
    paper_guard_parser.add_argument(
        "--symbol",
        default="BTC/USD",
        help="Crypto pair to guard, for example BTC/USD or ETH/USD.",
    )
    paper_guard_parser.add_argument(
        "--stop-loss-pct",
        type=float,
        default=None,
        help="Close if price moves this percent against entry, for example 5.",
    )
    paper_guard_parser.add_argument(
        "--take-profit-pct",
        type=float,
        default=None,
        help="Close if price moves this percent in favor of entry, for example 10.",
    )
    paper_guard_parser.add_argument(
        "--trailing-stop-pct",
        type=float,
        default=None,
        help="Trail the best seen price by this percent, for example 3.",
    )
    paper_guard_parser.add_argument(
        "--price-source",
        choices=("trade", "quote"),
        default="quote",
        help="Use latest trade price or quote midpoint to evaluate exits.",
    )
    paper_guard_parser.add_argument(
        "--loc",
        choices=("auto", "us", "us-1", "us-2", "eu-1", "bs-1"),
        default="auto",
        help="Crypto market-data location. auto selects the freshest available location.",
    )
    paper_guard_parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Refresh interval in seconds.",
    )
    paper_guard_parser.add_argument(
        "--once",
        action="store_true",
        help="Evaluate once and exit instead of running continuously.",
    )
    paper_guard_parser.add_argument(
        "--submit",
        action="store_true",
        help="Actually submit a paper close order when an exit rule is hit.",
    )
    paper_guard_parser.add_argument(
        "--no-persist",
        action="store_true",
        help="Do not persist guard close orders to the local database.",
    )
    paper_guard_parser.set_defaults(func=paper_guard)

    return parser


def _parse_order_type(value: str) -> OrderType:
    """Parse CLI order type values into internal enum values."""

    return OrderType(value.replace("-", "_").upper())


def _print_paper_trade_result(result: PaperTradeResult) -> None:
    """Print a concise, secret-safe paper-trade result."""

    order = result.order
    mode = "SUBMITTED" if result.submitted else "DRY RUN"
    print(f"Alpaca crypto paper trade: {mode}")
    print(f"Account status: {result.account.status}")
    print(f"Buying power: {_format_money(result.account.buying_power)}")
    print(
        "Asset: "
        f"{result.asset.symbol} "
        f"tradable={result.asset.tradable} "
        f"fractionable={result.asset.fractionable}"
    )
    if result.asset.min_order_size is not None:
        print(f"Minimum order size: {result.asset.min_order_size:g}")
    print(_format_paper_order_line(order))
    if order.metadata.get("sizing_method") == "risk_pct":
        print(
            "Sizing: "
            f"risk={order.metadata['risk_pct']:.2f}% "
            f"stop={order.metadata['stop_loss_pct']:.2f}% "
            f"risk_dollars={_format_money(float(order.metadata['risk_dollars']))} "
            f"notional={_format_money(float(order.metadata['notional']))}"
        )
        print("Note: sizing assumes that stop distance; no stop-loss order is sent yet.")
    if order.limit_price is not None:
        print(f"Limit price: {order.limit_price:g}")
    if order.stop_price is not None:
        print(f"Stop price: {order.stop_price:g}")
    if not result.submitted:
        print("No order was sent. Re-run with --submit to send this as a paper order.")
        return
    if result.broker_order is not None:
        print(f"Broker order id: {result.broker_order.order_id}")
        print(f"Broker status: {result.broker_order.status}")
    print(f"Persisted locally: {result.persisted}")


def _guard_live_price(
    client: AlpacaTradingClient,
    symbol: str,
    *,
    source: str,
    location: str,
) -> tuple[float, str | None]:
    """Fetch the live price used by the paper guard."""

    normalized_symbol = _slash_symbol(symbol)
    if source == "trade":
        trades = _latest_crypto_trades(client, [normalized_symbol], location=location)
        trade = trades.get(normalized_symbol) or next(iter(trades.values()), None)
        if trade is None or trade.price <= 0.0:
            msg = f"No latest trade price returned for {normalized_symbol}."
            raise BrokerError(msg)
        return trade.price, trade.timestamp

    quotes = _latest_crypto_quotes(client, [normalized_symbol], location=location)
    quote = quotes.get(normalized_symbol) or next(iter(quotes.values()), None)
    if quote is None or quote.mid_price <= 0.0:
        msg = f"No latest quote midpoint returned for {normalized_symbol}."
        raise BrokerError(msg)
    return quote.mid_price, quote.timestamp


def _guard_report(
    decision: GuardDecision,
    config: PaperGuardConfig,
    *,
    market_timestamp: str | None,
) -> str:
    """Build a terminal-friendly paper-guard report."""

    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    mode = "SUBMIT" if config.submit else "DRY RUN"
    levels = [
        _format_optional_level("stop", decision.stop_loss_price),
        _format_optional_level("target", decision.take_profit_price),
        _format_optional_level("trail", decision.trailing_stop_price),
        _format_optional_level("high", decision.high_water_price),
        _format_optional_level("low", decision.low_water_price),
    ]
    active_levels = [level for level in levels if level]
    return "\n".join(
        [
            f"Paper guard @ {timestamp}",
            (
                f"Mode: {mode} | Symbol: {decision.symbol} | "
                f"Source: {config.price_source} ({config.location}) | "
                f"Data age: {_format_timestamp_age(market_timestamp or '')}"
            ),
            (
                f"Position: {decision.side} qty={_format_quantity(decision.quantity)} | "
                f"entry={_format_money(decision.entry_price)} | "
                f"price={_format_money(decision.current_price)} | "
                f"value={_format_money(decision.market_value)}"
            ),
            (
                f"P/L: {_format_money(decision.unrealized_pl)} "
                f"({_format_guard_pct(decision.pnl_pct)})"
            ),
            f"Levels: {' | '.join(active_levels) if active_levels else '-'}",
            f"Decision: {decision.action.upper()} ({decision.reason})",
        ]
    )


def _guard_no_position_report(
    symbol: str,
    config: PaperGuardConfig,
) -> str:
    """Build a report for a guard loop that has no matching position."""

    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    mode = "SUBMIT" if config.submit else "DRY RUN"
    return "\n".join(
        [
            f"Paper guard @ {timestamp}",
            f"Mode: {mode} | Symbol: {_slash_symbol(symbol)}",
            "No open matching position. Waiting for a position to guard.",
        ]
    )


def _format_optional_level(label: str, value: float | None) -> str | None:
    """Format an optional guard price level."""

    if value is None:
        return None
    return f"{label}={_format_money(value)}"


def _format_guard_pct(value: float) -> str:
    """Format guard percentage values already expressed as percentage points."""

    return f"{value:.2f}%"


def _latest_crypto_trades(
    client: AlpacaTradingClient,
    symbols: list[str],
    *,
    location: str,
) -> dict[str, BrokerCryptoTrade]:
    """Fetch latest trades, choosing the freshest location when requested."""

    if location != "auto":
        return client.latest_crypto_trades(symbols, location=location)

    selected: dict[str, BrokerCryptoTrade] = {}
    for candidate_location in ("us-1", "eu-1", "us"):
        try:
            trades = client.latest_crypto_trades(symbols, location=candidate_location)
        except BrokerError:
            continue
        for symbol, trade in trades.items():
            current = selected.get(symbol)
            if current is None or _timestamp_sort_key(trade.timestamp) > _timestamp_sort_key(
                current.timestamp
            ):
                selected[symbol] = trade
    return selected


def _latest_crypto_quotes(
    client: AlpacaTradingClient,
    symbols: list[str],
    *,
    location: str,
) -> dict[str, BrokerCryptoQuote]:
    """Fetch latest quotes, choosing the freshest location when requested."""

    if location != "auto":
        return client.latest_crypto_quotes(symbols, location=location)

    selected: dict[str, BrokerCryptoQuote] = {}
    for candidate_location in ("us-1", "eu-1", "us"):
        try:
            quotes = client.latest_crypto_quotes(symbols, location=candidate_location)
        except BrokerError:
            continue
        for symbol, quote in quotes.items():
            current = selected.get(symbol)
            if current is None or _timestamp_sort_key(quote.timestamp) > _timestamp_sort_key(
                current.timestamp
            ):
                selected[symbol] = quote
    return selected


def _format_paper_order_line(order) -> str:
    """Format a paper order intent for terminal output."""

    if order.notional is not None:
        size = _format_money(order.notional)
    else:
        size = f"{order.quantity:g}"
    return (
        "Order: "
        f"{order.side.value.lower()} {size} {order.symbol} "
        f"type={order.order_type.value.lower()} "
        f"tif={order.time_in_force.value.lower()}"
    )


def _positions_report(
    account: BrokerAccount,
    positions: list[BrokerPosition],
    *,
    quotes: dict[str, BrokerCryptoQuote] | None = None,
    trades: dict[str, BrokerCryptoTrade] | None = None,
    price_source: str | None = None,
    location: str | None = None,
) -> str:
    """Build a terminal-friendly paper-position report."""

    quotes = quotes or {}
    trades = trades or {}
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    lines = [
        f"Alpaca paper positions @ {timestamp}",
        (
            f"Portfolio value: {_format_money(account.portfolio_value)} | "
            f"Cash: {_format_money(account.cash)} | "
            f"Buying power: {_format_money(account.buying_power)}"
        ),
    ]
    if price_source is not None and location is not None:
        lines.append(f"Live price source: {price_source} ({location})")
    if not positions:
        return "\n".join([*lines, "No open positions."])

    headers = [
        "Symbol",
        "Side",
        "Qty",
        "Value",
        "Avg Entry",
        "Price",
        "Unrealized P/L",
        "P/L %",
        "Data Age",
    ]
    rows = [
        _position_row(
            position,
            quote=quotes.get(position.symbol) or quotes.get(_slash_symbol(position.symbol)),
            trade=trades.get(position.symbol) or trades.get(_slash_symbol(position.symbol)),
        )
        for position in positions
    ]
    total_market_value = sum(
        _live_market_value(position, quotes, trades) for position in positions
    )
    total_unrealized = sum(
        _live_unrealized_pl(position, quotes, trades) for position in positions
    )
    return "\n".join(
        [
            *lines,
            _format_table(headers, rows),
            f"Total market value: {_format_money(total_market_value)}",
            f"Total unrealized P/L: {_format_money(total_unrealized)}",
        ]
    )


def _quotes_report(
    quotes: dict[str, BrokerCryptoQuote],
    *,
    location: str,
) -> str:
    """Build a terminal-friendly quote report."""

    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    if not quotes:
        return f"Alpaca crypto quotes @ {timestamp} ({location})\nNo quotes returned."
    headers = ["Symbol", "Bid", "Ask", "Mid", "Bid Size", "Ask Size", "Age", "Quote Time"]
    rows = [
        [
            quote.symbol,
            _format_money(quote.bid_price),
            _format_money(quote.ask_price),
            _format_money(quote.mid_price),
            _format_quantity(quote.bid_size),
            _format_quantity(quote.ask_size),
            _format_timestamp_age(quote.timestamp),
            quote.timestamp,
        ]
        for quote in quotes.values()
    ]
    return "\n".join(
        [f"Alpaca crypto quotes @ {timestamp} ({location})", _format_table(headers, rows)]
    )


def _trades_report(
    trades: dict[str, BrokerCryptoTrade],
    *,
    location: str,
) -> str:
    """Build a terminal-friendly latest-trade report."""

    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    if not trades:
        return f"Alpaca crypto trades @ {timestamp} ({location})\nNo trades returned."
    headers = ["Symbol", "Last", "Size", "Taker", "Age", "Trade Time"]
    rows = [
        [
            trade.symbol,
            _format_money(trade.price),
            _format_quantity(trade.size),
            trade.taker_side or "-",
            _format_timestamp_age(trade.timestamp),
            trade.timestamp,
        ]
        for trade in trades.values()
    ]
    return "\n".join(
        [f"Alpaca crypto trades @ {timestamp} ({location})", _format_table(headers, rows)]
    )


def _position_row(
    position: BrokerPosition,
    *,
    quote: BrokerCryptoQuote | None,
    trade: BrokerCryptoTrade | None,
) -> list[str]:
    """Build one position table row, optionally using live quote midpoint."""

    price = _live_price(position, quote, trade)
    if quote is None and trade is None:
        market_value = position.market_value
        unrealized = position.unrealized_pl
        plpc = position.unrealized_plpc
    else:
        market_value = position.quantity * price
        unrealized = market_value - position.cost_basis
        plpc = 0.0 if position.cost_basis == 0.0 else unrealized / position.cost_basis
    return [
        position.symbol,
        position.side or "-",
        _format_quantity(position.quantity),
        _format_money(market_value),
        _format_money(position.avg_entry_price),
        _format_money(price),
        _format_money(unrealized),
        _format_percent(plpc),
        _format_data_age(quote=quote, trade=trade),
    ]


def _live_market_value(
    position: BrokerPosition,
    quotes: dict[str, BrokerCryptoQuote],
    trades: dict[str, BrokerCryptoTrade],
) -> float:
    """Return live quote-based market value when available."""

    quote = quotes.get(position.symbol) or quotes.get(_slash_symbol(position.symbol))
    trade = trades.get(position.symbol) or trades.get(_slash_symbol(position.symbol))
    if quote is None and trade is None:
        return position.market_value
    return position.quantity * _live_price(position, quote, trade)


def _live_unrealized_pl(
    position: BrokerPosition,
    quotes: dict[str, BrokerCryptoQuote],
    trades: dict[str, BrokerCryptoTrade],
) -> float:
    """Return live quote-based unrealized P/L when available."""

    quote = quotes.get(position.symbol) or quotes.get(_slash_symbol(position.symbol))
    trade = trades.get(position.symbol) or trades.get(_slash_symbol(position.symbol))
    if quote is None and trade is None:
        return position.unrealized_pl
    return position.quantity * _live_price(position, quote, trade) - position.cost_basis


def _live_price(
    position: BrokerPosition,
    quote: BrokerCryptoQuote | None,
    trade: BrokerCryptoTrade | None,
) -> float:
    """Choose the live display price."""

    if trade is not None and trade.price > 0.0:
        return trade.price
    if quote is not None and quote.mid_price > 0.0:
        return quote.mid_price
    return position.current_price


def _filter_positions(
    positions: list[BrokerPosition],
    symbol: str | None,
) -> list[BrokerPosition]:
    """Filter positions by symbol while tolerating BTCUSD/BTC/USD variants."""

    if symbol is None:
        return positions
    requested = _symbol_key(symbol)
    return [position for position in positions if _symbol_key(position.symbol) == requested]


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Format a simple left-aligned ASCII table."""

    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    header_line = "  ".join(
        header.ljust(widths[index]) for index, header in enumerate(headers)
    )
    separator = "  ".join("-" * width for width in widths)
    body = [
        "  ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in rows
    ]
    return "\n".join([header_line, separator, *body])


def _symbol_key(symbol: str) -> str:
    """Normalize symbols for filtering."""

    return symbol.strip().upper().replace("/", "").replace("-", "")


def _slash_symbol(symbol: str) -> str:
    """Convert common BTCUSD style symbols to BTC/USD for quote lookup."""

    normalized = symbol.strip().upper().replace("-", "/")
    if "/" in normalized:
        return normalized
    for suffix in ("USDT", "USDC", "USD", "BTC"):
        if normalized.endswith(suffix) and len(normalized) > len(suffix):
            return f"{normalized[: -len(suffix)]}/{suffix}"
    return normalized


def _format_quantity(value: float) -> str:
    """Format crypto quantities without noisy trailing zeros."""

    return f"{value:,.8f}".rstrip("0").rstrip(".")


def _format_percent(value: float) -> str:
    """Format decimal percentage values from broker payloads."""

    return f"{value * 100:.2f}%"


def _format_data_age(
    *,
    quote: BrokerCryptoQuote | None,
    trade: BrokerCryptoTrade | None,
) -> str:
    """Format live market-data age for a position row."""

    if trade is not None:
        return _format_timestamp_age(trade.timestamp)
    if quote is not None:
        return _format_timestamp_age(quote.timestamp)
    return "-"


def _format_timestamp_age(value: str) -> str:
    """Format an Alpaca market-data timestamp as an approximate age."""

    parsed = _parse_market_data_timestamp(value)
    if parsed is None:
        return "-"
    seconds = max((datetime.now(UTC) - parsed).total_seconds(), 0.0)
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes = seconds / 60.0
    if minutes < 60.0:
        return f"{minutes:.1f}m"
    return f"{minutes / 60.0:.1f}h"


def _parse_market_data_timestamp(value: str) -> datetime | None:
    """Parse Alpaca timestamps that can include nanosecond precision."""

    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    if "." in normalized:
        prefix, suffix = normalized.split(".", maxsplit=1)
        offset = ""
        fraction = suffix
        for marker in ("+", "-"):
            if marker in suffix:
                fraction, offset_part = suffix.split(marker, maxsplit=1)
                offset = f"{marker}{offset_part}"
                break
        normalized = f"{prefix}.{fraction[:6]}{offset}"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _timestamp_sort_key(value: str) -> float:
    """Return a sortable timestamp key for freshness comparisons."""

    parsed = _parse_market_data_timestamp(value)
    if parsed is None:
        return 0.0
    return parsed.timestamp()


def _format_cli_error(exc: BrokerError | ConfigurationError) -> str:
    """Format CLI errors with specific guidance for common broker rejections."""

    message = f"{exc.__class__.__name__}: {exc}"
    if isinstance(exc, BrokerError) and "minimal amount of order 10" in str(exc):
        return (
            f"{message}\n"
            "No paper order was placed. Alpaca requires crypto orders to be at "
            "least about $10 notional. For BTC/USD, try a larger quantity such "
            "as --qty 0.0002, and dry-run it once before adding --submit."
        )
    return message


def _format_money(value: float) -> str:
    """Format account money values for CLI output."""

    return f"${value:,.2f}"


def _date_from_iso(value: str) -> date:
    """Parse an ISO date for argparse without importing at module top."""

    return date.fromisoformat(value)


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (BrokerError, ConfigurationError) as exc:
        print(_format_cli_error(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
