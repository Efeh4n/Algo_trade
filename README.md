# quant-trading-platform

Production-style quantitative trading research and execution platform written in
Python. The project is organized as an installable package with reproducible
configuration, local data storage, an event-driven backtesting core, research
modules, risk management, paper trading, API services, and dashboard tooling.

This repository is being built in phases. The current surface includes
configuration, data ingestion/storage, event-driven backtesting, statistical
arbitrage research, factor and volatility research, risk management, portfolio
accounting, performance analytics, and SQL database persistence. Subsequent
phases add paper trading, API services, dashboard tooling, Docker, CI, and a
final audit.

## Current Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
quant-platform config-check
quant-platform show-config --section settings
python scripts/init_db.py
quant-platform paper-account
quant-platform paper-positions
quant-platform crypto-quote --symbols BTC/USD
quant-platform paper-trade --symbol BTC/USD --qty 0.0002
quant-platform paper-guard --symbol BTC/USD --stop-loss-pct 5 --take-profit-pct 10 --trailing-stop-pct 3
python scripts/download_data.py --symbols SPY,QQQ --skip-macro
python scripts/run_research.py --synthetic
python scripts/run_research.py --synthetic --factors
python scripts/run_research.py --synthetic --volatility
python scripts/run_research.py --synthetic --walk-forward
python scripts/run_backtest.py
```

Detailed paper-trading workflow and sizing notes are in
[PAPER_TRADING_STRATEGY_README.md](PAPER_TRADING_STRATEGY_README.md).

## Planned Architecture

```mermaid
flowchart LR
    CFG[Configuration] --> DATA[Data Layer]
    DATA --> EVENTS[Event Queue]
    EVENTS --> STRAT[Strategy]
    STRAT --> RISK[Risk Manager]
    RISK --> EXEC[Execution Handler]
    EXEC --> PORT[Portfolio]
    PORT --> PERF[Performance Analyzer]
    PORT --> DB[(Database)]
    PERF --> API[FastAPI]
    DB --> API
    API --> DASH[Dashboard]
```

## Safety Notice

This project is for research and educational purposes only. Backtest results do
not guarantee future performance. Paper trading differs from real execution.
Market impact and liquidity assumptions are simplified. Free data sources may
contain errors. Nothing in this repository constitutes financial advice.
