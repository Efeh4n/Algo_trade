.PHONY: install install-dev config-check init-db paper-account paper-positions crypto-quote paper-trade-dry-run download-data research factor-research volatility-research walk-forward backtest-smoke lint format type-check test coverage clean

install:
	python -m pip install -e .

install-dev:
	python -m pip install -e ".[dev,research]"

config-check:
	quant-platform config-check

init-db:
	python scripts/init_db.py

paper-account:
	quant-platform paper-account

paper-positions:
	quant-platform paper-positions

crypto-quote:
	quant-platform crypto-quote --symbols BTC/USD

paper-trade-dry-run:
	quant-platform paper-trade --symbol BTC/USD --qty 0.0002

download-data:
	python scripts/download_data.py --skip-macro

research:
	python scripts/run_research.py --synthetic

factor-research:
	python scripts/run_research.py --synthetic --factors

volatility-research:
	python scripts/run_research.py --synthetic --volatility

walk-forward:
	python scripts/run_research.py --synthetic --walk-forward

backtest-smoke:
	python scripts/run_backtest.py

lint:
	ruff check src tests scripts

format:
	ruff format src tests scripts
	ruff check --fix src tests scripts

type-check:
	mypy src

test:
	pytest

coverage:
	pytest --cov=quant_platform --cov-report=term-missing --cov-report=html

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov build dist *.egg-info
