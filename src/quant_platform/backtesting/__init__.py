"""Event-driven backtesting components."""

from quant_platform.backtesting.data_handler import HistoricalDataHandler
from quant_platform.backtesting.engine import BacktestEngine, BacktestResult
from quant_platform.backtesting.interfaces import SignalHandler, Strategy

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "HistoricalDataHandler",
    "SignalHandler",
    "Strategy",
]

