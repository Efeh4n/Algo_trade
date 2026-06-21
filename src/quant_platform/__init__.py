"""Quantitative trading research, backtesting, and paper-trading platform."""

from quant_platform.config.loader import load_config
from quant_platform.config.models import PlatformConfig

__all__ = ["PlatformConfig", "load_config"]

__version__ = "0.1.0"

