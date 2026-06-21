"""Protocols used by the event-driven backtesting engine."""

from __future__ import annotations

from typing import Protocol

from quant_platform.events.queue import EventQueue
from quant_platform.events.types import MarketEvent, SignalEvent


class Strategy(Protocol):
    """Strategy interface for market-event consumers."""

    name: str

    def on_market_event(self, event: MarketEvent, queue: EventQueue) -> None:
        """React to a market event and enqueue downstream events."""


class SignalHandler(Protocol):
    """Optional adapter that turns strategy signals into orders."""

    def on_signal_event(self, event: SignalEvent, queue: EventQueue) -> None:
        """React to a signal and enqueue orders or risk events."""

