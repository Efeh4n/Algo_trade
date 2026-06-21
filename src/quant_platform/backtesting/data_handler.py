"""Historical market data handler for synchronous event-driven backtests."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from quant_platform.data.validation import validate_price_frame
from quant_platform.events.queue import EventQueue
from quant_platform.events.types import MarketEvent


class HistoricalDataHandler:
    """Stream normalized historical OHLCV data as MarketEvent objects."""

    def __init__(
        self,
        data: Mapping[str, pd.DataFrame],
        event_queue: EventQueue,
    ) -> None:
        if not data:
            msg = "HistoricalDataHandler requires at least one symbol dataframe."
            raise ValueError(msg)
        self.event_queue = event_queue
        self.data = {
            symbol.upper(): self._prepare_frame(symbol.upper(), frame)
            for symbol, frame in data.items()
        }
        self.timestamps = sorted(set().union(*(frame.index for frame in self.data.values())))
        if not self.timestamps:
            msg = "HistoricalDataHandler received no timestamps."
            raise ValueError(msg)
        self.cursor = 0
        self.latest_bars: dict[str, MarketEvent] = {}

    @property
    def continue_backtest(self) -> bool:
        """Return True while more timestamps are available."""

        return self.cursor < len(self.timestamps)

    @property
    def current_timestamp(self) -> pd.Timestamp | None:
        """Return the most recently processed timestamp."""

        if self.cursor == 0:
            return None
        return pd.Timestamp(self.timestamps[self.cursor - 1])

    def latest_bar(self, symbol: str) -> MarketEvent | None:
        """Return the most recent bar for a symbol, if available."""

        return self.latest_bars.get(symbol.upper())

    def update_bars(self) -> bool:
        """Emit all market events available for the next timestamp."""

        if not self.continue_backtest:
            return False
        timestamp = pd.Timestamp(self.timestamps[self.cursor])
        for symbol, frame in self.data.items():
            if timestamp not in frame.index:
                continue
            row = frame.loc[timestamp]
            event = MarketEvent(
                timestamp=timestamp,
                symbol=symbol,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                adj_close=float(row["adj_close"]),
                volume=float(row["volume"]),
                returns=float(row.get("returns", 0.0)),
            )
            self.latest_bars[symbol] = event
            self.event_queue.put(event)
        self.cursor += 1
        return True

    @staticmethod
    def _prepare_frame(symbol: str, frame: pd.DataFrame) -> pd.DataFrame:
        """Validate and sort one normalized price dataframe."""

        prepared = frame.copy()
        if not isinstance(prepared.index, pd.DatetimeIndex):
            prepared.index = pd.to_datetime(prepared.index)
        if prepared.index.tz is None:
            prepared.index = prepared.index.tz_localize("UTC")
        else:
            prepared.index = prepared.index.tz_convert("UTC")
        prepared = prepared.sort_index()
        validate_price_frame(prepared, symbol)
        return prepared

