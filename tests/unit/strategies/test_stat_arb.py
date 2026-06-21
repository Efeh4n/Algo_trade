"""Tests for the event-driven statistical arbitrage strategy."""

from __future__ import annotations

import pandas as pd

from quant_platform.config.loader import load_config
from quant_platform.events import EventQueue, MarketEvent, SignalDirection
from quant_platform.research import PairCandidate
from quant_platform.strategies import RegimeAwareStatArbStrategy


def make_strategy() -> RegimeAwareStatArbStrategy:
    """Create a strategy with short test lookbacks."""

    config = load_config().strategy
    pair_selection = config.pair_selection.model_copy(
        update={
            "min_history_bars": 10,
            "lookback_bars": 20,
            "hedge_ratio_method": "kalman",
            "hedge_ratio_lookback": 5,
        }
    )
    signals = config.signals.model_copy(
        update={
            "zscore_lookback": 10,
            "entry_zscore": 2.0,
            "exit_zscore": 0.5,
            "stop_zscore": 4.0,
            "max_holding_bars": 5,
            "cooldown_bars_after_stop": 2,
        }
    )
    strategy_config = config.model_copy(
        update={"pair_selection": pair_selection, "signals": signals}
    )
    candidate = PairCandidate(
        symbol_a="XLK",
        symbol_b="XLY",
        correlation=0.95,
        cointegration_pvalue=0.01,
        adf_pvalue=0.01,
        hedge_ratio=1.0,
        half_life=5.0,
        observations=120,
        score=1.0,
    )
    return RegimeAwareStatArbStrategy(strategy_config, pairs=[candidate])


def make_market_event(timestamp: pd.Timestamp, symbol: str, close: float) -> MarketEvent:
    """Create a deterministic market event."""

    return MarketEvent(
        timestamp=timestamp,
        symbol=symbol,
        open=close,
        high=close + 1.0,
        low=max(close - 1.0, 0.01),
        close=close,
        adj_close=close,
        volume=1000.0,
    )


def feed_pair_history(
    strategy: RegimeAwareStatArbStrategy,
    queue: EventQueue,
    *,
    final_price_a: float,
) -> None:
    """Feed paired bars where the last bar creates a spread outlier."""

    timestamps = pd.date_range("2024-01-01", periods=10, tz="UTC")
    for timestamp in timestamps[:-1]:
        strategy.on_market_event(make_market_event(timestamp, "XLK", 100.0), queue)
        strategy.on_market_event(make_market_event(timestamp, "XLY", 100.0), queue)
    strategy.on_market_event(make_market_event(timestamps[-1], "XLK", final_price_a), queue)
    strategy.on_market_event(make_market_event(timestamps[-1], "XLY", 100.0), queue)


def test_stat_arb_strategy_emits_short_spread_entry() -> None:
    """A positive z-score breach should short A and long B."""

    strategy = make_strategy()
    queue = EventQueue()

    feed_pair_history(strategy, queue, final_price_a=115.0)
    events = queue.drain()

    assert len(events) == 2
    assert events[0].symbol == "XLK"
    assert events[0].direction is SignalDirection.SHORT
    assert events[1].symbol == "XLY"
    assert events[1].direction is SignalDirection.LONG
    assert events[0].metadata["reason"] == "short_spread_entry"
    assert events[0].metadata["target_spread_position"] == -1


def test_stat_arb_strategy_blocks_entries_in_stress_regime() -> None:
    """Stress regime should prevent new entries when configured."""

    strategy = make_strategy()
    strategy.set_stress_regime(True)
    queue = EventQueue()

    feed_pair_history(strategy, queue, final_price_a=115.0)

    assert queue.drain() == []

