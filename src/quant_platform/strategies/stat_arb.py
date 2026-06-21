"""Event-driven regime-aware statistical arbitrage strategy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_platform.config.models import StrategyConfig
from quant_platform.events import EventQueue, MarketEvent, SignalDirection, SignalEvent
from quant_platform.research.models import PairCandidate
from quant_platform.research.spread import compute_spread, rolling_zscore
from quant_platform.research.stat_tests import rolling_hedge_ratio


@dataclass(slots=True)
class PairRuntimeState:
    """Mutable trading state for one pair."""

    target_position: int = 0
    holding_bars: int = 0
    cooldown_remaining: int = 0
    last_evaluated_at: pd.Timestamp | None = None


class RegimeAwareStatArbStrategy:
    """Pairs-trading strategy that emits market-neutral leg signals."""

    name = "regime_aware_sector_pairs"

    def __init__(
        self,
        config: StrategyConfig,
        pairs: list[PairCandidate] | tuple[PairCandidate, ...],
    ) -> None:
        self.config = config
        self.pairs = tuple(pairs)
        self.history: dict[str, list[tuple[pd.Timestamp, float]]] = {}
        self.states = {
            candidate.pair_id: PairRuntimeState() for candidate in self.pairs
        }
        self.stress_regime_active = False
        self.max_history = max(
            config.pair_selection.min_history_bars,
            config.pair_selection.lookback_bars,
            config.pair_selection.hedge_ratio_lookback,
            config.signals.zscore_lookback,
        ) * 2

    def set_stress_regime(self, active: bool) -> None:
        """Set whether the strategy should treat the market as stressed."""

        self.stress_regime_active = active

    def on_market_event(self, event: MarketEvent, queue: EventQueue) -> None:
        """Update symbol history and emit pair signals when thresholds trigger."""

        self._append_history(event)
        for candidate in self.pairs:
            if event.symbol not in {candidate.symbol_a, candidate.symbol_b}:
                continue
            signal_events = self._evaluate_candidate(candidate, event.timestamp)
            for signal_event in signal_events:
                queue.put(signal_event)

    def _append_history(self, event: MarketEvent) -> None:
        """Append a close observation for one symbol."""

        rows = self.history.setdefault(event.symbol, [])
        rows.append((event.timestamp, event.close))
        if len(rows) > self.max_history:
            del rows[: len(rows) - self.max_history]

    def _evaluate_candidate(
        self,
        candidate: PairCandidate,
        timestamp: pd.Timestamp,
    ) -> list[SignalEvent]:
        """Evaluate one pair and return generated signal events."""

        state = self.states[candidate.pair_id]
        if state.last_evaluated_at == timestamp:
            return []
        series_a = self._series(candidate.symbol_a)
        series_b = self._series(candidate.symbol_b)
        if series_a.empty or series_b.empty:
            return []
        if series_a.index[-1] != timestamp or series_b.index[-1] != timestamp:
            return []
        zscore = self._latest_zscore(candidate, series_a, series_b)
        if zscore is None:
            return []

        state.last_evaluated_at = timestamp
        previous_position = state.target_position
        next_position, reason = self._next_position(state, zscore)
        if next_position == previous_position:
            return []
        state.target_position = next_position
        return self._build_signal_events(
            candidate=candidate,
            timestamp=timestamp,
            previous_position=previous_position,
            next_position=next_position,
            zscore=zscore,
            reason=reason,
        )

    def _latest_zscore(
        self,
        candidate: PairCandidate,
        series_a: pd.Series,
        series_b: pd.Series,
    ) -> float | None:
        """Calculate the latest spread z-score for a pair."""

        aligned = pd.concat([series_a.rename("a"), series_b.rename("b")], axis=1).dropna()
        required = max(
            self.config.signals.zscore_lookback,
            self.config.pair_selection.hedge_ratio_lookback,
        )
        if len(aligned) < required:
            return None
        if self.config.pair_selection.hedge_ratio_method == "rolling_ols":
            beta = rolling_hedge_ratio(
                dependent=pd.Series(np.log(aligned["a"]), index=aligned.index),
                independent=pd.Series(np.log(aligned["b"]), index=aligned.index),
                lookback=self.config.pair_selection.hedge_ratio_lookback,
            )
            spread = compute_spread(aligned["a"], aligned["b"], beta)
        else:
            spread = compute_spread(aligned["a"], aligned["b"], candidate.hedge_ratio)
        zscores = rolling_zscore(spread, self.config.signals.zscore_lookback)
        latest = zscores.dropna().iloc[-1] if not zscores.dropna().empty else None
        return None if latest is None else float(latest)

    def _next_position(
        self,
        state: PairRuntimeState,
        zscore: float,
    ) -> tuple[int, str]:
        """Return next target spread position and transition reason."""

        signals = self.config.signals
        if state.cooldown_remaining > 0:
            state.cooldown_remaining -= 1
            state.holding_bars = 0
            return 0, "cooldown"

        if state.target_position != 0:
            state.holding_bars += 1
            if abs(zscore) > signals.stop_zscore:
                state.cooldown_remaining = signals.cooldown_bars_after_stop
                state.holding_bars = 0
                return 0, "stop"
            if abs(zscore) < signals.exit_zscore:
                state.holding_bars = 0
                return 0, "mean_reversion_exit"
            if state.holding_bars >= signals.max_holding_bars:
                state.holding_bars = 0
                return 0, "max_holding_exit"
            return state.target_position, "hold"

        if (
            self.stress_regime_active
            and self.config.regime_filter.block_new_trades_in_stress
        ):
            return 0, "stress_regime_block"
        if zscore > signals.entry_zscore:
            state.holding_bars = 0
            return -1, "short_spread_entry"
        if zscore < -signals.entry_zscore:
            state.holding_bars = 0
            return 1, "long_spread_entry"
        return 0, "flat"

    def _build_signal_events(
        self,
        *,
        candidate: PairCandidate,
        timestamp: pd.Timestamp,
        previous_position: int,
        next_position: int,
        zscore: float,
        reason: str,
    ) -> list[SignalEvent]:
        """Create leg-level signal events for a pair transition."""

        metadata = {
            "pair_id": candidate.pair_id,
            "symbol_a": candidate.symbol_a,
            "symbol_b": candidate.symbol_b,
            "hedge_ratio": candidate.hedge_ratio,
            "zscore": zscore,
            "previous_spread_position": previous_position,
            "target_spread_position": next_position,
            "reason": reason,
            "stress_regime_active": self.stress_regime_active,
        }
        if next_position == 0:
            return [
                SignalEvent(
                    timestamp=timestamp,
                    strategy_name=self.name,
                    symbol=candidate.symbol_a,
                    direction=SignalDirection.EXIT,
                    strength=1.0,
                    metadata={**metadata, "leg": "A"},
                ),
                SignalEvent(
                    timestamp=timestamp,
                    strategy_name=self.name,
                    symbol=candidate.symbol_b,
                    direction=SignalDirection.EXIT,
                    strength=abs(candidate.hedge_ratio),
                    metadata={**metadata, "leg": "B"},
                ),
            ]

        long_spread = next_position > 0
        direction_a = SignalDirection.LONG if long_spread else SignalDirection.SHORT
        direction_b = SignalDirection.SHORT if long_spread else SignalDirection.LONG
        return [
            SignalEvent(
                timestamp=timestamp,
                strategy_name=self.name,
                symbol=candidate.symbol_a,
                direction=direction_a,
                strength=1.0,
                metadata={**metadata, "leg": "A"},
            ),
            SignalEvent(
                timestamp=timestamp,
                strategy_name=self.name,
                symbol=candidate.symbol_b,
                direction=direction_b,
                strength=abs(candidate.hedge_ratio),
                metadata={**metadata, "leg": "B"},
            ),
        ]

    def _series(self, symbol: str) -> pd.Series:
        """Return a close-price series for a symbol."""

        rows = self.history.get(symbol, [])
        if not rows:
            return pd.Series(dtype="float64", name=symbol)
        index = pd.DatetimeIndex([timestamp for timestamp, _ in rows], name="timestamp")
        values = [close for _, close in rows]
        return pd.Series(values, index=index, dtype="float64", name=symbol)
