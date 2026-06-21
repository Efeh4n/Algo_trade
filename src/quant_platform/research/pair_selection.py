"""Pair selection for market-neutral statistical arbitrage research."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from quant_platform.config.models import PairSelectionConfig
from quant_platform.research.models import PairCandidate
from quant_platform.research.spread import compute_spread
from quant_platform.research.stat_tests import (
    adf_pvalue,
    calculate_hedge_ratio,
    engle_granger_pvalue,
    hurst_exponent,
    spread_half_life,
)


class PairSelector:
    """Select statistically plausible mean-reverting pairs from price history."""

    def __init__(self, config: PairSelectionConfig) -> None:
        self.config = config

    def select_pairs(
        self,
        prices: pd.DataFrame,
        *,
        as_of: pd.Timestamp | str | None = None,
    ) -> list[PairCandidate]:
        """Select and rank pair candidates using only data up to as_of."""

        window = self._window(prices, as_of=as_of)
        candidates = [
            candidate
            for symbol_a, symbol_b in combinations(window.columns, 2)
            if (
                candidate := self._evaluate_pair(
                    window[symbol_a],
                    window[symbol_b],
                    symbol_a=str(symbol_a),
                    symbol_b=str(symbol_b),
                )
            )
            is not None
        ]
        return sorted(candidates, key=lambda candidate: candidate.score, reverse=True)[
            : self.config.max_pairs
        ]

    def _window(
        self,
        prices: pd.DataFrame,
        *,
        as_of: pd.Timestamp | str | None,
    ) -> pd.DataFrame:
        """Return a clean trailing analysis window."""

        if prices.empty:
            msg = "prices must not be empty."
            raise ValueError(msg)
        frame = prices.copy()
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame = frame.sort_index()
        if as_of is not None:
            frame = frame.loc[:_normalize_timestamp(as_of)]
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
        window_length = max(self.config.lookback_bars, self.config.min_history_bars)
        frame = frame.iloc[-window_length:]
        valid_columns = [
            column
            for column in frame.columns
            if frame[column].dropna().shape[0] >= self.config.min_history_bars
        ]
        return frame[valid_columns].dropna(how="any")

    def _evaluate_pair(
        self,
        price_a: pd.Series,
        price_b: pd.Series,
        *,
        symbol_a: str,
        symbol_b: str,
    ) -> PairCandidate | None:
        """Evaluate one candidate pair and return diagnostics when it passes."""

        aligned = pd.concat([price_a.rename("a"), price_b.rename("b")], axis=1).dropna()
        if len(aligned) < self.config.min_history_bars:
            return None
        returns = aligned.pct_change(fill_method=None).dropna()
        if returns.empty:
            return None
        correlation = float(returns["a"].corr(returns["b"]))
        if not np.isfinite(correlation) or correlation < self.config.min_correlation:
            return None

        log_a = np.log(aligned["a"].astype(float))
        log_b = np.log(aligned["b"].astype(float))
        hedge_ratio = calculate_hedge_ratio(log_a, log_b)
        if not np.isfinite(hedge_ratio):
            return None
        spread = compute_spread(aligned["a"], aligned["b"], hedge_ratio)
        if spread.empty or float(spread.std(ddof=0)) == 0.0:
            return None

        coint_p = engle_granger_pvalue(log_a, log_b)
        if coint_p > self.config.cointegration_pvalue:
            return None
        adf_p = adf_pvalue(spread)
        if adf_p > self.config.adf_pvalue:
            return None
        half_life = spread_half_life(spread)
        if not self.config.min_half_life <= half_life <= self.config.max_half_life:
            return None
        hurst = hurst_exponent(spread) if self.config.use_hurst_filter else None
        if (
            self.config.use_hurst_filter
            and hurst is not None
            and np.isfinite(hurst)
            and hurst > self.config.max_hurst
        ):
            return None

        score = self._score(
            correlation=correlation,
            cointegration_pvalue=coint_p,
            adf_pvalue_value=adf_p,
            half_life=half_life,
            hurst=hurst,
        )
        return PairCandidate(
            symbol_a=symbol_a.upper(),
            symbol_b=symbol_b.upper(),
            correlation=correlation,
            cointegration_pvalue=coint_p,
            adf_pvalue=adf_p,
            hedge_ratio=hedge_ratio,
            half_life=half_life,
            observations=len(aligned),
            score=score,
            hurst_exponent=hurst if hurst is not None and np.isfinite(hurst) else None,
        )

    def _score(
        self,
        *,
        correlation: float,
        cointegration_pvalue: float,
        adf_pvalue_value: float,
        half_life: float,
        hurst: float | None,
    ) -> float:
        """Score candidates higher when correlation and stationarity are stronger."""

        midpoint_half_life = (self.config.min_half_life + self.config.max_half_life) / 2.0
        half_life_penalty = abs(half_life - midpoint_half_life) / midpoint_half_life
        hurst_bonus = 0.0
        if hurst is not None and np.isfinite(hurst):
            hurst_bonus = max(0.0, self.config.max_hurst - hurst)
        return (
            correlation
            - cointegration_pvalue
            - adf_pvalue_value
            - 0.10 * half_life_penalty
            + 0.10 * hurst_bonus
        )


def _normalize_timestamp(value: pd.Timestamp | str) -> pd.Timestamp:
    """Normalize an as-of timestamp to UTC."""

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")
