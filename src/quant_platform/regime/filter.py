"""Lagged regime filter for stress-aware portfolio controls."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quant_platform.config.models import RegimeFilterConfig
from quant_platform.regime.models import RegimeState


class RegimeFilter:
    """Classify stress regimes using lagged market and macro information only."""

    def __init__(self, config: RegimeFilterConfig) -> None:
        self.config = config

    def classify(
        self,
        *,
        macro: pd.DataFrame | None = None,
        benchmark_prices: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Return a lagged regime dataframe indexed by timestamp."""

        if not self.config.enabled:
            return self._disabled_frame(macro=macro, benchmark_prices=benchmark_prices)

        feature_frames: list[pd.DataFrame] = []
        if macro is not None and not macro.empty:
            feature_frames.append(self._macro_features(macro))
        if benchmark_prices is not None and not benchmark_prices.empty:
            feature_frames.append(self._realized_vol_features(benchmark_prices))

        if not feature_frames:
            return pd.DataFrame(
                columns=[
                    "vix_percentile",
                    "vix_stress",
                    "realized_volatility",
                    "realized_vol_percentile",
                    "realized_vol_stress",
                    "credit_spread_percentile",
                    "credit_spread_stress",
                    "yield_curve_inverted",
                    "stress_score",
                    "is_stress",
                    "reasons",
                ]
            )

        frame = pd.concat(feature_frames, axis=1).sort_index()
        for column in (
            "vix_stress",
            "realized_vol_stress",
            "credit_spread_stress",
            "yield_curve_inverted",
        ):
            if column not in frame.columns:
                frame[column] = False
            frame[column] = frame[column].fillna(False).astype(bool)

        stress_columns = [
            "vix_stress",
            "realized_vol_stress",
            "credit_spread_stress",
            "yield_curve_inverted",
        ]
        frame["stress_score"] = frame[stress_columns].sum(axis=1).astype(int)
        frame["is_stress"] = frame["stress_score"] > 0
        frame["reasons"] = [
            ",".join(
                reason
                for reason, active in (
                    ("vix", bool(row.vix_stress)),
                    ("realized_vol", bool(row.realized_vol_stress)),
                    ("credit_spread", bool(row.credit_spread_stress)),
                    ("yield_curve", bool(row.yield_curve_inverted)),
                )
                if active
            )
            for row in frame.itertuples()
        ]
        return frame

    def state_at(
        self,
        timestamp: pd.Timestamp | str,
        *,
        macro: pd.DataFrame | None = None,
        benchmark_prices: pd.Series | None = None,
    ) -> RegimeState:
        """Return the latest available regime state at or before timestamp."""

        regimes = self.classify(macro=macro, benchmark_prices=benchmark_prices)
        if regimes.empty:
            normalized = _normalize_index(pd.DatetimeIndex([timestamp]))[0]
            return RegimeState(
                timestamp=normalized,
                is_stress=False,
                stress_score=0,
                reasons=(),
            )
        normalized_timestamp = _normalize_index(pd.DatetimeIndex([timestamp]))[0]
        history = regimes.loc[:normalized_timestamp]
        if history.empty:
            return RegimeState(
                timestamp=normalized_timestamp,
                is_stress=False,
                stress_score=0,
                reasons=(),
            )
        row = history.iloc[-1]
        reasons = tuple(reason for reason in str(row["reasons"]).split(",") if reason)
        return RegimeState(
            timestamp=pd.Timestamp(history.index[-1]),
            is_stress=bool(row["is_stress"]),
            stress_score=int(row["stress_score"]),
            reasons=reasons,
        )

    def _macro_features(self, macro: pd.DataFrame) -> pd.DataFrame:
        """Create lagged stress features from macro time series."""

        frame = _prepare_frame(macro)
        features = pd.DataFrame(index=frame.index)
        if self.config.vix_symbol in frame.columns:
            vix = frame[self.config.vix_symbol].astype(float)
            features["vix_percentile"] = _rolling_percentile(
                vix.shift(self.config.lag_regime_by_bars),
                self.config.vix_lookback,
            )
            features["vix_stress"] = (
                features["vix_percentile"] >= self.config.vix_percentile_threshold
            )

        if self.config.credit_spread_symbol in frame.columns:
            credit = frame[self.config.credit_spread_symbol].astype(float)
            features["credit_spread_percentile"] = _rolling_percentile(
                credit.shift(self.config.lag_regime_by_bars),
                self.config.credit_spread_lookback,
            )
            features["credit_spread_stress"] = (
                features["credit_spread_percentile"]
                >= self.config.credit_spread_percentile_threshold
            )

        if self.config.yield_curve_symbol in frame.columns:
            yield_curve = frame[self.config.yield_curve_symbol].astype(float)
            features["yield_curve_inverted"] = (
                yield_curve.shift(self.config.lag_regime_by_bars) < 0.0
            )
        return features

    def _realized_vol_features(self, benchmark_prices: pd.Series) -> pd.DataFrame:
        """Create lagged realized-volatility stress features."""

        prices = benchmark_prices.astype(float).copy()
        prices.index = _normalize_index(pd.DatetimeIndex(prices.index))
        prices = prices.sort_index()
        returns = prices.pct_change(fill_method=None)
        realized_vol = (
            returns.rolling(self.config.realized_vol_lookback)
            .std(ddof=0)
            .mul(math.sqrt(252.0))
        )
        shifted_vol = realized_vol.shift(self.config.lag_regime_by_bars)
        frame = pd.DataFrame(index=prices.index)
        frame["realized_volatility"] = shifted_vol
        frame["realized_vol_percentile"] = _rolling_percentile(
            shifted_vol,
            max(self.config.vix_lookback, self.config.realized_vol_lookback),
        )
        frame["realized_vol_stress"] = (
            frame["realized_vol_percentile"]
            >= self.config.realized_vol_percentile_threshold
        )
        return frame

    def _disabled_frame(
        self,
        *,
        macro: pd.DataFrame | None,
        benchmark_prices: pd.Series | None,
    ) -> pd.DataFrame:
        """Return a non-stress regime frame when the filter is disabled."""

        index: pd.DatetimeIndex
        if benchmark_prices is not None and not benchmark_prices.empty:
            index = _normalize_index(pd.DatetimeIndex(benchmark_prices.index))
        elif macro is not None and not macro.empty:
            index = _normalize_index(pd.DatetimeIndex(macro.index))
        else:
            index = pd.DatetimeIndex([], tz="UTC")
        return pd.DataFrame(
            {
                "stress_score": pd.Series(0, index=index, dtype="int64"),
                "is_stress": pd.Series(False, index=index, dtype="bool"),
                "reasons": pd.Series("", index=index, dtype="object"),
            }
        )


def _prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize a macro dataframe index and columns."""

    prepared = frame.copy()
    prepared.index = _normalize_index(pd.DatetimeIndex(prepared.index))
    prepared.columns = [str(column).upper() for column in prepared.columns]
    return prepared.sort_index().replace([np.inf, -np.inf], np.nan)


def _rolling_percentile(series: pd.Series, lookback: int) -> pd.Series:
    """Percentile rank of the latest value within a trailing window."""

    if lookback < 2:
        msg = "lookback must be at least 2."
        raise ValueError(msg)
    return series.rolling(lookback, min_periods=lookback).apply(
        lambda values: float(np.mean(values <= values[-1])),
        raw=True,
    )


def _normalize_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Normalize timestamps to a UTC DatetimeIndex."""

    normalized = pd.to_datetime(index, utc=False)
    if normalized.tz is None:
        normalized = normalized.tz_localize("UTC")
    return normalized.tz_convert("UTC")

