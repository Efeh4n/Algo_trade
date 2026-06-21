"""Cross-sectional factor portfolio construction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def quantile_portfolio_membership(
    factor: pd.DataFrame,
    *,
    quantiles: int = 5,
) -> pd.DataFrame:
    """Assign each asset to a cross-sectional factor quantile per timestamp."""

    if quantiles < 2:
        msg = "quantiles must be at least 2."
        raise ValueError(msg)
    frame = factor.astype(float).replace([np.inf, -np.inf], np.nan)
    memberships = pd.DataFrame(index=frame.index, columns=frame.columns, dtype="float64")
    for timestamp, row in frame.iterrows():
        valid = row.dropna()
        if len(valid) < quantiles:
            continue
        ranks = valid.rank(method="first")
        labels = pd.qcut(ranks, q=quantiles, labels=False) + 1
        memberships.loc[timestamp, labels.index] = labels.astype(float)
    return memberships


def long_short_factor_weights(
    factor: pd.DataFrame,
    *,
    quantiles: int = 5,
    long_quantile: int | None = None,
    short_quantile: int = 1,
) -> pd.DataFrame:
    """Build dollar-neutral long-short weights from factor quantiles."""

    if quantiles < 2:
        msg = "quantiles must be at least 2."
        raise ValueError(msg)
    target_long_quantile = quantiles if long_quantile is None else long_quantile
    if not 1 <= short_quantile <= quantiles or not 1 <= target_long_quantile <= quantiles:
        msg = "long_quantile and short_quantile must be within quantile bounds."
        raise ValueError(msg)

    memberships = quantile_portfolio_membership(factor, quantiles=quantiles)
    weights = pd.DataFrame(0.0, index=factor.index, columns=factor.columns)
    for timestamp, row in memberships.iterrows():
        longs = row[row == float(target_long_quantile)].index
        shorts = row[row == float(short_quantile)].index
        if len(longs) == 0 or len(shorts) == 0:
            continue
        weights.loc[timestamp, longs] = 0.5 / len(longs)
        weights.loc[timestamp, shorts] = -0.5 / len(shorts)
    return weights


def quantile_factor_returns(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    quantiles: int = 5,
) -> pd.DataFrame:
    """Calculate equal-weighted forward returns for each factor quantile."""

    memberships = quantile_portfolio_membership(factor, quantiles=quantiles)
    returns = forward_returns.reindex(index=factor.index, columns=factor.columns)
    result = pd.DataFrame(index=factor.index)
    for quantile in range(1, quantiles + 1):
        mask = memberships == float(quantile)
        result[f"q{quantile}"] = returns.where(mask).mean(axis=1)
    result["long_short"] = result[f"q{quantiles}"] - result["q1"]
    return result

