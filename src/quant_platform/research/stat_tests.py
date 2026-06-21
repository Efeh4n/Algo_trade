"""Statistical tests and estimators used by pairs research."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint


def align_series(left: pd.Series, right: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Align two series on timestamp and drop missing values."""

    aligned = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    return aligned["left"], aligned["right"]


def calculate_hedge_ratio(dependent: pd.Series, independent: pd.Series) -> float:
    """Estimate OLS hedge ratio in dependent = alpha + beta * independent."""

    y, x = align_series(dependent.astype(float), independent.astype(float))
    if len(y) < 2:
        msg = "At least two aligned observations are required."
        raise ValueError(msg)
    design = np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])
    _, beta = np.linalg.lstsq(design, y.to_numpy(dtype=float), rcond=None)[0]
    return float(beta)


def rolling_hedge_ratio(
    dependent: pd.Series,
    independent: pd.Series,
    lookback: int,
) -> pd.Series:
    """Estimate a rolling OLS hedge ratio using trailing windows only."""

    if lookback < 2:
        msg = "lookback must be at least 2."
        raise ValueError(msg)
    y, x = align_series(dependent.astype(float), independent.astype(float))
    betas = pd.Series(index=y.index, dtype="float64", name="hedge_ratio")
    for end in range(lookback, len(y) + 1):
        window_y = y.iloc[end - lookback : end]
        window_x = x.iloc[end - lookback : end]
        betas.iloc[end - 1] = calculate_hedge_ratio(window_y, window_x)
    return betas


def engle_granger_pvalue(left: pd.Series, right: pd.Series) -> float:
    """Return the Engle-Granger cointegration p-value."""

    aligned_left, aligned_right = align_series(left.astype(float), right.astype(float))
    if len(aligned_left) < 20:
        return 1.0
    try:
        _, pvalue, _ = coint(aligned_left, aligned_right)
    except (ValueError, np.linalg.LinAlgError):
        return 1.0
    if not np.isfinite(pvalue):
        return 1.0
    return float(pvalue)


def adf_pvalue(series: pd.Series) -> float:
    """Return the Augmented Dickey-Fuller p-value for a spread."""

    clean = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 20 or float(clean.std(ddof=0)) == 0.0:
        return 1.0
    try:
        result = adfuller(clean, autolag="AIC")
    except (ValueError, np.linalg.LinAlgError):
        return 1.0
    pvalue = float(result[1])
    return pvalue if np.isfinite(pvalue) else 1.0


def spread_half_life(spread: pd.Series) -> float:
    """Estimate mean-reversion half-life from an AR(1) spread process."""

    clean = spread.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 3:
        return math.inf
    lagged = clean.shift(1).dropna()
    delta = clean.diff().dropna()
    lagged, delta = align_series(lagged, delta)
    if len(lagged) < 2 or float(lagged.std(ddof=0)) == 0.0:
        return math.inf
    design = np.column_stack([np.ones(len(lagged)), lagged.to_numpy(dtype=float)])
    beta = np.linalg.lstsq(design, delta.to_numpy(dtype=float), rcond=None)[0][1]
    if beta >= 0.0 or not np.isfinite(beta):
        return math.inf
    return float(-math.log(2.0) / beta)


def hurst_exponent(series: pd.Series, *, max_lag: int = 20) -> float:
    """Estimate the Hurst exponent using log-log lagged difference scaling."""

    clean = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < max_lag + 2:
        return math.nan
    values = clean.to_numpy(dtype=float)
    lags = range(2, max_lag + 1)
    tau = [
        float(np.sqrt(np.std(values[lag:] - values[:-lag], ddof=0)))
        for lag in lags
    ]
    valid = [(lag, value) for lag, value in zip(lags, tau, strict=True) if value > 0.0]
    if len(valid) < 2:
        return math.nan
    log_lags = np.log([lag for lag, _ in valid])
    log_tau = np.log([value for _, value in valid])
    slope = np.polyfit(log_lags, log_tau, 1)[0]
    return float(slope * 2.0)

