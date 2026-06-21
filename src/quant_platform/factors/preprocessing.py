"""Cross-sectional factor preprocessing utilities."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


def winsorize_cross_section(
    values: pd.DataFrame,
    *,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    """Clip each timestamp's cross-section to quantile bounds."""

    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        msg = "Quantile bounds must satisfy 0 <= lower < upper <= 1."
        raise ValueError(msg)
    frame = _as_float_frame(values)
    lower = frame.quantile(lower_quantile, axis=1)
    upper = frame.quantile(upper_quantile, axis=1)
    return frame.clip(lower=lower, upper=upper, axis=0)


def fill_missing_cross_section(
    values: pd.DataFrame,
    *,
    method: Literal["median", "zero", "ffill_median"] = "median",
) -> pd.DataFrame:
    """Fill factor missing values using cross-sectional methods."""

    frame = _as_float_frame(values)
    if method == "zero":
        return frame.fillna(0.0)
    if method == "ffill_median":
        frame = frame.ffill()
    if method in {"median", "ffill_median"}:
        medians = frame.median(axis=1)
        return frame.T.fillna(medians).T
    msg = f"Unsupported missing-value method: {method}"
    raise ValueError(msg)


def zscore_cross_section(values: pd.DataFrame) -> pd.DataFrame:
    """Normalize each timestamp's cross-section to zero mean and unit variance."""

    frame = _as_float_frame(values)
    means = frame.mean(axis=1)
    stds = frame.std(axis=1, ddof=0).replace(0.0, np.nan)
    return frame.sub(means, axis=0).div(stds, axis=0).fillna(0.0)


def rank_cross_section(
    values: pd.DataFrame,
    *,
    ascending: bool = True,
    pct: bool = True,
) -> pd.DataFrame:
    """Rank each timestamp's cross-section."""

    frame = _as_float_frame(values)
    return frame.rank(axis=1, ascending=ascending, pct=pct)


def neutralize_by_group(
    values: pd.DataFrame,
    group_map: dict[str, str],
) -> pd.DataFrame:
    """Demean factor values within each cross-sectional group."""

    frame = _as_float_frame(values)
    result = pd.DataFrame(index=frame.index, columns=frame.columns, dtype="float64")
    groups = pd.Series(
        {column: group_map.get(str(column), "Unknown") for column in frame.columns}
    )
    for group_name in sorted(groups.unique()):
        columns = groups[groups == group_name].index
        group_values = frame.loc[:, columns]
        result.loc[:, columns] = group_values.sub(group_values.mean(axis=1), axis=0)
    return result


def beta_neutralize(
    values: pd.DataFrame,
    betas: pd.Series | pd.DataFrame,
) -> pd.DataFrame:
    """Remove cross-sectional linear exposure to market beta."""

    frame = _as_float_frame(values)
    result = pd.DataFrame(index=frame.index, columns=frame.columns, dtype="float64")
    for timestamp, row in frame.iterrows():
        beta_row = _beta_row(betas, timestamp, frame.columns)
        aligned = pd.concat([row.rename("factor"), beta_row.rename("beta")], axis=1).dropna()
        if len(aligned) < 2 or float(aligned["beta"].std(ddof=0)) == 0.0:
            result.loc[timestamp, row.index] = row
            continue
        design = np.column_stack(
            [np.ones(len(aligned)), aligned["beta"].to_numpy(dtype=float)]
        )
        coefficients = np.linalg.lstsq(
            design,
            aligned["factor"].to_numpy(dtype=float),
            rcond=None,
        )[0]
        fitted = design @ coefficients
        residuals = aligned["factor"].to_numpy(dtype=float) - fitted
        result.loc[timestamp, aligned.index] = residuals
    return result


def standardize_factor(
    values: pd.DataFrame,
    *,
    group_map: dict[str, str] | None = None,
    betas: pd.Series | pd.DataFrame | None = None,
    winsorize: bool = True,
) -> pd.DataFrame:
    """Apply common factor preprocessing in a conservative order."""

    frame = winsorize_cross_section(values) if winsorize else _as_float_frame(values)
    frame = fill_missing_cross_section(frame, method="median")
    if group_map is not None:
        frame = neutralize_by_group(frame, group_map)
    if betas is not None:
        frame = beta_neutralize(frame, betas)
    return zscore_cross_section(frame)


def _as_float_frame(values: pd.DataFrame) -> pd.DataFrame:
    """Return a float dataframe with sorted UTC timestamps when possible."""

    frame = values.astype(float).copy()
    if isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame = frame.sort_index()
    return frame.replace([np.inf, -np.inf], np.nan)


def _beta_row(
    betas: pd.Series | pd.DataFrame,
    timestamp: object,
    columns: pd.Index,
) -> pd.Series:
    """Return beta exposures for one timestamp and factor column set."""

    if isinstance(betas, pd.Series):
        return betas.reindex(columns).astype(float)
    if timestamp in betas.index:
        return betas.loc[timestamp].reindex(columns).astype(float)
    prior = betas.loc[:timestamp]
    if prior.empty:
        return pd.Series(index=columns, dtype="float64")
    return prior.iloc[-1].reindex(columns).astype(float)

