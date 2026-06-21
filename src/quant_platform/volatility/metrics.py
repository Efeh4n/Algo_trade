"""Evaluation metrics for volatility forecasts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class VolatilityModelScore:
    """Scalar evaluation metrics for one volatility model."""

    model_name: str
    observations: int
    mae: float
    rmse: float
    qlike: float


def mae(actual: pd.Series, forecast: pd.Series) -> float:
    """Calculate mean absolute error."""

    aligned = _align(actual, forecast)
    if aligned.empty:
        return float("nan")
    return float((aligned["actual"] - aligned["forecast"]).abs().mean())


def rmse(actual: pd.Series, forecast: pd.Series) -> float:
    """Calculate root mean squared error."""

    aligned = _align(actual, forecast)
    if aligned.empty:
        return float("nan")
    return float(np.sqrt(np.square(aligned["actual"] - aligned["forecast"]).mean()))


def qlike_loss(actual: pd.Series, forecast: pd.Series, *, epsilon: float = 1e-10) -> float:
    """Calculate QLIKE loss using volatility inputs."""

    aligned = _align(actual, forecast)
    if aligned.empty:
        return float("nan")
    actual_variance = np.square(aligned["actual"].clip(lower=epsilon))
    forecast_variance = np.square(aligned["forecast"].clip(lower=epsilon))
    losses = np.log(forecast_variance) + actual_variance / forecast_variance
    return float(losses.mean())


def evaluate_forecasts(
    actual: pd.Series,
    forecasts: dict[str, pd.Series],
) -> pd.DataFrame:
    """Evaluate a collection of forecast series against actual volatility."""

    rows: list[dict[str, float | int | str]] = []
    for model_name, forecast in forecasts.items():
        aligned = _align(actual, forecast)
        rows.append(
            {
                "model_name": model_name,
                "observations": int(len(aligned)),
                "mae": mae(actual, forecast),
                "rmse": rmse(actual, forecast),
                "qlike": qlike_loss(actual, forecast),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["observations", "mae", "rmse", "qlike"])
    return pd.DataFrame(rows).set_index("model_name").sort_values("qlike")


def _align(actual: pd.Series, forecast: pd.Series) -> pd.DataFrame:
    """Align actual and forecast volatility series and remove invalid values."""

    frame = pd.concat(
        [
            actual.astype(float).rename("actual"),
            forecast.astype(float).rename("forecast"),
        ],
        axis=1,
        join="inner",
    )
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    return frame[(frame["actual"] >= 0.0) & (frame["forecast"] > 0.0)]

