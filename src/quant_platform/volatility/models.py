"""Volatility forecast models with lag-safe alignment."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression


@dataclass(frozen=True, slots=True)
class ForecastResult:
    """Forecast series plus model metadata."""

    model_name: str
    forecast: pd.Series
    metadata: dict[str, str | float | int | bool] = field(default_factory=dict)


class SklearnRegressor(Protocol):
    """Small protocol for sklearn-style regressors."""

    def fit(self, x: pd.DataFrame, y: pd.Series) -> SklearnRegressor:
        """Fit a model."""

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Predict values for x."""


def realized_volatility(
    returns: pd.Series,
    *,
    lookback: int = 21,
    annualization_factor: int = 252,
) -> pd.Series:
    """Calculate annualized rolling realized volatility."""

    _validate_window(lookback, "lookback")
    series = _returns_series(returns)
    realized = series.rolling(lookback, min_periods=lookback).std(ddof=0)
    realized = realized * math.sqrt(annualization_factor)
    realized.name = "realized_volatility"
    return realized


def historical_volatility_forecast(
    returns: pd.Series,
    *,
    lookback: int = 21,
    annualization_factor: int = 252,
) -> ForecastResult:
    """Forecast volatility with trailing historical realized volatility."""

    series = _returns_series(returns)
    forecast = realized_volatility(
        series.shift(1),
        lookback=lookback,
        annualization_factor=annualization_factor,
    )
    forecast.name = "historical_volatility"
    return ForecastResult(
        model_name="historical",
        forecast=forecast,
        metadata={"lookback": lookback, "annualization_factor": annualization_factor},
    )


def ewma_volatility_forecast(
    returns: pd.Series,
    *,
    span: int = 21,
    annualization_factor: int = 252,
) -> ForecastResult:
    """Forecast volatility with exponentially weighted historical returns."""

    _validate_window(span, "span")
    series = _returns_series(returns)
    forecast = series.shift(1).ewm(span=span, adjust=False, min_periods=span).std()
    forecast = forecast * math.sqrt(annualization_factor)
    forecast.name = "ewma_volatility"
    return ForecastResult(
        model_name="ewma",
        forecast=forecast,
        metadata={"span": span, "annualization_factor": annualization_factor},
    )


def garch_volatility_forecast(
    returns: pd.Series,
    *,
    lookback: int = 252,
    annualization_factor: int = 252,
) -> ForecastResult:
    """Forecast volatility with GARCH(1,1) when arch is installed.

    If the optional ``arch`` package is unavailable, returns an EWMA fallback
    with metadata explicitly marking the approximation.
    """

    _validate_window(lookback, "lookback")
    series = _returns_series(returns)
    try:
        from arch import arch_model
    except ImportError:
        fallback = ewma_volatility_forecast(
            series,
            span=min(lookback, 63),
            annualization_factor=annualization_factor,
        )
        return ForecastResult(
            model_name="garch_fallback_ewma",
            forecast=fallback.forecast.rename("garch_fallback_volatility"),
            metadata={
                "lookback": lookback,
                "annualization_factor": annualization_factor,
                "fallback": True,
                "reason": "arch package not installed",
            },
        )

    forecasts = pd.Series(index=series.index, dtype="float64", name="garch_volatility")
    scaled = series * 100.0
    for end in range(lookback, len(series)):
        train = scaled.iloc[end - lookback : end].dropna()
        if len(train) < lookback // 2:
            continue
        try:
            model = arch_model(train, vol="Garch", p=1, q=1, mean="Zero", rescale=False)
            result = model.fit(disp="off")
            variance = float(result.forecast(horizon=1).variance.iloc[-1, 0])
        except Exception:
            continue
        forecasts.iloc[end] = math.sqrt(max(variance, 0.0)) / 100.0 * math.sqrt(
            annualization_factor
        )
    return ForecastResult(
        model_name="garch_1_1",
        forecast=forecasts,
        metadata={
            "lookback": lookback,
            "annualization_factor": annualization_factor,
            "fallback": False,
        },
    )


def har_realized_volatility_forecast(
    returns: pd.Series,
    *,
    min_train_size: int = 126,
    annualization_factor: int = 252,
) -> ForecastResult:
    """Forecast volatility with a HAR-style linear model."""

    _validate_window(min_train_size, "min_train_size")
    features, target = har_features_and_target(
        returns,
        annualization_factor=annualization_factor,
    )
    forecast = _expanding_sklearn_forecast(
        model_factory=LinearRegression,
        features=features,
        target=target,
        min_train_size=min_train_size,
        refit_every=1,
    )
    forecast.name = "har_realized_volatility"
    return ForecastResult(
        model_name="har_rv",
        forecast=forecast,
        metadata={
            "min_train_size": min_train_size,
            "annualization_factor": annualization_factor,
        },
    )


def random_forest_volatility_forecast(
    returns: pd.Series,
    *,
    min_train_size: int = 126,
    annualization_factor: int = 252,
    random_state: int = 42,
    refit_every: int = 5,
) -> ForecastResult:
    """Forecast volatility with a Random Forest regressor."""

    features, target = har_features_and_target(
        returns,
        annualization_factor=annualization_factor,
    )

    def factory() -> RandomForestRegressor:
        return RandomForestRegressor(
            n_estimators=50,
            max_depth=4,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=1,
        )

    forecast = _expanding_sklearn_forecast(
        model_factory=factory,
        features=features,
        target=target,
        min_train_size=min_train_size,
        refit_every=refit_every,
    )
    forecast.name = "random_forest_volatility"
    return ForecastResult(
        model_name="random_forest",
        forecast=forecast,
        metadata={
            "min_train_size": min_train_size,
            "annualization_factor": annualization_factor,
            "random_state": random_state,
            "refit_every": refit_every,
        },
    )


def gradient_boosting_volatility_forecast(
    returns: pd.Series,
    *,
    min_train_size: int = 126,
    annualization_factor: int = 252,
    random_state: int = 42,
    refit_every: int = 5,
) -> ForecastResult:
    """Forecast volatility with a gradient-boosted tree regressor."""

    features, target = har_features_and_target(
        returns,
        annualization_factor=annualization_factor,
    )

    def factory() -> GradientBoostingRegressor:
        return GradientBoostingRegressor(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.05,
            random_state=random_state,
        )

    forecast = _expanding_sklearn_forecast(
        model_factory=factory,
        features=features,
        target=target,
        min_train_size=min_train_size,
        refit_every=refit_every,
    )
    forecast.name = "gradient_boosting_volatility"
    return ForecastResult(
        model_name="gradient_boosting",
        forecast=forecast,
        metadata={
            "min_train_size": min_train_size,
            "annualization_factor": annualization_factor,
            "random_state": random_state,
            "refit_every": refit_every,
        },
    )


def har_features_and_target(
    returns: pd.Series,
    *,
    annualization_factor: int = 252,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build lagged HAR features and same-date realized volatility target."""

    series = _returns_series(returns)
    daily_rv = series.abs() * math.sqrt(annualization_factor)
    weekly_rv = daily_rv.rolling(5, min_periods=5).mean()
    monthly_rv = daily_rv.rolling(22, min_periods=22).mean()
    features = pd.DataFrame(
        {
            "rv_lag1": daily_rv.shift(1),
            "rv_week_lag1": weekly_rv.shift(1),
            "rv_month_lag1": monthly_rv.shift(1),
            "abs_return_lag1": series.abs().shift(1),
            "squared_return_lag1": series.pow(2).shift(1),
        },
        index=series.index,
    )
    target = realized_volatility(
        series,
        lookback=5,
        annualization_factor=annualization_factor,
    ).rename("target_volatility")
    return features, target


def _expanding_sklearn_forecast(
    *,
    model_factory: Callable[[], SklearnRegressor],
    features: pd.DataFrame,
    target: pd.Series,
    min_train_size: int,
    refit_every: int,
) -> pd.Series:
    """Create expanding-window predictions using only past rows."""

    _validate_window(min_train_size, "min_train_size")
    _validate_window(refit_every, "refit_every")
    aligned = pd.concat([target, features], axis=1).dropna()
    if aligned.empty:
        return pd.Series(index=target.index, dtype="float64")
    y = aligned[target.name or "target_volatility"]
    x = aligned.drop(columns=[target.name or "target_volatility"])
    forecasts = pd.Series(index=target.index, dtype="float64")
    fitted_model: SklearnRegressor | None = None
    for position in range(min_train_size, len(aligned)):
        if fitted_model is None or (position - min_train_size) % refit_every == 0:
            fitted_model = model_factory()
            fitted_model.fit(x.iloc[:position], y.iloc[:position])
        prediction = float(fitted_model.predict(x.iloc[[position]])[0])
        forecasts.loc[aligned.index[position]] = max(prediction, 1e-8)
    return forecasts


def _returns_series(returns: pd.Series) -> pd.Series:
    """Normalize a return series to float values sorted by UTC timestamp."""

    series = returns.astype(float).replace([np.inf, -np.inf], np.nan).copy()
    if isinstance(series.index, pd.DatetimeIndex):
        series.index = pd.to_datetime(series.index, utc=True)
        series = series.sort_index()
    return series


def _validate_window(value: int, label: str) -> None:
    """Validate a positive integer rolling/training window."""

    if value < 1:
        msg = f"{label} must be positive."
        raise ValueError(msg)
