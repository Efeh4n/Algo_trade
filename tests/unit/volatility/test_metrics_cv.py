"""Tests for volatility forecast metrics and CV windows."""

from __future__ import annotations

import pandas as pd
import pytest

from quant_platform.volatility import (
    evaluate_forecasts,
    mae,
    qlike_loss,
    rmse,
    time_series_cv_splits,
)


def test_error_metrics_prefer_better_forecast() -> None:
    """MAE, RMSE, and QLIKE should rank closer forecasts better."""

    index = pd.date_range("2024-01-01", periods=4, tz="UTC")
    actual = pd.Series([0.10, 0.12, 0.11, 0.09], index=index)
    good = pd.Series([0.10, 0.11, 0.11, 0.10], index=index)
    bad = pd.Series([0.30, 0.30, 0.30, 0.30], index=index)

    assert mae(actual, good) < mae(actual, bad)
    assert rmse(actual, good) < rmse(actual, bad)
    assert qlike_loss(actual, good) < qlike_loss(actual, bad)


def test_evaluate_forecasts_returns_sorted_score_frame() -> None:
    """Forecast evaluation should return metrics indexed by model name."""

    index = pd.date_range("2024-01-01", periods=4, tz="UTC")
    actual = pd.Series([0.10, 0.12, 0.11, 0.09], index=index)
    forecasts = {
        "good": pd.Series([0.10, 0.11, 0.11, 0.10], index=index),
        "bad": pd.Series([0.30, 0.30, 0.30, 0.30], index=index),
    }

    scores = evaluate_forecasts(actual, forecasts)

    assert list(scores.index)[0] == "good"
    assert scores.loc["good", "observations"] == 4


def test_time_series_cv_splits_are_chronological() -> None:
    """CV windows should have train periods strictly before test periods."""

    index = pd.date_range("2024-01-01", periods=100, freq="B", tz="UTC")

    windows = time_series_cv_splits(
        index,
        n_splits=3,
        min_train_size=40,
        test_size=10,
    )

    assert len(windows) == 3
    for window in windows:
        assert window.train_start < window.train_end < window.test_start < window.test_end
        assert window.train_size >= 40
        assert window.test_size == 10


def test_time_series_cv_rejects_invalid_inputs() -> None:
    """Invalid CV parameters should raise ValueError."""

    index = pd.date_range("2024-01-01", periods=10, tz="UTC")

    with pytest.raises(ValueError, match="n_splits"):
        time_series_cv_splits(index, n_splits=0)

