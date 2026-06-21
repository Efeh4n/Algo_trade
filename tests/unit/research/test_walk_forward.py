"""Tests for walk-forward validation utilities."""

from __future__ import annotations

import pandas as pd

from quant_platform.config.loader import load_config
from quant_platform.research.runner import synthetic_sector_price_matrix
from quant_platform.research.walk_forward import WalkForwardValidator, years_to_bars


def test_walk_forward_windows_do_not_overlap_and_exclude_holdout() -> None:
    """Generated folds should keep train/test/holdout periods separated."""

    config = load_config()
    prices = synthetic_sector_price_matrix(config.strategy.universe, config)
    validator = WalkForwardValidator(config.strategy)

    windows, holdout_start = validator.generate_windows(prices.index)

    assert windows
    assert holdout_start is not None
    for window in windows:
        assert window.train_start < window.train_end < window.test_start <= window.test_end
        assert window.test_end < holdout_start


def test_walk_forward_pair_selection_uses_training_slice_only() -> None:
    """Each fold should produce candidates from training data before test data."""

    config = load_config()
    prices = synthetic_sector_price_matrix(config.strategy.universe, config)
    result = WalkForwardValidator(config.strategy).run_pair_selection(prices)

    assert result.fold_count >= 1
    first_fold = result.folds[0]
    assert first_fold.train_observations >= config.strategy.pair_selection.min_history_bars
    assert first_fold.test_observations > 0
    assert first_fold.window.train_end < first_fold.window.test_start
    assert first_fold.candidates


def test_years_to_bars_converts_trading_years() -> None:
    """Year-to-bar conversion should use the supplied annualization factor."""

    assert years_to_bars(3) == 756
    assert years_to_bars(2, annualization_factor=365) == 730

