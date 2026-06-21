"""Shared pytest configuration."""

from __future__ import annotations

import random

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def fixed_random_seed() -> None:
    """Make tests deterministic by default."""

    random.seed(42)
    np.random.seed(42)

