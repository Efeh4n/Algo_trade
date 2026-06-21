"""Quantitative research utilities for strategy development."""

from quant_platform.research.models import PairCandidate
from quant_platform.research.pair_selection import PairSelector
from quant_platform.research.runner import PairResearchResult, run_pair_selection_research
from quant_platform.research.spread import (
    compute_spread,
    generate_zscore_positions,
    rolling_zscore,
)
from quant_platform.research.stat_tests import (
    adf_pvalue,
    calculate_hedge_ratio,
    engle_granger_pvalue,
    hurst_exponent,
    rolling_hedge_ratio,
    spread_half_life,
)
from quant_platform.research.walk_forward import (
    WalkForwardFoldResult,
    WalkForwardResult,
    WalkForwardValidator,
    WalkForwardWindow,
)

__all__ = [
    "PairCandidate",
    "PairResearchResult",
    "PairSelector",
    "WalkForwardFoldResult",
    "WalkForwardResult",
    "WalkForwardValidator",
    "WalkForwardWindow",
    "adf_pvalue",
    "calculate_hedge_ratio",
    "compute_spread",
    "engle_granger_pvalue",
    "generate_zscore_positions",
    "hurst_exponent",
    "rolling_hedge_ratio",
    "rolling_zscore",
    "run_pair_selection_research",
    "spread_half_life",
]
