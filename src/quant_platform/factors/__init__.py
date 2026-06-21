"""Cross-sectional factor research framework."""

from quant_platform.factors.analytics import (
    FactorAnalyticsResult,
    analyze_factor,
    capacity_approximation,
    cumulative_factor_performance,
    factor_correlation,
    factor_returns,
    factor_turnover,
    forward_returns,
    ic_decay,
    information_coefficient,
    rank_information_coefficient,
    transaction_cost_sensitivity,
)
from quant_platform.factors.library import (
    build_price_factors,
    low_volatility,
    momentum,
    residual_momentum,
    short_term_reversal,
    volume_surprise,
)
from quant_platform.factors.portfolio import (
    long_short_factor_weights,
    quantile_factor_returns,
    quantile_portfolio_membership,
)
from quant_platform.factors.preprocessing import (
    beta_neutralize,
    fill_missing_cross_section,
    neutralize_by_group,
    rank_cross_section,
    standardize_factor,
    winsorize_cross_section,
    zscore_cross_section,
)

__all__ = [
    "FactorAnalyticsResult",
    "analyze_factor",
    "beta_neutralize",
    "build_price_factors",
    "capacity_approximation",
    "cumulative_factor_performance",
    "factor_correlation",
    "factor_returns",
    "factor_turnover",
    "forward_returns",
    "fill_missing_cross_section",
    "ic_decay",
    "information_coefficient",
    "long_short_factor_weights",
    "low_volatility",
    "momentum",
    "neutralize_by_group",
    "quantile_factor_returns",
    "quantile_portfolio_membership",
    "rank_cross_section",
    "rank_information_coefficient",
    "residual_momentum",
    "short_term_reversal",
    "standardize_factor",
    "transaction_cost_sensitivity",
    "volume_surprise",
    "winsorize_cross_section",
    "zscore_cross_section",
]
