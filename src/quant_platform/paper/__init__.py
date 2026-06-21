"""Paper-trading runners and safeguards."""

from quant_platform.paper.guard import (
    GuardDecision,
    GuardState,
    PaperGuardConfig,
    close_side_for_position,
    evaluate_guard,
    persist_guard_close,
    select_guard_position,
    submit_guard_close,
    validate_guard_config,
)
from quant_platform.paper.runner import (
    PaperOrderIntent,
    PaperTradeRequest,
    PaperTradeResult,
    build_crypto_order,
    normalize_crypto_symbol,
    run_crypto_paper_trade,
)

__all__ = [
    "GuardDecision",
    "GuardState",
    "PaperGuardConfig",
    "PaperTradeRequest",
    "PaperTradeResult",
    "PaperOrderIntent",
    "build_crypto_order",
    "close_side_for_position",
    "evaluate_guard",
    "normalize_crypto_symbol",
    "persist_guard_close",
    "run_crypto_paper_trade",
    "select_guard_position",
    "submit_guard_close",
    "validate_guard_config",
]
