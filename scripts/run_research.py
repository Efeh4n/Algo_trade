"""Run pair-selection research from cached or synthetic price data."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from quant_platform.config.loader import load_config
from quant_platform.factors.runner import run_factor_research
from quant_platform.research.runner import (
    run_pair_selection_research,
    run_walk_forward_research,
)
from quant_platform.utils.logging import setup_logging
from quant_platform.volatility.runner import run_volatility_research


def parse_date(value: str | None) -> date | None:
    """Parse an optional ISO date."""

    return date.fromisoformat(value) if value else None


def build_parser() -> argparse.ArgumentParser:
    """Build the research script parser."""

    parser = argparse.ArgumentParser(description="Run stat-arb pair research.")
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument("--factors", action="store_true")
    parser.add_argument("--volatility", action="store_true")
    parser.add_argument("--symbol", type=str, default=None)
    parser.add_argument("--as-of", type=str, default=None)
    parser.add_argument("--max-pairs", type=int, default=5)
    return parser


def main() -> int:
    """Run the pair-selection research workflow."""

    args = build_parser().parse_args()
    config = load_config(args.config_dir)
    setup_logging(config.logging)
    if args.factors:
        result = run_factor_research(config, synthetic=args.synthetic)
        print(f"Factor research source: {result.source}")
        print(
            "Price matrix: "
            f"{result.prices.shape[0]} rows x {result.prices.shape[1]} symbols"
        )
        for name, analytics in result.analytics.items():
            cost_column = "cost_10bps"
            cost_adjusted = (
                analytics.transaction_cost_sensitivity[cost_column].sum()
                if cost_column in analytics.transaction_cost_sensitivity
                else analytics.factor_returns.sum()
            )
            print(
                f"{name}: "
                f"mean_ic={analytics.information_coefficient.mean():.4f} "
                f"mean_rank_ic={analytics.rank_information_coefficient.mean():.4f} "
                f"total_return={analytics.factor_returns.sum():.4f} "
                f"avg_turnover={analytics.turnover.mean():.4f} "
                f"cost10_return={cost_adjusted:.4f}"
            )
        return 0

    if args.volatility:
        result = run_volatility_research(
            config,
            symbol=args.symbol,
            synthetic=args.synthetic,
        )
        print(f"Volatility research source: {result.source}")
        print(f"Symbol: {result.symbol}")
        print(f"Return observations: {len(result.returns)}")
        for model_name, row in result.scores.iterrows():
            print(
                f"{model_name}: "
                f"obs={int(row['observations'])} "
                f"mae={row['mae']:.6f} "
                f"rmse={row['rmse']:.6f} "
                f"qlike={row['qlike']:.6f}"
            )
        return 0

    if args.walk_forward:
        result = run_walk_forward_research(config, synthetic=args.synthetic)
        print(f"Research source: {result.source}")
        print(
            "Price matrix: "
            f"{result.price_matrix.shape[0]} rows x "
            f"{result.price_matrix.shape[1]} symbols"
        )
        print(f"Walk-forward folds: {result.result.fold_count}")
        if result.result.holdout_start is not None:
            print(
                "Holdout: "
                f"{result.result.holdout_start.date()} to "
                f"{result.result.holdout_end.date() if result.result.holdout_end else 'n/a'}"
            )
        for fold in result.result.folds[: args.max_pairs]:
            top_pair = fold.candidates[0].pair_id if fold.candidates else "none"
            print(
                f"Fold {fold.window.fold}: "
                f"train={fold.train_observations} "
                f"test={fold.test_observations} "
                f"top_pair={top_pair}"
            )
        return 0

    result = run_pair_selection_research(
        config,
        synthetic=args.synthetic,
        as_of=parse_date(args.as_of),
    )
    candidates = result.candidates[: args.max_pairs]
    print(f"Research source: {result.source}")
    print(
        "Price matrix: "
        f"{result.price_matrix.shape[0]} rows x {result.price_matrix.shape[1]} symbols"
    )
    if not candidates:
        print("No pair candidates passed the configured filters.")
        return 0
    for rank, candidate in enumerate(candidates, start=1):
        print(
            f"{rank}. {candidate.pair_id} "
            f"score={candidate.score:.4f} "
            f"corr={candidate.correlation:.3f} "
            f"coint_p={candidate.cointegration_pvalue:.4f} "
            f"adf_p={candidate.adf_pvalue:.4f} "
            f"beta={candidate.hedge_ratio:.3f} "
            f"half_life={candidate.half_life:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
