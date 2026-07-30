#!/usr/bin/env python3
"""Run all 10 isolated strategies over many synthetic games and summarize results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

# Ensure local package imports work when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kalshi_algo.models import MarketQuote, NBAEvent
from kalshi_algo.strategy_sweep import (
    STRATEGIES,
    IsolatedStrategyBacktester,
    SweepRunResult,
    summarize_runs,
)
from kalshi_algo.synthetic import generate_synthetic_game


def _write_run_csv(path: Path, rows: list[SweepRunResult]) -> None:
    """Write per-seed strategy run results for reproducibility."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["strategy", "seed", "pnl", "return_pct", "num_fills", "max_drawdown"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "strategy": row.strategy,
                    "seed": row.seed,
                    "pnl": f"{row.pnl:.6f}",
                    "return_pct": f"{row.return_pct:.6f}",
                    "num_fills": row.num_fills,
                    "max_drawdown": f"{row.max_drawdown:.6f}",
                }
            )


def _write_summary_csv(path: Path, rows) -> None:
    """Write aggregated strategy statistics."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "strategy",
                "games",
                "avg_pnl",
                "pnl_std",
                "pnl_min",
                "pnl_max",
                "pnl_spread",
                "avg_return_pct",
                "return_std",
                "return_min",
                "return_max",
                "return_spread",
                "avg_fills",
                "positive_pnl_rate",
                "avg_max_drawdown",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "strategy": row.strategy,
                    "games": row.games,
                    "avg_pnl": f"{row.avg_pnl:.6f}",
                    "pnl_std": f"{row.pnl_std:.6f}",
                    "pnl_min": f"{row.pnl_min:.6f}",
                    "pnl_max": f"{row.pnl_max:.6f}",
                    "pnl_spread": f"{row.pnl_spread:.6f}",
                    "avg_return_pct": f"{row.avg_return_pct:.6f}",
                    "return_std": f"{row.return_std:.6f}",
                    "return_min": f"{row.return_min:.6f}",
                    "return_max": f"{row.return_max:.6f}",
                    "return_spread": f"{row.return_spread:.6f}",
                    "avg_fills": f"{row.avg_fills:.6f}",
                    "positive_pnl_rate": f"{row.positive_pnl_rate:.6f}",
                    "avg_max_drawdown": f"{row.avg_max_drawdown:.6f}",
                }
            )


def main() -> None:
    """CLI entry point for isolated strategy sweep."""

    parser = argparse.ArgumentParser(description="Run 10 isolated strategy simulations.")
    parser.add_argument(
        "--games",
        type=int,
        default=10,
        help="Number of synthetic games (seeds) per strategy.",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=100,
        help="Starting seed for deterministic game generation.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/strategy_sweep",
        help="Output directory for run and summary CSVs.",
    )
    parser.add_argument(
        "--order-profile",
        default="conservative",
        choices=["conservative", "aggressive"],
        help="Execution profile controlling entry frequency and hold behavior.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    run_rows: list[SweepRunResult] = []

    # Run each strategy over the requested number of games.
    for strategy in STRATEGIES:
        for offset in range(args.games):
            seed = args.seed_start + offset
            synthetic = generate_synthetic_game(seed=seed)
            nba_events = [NBAEvent.from_dict(row) for row in synthetic.nba_events]
            market_quotes = [MarketQuote.from_dict(row) for row in synthetic.market_quotes]

            tester = IsolatedStrategyBacktester(
                strategy_name=strategy,
                order_profile=args.order_profile,
            )
            result = tester.run(nba_events=nba_events, market_quotes=market_quotes)
            result.seed = seed
            run_rows.append(result)

    summary_rows = summarize_runs(run_rows)

    # Rank by average PnL descending for quick top-strategy review.
    summary_rows.sort(key=lambda row: row.avg_pnl, reverse=True)

    _write_run_csv(outdir / "strategy_runs.csv", run_rows)
    _write_summary_csv(outdir / "strategy_summary.csv", summary_rows)

    print(
        f"Ran {len(STRATEGIES)} strategies x {args.games} games each = "
        f"{len(run_rows)} runs (order_profile={args.order_profile})"
    )
    print("Top strategies by avg_pnl:")
    for idx, row in enumerate(summary_rows[:5], start=1):
        print(
            f"  {idx}. {row.strategy}: avg_pnl={row.avg_pnl:.3f}, "
            f"avg_return={row.avg_return_pct:.4f}%, pnl_spread={row.pnl_spread:.3f}"
        )
    print(f"Detailed outputs: {outdir}")

    # Actual live-order implementation is intentionally commented out for safety.
    # Uncomment and adapt only after you validate these strategies on replay + demo account.
    #
    # from kalshi_algo.live.kalshi_client import KalshiClient, KalshiConnectionConfig
    # live_client = KalshiClient(KalshiConnectionConfig(...))
    # live_client.place_limit_order(side="YES", action="BUY", count=1, price=51)


if __name__ == "__main__":
    main()
