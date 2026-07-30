#!/usr/bin/env python3
"""Run replay backtest and export metrics/trades/equity artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure local package imports work when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kalshi_algo.backtest import run_backtest
from kalshi_algo.io_utils import (
    load_json,
    load_market_quotes,
    load_nba_events,
    write_equity_csv,
    write_feature_rows_csv,
    write_fills_csv,
    write_metrics_json,
)
from kalshi_algo.models import BacktestConfig


def main() -> None:
    """CLI entry point for replay backtesting."""

    parser = argparse.ArgumentParser(description="Run Kalshi replay backtest.")
    parser.add_argument(
        "--config",
        default="configs/strategy.example.json",
        help="Path to JSON config file.",
    )
    parser.add_argument(
        "--nba-events",
        default="data/sample_nba_events.jsonl",
        help="Path to normalized NBA events JSONL.",
    )
    parser.add_argument(
        "--market-quotes",
        default="data/sample_market_quotes.jsonl",
        help="Path to market quote JSONL.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/latest",
        help="Directory where output artifacts are saved.",
    )
    args = parser.parse_args()

    config_payload = load_json(args.config)
    config = BacktestConfig.from_dict(config_payload)

    nba_events = load_nba_events(args.nba_events)
    market_quotes = load_market_quotes(args.market_quotes)

    if not nba_events:
        raise RuntimeError("No NBA events loaded. Check --nba-events path.")
    if not market_quotes:
        raise RuntimeError("No market quotes loaded. Check --market-quotes path.")

    result = run_backtest(config, nba_events, market_quotes)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    write_metrics_json(outdir / "metrics.json", result.metrics)
    write_fills_csv(outdir / "fills.csv", result.fills)
    write_equity_csv(outdir / "equity.csv", result.equity_curve)
    write_feature_rows_csv(outdir / "features.csv", result.feature_rows)

    # Print concise summary for quick iteration from terminal.
    print("Backtest complete")
    print(f"  fills:        {int(result.metrics['num_fills'])}")
    print(f"  final_equity: {result.metrics['final_equity']:.2f}")
    print(f"  net_pnl:      {result.metrics['net_pnl']:.2f}")
    print(f"  return_pct:   {result.metrics['return_pct']:.2f}%")
    print(f"  max_drawdown: {result.metrics['max_drawdown']:.2f}")
    print(f"Artifacts written to: {outdir}")


if __name__ == "__main__":
    main()
