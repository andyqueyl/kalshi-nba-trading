#!/usr/bin/env python3
"""Analyze a combined portfolio of multiple strategy outputs.

This script reads one or more per-game CSV files produced by
`scripts/run_top3_real_games_cdn.py` and computes the portfolio behavior when
all listed strategies trade simultaneously.

Assumption in this analysis:
- Each strategy keeps its existing order logic and size.
- Combined PnL per game is the sum of strategy PnLs for that same game.
- Combined fills per game is the sum of fills for those strategies.

The script also reports a "capital-split" view where combined PnL/return are
scaled by 1/N strategies (useful if you want to keep total risk budget fixed).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics
from typing import Dict, Iterable, List


DEFAULT_STRATEGIES = [
    "maker_shock_fair_confluence",
    "maker_fair_value_gap_strict",
    "maker_fair_value_gap",
]


def _read_rows(path: Path) -> List[Dict[str, str]]:
    """Read CSV rows as dictionaries."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _safe_float(value: str) -> float:
    """Parse float with explicit conversion helper."""

    return float(value)


def _summarize(values: List[float]) -> Dict[str, float]:
    """Build a compact summary dictionary for one numeric series."""

    return {
        "avg": statistics.mean(values) if values else 0.0,
        "min": min(values) if values else 0.0,
        "max": max(values) if values else 0.0,
        "spread": (max(values) - min(values)) if values else 0.0,
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def _write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, object]]) -> None:
    """Write a generic CSV with header."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _analyze_one(
    per_game_csv: Path,
    label: str,
    strategies: List[str],
) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    """Analyze one per-game file and return per-game + summary rows."""

    rows = _read_rows(per_game_csv)
    if not rows:
        raise RuntimeError(f"No rows found in {per_game_csv}")

    # Validate expected strategy columns exist before processing.
    for strategy in strategies:
        for suffix in ("_pnl", "_return_pct", "_fills"):
            key = f"{strategy}{suffix}"
            if key not in rows[0]:
                raise RuntimeError(
                    f"Missing required column '{key}' in {per_game_csv}. "
                    f"Available keys: {sorted(rows[0].keys())}"
                )

    per_game_out: List[Dict[str, object]] = []
    combined_pnls: List[float] = []
    combined_returns: List[float] = []
    combined_fills: List[float] = []

    # Capital-split view (for fixed-risk-budget interpretation).
    split_pnls: List[float] = []
    split_returns: List[float] = []

    n = float(len(strategies))

    for row in rows:
        # Sum strategy outputs to represent simultaneous trading.
        total_pnl = sum(_safe_float(row[f"{s}_pnl"]) for s in strategies)
        total_return_pct = sum(_safe_float(row[f"{s}_return_pct"]) for s in strategies)
        total_fills = sum(_safe_float(row[f"{s}_fills"]) for s in strategies)

        # Fixed-risk-budget approximation: allocate equal capital sleeve to each strategy.
        split_pnl = total_pnl / n
        split_return_pct = total_return_pct / n

        combined_pnls.append(total_pnl)
        combined_returns.append(total_return_pct)
        combined_fills.append(total_fills)
        split_pnls.append(split_pnl)
        split_returns.append(split_return_pct)

        per_game_out.append(
            {
                "sample_label": label,
                "game_id": row.get("game_id", ""),
                "game_date": row.get("game_date", ""),
                "away_team": row.get("away_team", ""),
                "home_team": row.get("home_team", ""),
                "combined_raw_pnl": round(total_pnl, 6),
                "combined_raw_return_pct": round(total_return_pct, 6),
                "combined_raw_fills": round(total_fills, 6),
                "combined_split_pnl": round(split_pnl, 6),
                "combined_split_return_pct": round(split_return_pct, 6),
            }
        )

    raw_stats = _summarize(combined_pnls)
    ret_stats = _summarize(combined_returns)
    fill_stats = _summarize(combined_fills)
    split_stats = _summarize(split_pnls)
    split_ret_stats = _summarize(split_returns)

    summary = {
        "sample_label": label,
        "games": len(rows),
        "strategies": ",".join(strategies),
        "raw_avg_pnl": round(raw_stats["avg"], 6),
        "raw_pnl_min": round(raw_stats["min"], 6),
        "raw_pnl_max": round(raw_stats["max"], 6),
        "raw_pnl_spread": round(raw_stats["spread"], 6),
        "raw_pnl_std": round(raw_stats["std"], 6),
        "raw_avg_return_pct": round(ret_stats["avg"], 6),
        "raw_avg_fills": round(fill_stats["avg"], 6),
        "raw_positive_pnl_rate": round(
            sum(1 for value in combined_pnls if value > 0.0) / float(len(combined_pnls)),
            6,
        ),
        "split_avg_pnl": round(split_stats["avg"], 6),
        "split_pnl_min": round(split_stats["min"], 6),
        "split_pnl_max": round(split_stats["max"], 6),
        "split_pnl_spread": round(split_stats["spread"], 6),
        "split_avg_return_pct": round(split_ret_stats["avg"], 6),
        "split_positive_pnl_rate": round(
            sum(1 for value in split_pnls if value > 0.0) / float(len(split_pnls)),
            6,
        ),
    }

    return per_game_out, summary


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description="Combine strategy per-game outputs into a simultaneous portfolio view.",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Per-game CSV paths (top3_real_per_game.csv files).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help="Sample labels in same order as --inputs.",
    )
    parser.add_argument(
        "--strategies",
        default=",".join(DEFAULT_STRATEGIES),
        help="Comma-separated strategy names to combine.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/combined_top3_analysis",
        help="Directory for combined outputs.",
    )
    args = parser.parse_args()

    if len(args.inputs) != len(args.labels):
        raise RuntimeError("--inputs and --labels must have the same length.")

    strategies = [name.strip() for name in str(args.strategies).split(",") if name.strip()]
    if not strategies:
        raise RuntimeError("No strategies provided.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    all_per_game_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for input_path, label in zip(args.inputs, args.labels):
        per_game_rows, summary = _analyze_one(Path(input_path), label, strategies)
        all_per_game_rows.extend(per_game_rows)
        summary_rows.append(summary)

    _write_csv(
        outdir / "combined_per_game.csv",
        [
            "sample_label",
            "game_id",
            "game_date",
            "away_team",
            "home_team",
            "combined_raw_pnl",
            "combined_raw_return_pct",
            "combined_raw_fills",
            "combined_split_pnl",
            "combined_split_return_pct",
        ],
        all_per_game_rows,
    )
    _write_csv(
        outdir / "combined_summary.csv",
        [
            "sample_label",
            "games",
            "strategies",
            "raw_avg_pnl",
            "raw_pnl_min",
            "raw_pnl_max",
            "raw_pnl_spread",
            "raw_pnl_std",
            "raw_avg_return_pct",
            "raw_avg_fills",
            "raw_positive_pnl_rate",
            "split_avg_pnl",
            "split_pnl_min",
            "split_pnl_max",
            "split_pnl_spread",
            "split_avg_return_pct",
            "split_positive_pnl_rate",
        ],
        summary_rows,
    )

    print(f"Wrote: {outdir / 'combined_per_game.csv'}")
    print(f"Wrote: {outdir / 'combined_summary.csv'}")
    print("\nCombined summary:")
    for row in summary_rows:
        print(
            f"{row['sample_label']}: raw_avg_pnl={row['raw_avg_pnl']}, "
            f"raw_pos_rate={row['raw_positive_pnl_rate']}, raw_avg_fills={row['raw_avg_fills']}, "
            f"split_avg_pnl={row['split_avg_pnl']}"
        )


if __name__ == "__main__":
    main()
