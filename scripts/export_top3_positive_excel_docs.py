#!/usr/bin/env python3
"""Export spreadsheet-friendly summaries for the frozen top-3 strategy set.

This script scans existing output CSVs and writes ranked "Excel-esque" docs:
1) Strategy-level ranking across all test folders that contain top3_real_summary.csv.
2) Test-level ranking that aggregates the 3 strategies into one score per test.
3) Combined-portfolio ranking from combined_summary.csv files.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import statistics
from typing import Dict, Iterable, List


# Resolve project root from the script location.
ROOT = Path(__file__).resolve().parents[1]

# Define the exact 3 strategies the user asked to summarize.
TOP3 = [
    "maker_shock_fair_confluence",
    "maker_fair_value_gap_strict",
    "maker_fair_value_gap",
]


@dataclass(frozen=True)
class StrategySummaryRow:
    """One strategy row from one summary file."""

    test_name: str
    source_file: str
    strategy: str
    games: int
    avg_pnl: float
    avg_return_pct: float
    positive_pnl_rate: float
    pnl_min: float
    pnl_max: float
    pnl_spread: float
    avg_fills: float


def _safe_float(value: object, default: float = 0.0) -> float:
    """Parse float with fallback for blank/missing cells."""

    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _safe_int(value: object, default: int = 0) -> int:
    """Parse int with fallback for blank/missing cells."""

    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def _read_csv(path: Path) -> List[Dict[str, str]]:
    """Read CSV rows into dictionaries."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, object]]) -> None:
    """Write rows to CSV with explicit field order."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_strategy_rows() -> List[StrategySummaryRow]:
    """Load all strategy rows for TOP3 from every top3_real_summary.csv file."""

    rows: List[StrategySummaryRow] = []

    # Scan all output subfolders for historical top-3 summary files.
    for summary_path in sorted(ROOT.glob("outputs/**/top3_real_summary.csv")):
        test_name = summary_path.parent.name
        for row in _read_csv(summary_path):
            strategy = str(row.get("strategy", "")).strip()
            if strategy not in TOP3:
                continue

            # Build a normalized record so downstream ranking is easy.
            rows.append(
                StrategySummaryRow(
                    test_name=test_name,
                    source_file=str(summary_path.relative_to(ROOT)),
                    strategy=strategy,
                    games=_safe_int(row.get("games")),
                    avg_pnl=_safe_float(row.get("avg_pnl")),
                    avg_return_pct=_safe_float(row.get("avg_return_pct")),
                    positive_pnl_rate=_safe_float(row.get("positive_pnl_rate")),
                    pnl_min=_safe_float(row.get("pnl_min")),
                    pnl_max=_safe_float(row.get("pnl_max")),
                    pnl_spread=_safe_float(row.get("pnl_spread")),
                    avg_fills=_safe_float(row.get("avg_fills")),
                )
            )

    return rows


def build_strategy_ranked_rows(rows: List[StrategySummaryRow]) -> List[Dict[str, object]]:
    """Create strategy-level ranking rows sorted by avg_pnl descending."""

    ranked = sorted(rows, key=lambda r: r.avg_pnl, reverse=True)
    return [
        {
            "rank": i + 1,
            "test_name": r.test_name,
            "strategy": r.strategy,
            "avg_pnl": round(r.avg_pnl, 6),
            "avg_return_pct": round(r.avg_return_pct, 6),
            "positive_pnl_rate": round(r.positive_pnl_rate, 6),
            "games": r.games,
            "avg_fills": round(r.avg_fills, 6),
            "pnl_min": round(r.pnl_min, 6),
            "pnl_max": round(r.pnl_max, 6),
            "pnl_spread": round(r.pnl_spread, 6),
            "source_file": r.source_file,
        }
        for i, r in enumerate(ranked)
    ]


def build_test_ranked_rows(rows: List[StrategySummaryRow]) -> List[Dict[str, object]]:
    """Aggregate into one row per test folder and rank by mean avg_pnl."""

    by_test: Dict[str, Dict[str, StrategySummaryRow]] = {}
    for row in rows:
        by_test.setdefault(row.test_name, {})[row.strategy] = row

    test_rows: List[Dict[str, object]] = []
    for test_name, strategy_map in by_test.items():
        # Keep only tests that contain all 3 target strategies.
        if not all(name in strategy_map for name in TOP3):
            continue

        s1 = strategy_map["maker_shock_fair_confluence"]
        s2 = strategy_map["maker_fair_value_gap_strict"]
        s3 = strategy_map["maker_fair_value_gap"]

        avg_pnl_triplet = statistics.mean([s1.avg_pnl, s2.avg_pnl, s3.avg_pnl])
        avg_ret_triplet = statistics.mean([s1.avg_return_pct, s2.avg_return_pct, s3.avg_return_pct])
        avg_pos_rate_triplet = statistics.mean(
            [s1.positive_pnl_rate, s2.positive_pnl_rate, s3.positive_pnl_rate]
        )
        min_avg_pnl_among_3 = min([s1.avg_pnl, s2.avg_pnl, s3.avg_pnl])
        all_three_positive = int(all(value > 0.0 for value in [s1.avg_pnl, s2.avg_pnl, s3.avg_pnl]))

        test_rows.append(
            {
                "test_name": test_name,
                "avg_pnl_triplet": round(avg_pnl_triplet, 6),
                "avg_return_pct_triplet": round(avg_ret_triplet, 6),
                "avg_positive_pnl_rate_triplet": round(avg_pos_rate_triplet, 6),
                "min_avg_pnl_among_3": round(min_avg_pnl_among_3, 6),
                "all_three_positive_flag": all_three_positive,
                "shock_avg_pnl": round(s1.avg_pnl, 6),
                "strict_avg_pnl": round(s2.avg_pnl, 6),
                "gap_avg_pnl": round(s3.avg_pnl, 6),
                "shock_avg_return_pct": round(s1.avg_return_pct, 6),
                "strict_avg_return_pct": round(s2.avg_return_pct, 6),
                "gap_avg_return_pct": round(s3.avg_return_pct, 6),
                "shock_positive_pnl_rate": round(s1.positive_pnl_rate, 6),
                "strict_positive_pnl_rate": round(s2.positive_pnl_rate, 6),
                "gap_positive_pnl_rate": round(s3.positive_pnl_rate, 6),
                "source_file_example": s1.source_file,
            }
        )

    # Rank strongest tests first by triplet avg pnl.
    test_rows.sort(key=lambda row: float(row["avg_pnl_triplet"]), reverse=True)
    for idx, row in enumerate(test_rows, start=1):
        row["rank"] = idx

    return test_rows


def build_combined_portfolio_rows() -> List[Dict[str, object]]:
    """Load and rank combined 3-strategy portfolio test rows."""

    combined_rows: List[Dict[str, object]] = []

    # Two known files exist in this project; glob keeps this generic.
    for path in sorted(ROOT.glob("outputs/**/combined_summary.csv")):
        source_file = str(path.relative_to(ROOT))
        for row in _read_csv(path):
            # Keep only rows that explicitly refer to the target triplet.
            strategy_label = str(row.get("strategies", "")).strip()
            if "maker_shock_fair_confluence" not in strategy_label:
                continue
            if "maker_fair_value_gap_strict" not in strategy_label:
                continue
            if "maker_fair_value_gap" not in strategy_label:
                continue

            # Support older/newer column variants used across combined summary files.
            dataset = str(row.get("dataset", "")).strip()
            if dataset == "":
                dataset = str(row.get("sample", "")).strip()
            if dataset == "":
                dataset = str(row.get("sample_label", "")).strip()

            # Map aggregate fields from either "avg_*" naming or legacy raw/split naming.
            avg_pnl_total = _safe_float(row.get("avg_pnl_total"))
            if avg_pnl_total == 0.0:
                avg_pnl_total = _safe_float(row.get("raw_avg_pnl"))

            avg_return_pct_total = _safe_float(row.get("avg_return_pct_total"))
            if avg_return_pct_total == 0.0:
                avg_return_pct_total = _safe_float(row.get("raw_avg_return_pct"))

            positive_total_rate = _safe_float(row.get("positive_total_rate"))
            if positive_total_rate == 0.0:
                positive_total_rate = _safe_float(row.get("raw_positive_pnl_rate"))

            avg_pnl_per_strategy = _safe_float(row.get("avg_pnl_per_strategy"))
            if avg_pnl_per_strategy == 0.0:
                avg_pnl_per_strategy = _safe_float(row.get("split_avg_pnl"))

            avg_return_pct_per_strategy = _safe_float(row.get("avg_return_pct_per_strategy"))
            if avg_return_pct_per_strategy == 0.0:
                avg_return_pct_per_strategy = _safe_float(row.get("split_avg_return_pct"))

            positive_rate_per_strategy = _safe_float(row.get("positive_rate_per_strategy"))
            if positive_rate_per_strategy == 0.0:
                positive_rate_per_strategy = _safe_float(row.get("split_positive_pnl_rate"))

            pnl_total_min = _safe_float(row.get("pnl_total_min"))
            if pnl_total_min == 0.0:
                pnl_total_min = _safe_float(row.get("raw_pnl_min"))

            pnl_total_max = _safe_float(row.get("pnl_total_max"))
            if pnl_total_max == 0.0:
                pnl_total_max = _safe_float(row.get("raw_pnl_max"))

            pnl_total_spread = _safe_float(row.get("pnl_total_spread"))
            if pnl_total_spread == 0.0:
                pnl_total_spread = _safe_float(row.get("raw_pnl_spread"))

            combined_rows.append(
                {
                    "dataset": dataset,
                    "games": _safe_int(row.get("games")),
                    "avg_pnl_total": round(avg_pnl_total, 6),
                    "avg_return_pct_total": round(avg_return_pct_total, 6),
                    "positive_total_rate": round(positive_total_rate, 6),
                    "avg_pnl_per_strategy": round(avg_pnl_per_strategy, 6),
                    "avg_return_pct_per_strategy": round(avg_return_pct_per_strategy, 6),
                    "positive_rate_per_strategy": round(positive_rate_per_strategy, 6),
                    "pnl_total_min": round(pnl_total_min, 6),
                    "pnl_total_max": round(pnl_total_max, 6),
                    "pnl_total_spread": round(pnl_total_spread, 6),
                    "source_file": source_file,
                }
            )

    # Deduplicate repeated rows that appear in multiple combined summary exports.
    deduped: List[Dict[str, object]] = []
    seen = set()
    for row in combined_rows:
        key = (
            row["dataset"],
            row["games"],
            row["avg_pnl_total"],
            row["avg_return_pct_total"],
            row["positive_total_rate"],
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)

    # Highest combined average pnl first.
    deduped.sort(key=lambda row: float(row["avg_pnl_total"]), reverse=True)
    for idx, row in enumerate(deduped, start=1):
        row["rank"] = idx

    return deduped


def main() -> None:
    """Generate all spreadsheet-friendly top-3 summary docs."""

    outdir = ROOT / "outputs" / "excel_docs_top3_positive"
    outdir.mkdir(parents=True, exist_ok=True)

    # Build strategy-level and test-level exports.
    strategy_rows = load_strategy_rows()
    strategy_ranked = build_strategy_ranked_rows(strategy_rows)
    test_ranked = build_test_ranked_rows(strategy_rows)
    combined_ranked = build_combined_portfolio_rows()

    # Keep "most positive" focused docs for quick review.
    positive_strategy_rows = [row for row in strategy_ranked if float(row["avg_pnl"]) > 0.0]
    positive_test_rows = [row for row in test_ranked if float(row["avg_pnl_triplet"]) > 0.0]
    positive_combined_rows = [row for row in combined_ranked if float(row["avg_pnl_total"]) > 0.0]

    # Write full ranked docs.
    _write_csv(
        outdir / "top3_strategy_ranked_all.csv",
        [
            "rank",
            "test_name",
            "strategy",
            "avg_pnl",
            "avg_return_pct",
            "positive_pnl_rate",
            "games",
            "avg_fills",
            "pnl_min",
            "pnl_max",
            "pnl_spread",
            "source_file",
        ],
        strategy_ranked,
    )
    _write_csv(
        outdir / "top3_test_ranked_all.csv",
        [
            "rank",
            "test_name",
            "avg_pnl_triplet",
            "avg_return_pct_triplet",
            "avg_positive_pnl_rate_triplet",
            "min_avg_pnl_among_3",
            "all_three_positive_flag",
            "shock_avg_pnl",
            "strict_avg_pnl",
            "gap_avg_pnl",
            "shock_avg_return_pct",
            "strict_avg_return_pct",
            "gap_avg_return_pct",
            "shock_positive_pnl_rate",
            "strict_positive_pnl_rate",
            "gap_positive_pnl_rate",
            "source_file_example",
        ],
        test_ranked,
    )
    _write_csv(
        outdir / "top3_combined_portfolio_ranked_all.csv",
        [
            "rank",
            "dataset",
            "games",
            "avg_pnl_total",
            "avg_return_pct_total",
            "positive_total_rate",
            "avg_pnl_per_strategy",
            "avg_return_pct_per_strategy",
            "positive_rate_per_strategy",
            "pnl_total_min",
            "pnl_total_max",
            "pnl_total_spread",
            "source_file",
        ],
        combined_ranked,
    )

    # Write positive-only docs for quick "best tests" browsing in Excel.
    _write_csv(
        outdir / "top3_strategy_ranked_positive_only.csv",
        [
            "rank",
            "test_name",
            "strategy",
            "avg_pnl",
            "avg_return_pct",
            "positive_pnl_rate",
            "games",
            "avg_fills",
            "pnl_min",
            "pnl_max",
            "pnl_spread",
            "source_file",
        ],
        positive_strategy_rows,
    )
    _write_csv(
        outdir / "top3_test_ranked_positive_only.csv",
        [
            "rank",
            "test_name",
            "avg_pnl_triplet",
            "avg_return_pct_triplet",
            "avg_positive_pnl_rate_triplet",
            "min_avg_pnl_among_3",
            "all_three_positive_flag",
            "shock_avg_pnl",
            "strict_avg_pnl",
            "gap_avg_pnl",
            "shock_avg_return_pct",
            "strict_avg_return_pct",
            "gap_avg_return_pct",
            "shock_positive_pnl_rate",
            "strict_positive_pnl_rate",
            "gap_positive_pnl_rate",
            "source_file_example",
        ],
        positive_test_rows,
    )
    _write_csv(
        outdir / "top3_combined_portfolio_ranked_positive_only.csv",
        [
            "rank",
            "dataset",
            "games",
            "avg_pnl_total",
            "avg_return_pct_total",
            "positive_total_rate",
            "avg_pnl_per_strategy",
            "avg_return_pct_per_strategy",
            "positive_rate_per_strategy",
            "pnl_total_min",
            "pnl_total_max",
            "pnl_total_spread",
            "source_file",
        ],
        positive_combined_rows,
    )

    # Emit a concise CLI summary for quick terminal checks.
    print("Done")
    print(f"Output directory: {outdir}")
    print(f"Strategy rows (all): {len(strategy_ranked)}")
    print(f"Strategy rows (positive): {len(positive_strategy_rows)}")
    print(f"Test rows (all): {len(test_ranked)}")
    print(f"Test rows (positive): {len(positive_test_rows)}")
    print(f"Combined rows (all): {len(combined_ranked)}")
    print(f"Combined rows (positive): {len(positive_combined_rows)}")


if __name__ == "__main__":
    main()
