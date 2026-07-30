#!/usr/bin/env python3
"""Generate deterministic sample NBA + Kalshi replay data.

This synthetic generator is useful when you want to test the full pipeline immediately
without relying on external APIs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Ensure local package imports work when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kalshi_algo.synthetic import generate_synthetic_game


def _write_jsonl(path: Path, rows: List[Dict[str, object]]) -> None:
    """Write dictionary rows as newline-delimited JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(description="Generate sample replay data.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    parser.add_argument(
        "--nba-out",
        default="data/sample_nba_events.jsonl",
        help="Output path for NBA events JSONL.",
    )
    parser.add_argument(
        "--market-out",
        default="data/sample_market_quotes.jsonl",
        help="Output path for Kalshi quote JSONL.",
    )
    args = parser.parse_args()

    synthetic = generate_synthetic_game(seed=args.seed)
    nba_rows = synthetic.nba_events
    market_rows = synthetic.market_quotes

    nba_path = Path(args.nba_out)
    market_path = Path(args.market_out)
    _write_jsonl(nba_path, nba_rows)
    _write_jsonl(market_path, market_rows)

    print(f"Wrote {len(nba_rows)} NBA events -> {nba_path}")
    print(f"Wrote {len(market_rows)} market quotes -> {market_path}")


if __name__ == "__main__":
    main()
