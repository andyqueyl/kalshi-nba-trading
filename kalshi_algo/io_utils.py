"""File IO helpers for loading replay data and saving backtest artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from kalshi_algo.models import EquityPoint, Fill, MarketQuote, NBAEvent


def load_json(path: str | Path) -> Dict[str, Any]:
    """Load a JSON object from disk."""

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Load a JSONL file into a list of dictionaries."""

    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw in handle:
            stripped = raw.strip()
            # Skip blank lines so hand-edited files do not break parsing.
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def load_nba_events(path: str | Path) -> List[NBAEvent]:
    """Load and sort NBA events from a JSONL replay file."""

    events = [NBAEvent.from_dict(row) for row in load_jsonl(path)]
    return sorted(events, key=lambda event: event.timestamp)


def load_market_quotes(path: str | Path) -> List[MarketQuote]:
    """Load and sort market quote snapshots from a JSONL replay file."""

    quotes = [MarketQuote.from_dict(row) for row in load_jsonl(path)]
    return sorted(quotes, key=lambda quote: quote.timestamp)


def _write_csv(path: str | Path, field_names: List[str], rows: Iterable[Dict[str, Any]]) -> None:
    """Internal CSV writer used by export helpers."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_fills_csv(path: str | Path, fills: List[Fill]) -> None:
    """Export simulated fills for audit and PR evidence."""

    _write_csv(
        path,
        [
            "timestamp",
            "action",
            "side",
            "count",
            "price",
            "fee",
            "reason",
            "signal_strength",
        ],
        (
            {
                "timestamp": fill.timestamp,
                "action": fill.action,
                "side": fill.side,
                "count": fill.count,
                "price": fill.price,
                "fee": fill.fee,
                "reason": fill.reason,
                "signal_strength": fill.signal_strength,
            }
            for fill in fills
        ),
    )


def write_equity_csv(path: str | Path, points: List[EquityPoint]) -> None:
    """Export mark-to-market equity curve for plotting and diagnostics."""

    _write_csv(
        path,
        [
            "timestamp",
            "cash",
            "yes_position",
            "no_position",
            "yes_mid",
            "no_mid",
            "total_equity",
        ],
        (
            {
                "timestamp": point.timestamp,
                "cash": point.cash,
                "yes_position": point.yes_position,
                "no_position": point.no_position,
                "yes_mid": point.yes_mid,
                "no_mid": point.no_mid,
                "total_equity": point.total_equity,
            }
            for point in points
        ),
    )


def write_feature_rows_csv(path: str | Path, rows: List[Dict[str, float]]) -> None:
    """Export per-event feature rows used during replay for event-study analysis."""

    if not rows:
        return

    # Preserve stable column order for reproducible diffs in PRs.
    field_names = list(rows[0].keys())
    _write_csv(path, field_names, rows)


def write_metrics_json(path: str | Path, metrics: Dict[str, float]) -> None:
    """Write summary metrics to JSON."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
