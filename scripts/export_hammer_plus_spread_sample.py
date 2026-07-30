#!/usr/bin/env python3
"""Export a 100-game stratified sample for hf_shock_oracle_hammer_plus.

The sample is stratified across the full realized PnL spread so we capture games
from low, mid, and high outcomes instead of clustering in one region.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
import random
import statistics
import sys
from typing import Dict, Iterable, List, Optional


# Make local package imports work when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kalshi_algo.high_return_lab import HighReturnLabBacktester
from kalshi_algo.models import MarketQuote, NBAEvent
from scripts.run_top3_real_games_cdn import (
    _build_proxy_quotes,
    _normalize_events_from_cdn,
    _safe_int,
    _star_players_from_boxscore,
)


# Keep strategy name centralized so file names and columns stay aligned.
TARGET_STRATEGY = "hf_shock_oracle_hammer_plus"


@dataclass
class GameRow:
    """Per-game row loaded from prior full-season per_game exports."""

    season: str
    game_id: str
    game_date: str
    away_team: str
    home_team: str
    pnl: float
    return_pct: float
    fills: int


def _write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, object]]) -> None:
    """Write CSV with explicit header order."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_game_rows() -> List[GameRow]:
    """Load all valid games from the 2021-22, 2022-23, and 2023-24 full runs."""

    per_game_files = [
        ("2021-22", PROJECT_ROOT / "outputs" / "high_return_lab_2021_2024_full_2021_22" / "lab_per_game.csv"),
        ("2022-23", PROJECT_ROOT / "outputs" / "high_return_lab_2021_2024_full_2022_23" / "lab_per_game.csv"),
        ("2023-24", PROJECT_ROOT / "outputs" / "high_return_lab_2021_2024_full_2023_24" / "lab_per_game.csv"),
    ]

    rows: List[GameRow] = []
    for season, path in per_game_files:
        if not path.exists():
            raise RuntimeError(f"Missing per-game file: {path}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows.append(
                    GameRow(
                        season=season,
                        game_id=str(row["game_id"]),
                        game_date=str(row["game_date"]),
                        away_team=str(row["away_team"]),
                        home_team=str(row["home_team"]),
                        pnl=float(row[f"{TARGET_STRATEGY}_pnl"]),
                        return_pct=float(row[f"{TARGET_STRATEGY}_return_pct"]),
                        fills=int(float(row[f"{TARGET_STRATEGY}_fills"])),
                    )
                )

    if not rows:
        raise RuntimeError("No game rows loaded from full-season files.")
    return rows


def _assign_pnl_bins(rows: List[GameRow], bins: int) -> Dict[int, List[GameRow]]:
    """Assign rows to rank-based bins across sorted PnL values.

    Rank bins guarantee balanced counts per bin (as close as possible), which is
    better than value-threshold bins for this export goal.
    """

    sorted_rows = sorted(rows, key=lambda r: r.pnl)
    grouped: Dict[int, List[GameRow]] = {i: [] for i in range(bins)}

    n = len(sorted_rows)
    for idx, row in enumerate(sorted_rows):
        # Rank-based bin index in [0, bins-1].
        bucket = min(bins - 1, int((idx * bins) / n))
        grouped[bucket].append(row)

    return grouped


def _load_cached_json(path: Path) -> Dict[str, object]:
    """Read one cached JSON payload from disk."""

    if not path.exists():
        raise RuntimeError(f"Missing cached file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _build_bundle_from_cache(cache_root: Path, row: GameRow) -> Optional[tuple[List[NBAEvent], List[MarketQuote]]]:
    """Build normalized events and proxy quotes for one game from cached CDN files."""

    box_path = cache_root / row.season / f"{row.game_id}_box.json"
    pbp_path = cache_root / row.season / f"{row.game_id}_pbp.json"

    if not box_path.exists() or not pbp_path.exists():
        return None

    box = _load_cached_json(box_path)
    pbp = _load_cached_json(pbp_path)

    game = box.get("game", {})
    game_status = _safe_int(game.get("gameStatus"), 0)
    if game_status != 3:
        return None

    home = game.get("homeTeam", {})
    away = game.get("awayTeam", {})

    home_team_id = _safe_int(home.get("teamId"), 0)
    away_team_id = _safe_int(away.get("teamId"), 0)

    # Infer "star" players to populate foul-pressure metadata consistently.
    home_star_id = _star_players_from_boxscore(box, home_team_id)
    away_star_id = _star_players_from_boxscore(box, away_team_id)

    events = _normalize_events_from_cdn(
        game_id=row.game_id,
        pbp_json=pbp,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        home_star_id=home_star_id,
        away_star_id=away_star_id,
    )
    if len(events) < 80:
        return None

    quotes = _build_proxy_quotes(events, game_id=row.game_id)
    if len(quotes) < 200:
        return None

    return events, quotes


def _ts_to_period_clock(timestamp_sec: float) -> tuple[int, float]:
    """Convert elapsed game seconds to period and period-clock remaining."""

    if timestamp_sec < 2880.0:
        period = int(timestamp_sec // 720.0) + 1
        elapsed_in_period = timestamp_sec - ((period - 1) * 720.0)
        remaining = max(0.0, 720.0 - elapsed_in_period)
        return period, remaining

    overtime_elapsed = timestamp_sec - 2880.0
    period = 5 + int(overtime_elapsed // 300.0)
    elapsed_in_period = overtime_elapsed - ((period - 5) * 300.0)
    remaining = max(0.0, 300.0 - elapsed_in_period)
    return period, remaining


def _sec_to_mmss(seconds: float) -> str:
    """Format seconds as MM:SS.ss."""

    mins = int(seconds // 60.0)
    secs = seconds - (mins * 60.0)
    return f"{mins:02d}:{secs:05.2f}"


def main() -> None:
    """CLI entrypoint."""

    parser = argparse.ArgumentParser(
        description="Export stratified 100-game hammer-plus stats and full trade logs.",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=100,
        help="Total games to export (default: 100).",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=10,
        help="Number of spread bins across PnL rank (default: 10).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=20260303,
        help="Deterministic sample seed.",
    )
    parser.add_argument(
        "--fee-per-contract",
        type=float,
        default=0.18,
        help="Fee per contract in cents for replay.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/hf_shock_oracle_hammer_plus_100_spread_sample",
        help="Output directory.",
    )
    args = parser.parse_args()

    if args.games <= 0:
        raise RuntimeError("--games must be positive.")
    if args.bins <= 0:
        raise RuntimeError("--bins must be positive.")
    if args.games % args.bins != 0:
        raise RuntimeError("--games must be divisible by --bins for equal bin sampling.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = _load_game_rows()
    grouped = _assign_pnl_bins(rows, bins=args.bins)

    per_bin_target = args.games // args.bins
    rng = random.Random(args.sample_seed)

    selected: List[tuple[int, GameRow]] = []
    for bucket in range(args.bins):
        bucket_rows = grouped.get(bucket, [])
        if len(bucket_rows) < per_bin_target:
            raise RuntimeError(
                f"Bin {bucket} has only {len(bucket_rows)} rows; need {per_bin_target}."
            )
        # Random sample inside each bin to avoid date clustering.
        sampled = rng.sample(bucket_rows, k=per_bin_target)
        for row in sampled:
            selected.append((bucket, row))

    # Keep output deterministic and easy to scan.
    selected.sort(key=lambda item: (item[0], item[1].pnl, item[1].season, item[1].game_id))

    cache_root = PROJECT_ROOT / "data" / "cdn_cache"

    game_stats_rows: List[Dict[str, object]] = []
    trade_rows: List[Dict[str, object]] = []
    bin_rows: List[Dict[str, object]] = []

    for bucket in range(args.bins):
        bucket_vals = [row.pnl for b, row in selected if b == bucket]
        if not bucket_vals:
            continue
        bin_rows.append(
            {
                "pnl_bin": bucket,
                "selected_games": len(bucket_vals),
                "pnl_min": round(min(bucket_vals), 6),
                "pnl_max": round(max(bucket_vals), 6),
                "pnl_mean": round(sum(bucket_vals) / len(bucket_vals), 6),
                "pnl_median": round(statistics.median(bucket_vals), 6),
            }
        )

    for idx, (bucket, row) in enumerate(selected, start=1):
        bundle = _build_bundle_from_cache(cache_root=cache_root, row=row)
        if bundle is None:
            # Skip if cache payload is unexpectedly missing or invalid.
            continue
        events, quotes = bundle

        tester = HighReturnLabBacktester(
            strategy_name=TARGET_STRATEGY,
            fee_per_contract_cents=float(args.fee_per_contract),
        )
        result = tester.run(events, quotes)

        fills = tester.fills

        # Compute per-game trade summary stats from fills.
        total_contracts = sum(int(fill.count) for fill in fills)
        total_fee_cents = sum(float(fill.fee) * float(fill.count) for fill in fills)
        buy_fills = sum(1 for fill in fills if fill.action == "BUY")
        sell_fills = sum(1 for fill in fills if fill.action == "SELL")
        buy_yes = sum(1 for fill in fills if fill.action == "BUY" and fill.side == "YES")
        buy_no = sum(1 for fill in fills if fill.action == "BUY" and fill.side == "NO")
        avg_fill_size = (float(total_contracts) / float(len(fills))) if fills else 0.0
        weighted_notional = sum(float(fill.price) * float(fill.count) for fill in fills)
        avg_fill_price = (weighted_notional / float(total_contracts)) if total_contracts > 0 else 0.0
        avg_signal = statistics.mean(float(fill.signal_strength) for fill in fills) if fills else 0.0
        max_signal = max((float(fill.signal_strength) for fill in fills), default=0.0)
        min_signal = min((float(fill.signal_strength) for fill in fills), default=0.0)

        first_trade_ts = float(fills[0].timestamp) if fills else 0.0
        last_trade_ts = float(fills[-1].timestamp) if fills else 0.0
        active_trade_window_sec = max(0.0, last_trade_ts - first_trade_ts)

        # Quote-spread descriptors help show that games span different liquidity regimes.
        spreads = [float(q.spread) for q in quotes]
        spread_mean = statistics.mean(spreads) if spreads else 0.0
        spread_median = statistics.median(spreads) if spreads else 0.0
        spread_min = min(spreads) if spreads else 0.0
        spread_max = max(spreads) if spreads else 0.0

        game_stats_rows.append(
            {
                "sample_rank": idx,
                "pnl_bin": bucket,
                "season": row.season,
                "game_id": row.game_id,
                "game_date": row.game_date,
                "away_team": row.away_team,
                "home_team": row.home_team,
                "pnl": round(float(result.pnl), 6),
                "return_pct": round(float(result.return_pct), 6),
                "fills": len(fills),
                "buy_fills": buy_fills,
                "sell_fills": sell_fills,
                "buy_yes_fills": buy_yes,
                "buy_no_fills": buy_no,
                "total_contracts": total_contracts,
                "total_fee_cents": round(total_fee_cents, 6),
                "avg_fill_size": round(avg_fill_size, 6),
                "avg_fill_price_cents": round(avg_fill_price, 6),
                "avg_signal_strength": round(avg_signal, 6),
                "min_signal_strength": round(min_signal, 6),
                "max_signal_strength": round(max_signal, 6),
                "first_trade_ts": round(first_trade_ts, 6),
                "last_trade_ts": round(last_trade_ts, 6),
                "active_trade_window_sec": round(active_trade_window_sec, 6),
                "quote_spread_mean": round(spread_mean, 6),
                "quote_spread_median": round(spread_median, 6),
                "quote_spread_min": round(spread_min, 6),
                "quote_spread_max": round(spread_max, 6),
                "num_events": len(events),
                "num_quotes": len(quotes),
            }
        )

        # Export every fill for this game so you can drill into trade-by-trade behavior.
        for fill_idx, fill in enumerate(fills, start=1):
            period, clock_remaining = _ts_to_period_clock(float(fill.timestamp))
            trade_rows.append(
                {
                    "sample_rank": idx,
                    "pnl_bin": bucket,
                    "season": row.season,
                    "game_id": row.game_id,
                    "game_date": row.game_date,
                    "away_team": row.away_team,
                    "home_team": row.home_team,
                    "fill_num": fill_idx,
                    "timestamp_sec": round(float(fill.timestamp), 6),
                    "period": period,
                    "clock_remaining": _sec_to_mmss(clock_remaining),
                    "action": fill.action,
                    "side": fill.side,
                    "count": int(fill.count),
                    "price_cents": round(float(fill.price), 6),
                    "fee_per_contract_cents": round(float(fill.fee), 6),
                    "total_fee_cents": round(float(fill.fee) * float(fill.count), 6),
                    "reason": fill.reason,
                    "signal_strength": round(float(fill.signal_strength), 6),
                }
            )

        if (idx % 20) == 0:
            print(f"Processed {idx}/{len(selected)} sampled games", flush=True)

    # Sort trade rows for readable game-first ordering.
    trade_rows.sort(key=lambda r: (int(r["sample_rank"]), int(r["fill_num"])))

    # Write outputs.
    stats_path = outdir / "hammer_plus_100_games_stats.csv"
    trades_path = outdir / "hammer_plus_100_games_trades.csv"
    bins_path = outdir / "hammer_plus_100_games_bin_summary.csv"
    meta_path = outdir / "hammer_plus_100_games_metadata.json"

    if not game_stats_rows:
        raise RuntimeError("No game stats rows generated.")

    _write_csv(stats_path, list(game_stats_rows[0].keys()), game_stats_rows)

    if trade_rows:
        _write_csv(trades_path, list(trade_rows[0].keys()), trade_rows)
    else:
        # Still write an empty file with expected headers if no trades exist.
        _write_csv(
            trades_path,
            [
                "sample_rank",
                "pnl_bin",
                "season",
                "game_id",
                "game_date",
                "away_team",
                "home_team",
                "fill_num",
                "timestamp_sec",
                "period",
                "clock_remaining",
                "action",
                "side",
                "count",
                "price_cents",
                "fee_per_contract_cents",
                "total_fee_cents",
                "reason",
                "signal_strength",
            ],
            [],
        )

    _write_csv(bins_path, list(bin_rows[0].keys()), bin_rows)

    metadata = {
        "strategy": TARGET_STRATEGY,
        "sample_seed": int(args.sample_seed),
        "requested_games": int(args.games),
        "actual_games_exported": len(game_stats_rows),
        "bins": int(args.bins),
        "games_per_bin": int(per_bin_target),
        "fee_per_contract_cents": float(args.fee_per_contract),
        "note": "Sample is stratified by realized PnL rank bins to cover the full pnl spread.",
        "paths": {
            "game_stats_csv": str(stats_path),
            "trades_csv": str(trades_path),
            "bin_summary_csv": str(bins_path),
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Done")
    print(f"Game stats: {stats_path}")
    print(f"Trades: {trades_path}")
    print(f"Bin summary: {bins_path}")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
