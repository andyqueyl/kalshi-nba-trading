#!/usr/bin/env python3
"""Run the improved 18-strategy sweep on a deterministic 3,000 real-game sample.

This script is intentionally separate from existing runners so we can test the
user-requested improved strategy set without changing previously validated code paths.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
from typing import Dict, Iterable, List, Optional


# Ensure local package imports work from this script entrypoint.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kalshi_algo.models import MarketQuote, NBAEvent
from kalshi_algo.strategy_sweep_improved import (
    STRATEGIES,
    ImprovedIsolatedStrategyBacktester,
    summarize_runs,
)
from scripts.run_top3_real_games_cdn import (
    _build_proxy_quotes,
    _normalize_events_from_cdn,
    _safe_int,
    _star_players_from_boxscore,
)


@dataclass
class GameRef:
    """Lightweight game reference loaded from prior full-season manifests."""

    season: str
    game_id: str
    game_date: str
    away_team: str
    home_team: str
    final_away_score: int
    final_home_score: int


@dataclass
class RealGameBundle:
    """Normalized real game payload used by strategy replay."""

    game_ref: GameRef
    events: List[NBAEvent]
    quotes: List[MarketQuote]


def _write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, object]]) -> None:
    """Write rows to CSV with stable headers."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_manifest(path: Path, season: str) -> List[GameRef]:
    """Load one previously generated full-season manifest CSV."""

    if not path.exists():
        raise RuntimeError(f"Manifest not found: {path}")

    refs: List[GameRef] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            refs.append(
                GameRef(
                    season=season,
                    game_id=str(row["game_id"]),
                    game_date=str(row["game_date"]),
                    away_team=str(row["away_team"]),
                    home_team=str(row["home_team"]),
                    final_away_score=int(row["final_away_score"]),
                    final_home_score=int(row["final_home_score"]),
                )
            )
    return refs


def _load_cached_json(path: Path) -> Dict[str, object]:
    """Read one cached JSON payload from disk."""

    if not path.exists():
        raise RuntimeError(f"Missing cached file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _fetch_one_game_bundle_from_cache(cache_root: Path, ref: GameRef) -> Optional[RealGameBundle]:
    """Build normalized event+quote bundle from cached CDN payloads."""

    box_path = cache_root / ref.season / f"{ref.game_id}_box.json"
    pbp_path = cache_root / ref.season / f"{ref.game_id}_pbp.json"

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

    # Infer star players so foul-related features are properly populated.
    home_star_id = _star_players_from_boxscore(box, home_team_id)
    away_star_id = _star_players_from_boxscore(box, away_team_id)

    events = _normalize_events_from_cdn(
        game_id=ref.game_id,
        pbp_json=pbp,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        home_star_id=home_star_id,
        away_star_id=away_star_id,
    )
    if len(events) < 80:
        return None

    # Build proxy Kalshi-like quote stream from normalized events.
    quotes = _build_proxy_quotes(events, game_id=ref.game_id)
    if len(quotes) < 200:
        return None

    return RealGameBundle(game_ref=ref, events=events, quotes=quotes)


def main() -> None:
    """CLI entrypoint for improved 3k strategy sweep."""

    parser = argparse.ArgumentParser(
        description="Run improved strategy sweep on 3,000 real NBA games from local cache.",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=3000,
        help="Number of sampled games to run (default: 3000).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=20260303,
        help="Deterministic sampling seed.",
    )
    parser.add_argument(
        "--initial-cash",
        type=float,
        default=10000.0,
        help="Initial cash in cents.",
    )
    parser.add_argument(
        "--order-profile",
        default="conservative",
        choices=["conservative", "aggressive"],
        help="Execution profile used by improved backtester.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/strategy_sweep_improved_3k",
        help="Output directory for manifest/per-game/summary CSVs.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Source game universe from previously generated full-season manifests.
    # This keeps sample universe identical to earlier 2021-24 real-game runs.
    manifests = [
        (
            "2021-22",
            PROJECT_ROOT / "outputs" / "high_return_lab_2021_2024_full_2021_22" / "real_games_manifest.csv",
        ),
        (
            "2022-23",
            PROJECT_ROOT / "outputs" / "high_return_lab_2021_2024_full_2022_23" / "real_games_manifest.csv",
        ),
        (
            "2023-24",
            PROJECT_ROOT / "outputs" / "high_return_lab_2021_2024_full_2023_24" / "real_games_manifest.csv",
        ),
    ]

    universe: List[GameRef] = []
    for season, manifest_path in manifests:
        season_refs = _load_manifest(manifest_path, season=season)
        universe.extend(season_refs)

    if not universe:
        raise RuntimeError("No game refs loaded from full-season manifests.")

    target_games = min(int(args.games), len(universe))
    rng = random.Random(int(args.sample_seed))
    sampled_refs = rng.sample(universe, k=target_games)

    cache_root = PROJECT_ROOT / "data" / "cdn_cache"

    manifest_rows: List[Dict[str, object]] = []
    per_game_rows: List[Dict[str, object]] = []
    all_results = []

    skipped = 0
    valid = 0

    for idx, ref in enumerate(sampled_refs, start=1):
        bundle = _fetch_one_game_bundle_from_cache(cache_root=cache_root, ref=ref)
        if bundle is None:
            skipped += 1
            continue

        valid += 1

        manifest_rows.append(
            {
                "season": ref.season,
                "game_id": ref.game_id,
                "game_date": ref.game_date,
                "away_team": ref.away_team,
                "home_team": ref.home_team,
                "final_away_score": ref.final_away_score,
                "final_home_score": ref.final_home_score,
                "num_events": len(bundle.events),
                "num_quotes": len(bundle.quotes),
            }
        )

        # One wide per-game row with metrics for every strategy.
        row: Dict[str, object] = {
            "season": ref.season,
            "game_id": ref.game_id,
            "game_date": ref.game_date,
            "away_team": ref.away_team,
            "home_team": ref.home_team,
        }

        for strategy in STRATEGIES:
            tester = ImprovedIsolatedStrategyBacktester(
                strategy_name=strategy,
                initial_cash=float(args.initial_cash),
                order_profile=str(args.order_profile),
            )
            result = tester.run(bundle.events, bundle.quotes)
            all_results.append(result)

            # Store key net metrics per game for easier downstream slicing.
            row[f"{strategy}_pnl_after_fees"] = round(result.pnl_after_fees, 6)
            row[f"{strategy}_return_after_fees"] = round(result.return_pct_after_fees, 6)
            row[f"{strategy}_fills"] = result.num_fills

        per_game_rows.append(row)

        if (valid % 25) == 0:
            print(
                f"processed valid={valid} skipped={skipped} scanned={idx}/{target_games}",
                flush=True,
            )

    if not per_game_rows:
        raise RuntimeError("No valid games were processed. Check cache/manifests.")

    summary = summarize_runs(all_results)
    summary.sort(key=lambda row: row.avg_return_after_fees, reverse=True)

    _write_csv(
        outdir / "real_games_manifest.csv",
        [
            "season",
            "game_id",
            "game_date",
            "away_team",
            "home_team",
            "final_away_score",
            "final_home_score",
            "num_events",
            "num_quotes",
        ],
        manifest_rows,
    )

    _write_csv(
        outdir / "improved_sweep_per_game.csv",
        list(per_game_rows[0].keys()),
        per_game_rows,
    )

    summary_rows: List[Dict[str, object]] = []
    for row in summary:
        summary_rows.append(
            {
                "strategy": row.strategy,
                "games": row.games,
                "avg_pnl": round(row.avg_pnl, 6),
                "avg_pnl_after_fees": round(row.avg_pnl_after_fees, 6),
                "pnl_std": round(row.pnl_std, 6),
                "pnl_min": round(row.pnl_min, 6),
                "pnl_max": round(row.pnl_max, 6),
                "pnl_spread": round(row.pnl_spread, 6),
                "avg_return_pct": round(row.avg_return_pct, 6),
                "avg_return_after_fees": round(row.avg_return_after_fees, 6),
                "return_std": round(row.return_std, 6),
                "return_min": round(row.return_min, 6),
                "return_max": round(row.return_max, 6),
                "return_spread": round(row.return_spread, 6),
                "avg_fills": round(row.avg_fills, 6),
                "avg_fees_paid": round(row.avg_fees_paid, 6),
                "fee_breakeven_fills": round(row.fee_breakeven_fills, 6),
                "positive_pnl_rate": round(row.positive_pnl_rate, 6),
                "positive_pnl_rate_after_fees": round(row.positive_pnl_rate_after_fees, 6),
                "avg_max_drawdown": round(row.avg_max_drawdown, 6),
            }
        )

    _write_csv(
        outdir / "improved_sweep_summary.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )

    print("Done")
    print(f"Requested sample size: {target_games}")
    print(f"Valid games processed: {valid}")
    print(f"Skipped games: {skipped}")
    print(f"Manifest: {outdir / 'real_games_manifest.csv'}")
    print(f"Per-game: {outdir / 'improved_sweep_per_game.csv'}")
    print(f"Summary: {outdir / 'improved_sweep_summary.csv'}")
    print("Top 5 strategies by avg_return_after_fees:")
    for row in summary_rows[:5]:
        print(
            f"  {row['strategy']}: avg_return_after_fees={row['avg_return_after_fees']}, "
            f"avg_pnl_after_fees={row['avg_pnl_after_fees']}, pos_rate_net={row['positive_pnl_rate_after_fees']}, "
            f"avg_fills={row['avg_fills']}"
        )


if __name__ == "__main__":
    main()
