#!/usr/bin/env python3
"""Run new high-return strategies on full seasons (2021-22 .. 2023-24 by default).

This script is separated from existing sweep scripts to keep your current validated
triple-combo untouched while we iterate in a new lab track.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, List, Optional

# Ensure local imports work from script entrypoint.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests

from kalshi_algo.high_return_lab import HIGH_RETURN_STRATEGIES, HighReturnLabBacktester
from kalshi_algo.models import MarketQuote, NBAEvent
from scripts.run_top3_real_games_cdn import (
    _build_proxy_quotes,
    _fetch_game_catalog,
    _normalize_events_from_cdn,
    _safe_int,
    _star_players_from_boxscore,
)


@dataclass
class RealGameBundle:
    """Small holder for one normalized real game bundle."""

    game_id: str
    game_date: str
    season: str
    home_tricode: str
    away_tricode: str
    home_score: int
    away_score: int
    events: List[NBAEvent]
    quotes: List[MarketQuote]


def _retry_get_json_cached(url: str, cache_path: Path, timeout: float, retries: int = 3):
    """GET JSON with disk cache and retries."""

    if cache_path.exists():
        return __import__("json").loads(cache_path.read_text(encoding="utf-8"))

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
    }
    last_error: Optional[Exception] = None
    for attempt in range(retries):
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(__import__("json").dumps(payload), encoding="utf-8")
            return payload
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"GET failed after retries for {url}: {last_error}")


def _fetch_one_game_bundle_cached(
    season: str,
    game_id: str,
    game_date: str,
    timeout: float,
    cache_root: Path,
) -> Optional[RealGameBundle]:
    """Fetch one game (cached) and normalize into events + proxy quotes."""

    box_url = f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
    pbp_url = f"https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{game_id}.json"

    box = _retry_get_json_cached(
        box_url,
        cache_root / season / f"{game_id}_box.json",
        timeout=timeout,
    )
    pbp = _retry_get_json_cached(
        pbp_url,
        cache_root / season / f"{game_id}_pbp.json",
        timeout=timeout,
    )

    game = box.get("game", {})
    game_status = _safe_int(game.get("gameStatus"), 0)
    if game_status != 3:
        return None

    home = game.get("homeTeam", {})
    away = game.get("awayTeam", {})

    home_team_id = _safe_int(home.get("teamId"), 0)
    away_team_id = _safe_int(away.get("teamId"), 0)
    home_tricode = str(home.get("teamTricode", "HOME"))
    away_tricode = str(away.get("teamTricode", "AWAY"))
    home_score = _safe_int(home.get("score"), 0)
    away_score = _safe_int(away.get("score"), 0)

    home_star_id = _star_players_from_boxscore(box, home_team_id)
    away_star_id = _star_players_from_boxscore(box, away_team_id)

    events = _normalize_events_from_cdn(
        game_id=game_id,
        pbp_json=pbp,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        home_star_id=home_star_id,
        away_star_id=away_star_id,
    )
    if len(events) < 80:
        return None

    quotes = _build_proxy_quotes(events, game_id=game_id)
    if len(quotes) < 200:
        return None

    return RealGameBundle(
        game_id=game_id,
        game_date=game_date,
        season=season,
        home_tricode=home_tricode,
        away_tricode=away_tricode,
        home_score=home_score,
        away_score=away_score,
        events=events,
        quotes=quotes,
    )


def _write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, object]]) -> None:
    """Simple CSV writer."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    """CLI entrypoint."""

    parser = argparse.ArgumentParser(
        description="Run high-return lab strategies on full real seasons with fees.",
    )
    parser.add_argument(
        "--seasons",
        default="2021-22,2022-23,2023-24",
        help="Comma-separated seasons.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=20.0,
        help="HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--fee-per-contract",
        type=float,
        default=0.18,
        help="Per-contract fee in cents applied on each fill side.",
    )
    parser.add_argument(
        "--max-games-per-season",
        type=int,
        default=0,
        help="Optional cap for faster tuning runs (0 means full season).",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/high_return_lab_2021_2024",
        help="Output directory.",
    )
    args = parser.parse_args()

    seasons = [s.strip() for s in str(args.seasons).split(",") if s.strip()]
    if not seasons:
        raise RuntimeError("No seasons provided.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cache_root = PROJECT_ROOT / "data" / "cdn_cache"

    per_game_rows: List[Dict[str, object]] = []
    manifest_rows: List[Dict[str, object]] = []

    strategy_pnls: Dict[str, List[float]] = {name: [] for name in HIGH_RETURN_STRATEGIES}
    strategy_returns: Dict[str, List[float]] = {name: [] for name in HIGH_RETURN_STRATEGIES}
    strategy_fills: Dict[str, List[float]] = {name: [] for name in HIGH_RETURN_STRATEGIES}
    strategy_drawdown: Dict[str, List[float]] = {name: [] for name in HIGH_RETURN_STRATEGIES}

    for season in seasons:
        catalog = _fetch_game_catalog(season=season, timeout=args.request_timeout)
        if not catalog:
            print(f"No games found for season={season}", flush=True)
            continue

        target_rows = catalog
        if args.max_games_per_season > 0:
            target_rows = catalog[: args.max_games_per_season]

        valid_count = 0
        skip_count = 0
        for idx, row in enumerate(target_rows, start=1):
            game_id = row["game_id"]
            game_date = row["game_date"]

            try:
                bundle = _fetch_one_game_bundle_cached(
                    season=season,
                    game_id=game_id,
                    game_date=game_date,
                    timeout=args.request_timeout,
                    cache_root=cache_root,
                )
            except Exception:  # noqa: BLE001
                bundle = None

            if bundle is None:
                skip_count += 1
                continue

            valid_count += 1
            manifest_rows.append(
                {
                    "season": season,
                    "game_id": bundle.game_id,
                    "game_date": bundle.game_date,
                    "away_team": bundle.away_tricode,
                    "home_team": bundle.home_tricode,
                    "final_away_score": bundle.away_score,
                    "final_home_score": bundle.home_score,
                    "num_events": len(bundle.events),
                    "num_quotes": len(bundle.quotes),
                }
            )

            game_row: Dict[str, object] = {
                "season": season,
                "game_id": bundle.game_id,
                "game_date": bundle.game_date,
                "away_team": bundle.away_tricode,
                "home_team": bundle.home_tricode,
            }

            for strategy in HIGH_RETURN_STRATEGIES:
                tester = HighReturnLabBacktester(
                    strategy_name=strategy,
                    fee_per_contract_cents=float(args.fee_per_contract),
                )
                result = tester.run(bundle.events, bundle.quotes)

                strategy_pnls[strategy].append(result.pnl)
                strategy_returns[strategy].append(result.return_pct)
                strategy_fills[strategy].append(float(result.num_fills))
                strategy_drawdown[strategy].append(result.max_drawdown)

                game_row[f"{strategy}_pnl"] = round(result.pnl, 6)
                game_row[f"{strategy}_return_pct"] = round(result.return_pct, 6)
                game_row[f"{strategy}_fills"] = result.num_fills

            per_game_rows.append(game_row)

            if (valid_count % 50) == 0:
                print(
                    f"[{season}] processed valid={valid_count} skipped={skip_count} "
                    f"of {len(target_rows)} scanned={idx}",
                    flush=True,
                )

        print(
            f"[{season}] complete: valid={valid_count}, skipped={skip_count}, scanned={len(target_rows)}",
            flush=True,
        )

    summary_rows: List[Dict[str, object]] = []
    for strategy in HIGH_RETURN_STRATEGIES:
        pnls = strategy_pnls[strategy]
        rets = strategy_returns[strategy]
        fills = strategy_fills[strategy]
        dds = strategy_drawdown[strategy]

        if not pnls:
            continue

        summary_rows.append(
            {
                "strategy": strategy,
                "games": len(pnls),
                "avg_pnl": round(sum(pnls) / len(pnls), 6),
                "pnl_min": round(min(pnls), 6),
                "pnl_max": round(max(pnls), 6),
                "pnl_spread": round(max(pnls) - min(pnls), 6),
                "avg_return_pct": round(sum(rets) / len(rets), 6),
                "avg_fills": round(sum(fills) / len(fills), 6),
                "positive_pnl_rate": round(
                    sum(1 for v in pnls if v > 0.0) / float(len(pnls)),
                    6,
                ),
                "avg_max_drawdown": round(sum(dds) / len(dds), 6),
            }
        )

    summary_rows.sort(key=lambda row: float(row["avg_return_pct"]), reverse=True)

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

    if per_game_rows:
        _write_csv(
            outdir / "lab_per_game.csv",
            list(per_game_rows[0].keys()),
            per_game_rows,
        )
    else:
        raise RuntimeError("No per-game rows were produced. Check seasons/connectivity.")

    if summary_rows:
        _write_csv(
            outdir / "lab_summary.csv",
            list(summary_rows[0].keys()),
            summary_rows,
        )
    else:
        raise RuntimeError("No strategy summary rows produced.")

    print(f"Manifest: {outdir / 'real_games_manifest.csv'}")
    print(f"Per-game: {outdir / 'lab_per_game.csv'}")
    print(f"Summary: {outdir / 'lab_summary.csv'}")
    print("Top results by avg_return_pct:")
    for row in summary_rows[:5]:
        print(
            f"  {row['strategy']}: avg_return_pct={row['avg_return_pct']}, "
            f"avg_pnl={row['avg_pnl']}, pos_rate={row['positive_pnl_rate']}, avg_fills={row['avg_fills']}"
        )


if __name__ == "__main__":
    main()
