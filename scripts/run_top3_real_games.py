#!/usr/bin/env python3
"""Run top-3 strategies on real historical NBA games and export exact game IDs.

Important:
- We use real NBA play-by-play game IDs and event streams from stats.nba.com.
- Since historical Kalshi orderbook history is not available in this repo, we build a
  proxy Kalshi quote stream from real event dynamics (score, foul pressure, pace, subs).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Dict, Iterable, List, Optional, Tuple

# Ensure local package imports work when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nba_api.stats.endpoints import (
    boxscoresummaryv3,
    boxscoretraditionalv3,
    leaguegamefinder,
    playbyplayv3,
)

from kalshi_algo.models import MarketQuote, NBAEvent
from kalshi_algo.strategy_sweep import IsolatedStrategyBacktester


TOP3_STRATEGIES = [
    "maker_fair_value_gap",
    "maker_bench_shock_follow",
    "maker_foul_trouble_drift",
]


@dataclass
class RealGameBundle:
    """Normalized real game payload used by strategy sweep."""

    game_id: str
    game_date: str
    home_team_id: int
    away_team_id: int
    home_tricode: str
    away_tricode: str
    home_score: int
    away_score: int
    events: List[NBAEvent]
    quotes: List[MarketQuote]


def _safe_int(value: object, default: int = 0) -> int:
    """Convert value to int with safe fallback."""

    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def _parse_clock_to_seconds_remaining(clock_text: str) -> float:
    """Parse NBA clock text like PT11M39.00S -> seconds remaining in period."""

    pattern = r"PT(?:(\d+)M)?([0-9]+(?:\.[0-9]+)?)S"
    match = re.match(pattern, str(clock_text))
    if not match:
        return 0.0
    minutes = float(match.group(1) or 0.0)
    seconds = float(match.group(2) or 0.0)
    return (minutes * 60.0) + seconds


def _period_length_seconds(period: int) -> int:
    """Return period length in seconds for regulation and overtime."""

    return 720 if period <= 4 else 300


def _elapsed_before_period(period: int) -> int:
    """Return elapsed game seconds before the current period starts."""

    if period <= 1:
        return 0
    if period <= 4:
        return (period - 1) * 720
    return (4 * 720) + ((period - 5) * 300)


def _timestamp_from_period_clock(period: int, clock_text: str) -> float:
    """Convert period+clock into elapsed game timestamp in seconds."""

    remaining = _parse_clock_to_seconds_remaining(clock_text)
    elapsed_in_period = max(0.0, _period_length_seconds(period) - remaining)
    return float(_elapsed_before_period(period)) + elapsed_in_period


def _retry_endpoint(callable_fn, retries: int = 3, sleep_seconds: float = 0.4):
    """Retry transient endpoint failures to reduce flaky fetch errors."""

    last_error = None
    for attempt in range(retries):
        try:
            return callable_fn()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(sleep_seconds * (attempt + 1))
    raise RuntimeError(f"Endpoint failed after retries: {last_error}")


def _fetch_game_catalog(season: str, request_timeout: float) -> List[Dict[str, str]]:
    """Fetch and deduplicate regular-season NBA games for one season."""

    finder = _retry_endpoint(
        lambda: leaguegamefinder.LeagueGameFinder(
            season_nullable=season,
            season_type_nullable="Regular Season",
            timeout=request_timeout,
        )
    )
    frame = finder.get_data_frames()[0]
    rows = frame.to_dict("records")

    by_game_id: Dict[str, Dict[str, str]] = {}
    for row in rows:
        game_id = str(row.get("GAME_ID", ""))
        matchup = str(row.get("MATCHUP", ""))
        # Prefer the home-team row (contains "vs.") for cleaner manifest labels.
        if game_id not in by_game_id or "vs." in matchup:
            by_game_id[game_id] = {
                "game_id": game_id,
                "game_date": str(row.get("GAME_DATE", "")),
                "matchup": matchup,
            }

    # Keep deterministic ordering before sampling.
    unique_rows = list(by_game_id.values())
    unique_rows.sort(key=lambda row: (row["game_date"], row["game_id"]))
    return unique_rows


def _star_players_by_team(game_id: str, request_timeout: float) -> Dict[int, int]:
    """Infer one star player per team using highest points in box score."""

    frame = _retry_endpoint(
        lambda: boxscoretraditionalv3.BoxScoreTraditionalV3(
            game_id=game_id,
            timeout=request_timeout,
        )
    ).get_data_frames()[0]

    stars: Dict[int, Tuple[int, int]] = {}
    for row in frame.to_dict("records"):
        team_id = _safe_int(row.get("teamId"), 0)
        person_id = _safe_int(row.get("personId"), 0)
        points = _safe_int(row.get("points"), 0)
        minutes = str(row.get("minutes", "")).strip()
        # Ignore players with no minutes logged.
        if team_id <= 0 or person_id <= 0 or minutes == "":
            continue
        if team_id not in stars or points > stars[team_id][1]:
            stars[team_id] = (person_id, points)

    return {team_id: person_points[0] for team_id, person_points in stars.items()}


def _normalize_events_from_pbp(
    game_id: str,
    home_team_id: int,
    away_team_id: int,
    home_tricode: str,
    away_tricode: str,
    home_star_id: int,
    away_star_id: int,
    request_timeout: float,
) -> List[NBAEvent]:
    """Normalize real play-by-play rows into project NBAEvent format."""

    pbp = _retry_endpoint(
        lambda: playbyplayv3.PlayByPlayV3(game_id=game_id, timeout=request_timeout)
    ).get_data_frames()[0]
    rows = pbp.to_dict("records")

    # Keep events ordered by action sequence.
    rows.sort(key=lambda row: _safe_int(row.get("actionNumber"), 0))

    events: List[NBAEvent] = []
    last_home_score = 0
    last_away_score = 0

    # Track star foul totals for metadata.
    home_star_fouls = 0
    away_star_fouls = 0

    # Proxy possession boundaries from major possession-ending actions.
    last_possession_end_ts: Optional[float] = None
    possession_id = 0

    for row in rows:
        period = _safe_int(row.get("period"), 0)
        if period <= 0:
            continue

        timestamp = _timestamp_from_period_clock(period, str(row.get("clock", "PT12M00.00S")))
        action_type = str(row.get("actionType", "") or "")
        subtype = str(row.get("subType", "") or "")
        description = str(row.get("description", "") or "")
        action_text = f"{action_type} {subtype} {description}".lower()

        row_home_score = str(row.get("scoreHome", "")).strip()
        row_away_score = str(row.get("scoreAway", "")).strip()
        if row_home_score != "":
            last_home_score = _safe_int(row_home_score, last_home_score)
        if row_away_score != "":
            last_away_score = _safe_int(row_away_score, last_away_score)

        team_id = _safe_int(row.get("teamId"), 0)
        if team_id == home_team_id:
            team = "home"
        elif team_id == away_team_id:
            team = "away"
        else:
            team = None

        # Map raw action classes to normalized event categories used by strategy logic.
        event_type = "play"
        if action_type.lower() == "period" and "start" in action_text:
            event_type = "period_start"
        elif action_type.lower() == "period" and "end" in action_text:
            event_type = "period_end"
        elif "substitution" in action_text:
            event_type = "substitution"
        elif "timeout" in action_text:
            event_type = "timeout"
        elif "foul" in action_text:
            event_type = "foul"

        metadata: Dict[str, object] = {
            "raw_action_type": action_type,
            "raw_subtype": subtype,
            "raw_description": description,
        }

        player_name = str(row.get("playerName", "") or "").strip()
        if player_name:
            if team == "home":
                metadata["home_usage_player"] = player_name
            elif team == "away":
                metadata["away_usage_player"] = player_name

        if event_type == "foul":
            person_id = _safe_int(row.get("personId"), 0)
            is_star_home = team == "home" and person_id == home_star_id and home_star_id > 0
            is_star_away = team == "away" and person_id == away_star_id and away_star_id > 0
            is_star = bool(is_star_home or is_star_away)

            if is_star_home:
                home_star_fouls += 1
                foul_total = home_star_fouls
            elif is_star_away:
                away_star_fouls += 1
                foul_total = away_star_fouls
            else:
                foul_total = 1

            metadata["is_star"] = is_star
            metadata["foul_total"] = foul_total
            metadata["person_id"] = person_id

        possession_duration_seconds = None
        current_possession_id = None

        # Proxy possession-end actions to produce rolling pace features.
        is_possession_end = (
            action_type.lower() in {"made shot", "turnover"}
            or "defensive rebound" in action_text
        )
        if is_possession_end:
            possession_id += 1
            current_possession_id = possession_id
            if last_possession_end_ts is not None and timestamp > last_possession_end_ts:
                duration = timestamp - last_possession_end_ts
                if 4.0 <= duration <= 35.0:
                    possession_duration_seconds = duration
            last_possession_end_ts = timestamp

        event = NBAEvent(
            timestamp=timestamp,
            event_type=event_type,
            period=period,
            game_clock=_parse_clock_to_seconds_remaining(str(row.get("clock", "PT12M00.00S"))),
            home_score=last_home_score,
            away_score=last_away_score,
            team=team,
            # Real lineups are not directly available in this endpoint; bench logic uses
            # substitution metadata proxies below instead.
            home_lineup=[],
            away_lineup=[],
            possession_id=current_possession_id,
            possession_duration_seconds=possession_duration_seconds,
            metadata=metadata,
        )
        events.append(event)

    # Annotate substitution clusters and directional shock proxy used by bench-shock strategy.
    substitution_indices = [
        index for index, event in enumerate(events) if event.event_type == "substitution"
    ]
    for index in substitution_indices:
        base = events[index]
        cluster_count = 0
        for other_index in substitution_indices:
            other = events[other_index]
            if other.team != base.team:
                continue
            if abs(other.timestamp - base.timestamp) <= 18.0:
                cluster_count += 1

        cluster_count = max(1, cluster_count)
        team_sign = 1.0 if base.team == "home" else -1.0 if base.team == "away" else 0.0
        home_effect = team_sign * (0.32 + (0.22 * min(cluster_count, 3)))

        enriched = dict(base.metadata)
        enriched["simultaneous_bench_entries"] = cluster_count
        enriched["home_effect"] = home_effect
        enriched["style"] = "shooter" if cluster_count >= 2 else "defensive"

        events[index] = NBAEvent(
            timestamp=base.timestamp,
            event_type=base.event_type,
            period=base.period,
            game_clock=base.game_clock,
            home_score=base.home_score,
            away_score=base.away_score,
            team=base.team,
            home_lineup=base.home_lineup,
            away_lineup=base.away_lineup,
            possession_id=base.possession_id,
            possession_duration_seconds=base.possession_duration_seconds,
            metadata=enriched,
        )

    # Drop obviously broken entries and keep stable ordering.
    filtered = [event for event in events if event.period > 0]
    filtered.sort(key=lambda event: event.timestamp)
    return filtered


def _build_proxy_quotes(events: List[NBAEvent], game_id: str) -> List[MarketQuote]:
    """Build proxy Kalshi quote stream tied to real game event dynamics.

    This is a practical bridge until real historical Kalshi L2/L1 archives are available.
    """

    if not events:
        return []

    rng = random.Random(sum(ord(ch) for ch in game_id) + 991)

    game_end = int(max(event.timestamp for event in events))
    if game_end <= 0:
        game_end = 48 * 60

    event_index = 0
    current_score_diff = 0.0
    bench_shock_state = 0.0
    home_star_fouls = 0
    away_star_fouls = 0

    possession_durations: List[float] = []
    last_event_ts = -999.0

    quoted_yes_mid = 50.0
    quotes: List[MarketQuote] = []

    for timestamp in range(0, game_end + 1, 2):
        while event_index < len(events) and events[event_index].timestamp <= float(timestamp):
            event = events[event_index]
            current_score_diff = float(event.home_score - event.away_score)
            last_event_ts = event.timestamp

            if event.event_type == "substitution":
                bench_shock_state += float(event.metadata.get("home_effect", 0.0))

            if event.event_type == "foul":
                if event.team == "home" and bool(event.metadata.get("is_star", False)):
                    home_star_fouls = max(home_star_fouls, _safe_int(event.metadata.get("foul_total"), 0))
                if event.team == "away" and bool(event.metadata.get("is_star", False)):
                    away_star_fouls = max(away_star_fouls, _safe_int(event.metadata.get("foul_total"), 0))

            if event.possession_duration_seconds is not None:
                possession_durations.append(float(event.possession_duration_seconds))
                if len(possession_durations) > 12:
                    possession_durations = possession_durations[-12:]

            event_index += 1

        # Shock effects fade over time if no new substitution updates arrive.
        bench_shock_state *= 0.93

        foul_effect = 0.0
        if home_star_fouls >= 3:
            foul_effect -= 2.0
        if away_star_fouls >= 3:
            foul_effect += 2.0

        pace_effect = 0.0
        if len(possession_durations) >= 8:
            short_avg = sum(possession_durations[-4:]) / 4.0
            long_avg = sum(possession_durations[-8:]) / 8.0
            pace_effect = (long_avg - short_avg) * 0.55

        fair_yes = (
            50.0
            + (0.88 * current_score_diff)
            - (1.55 * bench_shock_state)
            + foul_effect
            + pace_effect
        )
        fair_yes = max(2.0, min(98.0, fair_yes))

        # Quote mid follows fair value with lag + micro-noise to create repricing dynamics.
        quoted_yes_mid += 0.14 * (fair_yes - quoted_yes_mid)
        quoted_yes_mid += rng.gauss(0.0, 0.16)
        quoted_yes_mid = max(1.0, min(99.0, quoted_yes_mid))

        # Spread widens around event bursts and rapid pace shifts.
        spread = 2.1 + abs(rng.gauss(0.0, 0.65))
        spread += min(2.2, abs(fair_yes - quoted_yes_mid) * 0.5)
        if (timestamp - last_event_ts) <= 8.0:
            spread += 0.55
        if len(possession_durations) >= 4:
            recent_poss = sum(possession_durations[-4:]) / 4.0
            if recent_poss < 12.5:
                spread += 0.45
        spread = max(1.8, min(8.2, spread))

        yes_bid = max(1.0, min(99.0, quoted_yes_mid - (spread / 2.0)))
        yes_ask = max(yes_bid + 0.35, min(99.5, quoted_yes_mid + (spread / 2.0)))

        quotes.append(
            MarketQuote(
                timestamp=float(timestamp),
                yes_bid=float(round(yes_bid, 3)),
                yes_ask=float(round(yes_ask, 3)),
                last_price=float(round(quoted_yes_mid + rng.gauss(0.0, 0.07), 3)),
            )
        )

    return quotes


def _fetch_one_game_bundle(
    game_id: str,
    game_date: str,
    request_timeout: float,
) -> Optional[RealGameBundle]:
    """Fetch one real game and convert to normalized bundle; returns None on skip."""

    summary_frames = _retry_endpoint(
        lambda: boxscoresummaryv3.BoxScoreSummaryV3(
            game_id=game_id,
            timeout=request_timeout,
        )
    ).get_data_frames()

    summary = summary_frames[0].to_dict("records")[0]
    # Only finalized games for stable historical replay.
    if _safe_int(summary.get("gameStatus"), 0) != 3:
        return None

    home_team_id = _safe_int(summary.get("homeTeamId"), 0)
    away_team_id = _safe_int(summary.get("awayTeamId"), 0)

    line_score = summary_frames[4].to_dict("records")
    team_map = {row["teamId"]: row for row in line_score}

    home_row = team_map.get(home_team_id, {})
    away_row = team_map.get(away_team_id, {})

    home_tricode = str(home_row.get("teamTricode", "HOME"))
    away_tricode = str(away_row.get("teamTricode", "AWAY"))

    home_score = _safe_int(home_row.get("score"), 0)
    away_score = _safe_int(away_row.get("score"), 0)

    stars = _star_players_by_team(game_id, request_timeout=request_timeout)
    home_star_id = _safe_int(stars.get(home_team_id), 0)
    away_star_id = _safe_int(stars.get(away_team_id), 0)

    events = _normalize_events_from_pbp(
        game_id=game_id,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        home_tricode=home_tricode,
        away_tricode=away_tricode,
        home_star_id=home_star_id,
        away_star_id=away_star_id,
        request_timeout=request_timeout,
    )
    if len(events) < 80:
        return None

    quotes = _build_proxy_quotes(events, game_id=game_id)
    if len(quotes) < 200:
        return None

    return RealGameBundle(
        game_id=game_id,
        game_date=game_date,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        home_tricode=home_tricode,
        away_tricode=away_tricode,
        home_score=home_score,
        away_score=away_score,
        events=events,
        quotes=quotes,
    )


def _write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, object]]) -> None:
    """Generic CSV writer."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description="Run top-3 strategy backtests on real historical NBA game IDs.",
    )
    parser.add_argument("--season", default="2024-25", help="NBA season string, e.g. 2024-25")
    parser.add_argument("--games", type=int, default=100, help="Number of real games to run")
    parser.add_argument("--sample-seed", type=int, default=5100, help="Sampling seed")
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=20.0,
        help="Timeout (seconds) per NBA API request.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/real_top3_100games",
        help="Output directory for manifest and strategy summaries",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    catalog = _fetch_game_catalog(
        season=args.season,
        request_timeout=args.request_timeout,
    )
    if not catalog:
        raise RuntimeError(f"No games returned for season={args.season}")

    rng = random.Random(args.sample_seed)
    rng.shuffle(catalog)

    bundles: List[RealGameBundle] = []
    skips = 0
    for row in catalog:
        if len(bundles) >= args.games:
            break
        game_id = row["game_id"]
        game_date = row["game_date"]

        try:
            bundle = _fetch_one_game_bundle(
                game_id=game_id,
                game_date=game_date,
                request_timeout=args.request_timeout,
            )
        except Exception:  # noqa: BLE001
            bundle = None

        if bundle is None:
            skips += 1
            continue

        bundles.append(bundle)
        if len(bundles) % 10 == 0:
            print(
                f"Fetched {len(bundles)}/{args.games} games so far (skipped {skips})",
                flush=True,
            )
        # Small pause to reduce endpoint burst pressure.
        time.sleep(0.08)

    if len(bundles) < args.games:
        raise RuntimeError(
            f"Only collected {len(bundles)} valid games (target={args.games}). "
            f"Try a different season or smaller --games."
        )

    manifest_rows: List[Dict[str, object]] = []
    per_game_rows: List[Dict[str, object]] = []

    strategy_pnls: Dict[str, List[float]] = {name: [] for name in TOP3_STRATEGIES}
    strategy_returns: Dict[str, List[float]] = {name: [] for name in TOP3_STRATEGIES}
    strategy_fills: Dict[str, List[float]] = {name: [] for name in TOP3_STRATEGIES}

    for bundle in bundles:
        manifest_rows.append(
            {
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

        game_result_row: Dict[str, object] = {
            "game_id": bundle.game_id,
            "game_date": bundle.game_date,
            "away_team": bundle.away_tricode,
            "home_team": bundle.home_tricode,
        }

        for strategy in TOP3_STRATEGIES:
            tester = IsolatedStrategyBacktester(
                strategy_name=strategy,
                order_profile="conservative",
            )
            result = tester.run(bundle.events, bundle.quotes)

            strategy_pnls[strategy].append(result.pnl)
            strategy_returns[strategy].append(result.return_pct)
            strategy_fills[strategy].append(float(result.num_fills))

            game_result_row[f"{strategy}_pnl"] = round(result.pnl, 6)
            game_result_row[f"{strategy}_return_pct"] = round(result.return_pct, 6)
            game_result_row[f"{strategy}_fills"] = result.num_fills

        per_game_rows.append(game_result_row)

    summary_rows: List[Dict[str, object]] = []
    for strategy in TOP3_STRATEGIES:
        pnls = strategy_pnls[strategy]
        returns = strategy_returns[strategy]
        fills = strategy_fills[strategy]

        summary_rows.append(
            {
                "strategy": strategy,
                "games": len(pnls),
                "avg_pnl": round(statistics.mean(pnls), 6),
                "pnl_min": round(min(pnls), 6),
                "pnl_max": round(max(pnls), 6),
                "pnl_spread": round(max(pnls) - min(pnls), 6),
                "avg_return_pct": round(statistics.mean(returns), 6),
                "avg_fills": round(statistics.mean(fills), 6),
                "positive_pnl_rate": round(
                    sum(1 for value in pnls if value > 0.0) / float(len(pnls)),
                    6,
                ),
            }
        )

    _write_csv(
        outdir / "real_games_manifest.csv",
        [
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
        outdir / "top3_real_per_game.csv",
        list(per_game_rows[0].keys()),
        per_game_rows,
    )
    _write_csv(
        outdir / "top3_real_summary.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )

    print(
        f"Collected {len(bundles)} real games for season {args.season} "
        f"(skipped {skips} candidates)."
    )
    print(f"Manifest: {outdir / 'real_games_manifest.csv'}")
    print(f"Per-game: {outdir / 'top3_real_per_game.csv'}")
    print(f"Summary: {outdir / 'top3_real_summary.csv'}")
    for row in summary_rows:
        print(
            f"{row['strategy']}: avg_pnl={row['avg_pnl']}, "
            f"pos_rate={row['positive_pnl_rate']}, avg_fills={row['avg_fills']}"
        )


if __name__ == "__main__":
    main()
