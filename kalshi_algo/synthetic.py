"""Synthetic NBA + Kalshi replay generator used for controlled strategy experiments.

The generator intentionally encodes short-lived pricing inefficiencies so strategy logic can
be tested end-to-end before wiring to live data.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class SyntheticGame:
    """Container for one synthetic game replay."""

    nba_events: List[Dict[str, object]]
    market_quotes: List[Dict[str, object]]


def _period_and_clock(timestamp: int) -> Tuple[int, float]:
    """Convert elapsed game seconds to period and remaining clock seconds."""

    period_length = 720
    period = (timestamp // period_length) + 1
    period = min(period, 4)
    elapsed_in_period = timestamp % period_length
    return period, float(max(0, period_length - elapsed_in_period))


def _bench_count(lineup: List[str], starters: List[str]) -> int:
    """Count non-starter players currently on the floor."""

    starter_set = set(starters)
    return sum(1 for player in lineup if player not in starter_set)


def _single_sub(
    lineup: List[str],
    starters: List[str],
    bench_pool: List[str],
    rng: random.Random,
    preference: str,
) -> Tuple[List[str], int]:
    """Perform one legal substitution and return new lineup + bench-entry count."""

    new_lineup = list(lineup)
    bench_on_floor = [player for player in new_lineup if player in bench_pool]
    starters_on_floor = [player for player in new_lineup if player in starters]

    # preference="add_bench" tries to increase bench presence; "remove_bench" does opposite.
    if preference == "add_bench" and starters_on_floor:
        out_player = rng.choice(starters_on_floor)
        options = [player for player in bench_pool if player not in new_lineup]
        if options:
            in_player = rng.choice(options)
            new_lineup[new_lineup.index(out_player)] = in_player
            return new_lineup, 1

    if preference == "remove_bench" and bench_on_floor:
        out_player = rng.choice(bench_on_floor)
        options = [player for player in starters if player not in new_lineup]
        if options:
            in_player = rng.choice(options)
            new_lineup[new_lineup.index(out_player)] = in_player
            return new_lineup, 0

    # If preferred path fails, try the opposite once.
    if preference == "add_bench" and bench_on_floor:
        out_player = rng.choice(bench_on_floor)
        options = [player for player in starters if player not in new_lineup]
        if options:
            in_player = rng.choice(options)
            new_lineup[new_lineup.index(out_player)] = in_player
            return new_lineup, 0

    if preference == "remove_bench" and starters_on_floor:
        out_player = rng.choice(starters_on_floor)
        options = [player for player in bench_pool if player not in new_lineup]
        if options:
            in_player = rng.choice(options)
            new_lineup[new_lineup.index(out_player)] = in_player
            return new_lineup, 1

    return new_lineup, 0


def _multi_sub(
    lineup: List[str],
    starters: List[str],
    bench_pool: List[str],
    rng: random.Random,
    count: int,
    preference: str,
) -> Tuple[List[str], int]:
    """Apply up to `count` substitutions and return total bench entries."""

    current = list(lineup)
    bench_entries = 0
    for _ in range(count):
        current, add_flag = _single_sub(current, starters, bench_pool, rng, preference)
        bench_entries += int(add_flag)
    return current, bench_entries


def generate_synthetic_game(seed: int = 42) -> SyntheticGame:
    """Build one synthetic game with event types needed by 10 strategy variants."""

    rng = random.Random(seed)

    total_seconds = 48 * 60
    quote_step = 2

    home_starters = ["H1", "H2", "H3", "H4", "H5"]
    away_starters = ["A1", "A2", "A3", "A4", "A5"]
    home_bench = ["H6", "H7", "H8", "H9"]
    away_bench = ["A6", "A7", "A8", "A9"]

    home_star = "H1"
    away_star = "A1"

    home_lineup = list(home_starters)
    away_lineup = list(away_starters)

    home_score = 0
    away_score = 0
    possession_id = 0
    next_possession_time = 9.0

    # Price state.
    quoted_yes_mid = 50.0
    fair_yes = 50.0

    # Event state trackers for synthetic microstructure effects.
    home_star_fouls = 0
    away_star_fouls = 0

    last_score_change_ts = -999.0
    last_timeout_ts = -999.0
    last_timeout_reversal_bias = 0.0

    # Rolling possession stats for synthetic "compression" regime.
    last_possession_durations: List[float] = []

    # Substitution cluster scheduling.
    scheduled_cluster = None

    nba_events: List[Dict[str, object]] = []
    market_quotes: List[Dict[str, object]] = []

    # Opening event with complete lineups supports starter inference downstream.
    nba_events.append(
        {
            "timestamp": 0.0,
            "event_type": "period_start",
            "period": 1,
            "game_clock": 720.0,
            "home_score": home_score,
            "away_score": away_score,
            "home_lineup": home_lineup,
            "away_lineup": away_lineup,
            "metadata": {},
        }
    )

    for t in range(0, total_seconds + 1, quote_step):
        period, game_clock = _period_and_clock(t)

        # Emit period starts as explicit boundaries.
        if t in {720, 1440, 2160}:
            nba_events.append(
                {
                    "timestamp": float(t),
                    "event_type": "period_start",
                    "period": period,
                    "game_clock": game_clock,
                    "home_score": home_score,
                    "away_score": away_score,
                    "home_lineup": home_lineup,
                    "away_lineup": away_lineup,
                    "metadata": {},
                }
            )

        # Timeout events inject short reversal tendency for timeout lag strategy.
        if t > 0 and (t % 220 == 0):
            last_timeout_ts = float(t)
            # Positive means prior move was up, so we bias toward downward drift next.
            last_timeout_reversal_bias = rng.uniform(-1.0, 1.0)
            nba_events.append(
                {
                    "timestamp": float(t),
                    "event_type": "timeout",
                    "period": period,
                    "game_clock": game_clock,
                    "home_score": home_score,
                    "away_score": away_score,
                    "home_lineup": home_lineup,
                    "away_lineup": away_lineup,
                    "metadata": {},
                }
            )

        # Foul events with star tracking create foul-accumulation opportunities.
        if t > 0 and (t % 70 == 0):
            foul_team = "home" if rng.random() < 0.5 else "away"
            is_star = rng.random() < 0.55
            player = home_star if (foul_team == "home" and is_star) else away_star
            if foul_team == "home" and is_star:
                home_star_fouls += 1
                foul_total = home_star_fouls
            elif foul_team == "away" and is_star:
                away_star_fouls += 1
                foul_total = away_star_fouls
            else:
                foul_total = 1
                player = "H2" if foul_team == "home" else "A2"

            nba_events.append(
                {
                    "timestamp": float(t),
                    "event_type": "foul",
                    "period": period,
                    "game_clock": game_clock,
                    "team": foul_team,
                    "home_score": home_score,
                    "away_score": away_score,
                    "home_lineup": home_lineup,
                    "away_lineup": away_lineup,
                    "metadata": {
                        "player": player,
                        "is_star": bool(is_star),
                        "foul_total": int(foul_total),
                    },
                }
            )

        # Substitutions every ~90 seconds with occasional 2-player "shock" entries.
        if t > 0 and (t % 90 == 0):
            sub_team = "home" if rng.random() < 0.5 else "away"
            style = "shooter" if rng.random() < 0.5 else "defensive"
            shock = rng.random() < 0.35
            sub_count = 2 if shock else 1

            preference = "add_bench" if (rng.random() < 0.55) else "remove_bench"

            if sub_team == "home":
                home_lineup, bench_entries = _multi_sub(
                    home_lineup,
                    home_starters,
                    home_bench,
                    rng,
                    count=sub_count,
                    preference=preference,
                )
                away_bench_entries = 0
            else:
                away_lineup, away_bench_entries = _multi_sub(
                    away_lineup,
                    away_starters,
                    away_bench,
                    rng,
                    count=sub_count,
                    preference=preference,
                )
                bench_entries = 0

            # Cluster events: schedule another substitution shortly after this one.
            if rng.random() < 0.28:
                cluster_delay = rng.choice([10, 12, 14, 18, 20])
                scheduled_cluster = {
                    "time": t + cluster_delay,
                    "team": sub_team,
                    "style": style,
                    "preference": preference,
                }

            # Convert substitution details into a signed home impact scalar.
            signed_bench_entries = (
                float(bench_entries) - float(away_bench_entries)
            )
            style_boost = 0.7 if style == "shooter" else 0.5
            team_sign = 1.0 if sub_team == "home" else -1.0
            home_effect = (team_sign * style_boost) - (0.9 * signed_bench_entries)

            nba_events.append(
                {
                    "timestamp": float(t),
                    "event_type": "substitution",
                    "period": period,
                    "game_clock": game_clock,
                    "team": sub_team,
                    "home_score": home_score,
                    "away_score": away_score,
                    "home_lineup": home_lineup,
                    "away_lineup": away_lineup,
                    "metadata": {
                        "style": style,
                        "simultaneous_bench_entries": int(bench_entries + away_bench_entries),
                        "home_effect": float(round(home_effect, 4)),
                    },
                }
            )

        # Execute scheduled substitution cluster if due.
        if scheduled_cluster and t == scheduled_cluster["time"]:
            sub_team = str(scheduled_cluster["team"])
            style = str(scheduled_cluster["style"])
            preference = str(scheduled_cluster["preference"])

            if sub_team == "home":
                home_lineup, bench_entries = _multi_sub(
                    home_lineup,
                    home_starters,
                    home_bench,
                    rng,
                    count=1,
                    preference=preference,
                )
                away_bench_entries = 0
            else:
                away_lineup, away_bench_entries = _multi_sub(
                    away_lineup,
                    away_starters,
                    away_bench,
                    rng,
                    count=1,
                    preference=preference,
                )
                bench_entries = 0

            signed_bench_entries = (
                float(bench_entries) - float(away_bench_entries)
            )
            style_boost = 0.8 if style == "shooter" else 0.55
            team_sign = 1.0 if sub_team == "home" else -1.0
            home_effect = (team_sign * style_boost) - (0.9 * signed_bench_entries)

            nba_events.append(
                {
                    "timestamp": float(t),
                    "event_type": "substitution",
                    "period": period,
                    "game_clock": game_clock,
                    "team": sub_team,
                    "home_score": home_score,
                    "away_score": away_score,
                    "home_lineup": home_lineup,
                    "away_lineup": away_lineup,
                    "metadata": {
                        "style": style,
                        "cluster_followup": True,
                        "simultaneous_bench_entries": int(bench_entries + away_bench_entries),
                        "home_effect": float(round(home_effect, 4)),
                    },
                }
            )
            scheduled_cluster = None

        # Simulate possessions and play events.
        while float(t) >= next_possession_time:
            possession_id += 1

            home_bench_count = _bench_count(home_lineup, home_starters)
            away_bench_count = _bench_count(away_lineup, away_starters)
            bench_diff = home_bench_count - away_bench_count

            # Compression regimes emerge when pace accelerates.
            base_duration = 14.8 + (0.7 * abs(bench_diff))
            if rng.random() < 0.22:
                base_duration -= 2.4
            duration = max(6.0, min(24.0, rng.gauss(base_duration, 2.0)))
            last_possession_durations.append(duration)
            if len(last_possession_durations) > 12:
                last_possession_durations = last_possession_durations[-12:]

            # Usage concentration is stronger in clutch and occasionally in bursts.
            in_clutch = (period >= 4 and game_clock <= 300.0)
            concentrated = in_clutch or (rng.random() < 0.22)
            if concentrated:
                home_usage_player = home_star if rng.random() < 0.68 else rng.choice(home_lineup)
                away_usage_player = away_star if rng.random() < 0.68 else rng.choice(away_lineup)
            else:
                home_usage_player = rng.choice(home_lineup)
                away_usage_player = rng.choice(away_lineup)

            # Determine scoring swing with bench and foul effects.
            home_foul_penalty = 0.45 if (home_star_fouls >= 3 and period <= 2) else 0.0
            away_foul_penalty = 0.45 if (away_star_fouls >= 3 and period <= 2) else 0.0

            tilt = (
                (-0.34 * bench_diff)
                - home_foul_penalty
                + away_foul_penalty
                + rng.gauss(0.0, 0.9)
            )
            if tilt > 0.5:
                home_score += 3 if rng.random() < 0.24 else 2
                last_score_change_ts = next_possession_time
            elif tilt < -0.5:
                away_score += 3 if rng.random() < 0.24 else 2
                last_score_change_ts = next_possession_time

            play_period, play_clock = _period_and_clock(int(next_possession_time))
            nba_events.append(
                {
                    "timestamp": float(round(next_possession_time, 3)),
                    "event_type": "play",
                    "period": int(play_period),
                    "game_clock": float(play_clock),
                    "home_score": int(home_score),
                    "away_score": int(away_score),
                    "home_lineup": home_lineup,
                    "away_lineup": away_lineup,
                    "possession_id": int(possession_id),
                    "possession_duration_seconds": float(round(duration, 3)),
                    "metadata": {
                        "home_usage_player": home_usage_player,
                        "away_usage_player": away_usage_player,
                    },
                }
            )
            next_possession_time += duration

        # Fair-value model combines score + bench + foul + tactical effects.
        score_diff = home_score - away_score
        home_bench_count = _bench_count(home_lineup, home_starters)
        away_bench_count = _bench_count(away_lineup, away_starters)
        bench_diff = home_bench_count - away_bench_count

        foul_effect = 0.0
        if period <= 2 and home_star_fouls >= 3:
            foul_effect -= 2.2
        if period <= 2 and away_star_fouls >= 3:
            foul_effect += 2.2

        # Compression factor from recent possession durations.
        compression_effect = 0.0
        if len(last_possession_durations) >= 10:
            short_avg = sum(last_possession_durations[-5:]) / 5.0
            long_avg = sum(last_possession_durations[-10:]) / 10.0
            compression_effect = (long_avg - short_avg) * 0.6

        fair_yes = (
            50.0
            + (0.82 * score_diff)
            - (2.35 * bench_diff)
            + foul_effect
            + compression_effect
        )
        fair_yes = max(4.0, min(96.0, fair_yes))

        # Build quoted mid with intentional lag + occasional overreaction/noise.
        quoted_yes_mid += 0.12 * (fair_yes - quoted_yes_mid)

        # Overreaction around score-change moments.
        if (float(t) - last_score_change_ts) <= 6.0:
            quoted_yes_mid += rng.gauss(0.0, 0.9)

        # Timeout reversal tendency over first minute after timeout.
        if (float(t) - last_timeout_ts) <= 60.0:
            quoted_yes_mid += (-0.08 * last_timeout_reversal_bias)

        # Random order-flow imbalance drift with future mean reversion.
        if rng.random() < 0.04:
            quoted_yes_mid += rng.uniform(-1.3, 1.3)

        quoted_yes_mid += rng.gauss(0.0, 0.18)
        quoted_yes_mid = max(1.0, min(99.0, quoted_yes_mid))

        # Spread widens during high volatility / clutch stretches.
        spread = 2.2 + abs(rng.gauss(0.0, 1.0)) + (0.45 * abs(bench_diff))
        if len(last_possession_durations) >= 8:
            poss_short = sum(last_possession_durations[-4:]) / 4.0
            if poss_short < 13.0:
                spread += 0.7
        if period >= 4 and game_clock <= 300.0:
            spread += 0.8
        spread = max(2.0, min(8.5, spread))

        yes_bid = max(1.0, min(99.0, quoted_yes_mid - (spread / 2.0)))
        yes_ask = max(yes_bid + 0.4, min(99.5, quoted_yes_mid + (spread / 2.0)))

        market_quotes.append(
            {
                "timestamp": float(t),
                "yes_bid": float(round(yes_bid, 3)),
                "yes_ask": float(round(yes_ask, 3)),
                "last_price": float(round(quoted_yes_mid + rng.gauss(0.0, 0.08), 3)),
            }
        )

    nba_events.sort(key=lambda row: float(row["timestamp"]))
    market_quotes.sort(key=lambda row: float(row["timestamp"]))
    return SyntheticGame(nba_events=nba_events, market_quotes=market_quotes)
