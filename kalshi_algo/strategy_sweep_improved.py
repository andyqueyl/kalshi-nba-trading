"""Improved strategy sweep module with fee-aware accounting and tighter signal gating.

This module intentionally lives beside ``strategy_sweep.py`` so we can evaluate the
upgraded logic without changing the currently validated pipelines.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from statistics import mean, pstdev
import random
from typing import Deque, Dict, List, Optional, Tuple

from kalshi_algo.execution import SimulatedExecutor
from kalshi_algo.features import FeatureEngine
from kalshi_algo.models import (
    ExecutionConfig,
    FeatureConfig,
    FeatureSnapshot,
    MarketQuote,
    NBAEvent,
    TradeDecision,
)


# Fees are represented in CENTS in this codebase because prices and cash are cents.
# User-provided values were in dollars ($0.07 taker / $0.03 maker), so we convert:
# $0.07 -> 7.0 cents, $0.03 -> 3.0 cents.
KALSHI_TAKER_FEE_CENTS = 7.0
KALSHI_MAKER_FEE_CENTS = 3.0
KALSHI_TAKER_ROUND_TRIP_CENTS = 2.0 * KALSHI_TAKER_FEE_CENTS
KALSHI_MAKER_ROUND_TRIP_CENTS = 2.0 * KALSHI_MAKER_FEE_CENTS


STRATEGIES: List[str] = [
    "stint_shock_indicator",
    "possession_compression_spike",
    "market_overreaction_filter",
    "timeout_lag_arbitrage",
    "substitution_clustering_momentum",
    "foul_accumulation_pressure",
    "spread_widening_exploit",
    "price_score_divergence_velocity",
    "bench_net_rating_drift",
    "clutch_isolation_spike",
    "maker_fair_value_gap",
    "maker_bench_shock_follow",
    "maker_foul_trouble_drift",
    "maker_timeout_reversion",
    "maker_spread_dislocation_reversion",
    "maker_fair_value_gap_strict",
    "maker_shock_fair_confluence",
    "maker_foul_timeout_confluence",
]


@dataclass
class SweepRunResult:
    """Per-game result for one strategy replay."""

    strategy: str
    seed: int
    # Gross pnl/return adds estimated fees back for diagnostics.
    pnl: float
    return_pct: float
    # Net pnl/return is true tradable output and should drive ranking.
    pnl_after_fees: float
    return_pct_after_fees: float
    num_fills: int
    total_fees_paid: float
    max_drawdown: float


@dataclass
class SweepSummaryRow:
    """Aggregated summary row for one strategy."""

    strategy: str
    games: int
    avg_pnl: float
    avg_pnl_after_fees: float
    pnl_std: float
    pnl_min: float
    pnl_max: float
    pnl_spread: float
    avg_return_pct: float
    avg_return_after_fees: float
    return_std: float
    return_min: float
    return_max: float
    return_spread: float
    avg_fills: float
    avg_fees_paid: float
    fee_breakeven_fills: float
    positive_pnl_rate: float
    positive_pnl_rate_after_fees: float
    avg_max_drawdown: float


def _max_drawdown(values: List[float]) -> float:
    """Compute max drawdown from a mark-to-market equity trace."""

    if not values:
        return 0.0
    peak = values[0]
    worst = 0.0
    for value in values:
        peak = max(peak, value)
        worst = min(worst, value - peak)
    return worst


def _safe_sign(value: float) -> float:
    """Map any number to a directional sign in {-1, 0, 1}."""

    if value > 0:
        return 1.0
    if value < 0:
        return -1.0
    return 0.0


def _clock_urgency(timestamp_sec: float, total_sec: float = 2880.0) -> float:
    """Map elapsed game time to urgency in [0,1] with late-game acceleration."""

    elapsed_frac = min(1.0, max(0.0, timestamp_sec / total_sec))
    return elapsed_frac ** 1.6


class VolatilityRegime:
    """Track short-horizon realised volatility of YES mids for gating rules."""

    def __init__(self, window: int = 30):
        # Deque stores recent mids for cheap rolling-vol computation.
        self._prices: Deque[float] = deque(maxlen=window)

    def update(self, mid: float) -> None:
        """Append one latest mid price."""

        self._prices.append(mid)

    @property
    def realised_vol(self) -> float:
        """Use stddev of recent mids as a lightweight realised-vol proxy."""

        if len(self._prices) < 4:
            return 0.0
        vals = list(self._prices)
        avg = mean(vals)
        return (sum((v - avg) ** 2 for v in vals) / len(vals)) ** 0.5

    def is_high_vol(self, threshold: float = 2.8) -> bool:
        """Return True when short-run market noise exceeds a threshold."""

        return self.realised_vol > threshold


class ImprovedIsolatedStrategyBacktester:
    """Replay simulator with fee-aware accounting and improved entry quality."""

    def __init__(
        self,
        strategy_name: str,
        initial_cash: float = 10000.0,
        order_profile: str = "conservative",
    ):
        if strategy_name not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy_name}")
        if order_profile not in {"aggressive", "conservative"}:
            raise ValueError(f"Unknown order_profile: {order_profile}")

        self.strategy_name = strategy_name
        self.initial_cash = initial_cash
        self.order_profile = order_profile
        self.rng = random.Random(
            # Keep deterministic RNG per strategy/profile for reproducible fills.
            sum(ord(ch) for ch in strategy_name)
            + (0 if order_profile == "aggressive" else 1000)
        )

        self.feature_engine = FeatureEngine(
            FeatureConfig(possession_window=10, bench_stint_window=10)
        )

        # Maker strategies in conservative profile use maker fee; everything else taker.
        fee_per_contract = (
            KALSHI_MAKER_FEE_CENTS
            if (order_profile == "conservative" and strategy_name.startswith("maker_"))
            else KALSHI_TAKER_FEE_CENTS
        )
        self.executor = SimulatedExecutor(
            ExecutionConfig(slippage_cents=0.05, fee_per_contract=fee_per_contract),
            initial_cash=initial_cash,
        )
        self._fee_per_contract = fee_per_contract

        # Explicit fee ledger for diagnostics and gross-vs-net reporting.
        self._total_fees_paid = 0.0

        # Rolling quote trackers used by many edge functions.
        self.recent_mid: Deque[Tuple[float, float]] = deque(maxlen=180)
        self.recent_spread: Deque[Tuple[float, float]] = deque(maxlen=180)
        self.recent_score_diff: Deque[Tuple[float, float]] = deque(maxlen=180)
        self.recent_usage_home: Deque[str] = deque(maxlen=12)
        self.recent_usage_away: Deque[str] = deque(maxlen=12)

        # Volatility regime gate.
        self.vol_regime = VolatilityRegime(window=40)

        # Event-driven state for decaying shock edges.
        self.active_edge = 0.0
        self.active_until = -1.0
        self.active_edge_confirming_signals = 0

        # Auxiliary state for fair-value and event interpretation.
        self.last_possession_avg: Optional[float] = None
        self.last_score_diff: Optional[float] = None
        self.last_score_mid: Optional[float] = None
        self.home_star_fouls = 0
        self.away_star_fouls = 0
        self.proxy_bench_shock = 0.0
        self.proxy_last_quote_ts: Optional[float] = None
        self.proxy_possession_durations: Deque[float] = deque(maxlen=12)
        self.last_substitution_ts = -999.0
        self.last_timeout_ts = -999.0
        self.sub_history: Deque[Tuple[float, str, str]] = deque(maxlen=8)

        # Trade lifecycle state.
        self.last_trade_ts = -999.0
        self.entry_ts_yes: Optional[float] = None
        self.entry_ts_no: Optional[float] = None
        self.num_entries = 0

        # Market reprice velocity used by adverse-selection guard.
        self._last_reprice_ts = -999.0
        self._last_reprice_vel = 0.0

        self.latest_quote: Optional[MarketQuote] = None
        self.latest_snapshot: Optional[FeatureSnapshot] = None
        self.fills = []
        self.equity_values: List[float] = []

        # Track "current time" for clock-urgency calculations in fair value.
        self._current_ts = 0.0

    def _prune(self, now: float) -> None:
        """Prune all trailing windows to a fixed history horizon."""

        while self.recent_mid and (now - self.recent_mid[0][0]) > 120.0:
            self.recent_mid.popleft()
        while self.recent_spread and (now - self.recent_spread[0][0]) > 120.0:
            self.recent_spread.popleft()
        while self.recent_score_diff and (now - self.recent_score_diff[0][0]) > 120.0:
            self.recent_score_diff.popleft()

    def _delta_over_window(self, series: Deque[Tuple[float, float]], seconds: float) -> float:
        """Compute trailing-window delta for one time series."""

        if not series:
            return 0.0
        latest_t, latest_v = series[-1]
        earliest_v = latest_v
        for ts, value in reversed(series):
            if latest_t - ts <= seconds:
                earliest_v = value
            else:
                break
        return latest_v - earliest_v

    def _score_unchanged(self, seconds: float) -> bool:
        """Check if score differential stayed constant in a trailing window."""

        if len(self.recent_score_diff) < 2:
            return False
        latest_t, latest_val = self.recent_score_diff[-1]
        for ts, value in reversed(self.recent_score_diff):
            if latest_t - ts <= seconds and abs(value - latest_val) > 1e-9:
                return False
            if latest_t - ts > seconds:
                break
        return True

    def _usage_concentration(self) -> float:
        """Simple concentration ratio of recent usage-player ids."""

        usage = list(self.recent_usage_home) + list(self.recent_usage_away)
        if not usage:
            return 0.0
        counts = Counter(usage)
        top = max(counts.values())
        return float(top) / float(len(usage))

    def _update_proxy_state_on_quote(self, now: float) -> None:
        """Decay proxy bench-shock state as quote time advances."""

        if self.proxy_last_quote_ts is None:
            self.proxy_last_quote_ts = now
            return

        elapsed = max(0.0, now - self.proxy_last_quote_ts)
        steps = max(0, int(round(elapsed / 2.0)))
        if steps > 0:
            self.proxy_bench_shock *= 0.93 ** steps
        self.proxy_last_quote_ts = now

    def _estimated_fair_yes(self, snapshot: FeatureSnapshot) -> float:
        """Richer fair-value model with urgency, pace, and lead stability effects."""

        score_diff = self.recent_score_diff[-1][1] if self.recent_score_diff else 0.0
        urgency = _clock_urgency(self._current_ts)

        # Score impact rises later because there is less time for mean reversion.
        score_weight = 0.88 + (0.55 * urgency)

        foul_adjust = 0.0
        if self.home_star_fouls >= 3:
            foul_adjust -= 2.0 * (1.0 - (0.4 * urgency))
        if self.away_star_fouls >= 3:
            foul_adjust += 2.0 * (1.0 - (0.4 * urgency))

        # Pace adjustment is damped late because clock dominates late-game pricing.
        pace_adjust = 0.0
        if len(self.proxy_possession_durations) >= 8:
            short_avg = sum(list(self.proxy_possession_durations)[-4:]) / 4.0
            long_avg = sum(list(self.proxy_possession_durations)[-8:]) / 8.0
            raw_pace = (long_avg - short_avg) * 0.55
            pace_adjust = raw_pace * (1.0 - (0.6 * urgency))

        # Stable medium/large leads get a modest directional confidence bonus.
        stability_bonus = 0.0
        if self._score_unchanged(45.0) and abs(score_diff) >= 5.0:
            stability_bonus = _safe_sign(score_diff) * min(1.2, abs(score_diff) * 0.08)

        estimated_fair = (
            50.0
            + (score_weight * score_diff)
            - (1.55 * self.proxy_bench_shock)
            + foul_adjust
            + pace_adjust
            + stability_bonus
        )

        # Clamp tighter near the end to avoid unrealistic near-resolution overshoots.
        if urgency > 0.85:
            return max(2.0, min(98.0, estimated_fair))
        return max(1.0, min(99.0, estimated_fair))

    def _is_adverse_selection(self, edge: float) -> bool:
        """Avoid entering when market is already repricing in our target direction."""

        recent_vel = self._delta_over_window(self.recent_mid, 8.0)
        if _safe_sign(recent_vel) == _safe_sign(edge) and abs(recent_vel) > 0.5:
            return True
        return False

    def _compute_edge(self, now: float) -> float:
        """Compute strategy-specific directional edge at current time."""

        quote = self.latest_quote
        snapshot = self.latest_snapshot
        if quote is None or snapshot is None:
            return 0.0

        # In very high volatility, only allow strategies designed for that regime.
        if self.vol_regime.is_high_vol(threshold=3.2):
            if self.strategy_name not in {
                "spread_widening_exploit",
                "maker_spread_dislocation_reversion",
                "market_overreaction_filter",
            }:
                return 0.0

        if self.strategy_name == "stint_shock_indicator":
            if now <= self.active_until:
                decay = max(0.0, (self.active_until - now) / 60.0)
                return self.active_edge * decay
            return 0.0

        if self.strategy_name == "possession_compression_spike":
            if self.last_possession_avg is None:
                return 0.0
            compression = self.last_possession_avg - snapshot.possession_rolling_avg
            move_20 = self._delta_over_window(self.recent_mid, 20.0)
            if compression > 0.6 and abs(move_20) >= 0.35:
                return -_safe_sign(move_20) * min(2.0, compression * 1.6)
            return 0.0

        if self.strategy_name == "market_overreaction_filter":
            if now <= self.active_until:
                decay = max(0.0, (self.active_until - now) / 45.0)
                return self.active_edge * decay
            return 0.0

        if self.strategy_name == "timeout_lag_arbitrage":
            if now <= self.active_until:
                decay = max(0.0, (self.active_until - now) / 60.0)
                return self.active_edge * decay
            return 0.0

        if self.strategy_name == "substitution_clustering_momentum":
            if now <= self.active_until:
                decay = max(0.0, (self.active_until - now) / 40.0)
                return self.active_edge * decay
            return 0.0

        if self.strategy_name == "foul_accumulation_pressure":
            if now <= self.active_until:
                decay = max(0.0, (self.active_until - now) / 120.0)
                return self.active_edge * decay
            return 0.0

        if self.strategy_name == "spread_widening_exploit":
            spreads = [value for _, value in self.recent_spread]
            if len(spreads) < 12:
                return 0.0
            median_spread = sorted(spreads)[len(spreads) // 2]
            if median_spread <= 0.0:
                return 0.0
            widening = quote.spread / median_spread
            velocity = self._delta_over_window(self.recent_mid, 14.0)
            if widening > 1.7 and abs(velocity) > 0.45:
                return -_safe_sign(velocity) * min(2.0, (widening - 1.0) * 1.6)
            return 0.0

        if self.strategy_name == "price_score_divergence_velocity":
            if not self._score_unchanged(30.0):
                return 0.0
            velocity = self._delta_over_window(self.recent_mid, 30.0)
            if abs(velocity) >= 0.8:
                return -_safe_sign(velocity) * min(2.6, abs(velocity) / 0.6)
            return 0.0

        if self.strategy_name == "bench_net_rating_drift":
            edge = snapshot.bench_beta * float(snapshot.current_bench_diff) * abs(snapshot.bench_corr)
            return float(edge)

        if self.strategy_name == "clutch_isolation_spike":
            in_clutch = snapshot.timestamp >= (48 * 60 - 300)
            if not in_clutch:
                return 0.0
            concentration = self._usage_concentration()
            velocity = self._delta_over_window(self.recent_mid, 12.0)
            if concentration > 0.30 and abs(velocity) > 0.35:
                return -_safe_sign(velocity) * min(2.0, (concentration - 0.30) * 6.5)
            return 0.0

        if self.strategy_name == "maker_fair_value_gap":
            estimated_fair = self._estimated_fair_yes(snapshot)
            fair_gap = estimated_fair - quote.yes_mid
            # Require a minimum expected edge that can realistically beat fees.
            if abs(fair_gap) < 1.5:
                return 0.0
            return max(-3.5, min(3.5, fair_gap / 1.25))

        if self.strategy_name == "maker_bench_shock_follow":
            if now <= self.active_until:
                decay = max(0.0, (self.active_until - now) / 80.0)
                return self.active_edge * decay
            return 0.0

        if self.strategy_name == "maker_foul_trouble_drift":
            if now <= self.active_until:
                decay = max(0.0, (self.active_until - now) / 180.0)
                return self.active_edge * decay
            return 0.0

        if self.strategy_name == "maker_timeout_reversion":
            if now <= self.active_until:
                decay = max(0.0, (self.active_until - now) / 75.0)
                return self.active_edge * decay
            return 0.0

        if self.strategy_name == "maker_spread_dislocation_reversion":
            spreads = [value for _, value in self.recent_spread]
            if len(spreads) < 14:
                return 0.0
            median_spread = sorted(spreads)[len(spreads) // 2]
            if median_spread <= 0.0:
                return 0.0
            widening = quote.spread / median_spread
            velocity = self._delta_over_window(self.recent_mid, 20.0)
            if widening > 1.6 and self._score_unchanged(20.0) and abs(velocity) >= 0.65:
                return -_safe_sign(velocity) * min(2.6, (widening - 1.0) * 2.1)
            return 0.0

        if self.strategy_name == "maker_fair_value_gap_strict":
            estimated_fair = self._estimated_fair_yes(snapshot)
            fair_gap = estimated_fair - quote.yes_mid
            required_gap = max(2.4, quote.spread * 1.1)
            if abs(fair_gap) < required_gap:
                return 0.0
            return max(-4.0, min(4.0, fair_gap / 1.1))

        if self.strategy_name == "maker_shock_fair_confluence":
            if now > self.active_until:
                return 0.0
            # Require two independent confirmations to reduce false positives.
            if self.active_edge_confirming_signals < 2:
                return 0.0
            decay = max(0.0, (self.active_until - now) / 90.0)
            estimated_fair = self._estimated_fair_yes(snapshot)
            fair_gap = estimated_fair - quote.yes_mid
            if _safe_sign(fair_gap) != _safe_sign(self.active_edge):
                return 0.0
            if abs(fair_gap) < max(2.0, quote.spread * 1.0):
                return 0.0
            return self.active_edge * decay * min(1.3, abs(fair_gap) / 2.1)

        if self.strategy_name == "maker_foul_timeout_confluence":
            if now > self.active_until:
                return 0.0
            decay = max(0.0, (self.active_until - now) / 180.0)
            estimated_fair = self._estimated_fair_yes(snapshot)
            fair_gap = estimated_fair - quote.yes_mid
            if _safe_sign(fair_gap) != _safe_sign(self.active_edge):
                return 0.0
            if abs(fair_gap) < max(1.5, quote.spread * 0.8):
                return 0.0
            return self.active_edge * decay * min(1.1, abs(fair_gap) / 2.2)

        return 0.0

    def _position_size(self, edge: float, now: float) -> int:
        """Dynamic sizing from 1..3 contracts with late-game risk cap."""

        urgency = _clock_urgency(now)
        # Final ~2 minutes: hard cap at one contract to avoid terminal gamma spikes.
        if urgency > 0.94:
            return 1

        abs_edge = abs(edge)
        if self.order_profile == "aggressive":
            if abs_edge >= 3.0:
                return 3
            if abs_edge >= 2.0:
                return 2
            return 1

        # Conservative profile keeps max size lower.
        if abs_edge >= 3.5:
            return 2
        return 1

    def _update_event_driven_state(self, event: NBAEvent) -> None:
        """Update event-conditioned state used by strategy edge computation."""

        metadata = event.metadata or {}
        score_diff = float(event.home_score - event.away_score)
        self.recent_score_diff.append((event.timestamp, score_diff))

        if event.event_type == "play":
            home_usage = metadata.get("home_usage_player")
            away_usage = metadata.get("away_usage_player")
            if isinstance(home_usage, str) and home_usage:
                self.recent_usage_home.append(home_usage)
            if isinstance(away_usage, str) and away_usage:
                self.recent_usage_away.append(away_usage)

        if self.strategy_name == "stint_shock_indicator" and event.event_type == "substitution":
            bench_entries = int(metadata.get("simultaneous_bench_entries", 0))
            if bench_entries >= 2:
                self.active_edge = float(metadata.get("home_effect", 0.0))
                self.active_until = event.timestamp + 60.0

        if self.strategy_name == "maker_bench_shock_follow" and event.event_type == "substitution":
            bench_entries = int(metadata.get("simultaneous_bench_entries", 0))
            home_effect = float(metadata.get("home_effect", 0.0))
            if bench_entries >= 2 and abs(home_effect) >= 0.35:
                self.active_edge = -home_effect * 1.9
                self.active_until = event.timestamp + 80.0

        if self.strategy_name == "maker_shock_fair_confluence" and event.event_type == "substitution":
            bench_entries = int(metadata.get("simultaneous_bench_entries", 0))
            home_effect = float(metadata.get("home_effect", 0.0))
            if bench_entries >= 2 and abs(home_effect) >= 0.45:
                self.active_edge = -home_effect * 2.2
                self.active_until = event.timestamp + 90.0
                # Substitution itself is first confirmation.
                self.active_edge_confirming_signals = 1

        if event.event_type == "substitution":
            self.last_substitution_ts = event.timestamp
            self.proxy_bench_shock += float(metadata.get("home_effect", 0.0))

            # Timeout near substitution counts as another confluence confirmation.
            if (
                self.strategy_name == "maker_shock_fair_confluence"
                and (event.timestamp - self.last_timeout_ts) <= 20.0
            ):
                self.active_edge_confirming_signals = max(
                    self.active_edge_confirming_signals,
                    2,
                )

        if self.strategy_name == "market_overreaction_filter":
            if self.last_score_diff is not None and score_diff != self.last_score_diff:
                if self.last_score_mid is not None and self.latest_quote is not None:
                    delta_score = score_diff - self.last_score_diff
                    expected_move = 0.85 * delta_score
                    actual_move = self.latest_quote.yes_mid - self.last_score_mid
                    overreaction = actual_move - expected_move
                    if abs(overreaction) > 0.7:
                        self.active_edge = -overreaction / 1.6
                        self.active_until = event.timestamp + 45.0
                if self.latest_quote is not None:
                    self.last_score_mid = self.latest_quote.yes_mid
            self.last_score_diff = score_diff

        if self.strategy_name == "timeout_lag_arbitrage" and event.event_type == "timeout":
            runup = self._delta_over_window(self.recent_mid, 45.0)
            if abs(runup) > 0.45:
                self.active_edge = -runup / 1.2
                self.active_until = event.timestamp + 60.0

        if self.strategy_name == "substitution_clustering_momentum" and event.event_type == "substitution":
            team = str(event.team or "")
            style = str(metadata.get("style", ""))
            self.sub_history.append((event.timestamp, team, style))
            if len(self.sub_history) >= 2:
                prev_ts, prev_team, prev_style = self.sub_history[-2]
                if (
                    (event.timestamp - prev_ts) <= 25.0
                    and team == prev_team
                    and style == prev_style
                    and style in {"shooter", "defensive"}
                ):
                    team_sign = 1.0 if team == "home" else -1.0
                    style_boost = 1.2 if style == "shooter" else 0.8
                    self.active_edge = team_sign * style_boost
                    self.active_until = event.timestamp + 40.0

        if self.strategy_name == "foul_accumulation_pressure" and event.event_type == "foul":
            is_star = bool(metadata.get("is_star", False))
            foul_total = int(metadata.get("foul_total", 0))
            if is_star and foul_total >= 3 and event.period <= 2:
                team = str(event.team or "")
                self.active_edge = -1.4 if team == "home" else 1.4
                self.active_until = event.timestamp + 120.0

        if event.event_type == "foul":
            is_star = bool(metadata.get("is_star", False))
            foul_total = int(metadata.get("foul_total", 0))
            if is_star:
                team = str(event.team or "")
                if team == "home":
                    self.home_star_fouls = max(self.home_star_fouls, foul_total)
                if team == "away":
                    self.away_star_fouls = max(self.away_star_fouls, foul_total)

            if (
                self.strategy_name == "maker_foul_trouble_drift"
                and is_star
                and foul_total >= 3
                and event.period <= 2
            ):
                team = str(event.team or "")
                self.active_edge = -1.9 if team == "home" else 1.9
                self.active_until = event.timestamp + 180.0

        if self.strategy_name == "maker_timeout_reversion" and event.event_type == "timeout":
            runup = self._delta_over_window(self.recent_mid, 55.0)
            if abs(runup) >= 0.55:
                self.active_edge = -runup / 0.9
                self.active_until = event.timestamp + 75.0

        if event.event_type == "timeout":
            self.last_timeout_ts = event.timestamp

            if self.strategy_name == "maker_shock_fair_confluence":
                if event.timestamp <= self.active_until and self.active_edge != 0.0:
                    self.active_edge_confirming_signals = max(
                        self.active_edge_confirming_signals,
                        2,
                    )

        if event.possession_duration_seconds is not None:
            duration = float(event.possession_duration_seconds)
            if 4.0 <= duration <= 35.0:
                self.proxy_possession_durations.append(duration)

        if self.strategy_name == "maker_foul_timeout_confluence":
            if event.event_type == "foul":
                is_star = bool(metadata.get("is_star", False))
                foul_total = int(metadata.get("foul_total", 0))
                score_diff_now = self.recent_score_diff[-1][1] if self.recent_score_diff else 0.0
                if is_star and foul_total >= 3 and event.period <= 2 and abs(score_diff_now) <= 12.0:
                    team = str(event.team or "")
                    self.active_edge = -2.0 if team == "home" else 2.0
                    self.active_until = event.timestamp + 180.0
            if event.event_type == "timeout":
                if event.timestamp <= self.active_until and self.active_edge != 0.0:
                    self.active_edge *= 1.15

    def _entry_threshold(self) -> float:
        """Return per-strategy entry threshold, widened in high-vol regime."""

        base = {
            "stint_shock_indicator": 0.65,
            "possession_compression_spike": 0.55,
            "market_overreaction_filter": 1.2,
            "timeout_lag_arbitrage": 0.65,
            "substitution_clustering_momentum": 0.7,
            "foul_accumulation_pressure": 0.7,
            "spread_widening_exploit": 0.75,
            "price_score_divergence_velocity": 1.3,
            "bench_net_rating_drift": 0.65,
            "clutch_isolation_spike": 0.45,
            "maker_fair_value_gap": 1.0,
            "maker_bench_shock_follow": 0.75,
            "maker_foul_trouble_drift": 0.8,
            "maker_timeout_reversion": 0.8,
            "maker_spread_dislocation_reversion": 0.85,
            "maker_fair_value_gap_strict": 1.2,
            "maker_shock_fair_confluence": 0.85,
            "maker_foul_timeout_confluence": 0.8,
        }[self.strategy_name]

        # Raise bar when market noise is elevated to reduce over-trading.
        if self.vol_regime.is_high_vol():
            base *= 1.25
        return base

    def _exit_threshold(self) -> float:
        """Exit threshold for edge-decay exits."""

        return 0.25

    def _min_hold(self) -> float:
        """Minimum hold time to avoid immediate churn exits."""

        if self.order_profile == "aggressive":
            return 0.0

        return {
            "stint_shock_indicator": 20.0,
            "possession_compression_spike": 20.0,
            "market_overreaction_filter": 30.0,
            "timeout_lag_arbitrage": 24.0,
            "substitution_clustering_momentum": 24.0,
            "foul_accumulation_pressure": 35.0,
            "spread_widening_exploit": 22.0,
            "price_score_divergence_velocity": 28.0,
            "bench_net_rating_drift": 26.0,
            "clutch_isolation_spike": 16.0,
            "maker_fair_value_gap": 30.0,
            "maker_bench_shock_follow": 24.0,
            "maker_foul_trouble_drift": 40.0,
            "maker_timeout_reversion": 26.0,
            "maker_spread_dislocation_reversion": 22.0,
            "maker_fair_value_gap_strict": 36.0,
            "maker_shock_fair_confluence": 28.0,
            "maker_foul_timeout_confluence": 44.0,
        }[self.strategy_name]

    def _max_hold(self) -> float:
        """Maximum hold time before forced risk-off exit."""

        return {
            "foul_accumulation_pressure": 120.0,
            "bench_net_rating_drift": 100.0,
            "clutch_isolation_spike": 50.0,
            "market_overreaction_filter": 55.0,
            "price_score_divergence_velocity": 45.0,
            "spread_widening_exploit": 45.0,
            "maker_fair_value_gap": 110.0,
            "maker_bench_shock_follow": 90.0,
            "maker_foul_trouble_drift": 180.0,
            "maker_timeout_reversion": 85.0,
            "maker_spread_dislocation_reversion": 70.0,
            "maker_fair_value_gap_strict": 120.0,
            "maker_shock_fair_confluence": 100.0,
            "maker_foul_timeout_confluence": 200.0,
        }.get(self.strategy_name, 80.0)

    def _cooldown(self) -> float:
        """Minimum spacing between entries."""

        if self.order_profile == "aggressive":
            return 12.0

        return {
            "stint_shock_indicator": 40.0,
            "possession_compression_spike": 45.0,
            "market_overreaction_filter": 55.0,
            "timeout_lag_arbitrage": 50.0,
            "substitution_clustering_momentum": 45.0,
            "foul_accumulation_pressure": 55.0,
            "spread_widening_exploit": 40.0,
            "price_score_divergence_velocity": 60.0,
            "bench_net_rating_drift": 45.0,
            "clutch_isolation_spike": 30.0,
            "maker_fair_value_gap": 60.0,
            "maker_bench_shock_follow": 55.0,
            "maker_foul_trouble_drift": 70.0,
            "maker_timeout_reversion": 65.0,
            "maker_spread_dislocation_reversion": 55.0,
            "maker_fair_value_gap_strict": 65.0,
            "maker_shock_fair_confluence": 60.0,
            "maker_foul_timeout_confluence": 80.0,
        }[self.strategy_name]

    def _entry_limit(self) -> int:
        """Per-game entry cap."""

        if self.order_profile == "aggressive":
            return 10000

        return {
            "stint_shock_indicator": 6,
            "possession_compression_spike": 8,
            "market_overreaction_filter": 10,
            "timeout_lag_arbitrage": 8,
            "substitution_clustering_momentum": 8,
            "foul_accumulation_pressure": 8,
            "spread_widening_exploit": 8,
            "price_score_divergence_velocity": 8,
            "bench_net_rating_drift": 12,
            "clutch_isolation_spike": 6,
            "maker_fair_value_gap": 8,
            "maker_bench_shock_follow": 6,
            "maker_foul_trouble_drift": 5,
            "maker_timeout_reversion": 6,
            "maker_spread_dislocation_reversion": 7,
            "maker_fair_value_gap_strict": 6,
            "maker_shock_fair_confluence": 6,
            "maker_foul_timeout_confluence": 5,
        }[self.strategy_name]

    def _uses_maker_entry(self) -> bool:
        """Only maker-prefixed strategies in conservative profile use maker entries."""

        return self.order_profile == "conservative" and self.strategy_name.startswith("maker_")

    def _maker_entry_price(self, side: str, quote: MarketQuote) -> float:
        """Compute maker-style inside-spread entry price."""

        improvement = min(1.25, quote.spread * 0.38)
        if side == "YES":
            return min(99.0, quote.yes_bid + improvement)
        return min(99.0, quote.no_bid + improvement)

    def _maker_fill_probability(self, edge: float, quote: MarketQuote) -> float:
        """Approximate maker fill probability with spread and regime adjustments."""

        probability = 0.16
        probability += min(0.52, quote.spread / 9.0)
        probability += min(0.22, abs(edge) / 8.0)
        if quote.spread < 2.5:
            probability -= 0.08
        if self.vol_regime.is_high_vol():
            probability -= 0.12
        return max(0.05, min(0.9, probability))

    def _record_fill(self, fill) -> None:
        """Centralized fill accounting to keep fee tally and history in sync."""

        if fill is None:
            return
        self.fills.append(fill)
        # Fee is per contract in this model; multiply by fill count.
        self._total_fees_paid += float(fill.fee) * float(fill.count)

    def _execute_entry(self, decision: TradeDecision, quote: MarketQuote, edge: float):
        """Execute entries with maker simulation for maker strategies."""

        if self._uses_maker_entry() and decision.action == "BUY":
            if self.rng.random() > self._maker_fill_probability(edge, quote):
                return None
            price = self._maker_entry_price(decision.side, quote)
            return self.executor.execute_with_price(decision, quote, price_override=price)

        return self.executor.execute(decision, quote)

    def _maybe_trade(self, now: float) -> None:
        """Evaluate edge and potentially place one entry/exit trade."""

        if self.latest_quote is None or self.latest_snapshot is None:
            return

        edge = self._compute_edge(now)
        quote = self.latest_quote
        portfolio = self.executor.portfolio

        yes_pos = portfolio.yes_position
        no_pos = portfolio.no_position

        # Exit side first to prioritize risk reduction.
        if yes_pos > 0:
            hold = now - (self.entry_ts_yes if self.entry_ts_yes is not None else now)
            if hold >= self._max_hold() or (
                hold >= self._min_hold() and edge <= self._exit_threshold()
            ):
                decision = TradeDecision(
                    timestamp=now,
                    action="SELL",
                    side="YES",
                    count=yes_pos,
                    reason=f"{self.strategy_name}_exit_yes",
                    signal_strength=abs(edge),
                )
                fill = self.executor.execute(decision, quote)
                if fill:
                    self._record_fill(fill)
                    self.entry_ts_yes = None
                    self.last_trade_ts = now
                return

        if no_pos > 0:
            hold = now - (self.entry_ts_no if self.entry_ts_no is not None else now)
            if hold >= self._max_hold() or (
                hold >= self._min_hold() and edge >= -self._exit_threshold()
            ):
                decision = TradeDecision(
                    timestamp=now,
                    action="SELL",
                    side="NO",
                    count=no_pos,
                    reason=f"{self.strategy_name}_exit_no",
                    signal_strength=abs(edge),
                )
                fill = self.executor.execute(decision, quote)
                if fill:
                    self._record_fill(fill)
                    self.entry_ts_no = None
                    self.last_trade_ts = now
                return

        # Entry gating conditions.
        if yes_pos > 0 or no_pos > 0:
            return
        if self.num_entries >= self._entry_limit():
            return
        if (now - self.last_trade_ts) < self._cooldown():
            return
        if quote.spread > 6.8:
            return
        if abs(edge) < self._entry_threshold():
            return

        # Skip stale alpha where market has already moved in target direction.
        if self._is_adverse_selection(edge):
            return

        side = "YES" if edge > 0 else "NO"
        count = self._position_size(edge=edge, now=now)

        decision = TradeDecision(
            timestamp=now,
            action="BUY",
            side=side,
            count=count,
            reason=f"{self.strategy_name}_entry",
            signal_strength=abs(edge),
        )
        fill = self._execute_entry(decision, quote, edge=edge)
        if fill:
            self._record_fill(fill)
            self.last_trade_ts = now
            self.num_entries += 1
            if side == "YES":
                self.entry_ts_yes = now
            else:
                self.entry_ts_no = now

    def run(self, nba_events: List[NBAEvent], market_quotes: List[MarketQuote]) -> SweepRunResult:
        """Replay full game timeline and return gross/net performance diagnostics."""

        timeline: List[Tuple[float, int, object]] = []
        # Process events before quotes at equal timestamps to keep state alignment.
        timeline.extend((quote.timestamp, 1, quote) for quote in market_quotes)
        timeline.extend((event.timestamp, 0, event) for event in nba_events)
        timeline.sort(key=lambda row: (row[0], row[1]))

        for timestamp, _, item in timeline:
            self._current_ts = timestamp

            if isinstance(item, MarketQuote):
                self._update_proxy_state_on_quote(timestamp)
                self.latest_quote = item
                self.recent_mid.append((timestamp, item.yes_mid))
                self.recent_spread.append((timestamp, item.spread))
                self.vol_regime.update(item.yes_mid)
                self._prune(timestamp)
                self._maybe_trade(timestamp)
                self.equity_values.append(
                    self.executor.equity_point(timestamp, item).total_equity
                )
                continue

            event = item
            prev_snapshot = self.latest_snapshot
            self.latest_snapshot = self.feature_engine.update(event)
            if prev_snapshot is not None:
                self.last_possession_avg = prev_snapshot.possession_rolling_avg
            self._update_event_driven_state(event)
            self._prune(timestamp)
            self._maybe_trade(timestamp)

            if self.latest_quote is not None:
                self.equity_values.append(
                    self.executor.equity_point(timestamp, self.latest_quote).total_equity
                )

        # Equity already includes fee debits because executor charges fees per fill.
        final_equity = self.equity_values[-1] if self.equity_values else self.initial_cash
        pnl_after_fees = final_equity - self.initial_cash
        return_after_fees = (pnl_after_fees / self.initial_cash) * 100.0

        # Gross estimate is net + observed fees so diagnostics can show fee drag.
        pnl_gross_est = pnl_after_fees + self._total_fees_paid
        return_gross_est = (pnl_gross_est / self.initial_cash) * 100.0

        return SweepRunResult(
            strategy=self.strategy_name,
            seed=-1,
            pnl=pnl_gross_est,
            return_pct=return_gross_est,
            pnl_after_fees=pnl_after_fees,
            return_pct_after_fees=return_after_fees,
            num_fills=len(self.fills),
            total_fees_paid=self._total_fees_paid,
            max_drawdown=_max_drawdown(self.equity_values),
        )


def summarize_runs(results: List[SweepRunResult]) -> List[SweepSummaryRow]:
    """Aggregate per-game outputs into one summary row per strategy."""

    grouped: Dict[str, List[SweepRunResult]] = {}
    for result in results:
        grouped.setdefault(result.strategy, []).append(result)

    rows: List[SweepSummaryRow] = []
    for strategy in STRATEGIES:
        bucket = grouped.get(strategy, [])
        if not bucket:
            continue

        pnls = [entry.pnl for entry in bucket]
        pnls_net = [entry.pnl_after_fees for entry in bucket]
        returns = [entry.return_pct for entry in bucket]
        returns_net = [entry.return_pct_after_fees for entry in bucket]
        fills = [float(entry.num_fills) for entry in bucket]
        fees = [entry.total_fees_paid for entry in bucket]
        drawdowns = [entry.max_drawdown for entry in bucket]

        avg_fees = mean(fees)
        avg_fills = mean(fills)
        fee_rt = (
            KALSHI_MAKER_ROUND_TRIP_CENTS if strategy.startswith("maker_") else KALSHI_TAKER_ROUND_TRIP_CENTS
        )
        # Approximate number of 1-contract round-trips needed to offset avg fees.
        fee_breakeven_fills = (avg_fees / fee_rt) if fee_rt > 0 else 0.0

        rows.append(
            SweepSummaryRow(
                strategy=strategy,
                games=len(bucket),
                avg_pnl=mean(pnls),
                avg_pnl_after_fees=mean(pnls_net),
                pnl_std=pstdev(pnls) if len(pnls) > 1 else 0.0,
                pnl_min=min(pnls),
                pnl_max=max(pnls),
                pnl_spread=max(pnls) - min(pnls),
                avg_return_pct=mean(returns),
                avg_return_after_fees=mean(returns_net),
                return_std=pstdev(returns) if len(returns) > 1 else 0.0,
                return_min=min(returns),
                return_max=max(returns),
                return_spread=max(returns) - min(returns),
                avg_fills=avg_fills,
                avg_fees_paid=avg_fees,
                fee_breakeven_fills=fee_breakeven_fills,
                positive_pnl_rate=(
                    sum(1 for value in pnls if value > 0.0) / float(len(pnls))
                ),
                positive_pnl_rate_after_fees=(
                    sum(1 for value in pnls_net if value > 0.0) / float(len(pnls_net))
                ),
                avg_max_drawdown=mean(drawdowns),
            )
        )

    return rows
