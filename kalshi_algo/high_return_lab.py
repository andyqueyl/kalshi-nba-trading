"""High-return strategy lab for new experimental strategies.

This module is intentionally separate from strategy_sweep.py so existing validated
strategies remain unchanged while we iterate on new ideas.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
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


LAB_STRATEGIES: List[str] = [
    "hf_fair_oracle_surge",
    "hf_shock_oracle_hammer",
    "hf_shock_oracle_hammer_plus",
    "hf_shock_timeout_blend",
    "hf_regime_dual_oracle",
    "hf_timeout_spring_revert",
    "hf_pressure_stack",
]

# Public alias used by runner scripts.
HIGH_RETURN_STRATEGIES = LAB_STRATEGIES


@dataclass
class LabRunResult:
    """Per-game result for one lab strategy."""

    strategy: str
    pnl: float
    return_pct: float
    num_fills: int
    max_drawdown: float


def _safe_sign(value: float) -> float:
    """Return sign-like value in {-1,0,1}."""

    if value > 0:
        return 1.0
    if value < 0:
        return -1.0
    return 0.0


def _max_drawdown(values: List[float]) -> float:
    """Compute drawdown in account-currency units."""

    if not values:
        return 0.0
    peak = values[0]
    worst = 0.0
    for value in values:
        peak = max(peak, value)
        worst = min(worst, value - peak)
    return worst


class HighReturnLabBacktester:
    """Backtester for new high-return strategies with explicit fee modeling."""

    def __init__(
        self,
        strategy_name: str,
        initial_cash: float = 10000.0,
        fee_per_contract_cents: float = 0.18,
    ):
        if strategy_name not in LAB_STRATEGIES:
            raise ValueError(f"Unknown lab strategy: {strategy_name}")

        self.strategy_name = strategy_name
        self.initial_cash = initial_cash
        self.rng = random.Random(9000 + sum(ord(ch) for ch in strategy_name))

        self.feature_engine = FeatureEngine(
            FeatureConfig(possession_window=10, bench_stint_window=10)
        )
        self.executor = SimulatedExecutor(
            ExecutionConfig(
                # Slightly wider slippage + non-zero fees to avoid optimistic assumptions.
                slippage_cents=0.08,
                fee_per_contract=fee_per_contract_cents,
            ),
            initial_cash=initial_cash,
        )

        # Rolling market/event state.
        self.recent_mid: Deque[Tuple[float, float]] = deque(maxlen=240)
        self.recent_spread: Deque[Tuple[float, float]] = deque(maxlen=240)
        self.recent_score_diff: Deque[Tuple[float, float]] = deque(maxlen=240)

        self.recent_usage_home: Deque[str] = deque(maxlen=20)
        self.recent_usage_away: Deque[str] = deque(maxlen=20)

        self.latest_quote: Optional[MarketQuote] = None
        self.latest_snapshot: Optional[FeatureSnapshot] = None

        # Proxy latent state aligned with quote-generation dynamics.
        self.proxy_bench_shock = 0.0
        self.proxy_last_quote_ts: Optional[float] = None
        self.proxy_possession_durations: Deque[float] = deque(maxlen=12)
        self.home_star_fouls = 0
        self.away_star_fouls = 0

        # Event-driven decaying edge window.
        self.active_edge = 0.0
        self.active_until = -1.0
        self.last_timeout_ts = -999.0

        self.last_trade_ts = -999.0
        self.entry_ts_yes: Optional[float] = None
        self.entry_ts_no: Optional[float] = None
        self.num_entries = 0

        self.fills = []
        self.equity_values: List[float] = []

    def _prune(self, now: float) -> None:
        """Prune rolling windows by age."""

        while self.recent_mid and (now - self.recent_mid[0][0]) > 150.0:
            self.recent_mid.popleft()
        while self.recent_spread and (now - self.recent_spread[0][0]) > 150.0:
            self.recent_spread.popleft()
        while self.recent_score_diff and (now - self.recent_score_diff[0][0]) > 150.0:
            self.recent_score_diff.popleft()

    def _delta_over_window(self, series: Deque[Tuple[float, float]], seconds: float) -> float:
        """Compute trailing-window delta."""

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
        """Whether score differential stayed constant over trailing window."""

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
        """Simple concentration proxy for clutch-like isolation usage."""

        usage = list(self.recent_usage_home) + list(self.recent_usage_away)
        if not usage:
            return 0.0
        counts = Counter(usage)
        return float(max(counts.values())) / float(len(usage))

    def _update_proxy_state_on_quote(self, now: float) -> None:
        """Advance quote-time decay of bench shock state."""

        if self.proxy_last_quote_ts is None:
            self.proxy_last_quote_ts = now
            return

        elapsed = max(0.0, now - self.proxy_last_quote_ts)
        steps = max(0, int(round(elapsed / 2.0)))
        if steps > 0:
            self.proxy_bench_shock *= 0.93 ** steps
        self.proxy_last_quote_ts = now

    def _estimated_fair_yes(self) -> float:
        """Estimate fair YES in cents from score + bench + foul + pace."""

        score_diff = self.recent_score_diff[-1][1] if self.recent_score_diff else 0.0

        foul_adjust = 0.0
        if self.home_star_fouls >= 3:
            foul_adjust -= 2.0
        if self.away_star_fouls >= 3:
            foul_adjust += 2.0

        pace_adjust = 0.0
        if len(self.proxy_possession_durations) >= 8:
            short_avg = sum(list(self.proxy_possession_durations)[-4:]) / 4.0
            long_avg = sum(list(self.proxy_possession_durations)[-8:]) / 8.0
            pace_adjust = (long_avg - short_avg) * 0.55

        fair = 50.0 + (0.88 * score_diff) - (1.55 * self.proxy_bench_shock) + foul_adjust + pace_adjust
        return max(1.0, min(99.0, fair))

    def _update_event_state(self, event: NBAEvent) -> None:
        """Update event-driven latent state."""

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

        if event.event_type == "substitution":
            self.proxy_bench_shock += float(metadata.get("home_effect", 0.0))
            bench_entries = int(metadata.get("simultaneous_bench_entries", 0))
            home_effect = float(metadata.get("home_effect", 0.0))
            if bench_entries >= 2 and abs(home_effect) >= 0.35:
                # Positive home_effect lowers fair YES in the proxy model.
                self.active_edge = -home_effect * 2.4
                self.active_until = event.timestamp + 110.0

        if event.event_type == "foul":
            is_star = bool(metadata.get("is_star", False))
            foul_total = int(metadata.get("foul_total", 0))
            if is_star:
                team = str(event.team or "")
                if team == "home":
                    self.home_star_fouls = max(self.home_star_fouls, foul_total)
                if team == "away":
                    self.away_star_fouls = max(self.away_star_fouls, foul_total)

        if event.event_type == "timeout":
            self.last_timeout_ts = event.timestamp

        if event.possession_duration_seconds is not None:
            duration = float(event.possession_duration_seconds)
            if 4.0 <= duration <= 35.0:
                self.proxy_possession_durations.append(duration)

    def _compute_edge(self, now: float) -> float:
        """Compute strategy-specific edge."""

        quote = self.latest_quote
        if quote is None:
            return 0.0

        fair_yes = self._estimated_fair_yes()
        fair_gap = fair_yes - quote.yes_mid
        move_18 = self._delta_over_window(self.recent_mid, 18.0)
        move_32 = self._delta_over_window(self.recent_mid, 32.0)
        concentration = self._usage_concentration()

        if self.strategy_name == "hf_fair_oracle_surge":
            # Strict fair-gap capture; only trade larger dislocations.
            required = max(2.3, quote.spread * 1.1)
            if abs(fair_gap) < required:
                return 0.0
            edge = fair_gap / (0.95 + (0.06 * quote.spread))
            return max(-9.0, min(9.0, edge))

        if self.strategy_name == "hf_shock_oracle_hammer":
            if now > self.active_until:
                return 0.0
            decay = max(0.0, (self.active_until - now) / 110.0)
            if _safe_sign(fair_gap) != _safe_sign(self.active_edge):
                return 0.0
            if abs(fair_gap) < max(1.1, quote.spread * 0.7):
                return 0.0
            edge = (self.active_edge * decay * 2.2) + (fair_gap / 2.4)
            return max(-10.0, min(10.0, edge))

        if self.strategy_name == "hf_shock_oracle_hammer_plus":
            if now > self.active_until:
                return 0.0
            decay = max(0.0, (self.active_until - now) / 110.0)
            if _safe_sign(fair_gap) != _safe_sign(self.active_edge):
                return 0.0
            if abs(fair_gap) < max(1.2, quote.spread * 0.75):
                return 0.0
            timeout_boost = 0.0
            if (now - self.last_timeout_ts) <= 42.0:
                # Timeout after shock often amplifies short-horizon repricing.
                timeout_boost = 0.8 * _safe_sign(self.active_edge)
            edge = (self.active_edge * decay * 2.6) + (fair_gap / 2.0) + timeout_boost
            return max(-11.0, min(11.0, edge))

        if self.strategy_name == "hf_shock_timeout_blend":
            shock_term = 0.0
            if now <= self.active_until:
                shock_term = self.active_edge * max(0.0, (self.active_until - now) / 120.0)
            timeout_term = 0.0
            if (now - self.last_timeout_ts) <= 55.0:
                move = self._delta_over_window(self.recent_mid, 16.0)
                if abs(move) >= 0.50:
                    timeout_term = -0.9 * _safe_sign(move)
            edge = (fair_gap / 1.25) + (shock_term * 1.9) + timeout_term
            if abs(edge) < 0.8:
                return 0.0
            if abs(fair_gap) < max(1.0, quote.spread * 0.65):
                return 0.0
            return max(-10.5, min(10.5, edge))

        if self.strategy_name == "hf_regime_dual_oracle":
            # Trade fair-gap only in regimes with either non-score drift or pace pressure.
            pace_pressure = 0.0
            if len(self.proxy_possession_durations) >= 8:
                short_avg = sum(list(self.proxy_possession_durations)[-4:]) / 4.0
                long_avg = sum(list(self.proxy_possession_durations)[-8:]) / 8.0
                pace_pressure = (long_avg - short_avg)

            drift_trigger = self._score_unchanged(30.0) and abs(move_32) >= 0.65
            pace_trigger = abs(pace_pressure) >= 1.0
            if not (drift_trigger or pace_trigger):
                return 0.0

            edge = (fair_gap / 1.25) - (0.9 * _safe_sign(move_32) if drift_trigger else 0.0)
            edge += (pace_pressure * 0.55)
            return max(-8.5, min(8.5, edge))

        if self.strategy_name == "hf_timeout_spring_revert":
            if self.last_timeout_ts < 0.0:
                return 0.0
            if (now - self.last_timeout_ts) > 70.0:
                return 0.0
            if abs(move_18) < 0.55:
                return 0.0
            edge = (fair_gap / 1.35) - (1.3 * _safe_sign(move_18))
            return max(-8.0, min(8.0, edge))

        if self.strategy_name == "hf_pressure_stack":
            # Stack fair-gap + shock decay + concentration in late game.
            shock_term = 0.0
            if now <= self.active_until:
                shock_term = self.active_edge * max(0.0, (self.active_until - now) / 120.0)
            clutch_boost = 0.0
            if self.latest_snapshot is not None and self.latest_snapshot.timestamp >= (48 * 60 - 300):
                clutch_boost = max(0.0, concentration - 0.30) * 3.2
            edge = (fair_gap / 1.15) + (shock_term * 1.5) + clutch_boost
            if abs(fair_gap) < max(0.9, quote.spread * 0.6):
                return 0.0
            return max(-10.5, min(10.5, edge))

        return 0.0

    def _entry_threshold(self) -> float:
        """Per-strategy entry edge thresholds."""

        return {
            "hf_fair_oracle_surge": 0.55,
            "hf_shock_oracle_hammer": 0.55,
            "hf_shock_oracle_hammer_plus": 0.55,
            "hf_shock_timeout_blend": 0.60,
            "hf_regime_dual_oracle": 0.65,
            "hf_timeout_spring_revert": 0.60,
            "hf_pressure_stack": 0.60,
        }[self.strategy_name]

    def _exit_threshold(self) -> float:
        """Per-strategy exit threshold."""

        return {
            "hf_fair_oracle_surge": 0.20,
            "hf_shock_oracle_hammer": 0.25,
            "hf_shock_oracle_hammer_plus": 0.25,
            "hf_shock_timeout_blend": 0.25,
            "hf_regime_dual_oracle": 0.25,
            "hf_timeout_spring_revert": 0.25,
            "hf_pressure_stack": 0.20,
        }[self.strategy_name]

    def _min_hold(self) -> float:
        """Minimum hold seconds."""

        return {
            "hf_fair_oracle_surge": 14.0,
            "hf_shock_oracle_hammer": 18.0,
            "hf_shock_oracle_hammer_plus": 18.0,
            "hf_shock_timeout_blend": 16.0,
            "hf_regime_dual_oracle": 16.0,
            "hf_timeout_spring_revert": 14.0,
            "hf_pressure_stack": 16.0,
        }[self.strategy_name]

    def _max_hold(self) -> float:
        """Maximum hold seconds."""

        return {
            "hf_fair_oracle_surge": 78.0,
            "hf_shock_oracle_hammer": 95.0,
            "hf_shock_oracle_hammer_plus": 100.0,
            "hf_shock_timeout_blend": 85.0,
            "hf_regime_dual_oracle": 84.0,
            "hf_timeout_spring_revert": 72.0,
            "hf_pressure_stack": 90.0,
        }[self.strategy_name]

    def _cooldown(self) -> float:
        """Minimum seconds between new entries."""

        return {
            "hf_fair_oracle_surge": 22.0,
            "hf_shock_oracle_hammer": 20.0,
            "hf_shock_oracle_hammer_plus": 20.0,
            "hf_shock_timeout_blend": 22.0,
            "hf_regime_dual_oracle": 24.0,
            "hf_timeout_spring_revert": 22.0,
            "hf_pressure_stack": 20.0,
        }[self.strategy_name]

    def _entry_limit(self) -> int:
        """Cap entries per game."""

        return {
            "hf_fair_oracle_surge": 16,
            "hf_shock_oracle_hammer": 14,
            "hf_shock_oracle_hammer_plus": 14,
            "hf_shock_timeout_blend": 14,
            "hf_regime_dual_oracle": 14,
            "hf_timeout_spring_revert": 12,
            "hf_pressure_stack": 15,
        }[self.strategy_name]

    def _suggest_count(self, edge: float, quote: MarketQuote) -> int:
        """High-conviction dynamic sizing with explicit caps."""

        abs_edge = abs(edge)
        spread_boost = max(0.0, min(2.0, quote.spread - 2.0))

        if self.strategy_name == "hf_fair_oracle_surge":
            count = 30 + int(abs_edge * 8.5) + int(spread_boost * 1.8)
            return max(20, min(84, count))

        if self.strategy_name == "hf_shock_oracle_hammer":
            count = 30 + int(abs_edge * 9.0) + int(spread_boost * 2.5)
            return max(22, min(88, count))

        if self.strategy_name == "hf_shock_oracle_hammer_plus":
            count = 34 + int(abs_edge * 9.8) + int(spread_boost * 2.6)
            return max(24, min(94, count))

        if self.strategy_name == "hf_shock_timeout_blend":
            count = 30 + int(abs_edge * 9.2) + int(spread_boost * 2.2)
            return max(22, min(90, count))

        if self.strategy_name == "hf_regime_dual_oracle":
            count = 28 + int(abs_edge * 8.5) + int(spread_boost * 2.0)
            return max(20, min(84, count))

        if self.strategy_name == "hf_timeout_spring_revert":
            count = 26 + int(abs_edge * 8.0) + int(spread_boost * 2.0)
            return max(18, min(80, count))

        if self.strategy_name == "hf_pressure_stack":
            count = 32 + int(abs_edge * 9.5) + int(spread_boost * 2.5)
            return max(24, min(94, count))

        return 20

    def _maker_entry_price(self, side: str, quote: MarketQuote) -> float:
        """Inside-spread maker-style entry price."""

        improvement = min(1.4, quote.spread * 0.40)
        if side == "YES":
            return min(99.0, quote.yes_bid + improvement)
        return min(99.0, quote.no_bid + improvement)

    def _maker_fill_probability(self, edge: float, quote: MarketQuote) -> float:
        """Fill probability model for maker entries."""

        prob = 0.20
        prob += min(0.55, quote.spread / 8.5)
        prob += min(0.25, abs(edge) / 9.0)
        if quote.spread < 2.4:
            prob -= 0.08
        return max(0.06, min(0.92, prob))

    def _execute_entry(self, decision: TradeDecision, quote: MarketQuote, edge: float):
        """Execute buy entries as maker fills to reduce crossing cost."""

        if decision.action == "BUY":
            if self.rng.random() > self._maker_fill_probability(edge, quote):
                return None
            price = self._maker_entry_price(decision.side, quote)
            return self.executor.execute_with_price(decision, quote, price_override=price)

        return self.executor.execute(decision, quote)

    def _maybe_trade(self, now: float) -> None:
        """Run entry/exit logic each quote tick."""

        if self.latest_quote is None:
            return

        edge = self._compute_edge(now)
        quote = self.latest_quote
        portfolio = self.executor.portfolio

        yes_pos = portfolio.yes_position
        no_pos = portfolio.no_position

        # Exit phase.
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
                    self.fills.append(fill)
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
                    self.fills.append(fill)
                    self.entry_ts_no = None
                    self.last_trade_ts = now
                return

        # Entry phase.
        if yes_pos > 0 or no_pos > 0:
            return
        if self.num_entries >= self._entry_limit():
            return
        if (now - self.last_trade_ts) < self._cooldown():
            return
        if quote.spread > 8.4:
            return
        if abs(edge) < self._entry_threshold():
            return

        side = "YES" if edge > 0 else "NO"
        count = self._suggest_count(edge=edge, quote=quote)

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
            self.fills.append(fill)
            self.last_trade_ts = now
            self.num_entries += 1
            if side == "YES":
                self.entry_ts_yes = now
            else:
                self.entry_ts_no = now

    def run(self, nba_events: List[NBAEvent], market_quotes: List[MarketQuote]) -> LabRunResult:
        """Replay game timeline and return strategy result."""

        timeline: List[Tuple[float, int, object]] = []
        # Process events before quotes at equal timestamps to keep state aligned.
        timeline.extend((quote.timestamp, 1, quote) for quote in market_quotes)
        timeline.extend((event.timestamp, 0, event) for event in nba_events)
        timeline.sort(key=lambda row: (row[0], row[1]))

        for timestamp, _, item in timeline:
            if isinstance(item, MarketQuote):
                self._update_proxy_state_on_quote(timestamp)
                self.latest_quote = item
                self.recent_mid.append((timestamp, item.yes_mid))
                self.recent_spread.append((timestamp, item.spread))
                self._prune(timestamp)
                self._maybe_trade(timestamp)
                self.equity_values.append(
                    self.executor.equity_point(timestamp, item).total_equity
                )
                continue

            event = item
            self.latest_snapshot = self.feature_engine.update(event)
            self._update_event_state(event)
            self._prune(timestamp)
            self._maybe_trade(timestamp)

            if self.latest_quote is not None:
                self.equity_values.append(
                    self.executor.equity_point(timestamp, self.latest_quote).total_equity
                )

        final_equity = self.equity_values[-1] if self.equity_values else self.initial_cash
        pnl = final_equity - self.initial_cash
        return_pct = (pnl / self.initial_cash) * 100.0

        return LabRunResult(
            strategy=self.strategy_name,
            pnl=pnl,
            return_pct=return_pct,
            num_fills=len(self.fills),
            max_drawdown=_max_drawdown(self.equity_values),
        )
