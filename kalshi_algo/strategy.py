"""Strategy logic for short-horizon Kalshi trading around NBA lineup changes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from kalshi_algo.models import FeatureSnapshot, MarketQuote, StrategyConfig, TradeDecision


@dataclass(frozen=True)
class PortfolioView:
    """Minimal portfolio view required by strategy decision logic."""

    yes_position: int
    no_position: int
    yes_open_timestamp: Optional[float]
    no_open_timestamp: Optional[float]


class BenchPossessionStrategy:
    """Event-driven strategy targeting pricing delays after substitution boundaries.

    The strategy is intentionally simple and auditable:
    - enter primarily on stint boundaries,
    - use bench impact + possession pace to estimate direction,
    - exit quickly when edge decays or hold-time expires.
    """

    def __init__(self, config: StrategyConfig):
        self.config = config
        self._last_trade_timestamp: Optional[float] = None

    def _cooldown_active(self, timestamp: float) -> bool:
        """Prevent over-trading in very noisy stretches."""

        if self._last_trade_timestamp is None:
            return False
        return (timestamp - self._last_trade_timestamp) < self.config.cooldown_seconds

    def _edge_score(self, snapshot: FeatureSnapshot) -> float:
        """Blend bench signal and pace signal into one scalar edge."""

        # Bench edge: expected score swing from current bench imbalance.
        bench_raw = snapshot.bench_beta * float(snapshot.current_bench_diff)
        bench_component = self.config.bench_weight * bench_raw * abs(snapshot.bench_corr)

        # Pace edge: faster possessions can imply higher short-term volatility.
        # Positive value means possessions are faster than benchmark.
        if snapshot.possession_rolling_avg <= 0.0:
            pace_component = 0.0
        else:
            pace_delta = (
                self.config.benchmark_possession_seconds - snapshot.possession_rolling_avg
            ) / self.config.benchmark_possession_seconds
            pace_component = self.config.pace_weight * pace_delta

        return bench_component + pace_component

    def _buy_side_from_edge(self, edge: float) -> str:
        """Map edge sign into YES/NO based on market semantics config."""

        if self.config.yes_maps_to_home_advantage:
            return "YES" if edge >= 0.0 else "NO"
        return "NO" if edge >= 0.0 else "YES"

    def _maybe_exit_position(
        self,
        timestamp: float,
        edge: float,
        portfolio: PortfolioView,
    ) -> Optional[TradeDecision]:
        """Close open positions if edge weakens, flips, or times out."""

        if portfolio.yes_position > 0:
            hold_seconds = (
                timestamp - portfolio.yes_open_timestamp
                if portfolio.yes_open_timestamp is not None
                else 0.0
            )
            if hold_seconds >= self.config.max_hold_seconds or edge <= self.config.exit_threshold:
                return TradeDecision(
                    timestamp=timestamp,
                    action="SELL",
                    side="YES",
                    count=min(self.config.order_size, portfolio.yes_position),
                    reason="exit_yes_edge_decay_or_timeout",
                    signal_strength=abs(edge),
                )

        if portfolio.no_position > 0:
            hold_seconds = (
                timestamp - portfolio.no_open_timestamp
                if portfolio.no_open_timestamp is not None
                else 0.0
            )
            if hold_seconds >= self.config.max_hold_seconds or edge >= -self.config.exit_threshold:
                return TradeDecision(
                    timestamp=timestamp,
                    action="SELL",
                    side="NO",
                    count=min(self.config.order_size, portfolio.no_position),
                    reason="exit_no_edge_decay_or_timeout",
                    signal_strength=abs(edge),
                )

        return None

    def decide(
        self,
        snapshot: FeatureSnapshot,
        quote: MarketQuote,
        portfolio: PortfolioView,
    ) -> Optional[TradeDecision]:
        """Return one trade decision for the current state, or None."""

        edge = self._edge_score(snapshot)

        # Always allow risk exits, even when spreads are wide or no boundary occurred.
        exit_decision = self._maybe_exit_position(snapshot.timestamp, edge, portfolio)
        if exit_decision is not None:
            self._last_trade_timestamp = snapshot.timestamp
            return exit_decision

        # Entry logic is intentionally strict to avoid random churn.
        if not snapshot.stint_boundary:
            return None
        if self._cooldown_active(snapshot.timestamp):
            return None
        if quote.spread > self.config.max_spread_cents:
            return None
        if abs(edge) < self.config.entry_threshold:
            return None

        side = self._buy_side_from_edge(edge)

        # Enforce position caps per side.
        if side == "YES" and portfolio.yes_position >= self.config.max_yes_position:
            return None
        if side == "NO" and portfolio.no_position >= self.config.max_no_position:
            return None

        self._last_trade_timestamp = snapshot.timestamp
        return TradeDecision(
            timestamp=snapshot.timestamp,
            action="BUY",
            side=side,
            count=self.config.order_size,
            reason="entry_stint_boundary_edge",
            signal_strength=abs(edge),
        )
