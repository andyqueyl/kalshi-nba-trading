"""Core typed models for the Kalshi NBA micro-trading project.

The goal of this module is to keep every other file strongly typed and easy to review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class NBAEvent:
    """Single normalized NBA event used by the feature engine.

    Expected input source is a parsed play-by-play feed (live or replay).
    """

    # Monotonic timestamp (seconds) used to merge with market quotes.
    timestamp: float
    # Event label, for example: "play", "substitution", "period_start".
    event_type: str
    # NBA period number (1..4, and 5+ for overtime).
    period: int
    # Seconds remaining in the current period.
    game_clock: float
    # Current scoreboard after this event.
    home_score: int
    away_score: int
    # Team linked to the event ("home" / "away") if relevant.
    team: Optional[str] = None
    # On-court players for each team (up to 5 names or player IDs).
    home_lineup: List[str] = field(default_factory=list)
    away_lineup: List[str] = field(default_factory=list)
    # Optional possession identifier from feed adapters.
    possession_id: Optional[int] = None
    # Optional direct possession duration, if the adapter already computed it.
    possession_duration_seconds: Optional[float] = None
    # Optional free-form metadata for adapters and debugging.
    metadata: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(payload: Dict[str, Any]) -> "NBAEvent":
        """Build a typed event from a raw dictionary with safe defaults."""

        return NBAEvent(
            timestamp=float(payload["timestamp"]),
            event_type=str(payload.get("event_type", "play")),
            period=int(payload.get("period", 1)),
            game_clock=float(payload.get("game_clock", 720.0)),
            home_score=int(payload.get("home_score", 0)),
            away_score=int(payload.get("away_score", 0)),
            team=payload.get("team"),
            home_lineup=list(payload.get("home_lineup", [])),
            away_lineup=list(payload.get("away_lineup", [])),
            possession_id=(
                int(payload["possession_id"])
                if payload.get("possession_id") is not None
                else None
            ),
            possession_duration_seconds=(
                float(payload["possession_duration_seconds"])
                if payload.get("possession_duration_seconds") is not None
                else None
            ),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(frozen=True)
class MarketQuote:
    """Single Kalshi quote snapshot for the YES contract price ladder."""

    # Monotonic timestamp (seconds) aligned to NBA events for replay.
    timestamp: float
    # Best YES bid and ask in cents (0..100).
    yes_bid: float
    yes_ask: float
    # Optional last traded price in cents.
    last_price: Optional[float] = None

    @property
    def yes_mid(self) -> float:
        """Midpoint of YES contract in cents."""

        return (self.yes_bid + self.yes_ask) / 2.0

    @property
    def spread(self) -> float:
        """Bid/ask spread in cents."""

        return self.yes_ask - self.yes_bid

    @property
    def no_bid(self) -> float:
        """Derived NO bid from YES ask."""

        return 100.0 - self.yes_ask

    @property
    def no_ask(self) -> float:
        """Derived NO ask from YES bid."""

        return 100.0 - self.yes_bid

    @property
    def no_mid(self) -> float:
        """Derived NO midpoint from YES midpoint."""

        return 100.0 - self.yes_mid

    @staticmethod
    def from_dict(payload: Dict[str, Any]) -> "MarketQuote":
        """Build a typed quote from raw payload and enforce basic validity."""

        yes_bid = float(payload["yes_bid"])
        yes_ask = float(payload["yes_ask"])
        if yes_bid < 0.0 or yes_ask > 100.0 or yes_bid > yes_ask:
            raise ValueError(f"Invalid quote payload: {payload}")

        return MarketQuote(
            timestamp=float(payload["timestamp"]),
            yes_bid=yes_bid,
            yes_ask=yes_ask,
            last_price=(
                float(payload["last_price"])
                if payload.get("last_price") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class StintRecord:
    """Closed stint segment used to estimate short-horizon bench impact."""

    start_timestamp: float
    end_timestamp: float
    home_score_start: int
    away_score_start: int
    home_score_end: int
    away_score_end: int
    home_bench_count: int
    away_bench_count: int

    @property
    def bench_diff(self) -> int:
        """Positive means home lineup is more bench-heavy than away lineup."""

        return self.home_bench_count - self.away_bench_count

    @property
    def score_swing(self) -> int:
        """Change in (home minus away) score differential during the stint."""

        start_diff = self.home_score_start - self.away_score_start
        end_diff = self.home_score_end - self.away_score_end
        return end_diff - start_diff


@dataclass(frozen=True)
class FeatureSnapshot:
    """Feature state emitted after each NBA event."""

    timestamp: float
    possession_rolling_avg: float
    possession_samples: int
    current_bench_diff: int
    bench_beta: float
    bench_corr: float
    stint_boundary: bool
    last_stint_score_swing: float


@dataclass(frozen=True)
class TradeDecision:
    """Decision emitted by strategy and consumed by executor."""

    timestamp: float
    action: str
    side: str
    count: int
    reason: str
    signal_strength: float


@dataclass(frozen=True)
class Fill:
    """Filled simulated order record."""

    timestamp: float
    action: str
    side: str
    count: int
    price: float
    fee: float
    reason: str
    signal_strength: float


@dataclass(frozen=True)
class EquityPoint:
    """Mark-to-market equity point for charting and risk metrics."""

    timestamp: float
    cash: float
    yes_position: int
    no_position: int
    yes_mid: float
    no_mid: float
    total_equity: float


@dataclass(frozen=True)
class FeatureConfig:
    """Feature-engine tuning parameters."""

    possession_window: int = 10
    bench_stint_window: int = 8


@dataclass(frozen=True)
class StrategyConfig:
    """Trading strategy tuning parameters."""

    # Minimum absolute edge to open a new position.
    entry_threshold: float = 0.9
    # If absolute edge drops under this, close exposure.
    exit_threshold: float = 0.3
    # Weight for bench-based edge signal.
    bench_weight: float = 1.0
    # Weight for possession-pace signal.
    pace_weight: float = 0.4
    # Pace anchor in seconds (around 14-16 is common for active possessions).
    benchmark_possession_seconds: float = 15.0
    # Avoid entering if spread is too wide.
    max_spread_cents: float = 6.0
    # Position sizing controls.
    order_size: int = 1
    max_yes_position: int = 5
    max_no_position: int = 5
    # Risk controls for stale positions and over-trading.
    max_hold_seconds: float = 90.0
    cooldown_seconds: float = 8.0
    # If True, positive edge maps to BUY YES; else positive edge maps to BUY NO.
    yes_maps_to_home_advantage: bool = True


@dataclass(frozen=True)
class ExecutionConfig:
    """Execution and cost assumptions for replay simulation."""

    slippage_cents: float = 0.3
    fee_per_contract: float = 0.0


@dataclass(frozen=True)
class BacktestConfig:
    """Top-level backtest configuration object."""

    initial_cash: float = 10000.0
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    @staticmethod
    def from_dict(payload: Dict[str, Any]) -> "BacktestConfig":
        """Create strongly typed config from nested dict payload."""

        feature_cfg = FeatureConfig(**payload.get("feature", {}))
        strategy_cfg = StrategyConfig(**payload.get("strategy", {}))
        execution_cfg = ExecutionConfig(**payload.get("execution", {}))
        return BacktestConfig(
            initial_cash=float(payload.get("initial_cash", 10000.0)),
            feature=feature_cfg,
            strategy=strategy_cfg,
            execution=execution_cfg,
        )


@dataclass(frozen=True)
class BacktestResult:
    """Bundle returned by backtest engine and consumed by report scripts."""

    fills: List[Fill]
    equity_curve: List[EquityPoint]
    metrics: Dict[str, float]
    feature_rows: List[Dict[str, float]]
