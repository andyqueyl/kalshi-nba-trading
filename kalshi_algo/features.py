"""Feature engine for possession pace and bench impact signals."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, List, Optional, Set, Tuple

from kalshi_algo.models import FeatureConfig, FeatureSnapshot, NBAEvent, StintRecord


def _mean(values: Iterable[float]) -> float:
    """Small dependency-free mean helper."""

    vals = list(values)
    return sum(vals) / float(len(vals)) if vals else 0.0


def _variance(values: List[float]) -> float:
    """Population variance helper with safe empty handling."""

    if not values:
        return 0.0
    mu = _mean(values)
    return sum((value - mu) ** 2 for value in values) / float(len(values))


def _covariance(x_values: List[float], y_values: List[float]) -> float:
    """Population covariance helper with size checks."""

    if not x_values or len(x_values) != len(y_values):
        return 0.0
    x_mu = _mean(x_values)
    y_mu = _mean(y_values)
    return sum((x - x_mu) * (y - y_mu) for x, y in zip(x_values, y_values)) / float(
        len(x_values)
    )


def _correlation(x_values: List[float], y_values: List[float]) -> float:
    """Pearson correlation in dependency-free form."""

    x_var = _variance(x_values)
    y_var = _variance(y_values)
    if x_var <= 0.0 or y_var <= 0.0:
        return 0.0
    return _covariance(x_values, y_values) / ((x_var**0.5) * (y_var**0.5))


@dataclass
class _OpenStint:
    """Internal mutable holder for currently active lineup stint."""

    start_timestamp: float
    home_score_start: int
    away_score_start: int
    home_bench_count: int
    away_bench_count: int


class FeatureEngine:
    """Stateful processor that turns NBA events into trade features.

    Two features are intentionally prioritized because they are your project focus:
    1) rolling average possession length,
    2) stint-based bench impact estimate.
    """

    def __init__(self, config: FeatureConfig):
        self.config = config

        # Rolling possession durations for the pace feature.
        self._possession_lengths: Deque[float] = deque(maxlen=config.possession_window)
        self._last_possession_id: Optional[int] = None
        self._last_possession_timestamp: Optional[float] = None

        # Starter sets are learned from first complete lineup per side.
        self._home_starters: Optional[Set[str]] = None
        self._away_starters: Optional[Set[str]] = None

        # Keep latest known lineups when events do not include full lineup data.
        self._current_home_lineup: List[str] = []
        self._current_away_lineup: List[str] = []

        # Closed stints support the rolling bench impact regression.
        self._stints: Deque[StintRecord] = deque(maxlen=config.bench_stint_window)
        self._open_stint: Optional[_OpenStint] = None

        # Exposed for debug/report rows.
        self._last_stint_score_swing: float = 0.0

    @property
    def stints(self) -> List[StintRecord]:
        """Read-only view of recent stints for reporting."""

        return list(self._stints)

    def _update_lineups_and_starters(self, event: NBAEvent) -> None:
        """Refresh current lineups and infer starters when first valid lineup appears."""

        if event.home_lineup:
            self._current_home_lineup = list(event.home_lineup)
        if event.away_lineup:
            self._current_away_lineup = list(event.away_lineup)

        # Infer starters once to keep bench-count logic stable across the game.
        if self._home_starters is None and len(self._current_home_lineup) == 5:
            self._home_starters = set(self._current_home_lineup)
        if self._away_starters is None and len(self._current_away_lineup) == 5:
            self._away_starters = set(self._current_away_lineup)

    def _bench_count(self, lineup: List[str], starters: Optional[Set[str]]) -> int:
        """Count active bench players relative to inferred starters."""

        if not lineup or not starters:
            return 0
        return sum(1 for player in lineup if player not in starters)

    def _current_bench_diff(self) -> int:
        """Current lineup bench differential (home minus away)."""

        home_bench = self._bench_count(self._current_home_lineup, self._home_starters)
        away_bench = self._bench_count(self._current_away_lineup, self._away_starters)
        return home_bench - away_bench

    def _maybe_add_possession_duration(self, event: NBAEvent) -> None:
        """Update possession rolling window from either explicit or inferred durations."""

        # Prefer adapter-provided possession durations when available.
        if event.possession_duration_seconds is not None:
            duration = float(event.possession_duration_seconds)
            if duration > 0.0:
                self._possession_lengths.append(duration)
            return

        # Fallback path: infer duration when possession_id increments.
        if event.possession_id is None:
            return

        if self._last_possession_id is None:
            self._last_possession_id = event.possession_id
            self._last_possession_timestamp = event.timestamp
            return

        if event.possession_id != self._last_possession_id:
            if self._last_possession_timestamp is not None:
                duration = event.timestamp - self._last_possession_timestamp
                if duration > 0.0:
                    self._possession_lengths.append(duration)
            # Reset reference at the start of the new possession id.
            self._last_possession_id = event.possession_id
            self._last_possession_timestamp = event.timestamp

    def _boundary_event(self, event: NBAEvent) -> bool:
        """Define which events close/open stints for bench impact estimation."""

        return event.event_type in {"substitution", "period_start", "period_end"}

    def _maybe_close_and_open_stint(self, event: NBAEvent) -> bool:
        """Close prior stint on boundaries and open a new one.

        Returns True when a stint was closed on this event.
        """

        current_home_bench = self._bench_count(self._current_home_lineup, self._home_starters)
        current_away_bench = self._bench_count(self._current_away_lineup, self._away_starters)

        # Ensure there is always an open stint once lineups are known.
        if self._open_stint is None and (self._current_home_lineup or self._current_away_lineup):
            self._open_stint = _OpenStint(
                start_timestamp=event.timestamp,
                home_score_start=event.home_score,
                away_score_start=event.away_score,
                home_bench_count=current_home_bench,
                away_bench_count=current_away_bench,
            )
            return False

        # Only boundaries trigger a close/open cycle.
        if self._open_stint is None or not self._boundary_event(event):
            return False

        # Close previous stint at the current event score/time.
        closed = StintRecord(
            start_timestamp=self._open_stint.start_timestamp,
            end_timestamp=event.timestamp,
            home_score_start=self._open_stint.home_score_start,
            away_score_start=self._open_stint.away_score_start,
            home_score_end=event.home_score,
            away_score_end=event.away_score,
            home_bench_count=self._open_stint.home_bench_count,
            away_bench_count=self._open_stint.away_bench_count,
        )
        self._stints.append(closed)
        self._last_stint_score_swing = float(closed.score_swing)

        # Start next stint from this boundary forward.
        self._open_stint = _OpenStint(
            start_timestamp=event.timestamp,
            home_score_start=event.home_score,
            away_score_start=event.away_score,
            home_bench_count=current_home_bench,
            away_bench_count=current_away_bench,
        )
        return True

    def _bench_regression(self) -> Tuple[float, float]:
        """Estimate bench impact slope and correlation over rolling stints."""

        if len(self._stints) < 3:
            return 0.0, 0.0

        x_values = [float(stint.bench_diff) for stint in self._stints]
        y_values = [float(stint.score_swing) for stint in self._stints]

        x_var = _variance(x_values)
        if x_var <= 0.0:
            return 0.0, 0.0

        beta = _covariance(x_values, y_values) / x_var
        corr = _correlation(x_values, y_values)
        return beta, corr

    def update(self, event: NBAEvent) -> FeatureSnapshot:
        """Consume one NBA event and return the latest feature snapshot."""

        # Keep lineups fresh before any bench-based calculations.
        self._update_lineups_and_starters(event)

        # Update possession pace signal from this event.
        self._maybe_add_possession_duration(event)

        # Update stint state and detect whether a boundary just happened.
        stint_boundary = self._maybe_close_and_open_stint(event)

        # Compute rolling summary metrics after state updates.
        possession_avg = _mean(list(self._possession_lengths))
        bench_beta, bench_corr = self._bench_regression()

        return FeatureSnapshot(
            timestamp=event.timestamp,
            possession_rolling_avg=possession_avg,
            possession_samples=len(self._possession_lengths),
            current_bench_diff=self._current_bench_diff(),
            bench_beta=bench_beta,
            bench_corr=bench_corr,
            stint_boundary=stint_boundary,
            last_stint_score_swing=self._last_stint_score_swing,
        )
