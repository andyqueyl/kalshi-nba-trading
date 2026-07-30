"""Unit tests for feature calculations."""

from __future__ import annotations

import unittest

from kalshi_algo.features import FeatureEngine
from kalshi_algo.models import FeatureConfig, NBAEvent


class FeatureEngineTests(unittest.TestCase):
    """Validate possession average and bench impact behavior."""

    def test_possession_average_and_bench_regression(self) -> None:
        """Engine should compute rolling pace and directional bench beta."""

        engine = FeatureEngine(FeatureConfig(possession_window=5, bench_stint_window=5))

        home_starters = ["H1", "H2", "H3", "H4", "H5"]
        away_starters = ["A1", "A2", "A3", "A4", "A5"]

        events = [
            # Open game with full lineups for starter inference.
            NBAEvent(
                timestamp=0.0,
                event_type="period_start",
                period=1,
                game_clock=720.0,
                home_score=0,
                away_score=0,
                home_lineup=home_starters,
                away_lineup=away_starters,
            ),
            # Add possession durations for rolling average test.
            NBAEvent(
                timestamp=8.0,
                event_type="play",
                period=1,
                game_clock=712.0,
                home_score=2,
                away_score=0,
                home_lineup=home_starters,
                away_lineup=away_starters,
                possession_id=1,
                possession_duration_seconds=12.0,
            ),
            NBAEvent(
                timestamp=16.0,
                event_type="play",
                period=1,
                game_clock=704.0,
                home_score=2,
                away_score=2,
                home_lineup=home_starters,
                away_lineup=away_starters,
                possession_id=2,
                possession_duration_seconds=10.0,
            ),
            NBAEvent(
                timestamp=24.0,
                event_type="play",
                period=1,
                game_clock=696.0,
                home_score=4,
                away_score=2,
                home_lineup=home_starters,
                away_lineup=away_starters,
                possession_id=3,
                possession_duration_seconds=14.0,
            ),
            # Close stint with neutral bench diff.
            NBAEvent(
                timestamp=30.0,
                event_type="substitution",
                period=1,
                game_clock=690.0,
                home_score=20,
                away_score=20,
                team="home",
                home_lineup=["H1", "H2", "H3", "H4", "H6"],
                away_lineup=away_starters,
            ),
            # Close stint where home was bench-heavier and lost ground.
            NBAEvent(
                timestamp=40.0,
                event_type="substitution",
                period=1,
                game_clock=680.0,
                home_score=21,
                away_score=24,
                team="away",
                home_lineup=home_starters,
                away_lineup=["A1", "A2", "A3", "A4", "A6"],
            ),
            # Close stint where away was bench-heavier and home recovered.
            NBAEvent(
                timestamp=60.0,
                event_type="substitution",
                period=1,
                game_clock=660.0,
                home_score=26,
                away_score=26,
                team="home",
                home_lineup=["H1", "H2", "H3", "H4", "H6"],
                away_lineup=away_starters,
            ),
        ]

        snapshot = None
        for event in events:
            snapshot = engine.update(event)

        assert snapshot is not None

        # Possession average should reflect the three inserted durations: (12+10+14)/3 = 12.
        self.assertAlmostEqual(snapshot.possession_rolling_avg, 12.0, places=6)

        # Bench beta should be negative in this crafted setup.
        self.assertLess(snapshot.bench_beta, -1.0)

        # Correlation should be strongly negative in this crafted setup.
        self.assertLess(snapshot.bench_corr, -0.8)


if __name__ == "__main__":
    unittest.main()
