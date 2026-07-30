"""Integration-style tests for replay backtest flow."""

from __future__ import annotations

import unittest

from kalshi_algo.backtest import run_backtest
from kalshi_algo.models import (
    BacktestConfig,
    ExecutionConfig,
    FeatureConfig,
    MarketQuote,
    NBAEvent,
    StrategyConfig,
)


class BacktestFlowTests(unittest.TestCase):
    """Ensure replay pipeline can generate entries and exits."""

    def test_backtest_executes_round_trip(self) -> None:
        """Backtest should open and close at least one position."""

        home_starters = ["H1", "H2", "H3", "H4", "H5"]
        away_starters = ["A1", "A2", "A3", "A4", "A5"]

        nba_events = [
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
            NBAEvent(
                timestamp=5.0,
                event_type="play",
                period=1,
                game_clock=715.0,
                home_score=2,
                away_score=0,
                home_lineup=home_starters,
                away_lineup=away_starters,
                possession_id=1,
                possession_duration_seconds=12.0,
            ),
            NBAEvent(
                timestamp=10.0,
                event_type="substitution",
                period=1,
                game_clock=710.0,
                home_score=20,
                away_score=20,
                home_lineup=["H1", "H2", "H3", "H4", "H6"],
                away_lineup=away_starters,
            ),
            NBAEvent(
                timestamp=15.0,
                event_type="play",
                period=1,
                game_clock=705.0,
                home_score=20,
                away_score=22,
                home_lineup=["H1", "H2", "H3", "H4", "H6"],
                away_lineup=away_starters,
                possession_id=2,
                possession_duration_seconds=13.0,
            ),
            NBAEvent(
                timestamp=20.0,
                event_type="substitution",
                period=1,
                game_clock=700.0,
                home_score=21,
                away_score=24,
                home_lineup=home_starters,
                away_lineup=["A1", "A2", "A3", "A4", "A6"],
            ),
            NBAEvent(
                timestamp=25.0,
                event_type="play",
                period=1,
                game_clock=695.0,
                home_score=24,
                away_score=24,
                home_lineup=home_starters,
                away_lineup=["A1", "A2", "A3", "A4", "A6"],
                possession_id=3,
                possession_duration_seconds=11.0,
            ),
            NBAEvent(
                timestamp=30.0,
                event_type="substitution",
                period=1,
                game_clock=690.0,
                home_score=26,
                away_score=26,
                home_lineup=["H1", "H2", "H3", "H4", "H6"],
                away_lineup=away_starters,
            ),
        ]

        market_quotes = [
            MarketQuote(timestamp=float(ts), yes_bid=49.0, yes_ask=51.0)
            for ts in range(0, 51, 2)
        ]

        config = BacktestConfig(
            initial_cash=10000.0,
            feature=FeatureConfig(possession_window=5, bench_stint_window=5),
            strategy=StrategyConfig(
                entry_threshold=0.4,
                exit_threshold=0.2,
                bench_weight=1.0,
                pace_weight=0.0,
                benchmark_possession_seconds=15.0,
                max_spread_cents=8.0,
                order_size=1,
                max_yes_position=3,
                max_no_position=3,
                max_hold_seconds=6.0,
                cooldown_seconds=0.0,
                yes_maps_to_home_advantage=True,
            ),
            execution=ExecutionConfig(slippage_cents=0.0, fee_per_contract=0.0),
        )

        result = run_backtest(config, nba_events, market_quotes)

        self.assertGreaterEqual(len(result.fills), 2)
        self.assertEqual(result.fills[0].action, "BUY")
        self.assertEqual(result.fills[0].side, "NO")
        self.assertEqual(result.fills[1].action, "SELL")
        self.assertEqual(result.fills[1].side, "NO")
        self.assertIn("final_equity", result.metrics)


if __name__ == "__main__":
    unittest.main()
