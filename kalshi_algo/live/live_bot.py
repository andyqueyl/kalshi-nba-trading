"""Live/paper bot runner using the same strategy logic as replay backtests."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

from kalshi_algo.execution import SimulatedExecutor
from kalshi_algo.features import FeatureEngine
from kalshi_algo.live.kalshi_client import KalshiClient, KalshiConnectionConfig
from kalshi_algo.live.nba_feed import LiveNBAPoller, ReplayNBAFeed
from kalshi_algo.models import BacktestConfig, MarketQuote
from kalshi_algo.strategy import BenchPossessionStrategy


@dataclass(frozen=True)
class LiveRunConfig:
    """Runtime settings specific to live/paper mode."""

    dry_run: bool
    quote_poll_seconds: float
    replay_mode: bool
    replay_path: Optional[str]
    replay_realtime: bool
    replay_speed: float
    game_id: Optional[str]

    @staticmethod
    def from_dict(payload: Dict[str, object]) -> "LiveRunConfig":
        """Create typed live-run config from raw dict."""

        return LiveRunConfig(
            dry_run=bool(payload.get("dry_run", True)),
            quote_poll_seconds=float(payload.get("quote_poll_seconds", 2.0)),
            replay_mode=bool(payload.get("replay_mode", True)),
            replay_path=(str(payload["replay_path"]) if payload.get("replay_path") else None),
            replay_realtime=bool(payload.get("replay_realtime", False)),
            replay_speed=float(payload.get("replay_speed", 1.0)),
            game_id=(str(payload["game_id"]) if payload.get("game_id") else None),
        )


class LiveBot:
    """Runs one strategy instance and optionally sends orders to Kalshi."""

    def __init__(
        self,
        backtest_config: BacktestConfig,
        run_config: LiveRunConfig,
        kalshi_config: KalshiConnectionConfig,
    ):
        self.backtest_config = backtest_config
        self.run_config = run_config
        self.kalshi_config = kalshi_config

        # Reuse exactly the same feature and strategy classes used in replay.
        self.feature_engine = FeatureEngine(backtest_config.feature)
        self.strategy = BenchPossessionStrategy(backtest_config.strategy)

        # Maintain shadow portfolio state for risk constraints in both dry/live modes.
        self.shadow_executor = SimulatedExecutor(
            backtest_config.execution,
            initial_cash=backtest_config.initial_cash,
        )

        # Kalshi client is required in both modes to fetch quotes.
        self.kalshi_client = KalshiClient(kalshi_config)

    def _best_limit_price(self, decision_side: str, decision_action: str, quote: MarketQuote) -> float:
        """Choose a simple aggressive limit price to prioritize fast fills."""

        if decision_action == "BUY" and decision_side == "YES":
            return quote.yes_ask
        if decision_action == "SELL" and decision_side == "YES":
            return quote.yes_bid
        if decision_action == "BUY" and decision_side == "NO":
            return quote.no_ask
        if decision_action == "SELL" and decision_side == "NO":
            return quote.no_bid
        raise ValueError(f"Unsupported action/side: {decision_action}/{decision_side}")

    def _nba_event_stream(self):
        """Create event stream from replay file or live poller stub."""

        if self.run_config.replay_mode:
            if not self.run_config.replay_path:
                raise ValueError("replay_mode is true but replay_path is missing.")
            replay = ReplayNBAFeed(
                path=self.run_config.replay_path,
                realtime=self.run_config.replay_realtime,
                speed=self.run_config.replay_speed,
            )
            yield from replay.events()
            return

        if not self.run_config.game_id:
            raise ValueError("replay_mode is false but game_id is missing.")

        # Live polling is intentionally explicit as a stub to avoid fake confidence.
        poller = LiveNBAPoller(game_id=self.run_config.game_id)
        while True:
            for event in poller.next_events():
                yield event
            time.sleep(self.run_config.quote_poll_seconds)

    def run(self) -> None:
        """Main live loop.

        In `dry_run` mode this prints decisions and updates shadow state only.
        In non-dry mode this also submits orders to Kalshi and mirrors fills locally.
        """

        for event in self._nba_event_stream():
            quote = self.kalshi_client.latest_quote(self.kalshi_config.market_ticker)
            snapshot = self.feature_engine.update(event)

            decision = self.strategy.decide(
                snapshot,
                quote,
                self.shadow_executor.portfolio.view(),
            )
            if decision is None:
                continue

            if self.run_config.dry_run:
                simulated_fill = self.shadow_executor.execute(decision, quote)
                print(
                    "[DRY RUN]",
                    f"t={event.timestamp:.1f}",
                    decision.action,
                    decision.side,
                    decision.count,
                    f"reason={decision.reason}",
                    f"fill={simulated_fill.price if simulated_fill else 'NA'}",
                )
                continue

            limit_price = self._best_limit_price(decision.side, decision.action, quote)
            response = self.kalshi_client.place_limit_order(
                side=decision.side,
                action=decision.action,
                count=decision.count,
                price=limit_price,
                ticker=self.kalshi_config.market_ticker,
            )

            # Mirror to shadow ledger so risk limits remain consistent locally.
            simulated_fill = self.shadow_executor.execute(decision, quote)
            print(
                "[LIVE ORDER]",
                f"t={event.timestamp:.1f}",
                decision.action,
                decision.side,
                decision.count,
                f"limit={limit_price:.2f}",
                f"resp={response}",
                f"shadow_fill={simulated_fill.price if simulated_fill else 'NA'}",
            )
