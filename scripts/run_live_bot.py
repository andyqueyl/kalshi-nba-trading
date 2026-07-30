#!/usr/bin/env python3
"""Launch live or dry-run bot using shared strategy logic."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure local package imports work when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kalshi_algo.io_utils import load_json
from kalshi_algo.live.kalshi_client import KalshiConnectionConfig
from kalshi_algo.live.live_bot import LiveBot, LiveRunConfig
from kalshi_algo.models import BacktestConfig


def main() -> None:
    """CLI entry point for live/dry bot mode."""

    parser = argparse.ArgumentParser(description="Run Kalshi live/dry bot.")
    parser.add_argument(
        "--config",
        default="configs/live.example.json",
        help="Path to live bot config JSON.",
    )
    args = parser.parse_args()

    payload = load_json(args.config)

    backtest_config = BacktestConfig.from_dict(payload.get("backtest", {}))
    live_config = LiveRunConfig.from_dict(payload.get("live", {}))

    kalshi_payload = payload.get("kalshi", {})
    kalshi_config = KalshiConnectionConfig(
        env=str(kalshi_payload.get("env", "demo")),
        api_key_id=str(kalshi_payload.get("api_key_id", "")),
        private_key_path=str(kalshi_payload.get("private_key_path", "")),
        market_ticker=str(kalshi_payload.get("market_ticker", "")),
    )

    if not kalshi_config.market_ticker:
        raise ValueError("Missing kalshi.market_ticker in config")

    bot = LiveBot(
        backtest_config=backtest_config,
        run_config=live_config,
        kalshi_config=kalshi_config,
    )
    bot.run()


if __name__ == "__main__":
    main()
