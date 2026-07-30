"""Replay backtest engine for bench-impact + possession-pace Kalshi strategy."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Tuple

from kalshi_algo.execution import SimulatedExecutor
from kalshi_algo.features import FeatureEngine
from kalshi_algo.models import (
    BacktestConfig,
    BacktestResult,
    FeatureSnapshot,
    MarketQuote,
    NBAEvent,
)
from kalshi_algo.strategy import BenchPossessionStrategy


def _max_drawdown(equity_values: List[float]) -> float:
    """Compute max drawdown in currency units from an equity series."""

    if not equity_values:
        return 0.0

    peak = equity_values[0]
    worst = 0.0
    for value in equity_values:
        peak = max(peak, value)
        worst = min(worst, value - peak)
    return worst


def _timeline(
    nba_events: List[NBAEvent],
    market_quotes: List[MarketQuote]
) -> List[Tuple[float, int, object]]:
    """Merge two streams into one deterministic timeline.

    Priority order:
    - market quote updates first (priority 0)
    - NBA events second (priority 1)

    This gives strategy decisions access to freshest quote data at shared timestamps.
    """

    rows: List[Tuple[float, int, object]] = []
    rows.extend((quote.timestamp, 0, quote) for quote in market_quotes)
    rows.extend((event.timestamp, 1, event) for event in nba_events)
    rows.sort(key=lambda row: (row[0], row[1]))
    return rows


def run_backtest(
    config: BacktestConfig,
    nba_events: List[NBAEvent],
    market_quotes: List[MarketQuote],
) -> BacktestResult:
    """Run replay simulation and return fills, equity curve, and summary metrics."""

    feature_engine = FeatureEngine(config.feature)
    strategy = BenchPossessionStrategy(config.strategy)
    executor = SimulatedExecutor(config.execution, config.initial_cash)

    latest_quote: Optional[MarketQuote] = None
    latest_snapshot: Optional[FeatureSnapshot] = None

    fills = []
    equity_curve = []
    feature_rows: List[Dict[str, float]] = []

    for timestamp, _, row in _timeline(nba_events, market_quotes):
        if isinstance(row, MarketQuote):
            latest_quote = row

            # Allow timeout/edge-decay exits on quote updates even with no new NBA event.
            if latest_snapshot is not None:
                quote_snapshot = replace(
                    latest_snapshot,
                    timestamp=timestamp,
                    stint_boundary=False,
                )
                decision = strategy.decide(
                    quote_snapshot,
                    latest_quote,
                    executor.portfolio.view(),
                )
                if decision is not None:
                    fill = executor.execute(decision, latest_quote)
                    if fill is not None:
                        fills.append(fill)

            equity_curve.append(executor.equity_point(timestamp, latest_quote))
            continue

        # Process NBA event and update features.
        nba_event = row
        latest_snapshot = feature_engine.update(nba_event)

        # Strategy needs quotes to trade. If none seen yet, continue building features.
        if latest_quote is None:
            continue

        feature_rows.append(
            {
                "timestamp": latest_snapshot.timestamp,
                "possession_rolling_avg": latest_snapshot.possession_rolling_avg,
                "possession_samples": float(latest_snapshot.possession_samples),
                "current_bench_diff": float(latest_snapshot.current_bench_diff),
                "bench_beta": latest_snapshot.bench_beta,
                "bench_corr": latest_snapshot.bench_corr,
                "stint_boundary": 1.0 if latest_snapshot.stint_boundary else 0.0,
                "last_stint_score_swing": latest_snapshot.last_stint_score_swing,
                "yes_bid": latest_quote.yes_bid,
                "yes_ask": latest_quote.yes_ask,
                "yes_mid": latest_quote.yes_mid,
                "spread": latest_quote.spread,
            }
        )

        decision = strategy.decide(
            latest_snapshot,
            latest_quote,
            executor.portfolio.view(),
        )
        if decision is not None:
            fill = executor.execute(decision, latest_quote)
            if fill is not None:
                fills.append(fill)

        equity_curve.append(executor.equity_point(timestamp, latest_quote))

    final_equity = equity_curve[-1].total_equity if equity_curve else config.initial_cash
    equity_values = [point.total_equity for point in equity_curve]

    metrics: Dict[str, float] = {
        "initial_cash": config.initial_cash,
        "final_equity": final_equity,
        "net_pnl": final_equity - config.initial_cash,
        "return_pct": ((final_equity - config.initial_cash) / config.initial_cash) * 100.0,
        "num_fills": float(len(fills)),
        "num_buy_fills": float(sum(1 for fill in fills if fill.action == "BUY")),
        "num_sell_fills": float(sum(1 for fill in fills if fill.action == "SELL")),
        "avg_signal_strength": (
            sum(fill.signal_strength for fill in fills) / float(len(fills))
            if fills
            else 0.0
        ),
        "max_drawdown": _max_drawdown(equity_values),
        "max_yes_position": (
            float(max(point.yes_position for point in equity_curve)) if equity_curve else 0.0
        ),
        "max_no_position": (
            float(max(point.no_position for point in equity_curve)) if equity_curve else 0.0
        ),
    }

    return BacktestResult(
        fills=fills,
        equity_curve=equity_curve,
        metrics=metrics,
        feature_rows=feature_rows,
    )
