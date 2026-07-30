"""Simulated execution model used by replay backtests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from kalshi_algo.models import EquityPoint, ExecutionConfig, Fill, MarketQuote, TradeDecision
from kalshi_algo.strategy import PortfolioView


@dataclass
class Portfolio:
    """Simple long-only YES/NO inventory and cash ledger."""

    cash: float
    yes_position: int = 0
    no_position: int = 0
    yes_open_timestamp: Optional[float] = None
    no_open_timestamp: Optional[float] = None

    def view(self) -> PortfolioView:
        """Return read-only subset for strategy decisions."""

        return PortfolioView(
            yes_position=self.yes_position,
            no_position=self.no_position,
            yes_open_timestamp=self.yes_open_timestamp,
            no_open_timestamp=self.no_open_timestamp,
        )


class SimulatedExecutor:
    """Apply strategy decisions against quote snapshots with slippage + fees."""

    def __init__(self, config: ExecutionConfig, initial_cash: float):
        self.config = config
        self.portfolio = Portfolio(cash=initial_cash)

    def _fill_price(self, decision: TradeDecision, quote: MarketQuote) -> float:
        """Compute deterministic fill price in cents for BUY/SELL and YES/NO."""

        slippage = self.config.slippage_cents

        if decision.action == "BUY" and decision.side == "YES":
            return min(100.0, quote.yes_ask + slippage)
        if decision.action == "SELL" and decision.side == "YES":
            return max(0.0, quote.yes_bid - slippage)
        if decision.action == "BUY" and decision.side == "NO":
            return min(100.0, quote.no_ask + slippage)
        if decision.action == "SELL" and decision.side == "NO":
            return max(0.0, quote.no_bid - slippage)

        raise ValueError(f"Unsupported decision: {decision}")

    def _apply_fill_to_portfolio(self, fill: Fill) -> bool:
        """Update cash/inventory state; return False if fill is invalid."""

        notional = fill.price * float(fill.count)
        fee_total = fill.fee * float(fill.count)

        if fill.action == "BUY" and fill.side == "YES":
            self.portfolio.cash -= (notional + fee_total)
            if self.portfolio.yes_position == 0:
                self.portfolio.yes_open_timestamp = fill.timestamp
            self.portfolio.yes_position += fill.count
            return True

        if fill.action == "SELL" and fill.side == "YES":
            if self.portfolio.yes_position < fill.count:
                return False
            self.portfolio.cash += (notional - fee_total)
            self.portfolio.yes_position -= fill.count
            if self.portfolio.yes_position == 0:
                self.portfolio.yes_open_timestamp = None
            return True

        if fill.action == "BUY" and fill.side == "NO":
            self.portfolio.cash -= (notional + fee_total)
            if self.portfolio.no_position == 0:
                self.portfolio.no_open_timestamp = fill.timestamp
            self.portfolio.no_position += fill.count
            return True

        if fill.action == "SELL" and fill.side == "NO":
            if self.portfolio.no_position < fill.count:
                return False
            self.portfolio.cash += (notional - fee_total)
            self.portfolio.no_position -= fill.count
            if self.portfolio.no_position == 0:
                self.portfolio.no_open_timestamp = None
            return True

        return False

    def execute_with_price(
        self,
        decision: TradeDecision,
        quote: MarketQuote,
        price_override: Optional[float] = None,
    ) -> Optional[Fill]:
        """Attempt execution with optional explicit price override."""

        if decision.count <= 0:
            return None

        fill = Fill(
            timestamp=decision.timestamp,
            action=decision.action,
            side=decision.side,
            count=decision.count,
            price=(
                float(price_override)
                if price_override is not None
                else self._fill_price(decision, quote)
            ),
            fee=self.config.fee_per_contract,
            reason=decision.reason,
            signal_strength=decision.signal_strength,
        )

        if not self._apply_fill_to_portfolio(fill):
            return None
        return fill

    def execute(self, decision: TradeDecision, quote: MarketQuote) -> Optional[Fill]:
        """Attempt to execute one decision at default modelled fill price."""

        return self.execute_with_price(decision, quote, price_override=None)

    def equity_point(self, timestamp: float, quote: MarketQuote) -> EquityPoint:
        """Mark current portfolio to latest mid prices."""

        total_equity = (
            self.portfolio.cash
            + (self.portfolio.yes_position * quote.yes_mid)
            + (self.portfolio.no_position * quote.no_mid)
        )
        return EquityPoint(
            timestamp=timestamp,
            cash=self.portfolio.cash,
            yes_position=self.portfolio.yes_position,
            no_position=self.portfolio.no_position,
            yes_mid=quote.yes_mid,
            no_mid=quote.no_mid,
            total_equity=total_equity,
        )
