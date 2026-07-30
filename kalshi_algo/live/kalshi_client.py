"""Thin wrapper around Kalshi's official Python SDK.

This module is intentionally defensive because SDK method names can change between versions.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

from kalshi_algo.models import MarketQuote


@dataclass(frozen=True)
class KalshiConnectionConfig:
    """Connection settings for demo/prod Kalshi environments."""

    env: str
    api_key_id: str
    private_key_path: str
    market_ticker: str

    @property
    def host(self) -> str:
        """Resolve REST host by environment."""

        if self.env == "demo":
            return "https://demo-api.kalshi.co/trade-api/v2"
        return "https://api.kalshi.com/trade-api/v2"


class KalshiClient:
    """REST client wrapper with relaxed compatibility handling."""

    def __init__(self, config: KalshiConnectionConfig):
        self.config = config
        self._exchange = self._build_exchange_client()

    def _build_exchange_client(self) -> Any:
        """Create SDK exchange client, raising actionable errors if unavailable."""

        try:
            sync_module = importlib.import_module("kalshi_python_sync")
        except ImportError as exc:
            raise RuntimeError(
                "Kalshi SDK missing. Install with: pip install kalshi_python_sync"
            ) from exc

        try:
            configuration_cls = getattr(sync_module, "Configuration")
            api_client_cls = getattr(sync_module, "ApiClient")
        except AttributeError as exc:
            raise RuntimeError(
                "kalshi_python_sync missing Configuration/ApiClient symbols."
            ) from exc

        # Try both common import paths for ExchangeApi.
        exchange_api_cls = None
        for module_name in (
            "kalshi_python_sync.api.exchange_api",
            "kalshi_python_sync.api",
        ):
            try:
                candidate_module = importlib.import_module(module_name)
            except ImportError:
                continue
            exchange_api_cls = getattr(candidate_module, "ExchangeApi", None)
            if exchange_api_cls is not None:
                break

        if exchange_api_cls is None:
            raise RuntimeError("Unable to locate ExchangeApi class in kalshi_python_sync.")

        # Configure host and authentication details.
        configuration = configuration_cls(host=self.config.host)

        # Most SDK versions support these auth slots directly.
        if hasattr(configuration, "api_key"):
            configuration.api_key["KALSHI-ACCESS-KEY"] = self.config.api_key_id
        if hasattr(configuration, "api_key_prefix"):
            configuration.api_key_prefix["KALSHI-ACCESS-KEY"] = ""

        # Some SDK versions read key path from this field.
        if hasattr(configuration, "key_file"):
            configuration.key_file = self.config.private_key_path
        if hasattr(configuration, "private_key_path"):
            configuration.private_key_path = self.config.private_key_path

        api_client = api_client_cls(configuration)
        return exchange_api_cls(api_client)

    def _call_first_available(
        self,
        method_names: Iterable[str],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Call first method name that exists on the exchange client."""

        last_error: Optional[Exception] = None
        for name in method_names:
            method = getattr(self._exchange, name, None)
            if method is None:
                continue
            try:
                return method(*args, **kwargs)
            except TypeError as exc:
                # Save and continue trying alternate method names/signatures.
                last_error = exc
                continue
        if last_error is not None:
            raise last_error
        raise RuntimeError(f"None of these methods exist: {list(method_names)}")

    def get_orderbook_raw(self, ticker: Optional[str] = None) -> Dict[str, Any]:
        """Fetch raw orderbook payload for one market ticker."""

        market_ticker = ticker or self.config.market_ticker

        # Try common signatures used across SDK versions.
        try:
            return self._call_first_available(
                ["get_orderbook", "get_market_orderbook"],
                ticker=market_ticker,
            )
        except TypeError:
            return self._call_first_available(
                ["get_orderbook", "get_market_orderbook"],
                market_ticker,
            )

    def _extract_top_price(
        self,
        side_book: Any,
        pick_highest: bool,
    ) -> Optional[float]:
        """Extract top-of-book price from multiple possible payload formats."""

        # Example formats handled:
        # - [ [price, size], [price, size], ... ]
        # - [ {"price": 53, "size": 10}, ... ]
        # - {"price": 53, "size": 10}
        if side_book is None:
            return None

        if isinstance(side_book, dict):
            price = side_book.get("price")
            return float(price) if price is not None else None

        if not isinstance(side_book, list) or not side_book:
            return None

        prices = []
        for level in side_book:
            if isinstance(level, dict) and level.get("price") is not None:
                prices.append(float(level["price"]))
            elif isinstance(level, list) and level:
                prices.append(float(level[0]))

        if not prices:
            return None
        return max(prices) if pick_highest else min(prices)

    def latest_quote(self, ticker: Optional[str] = None) -> MarketQuote:
        """Return normalized top-of-book quote as MarketQuote."""

        payload = self.get_orderbook_raw(ticker=ticker)

        # Try direct fields first.
        yes_bid = payload.get("yes_bid")
        yes_ask = payload.get("yes_ask")

        # Fallback to nested orderbook structures.
        if yes_bid is None or yes_ask is None:
            book = payload.get("orderbook", payload)
            yes_book = book.get("yes", {}) if isinstance(book, dict) else {}
            yes_bids = yes_book.get("bids") if isinstance(yes_book, dict) else None
            yes_asks = yes_book.get("asks") if isinstance(yes_book, dict) else None
            yes_bid = self._extract_top_price(yes_bids, pick_highest=True)
            yes_ask = self._extract_top_price(yes_asks, pick_highest=False)

        if yes_bid is None or yes_ask is None:
            raise RuntimeError(f"Unable to parse YES bid/ask from payload: {payload}")

        return MarketQuote(
            timestamp=time.time(),
            yes_bid=float(yes_bid),
            yes_ask=float(yes_ask),
            last_price=(
                float(payload["last_price"])
                if isinstance(payload, dict) and payload.get("last_price") is not None
                else None
            ),
        )

    def place_limit_order(
        self,
        side: str,
        action: str,
        count: int,
        price: float,
        ticker: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submit limit order using best-effort SDK compatibility handling."""

        if count <= 0:
            raise ValueError("count must be positive")

        market_ticker = ticker or self.config.market_ticker
        payload = {
            "ticker": market_ticker,
            "side": side.upper(),
            "action": action.upper(),
            "type": "limit",
            "count": int(count),
            "price": float(price),
        }

        # Try common function names / request signatures.
        try:
            return self._call_first_available(["create_order", "post_order"], body=payload)
        except TypeError:
            try:
                return self._call_first_available(
                    ["create_order", "post_order"],
                    create_order_request=payload,
                )
            except TypeError:
                return self._call_first_available(["create_order", "post_order"], payload)
