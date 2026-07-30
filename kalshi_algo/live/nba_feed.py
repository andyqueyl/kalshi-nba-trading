"""NBA feed adapters for live bot mode.

This project ships with a replay feed out of the box. A true live feed adapter can be
implemented later by plugging your preferred play-by-play endpoint into the same interface.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Iterator, List

from kalshi_algo.io_utils import load_nba_events
from kalshi_algo.models import NBAEvent


class ReplayNBAFeed:
    """Yield normalized NBA events from JSONL replay data in timestamp order."""

    def __init__(self, path: str, realtime: bool = False, speed: float = 1.0):
        self.path = path
        self.realtime = realtime
        self.speed = speed

    def events(self) -> Iterator[NBAEvent]:
        """Iterate through replay events; optionally sleep between events."""

        rows = load_nba_events(self.path)
        if not rows:
            return

        # Emit quickly by default; in realtime mode, preserve recorded gaps.
        previous_timestamp = rows[0].timestamp
        for event in rows:
            if self.realtime:
                delay = max(0.0, (event.timestamp - previous_timestamp) / self.speed)
                if delay > 0.0:
                    time.sleep(delay)
                previous_timestamp = event.timestamp
            yield event


class LiveNBAPoller:
    """Stub for true live play-by-play polling.

    Replace `next_events` implementation with your selected data source and ensure it
    outputs dictionaries compatible with `NBAEvent.from_dict`.
    """

    def __init__(self, game_id: str, poll_seconds: float = 2.0):
        self.game_id = game_id
        self.poll_seconds = poll_seconds

    def next_events(self) -> List[NBAEvent]:
        """Fetch new events since the last poll.

        A concrete implementation should:
        1) poll upstream play-by-play API,
        2) convert payload into normalized NBAEvent records,
        3) return only unseen events.
        """

        raise NotImplementedError(
            "Implement LiveNBAPoller.next_events with your chosen NBA data source."
        )
