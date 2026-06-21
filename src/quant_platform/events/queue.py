"""FIFO event queue used by the synchronous backtesting engine."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator

from quant_platform.events.types import Event


class EventQueue:
    """Small FIFO queue abstraction for deterministic event processing."""

    def __init__(self) -> None:
        self._queue: deque[Event] = deque()

    def put(self, event: Event) -> None:
        """Append an event to the back of the queue."""

        self._queue.append(event)

    def get(self) -> Event | None:
        """Pop the next event or return None when the queue is empty."""

        if not self._queue:
            return None
        return self._queue.popleft()

    def drain(self) -> list[Event]:
        """Remove and return all queued events in FIFO order."""

        drained: list[Event] = []
        while self._queue:
            drained.append(self._queue.popleft())
        return drained

    def clear(self) -> None:
        """Remove all pending events."""

        self._queue.clear()

    def empty(self) -> bool:
        """Return True when no events are pending."""

        return not self._queue

    def qsize(self) -> int:
        """Return the number of pending events."""

        return len(self._queue)

    def __len__(self) -> int:
        return len(self._queue)

    def __iter__(self) -> Iterator[Event]:
        return iter(tuple(self._queue))

