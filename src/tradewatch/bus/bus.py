"""EventBus: the one way components talk to each other.

Components depend on the EventBus *Protocol*, not on a concrete class. Today
InMemoryBus dispatches synchronously inside one process. In v2, a
RedisStreamsBus can implement the same two methods and nothing else changes.
This is the "ports and adapters" (hexagonal) idea.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Protocol

from pydantic import BaseModel

Handler = Callable[[BaseModel], None]


class EventBus(Protocol):
    def publish(self, topic: str, event: BaseModel) -> None: ...

    def subscribe(self, topic: str, handler: Handler) -> None: ...


class InMemoryBus:
    """Synchronous pub/sub. publish() calls every subscriber before returning.

    Handlers may publish new events (e.g. a detector publishing an alert);
    those are dispatched immediately, depth-first.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, list[Handler]] = defaultdict(list)
        self.published: dict[str, int] = defaultdict(int)  # simple metrics

    def publish(self, topic: str, event: BaseModel) -> None:
        self.published[topic] += 1
        for handler in self._handlers[topic]:
            handler(event)

    def subscribe(self, topic: str, handler: Handler) -> None:
        self._handlers[topic].append(handler)
