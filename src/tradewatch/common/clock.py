"""Simulated clock.

The simulator never reads the wall clock. Time only moves when we call
advance(), so a run with the same seed always produces the same events.
"""

NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000


def seconds(s: float) -> int:
    """Convert seconds to integer nanoseconds."""
    return int(s * NS_PER_SECOND)


class SimClock:
    def __init__(self, start_ns: int = 0) -> None:
        self._now = start_ns

    @property
    def now(self) -> int:
        return self._now

    def advance(self, delta_ns: int) -> int:
        if delta_ns < 0:
            raise ValueError("time cannot go backwards")
        self._now += delta_ns
        return self._now
