"""A small in-process failure counter used to slow down password guessing.

Counts live in memory, so each API process keeps its own. That is enough for a single
API process; running several replicas would need a shared store (PostgreSQL or Redis).
"""

import time
from collections import deque
from collections.abc import Callable
from threading import Lock

_SWEEP_THRESHOLD = 10_000


class FailureLimiter:
    """Blocks a key after `max_failures` failures within `window_seconds`."""

    def __init__(
        self,
        max_failures: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_failures = max_failures
        self._window = window_seconds
        self._clock = clock
        self._failures: dict[str, deque[float]] = {}
        self._lock = Lock()

    def _recent(self, key: str, now: float) -> deque[float]:
        failures = self._failures.get(key)
        if failures is None:
            return deque()
        while failures and failures[0] <= now - self._window:
            failures.popleft()
        if not failures:
            del self._failures[key]
        return failures

    def retry_after(self, key: str) -> int:
        """Seconds until the key may try again; 0 when it is not blocked."""
        with self._lock:
            now = self._clock()
            failures = self._recent(key, now)
            if len(failures) < self._max_failures:
                return 0
            return max(1, int(failures[0] + self._window - now) + 1)

    def record_failure(self, key: str) -> None:
        with self._lock:
            now = self._clock()
            if len(self._failures) >= _SWEEP_THRESHOLD:
                # Many distinct keys (e.g. an email spray): drop the ones that have expired.
                for stale_key in list(self._failures):
                    self._recent(stale_key, now)
            self._recent(key, now)
            self._failures.setdefault(key, deque()).append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
