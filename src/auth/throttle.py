"""Per-source-IP rolling-window failure counter.

This is a process-local primitive scoped to one Lambda execution
environment. The trade-off vs a DynamoDB-backed counter is documented
in ``.kiro/specs/server-side-web-auth/design.md`` under "Throttle
counter location" — short version, an attacker happens-to-be load-
balanced across N execution environments still gets at most
``threshold * N`` attempts per window per IP, well below useful brute-
force speed against a strong password.

Threshold semantics: ``is_blocked`` returns True iff there are
``>= threshold`` non-pruned failures in the current window. A
``record_failure`` at the threshold-th call flips the IP from
"not blocked" to "blocked" for the remainder of the window. Time
advances via ``time.monotonic`` so the counter is robust to wall-
clock jumps.
"""

from __future__ import annotations

import time
from collections import deque
from threading import Lock
from typing import Callable, Deque, Dict, Optional


class Throttle:
    """Rolling-window failure counter, scoped per source IP.

    All public methods take an internal lock so concurrent invocations
    inside one execution environment cannot race the deque mutation.
    """

    def __init__(
        self,
        window_seconds: int,
        threshold: int,
        *,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self._window: int = window_seconds
        self._threshold: int = threshold
        self._failures: Dict[str, Deque[float]] = {}
        self._lock: Lock = Lock()
        # Indirection over time.monotonic so tests can drive a fake
        # clock without monkeypatching the global module.
        self._clock: Callable[[], float] = clock or time.monotonic

    def is_blocked(self, ip: str) -> bool:
        """Return True iff ``ip`` has reached the threshold."""
        with self._lock:
            self._prune_locked(ip, self._clock())
            dq = self._failures.get(ip)
            return dq is not None and len(dq) >= self._threshold

    def record_failure(self, ip: str) -> None:
        """Record one failed authentication attempt from ``ip``."""
        with self._lock:
            now = self._clock()
            self._prune_locked(ip, now)
            self._failures.setdefault(ip, deque()).append(now)

    def reset(self, ip: str) -> None:
        """Clear the failure counter for ``ip`` (e.g. on success)."""
        with self._lock:
            self._failures.pop(ip, None)

    def _prune_locked(self, ip: str, now: float) -> None:
        """Drop entries older than ``now - window``. Caller holds lock."""
        dq = self._failures.get(ip)
        if dq is None:
            return
        cutoff = now - self._window
        # Entries are appended in monotonic order so we only need to
        # popleft from the head. The window is closed-closed: an
        # entry at exactly ``now - window`` is still in-window
        # (matches Property 8's [t-60, t] interval, design.md).
        while dq and dq[0] < cutoff:
            dq.popleft()
        if not dq:
            # Drop the empty deque so memory does not grow unboundedly
            # for one-shot IPs.
            self._failures.pop(ip, None)
