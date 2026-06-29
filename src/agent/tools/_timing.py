"""Timing + safety wrapper for MCP tool functions.

Provides the :func:`timed` decorator that every MCP tool is wrapped with.
It enforces Requirement 9.2 (annotate ``tool_name`` and ``duration_ms``),
Requirement 9.3 (convert exceptions into structured error dicts), and
Requirement 9.5 (a 30 s soft deadline, returning ``error_code="TOOL_TIMEOUT"``
on overrun).

We use a :class:`concurrent.futures.ThreadPoolExecutor` with a per-call
``future.result(timeout=...)`` rather than ``signal.SIGALRM`` because
Lambda's main invocation thread can't receive SIGALRM on all runtimes.
The wrapped function is expected to be I/O bound (Bedrock, DDB, KMS), so
thread-based cancellation is the right tradeoff; CPU-bound tools simply
keep running in the background until they finish — we just return the
timeout dict to the agent in the meantime.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from functools import wraps
from typing import Any, Callable, Dict, TypeVar

from src.logger import get_logger

# Module-level knob so tests can monkeypatch a shorter deadline. Production
# keeps the Req 9.5 contract at 30 s.
TIMED_TOOL_TIMEOUT_SECONDS: float = 30.0

_logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Dict[str, Any]])


def _now_ms() -> int:
    """Monotonic wall-clock in integer milliseconds."""
    return int(time.monotonic() * 1000)


def _error_dict(
    tool_name: str,
    duration_ms: int,
    *,
    error_code: str,
    error_message: str,
) -> Dict[str, Any]:
    """Build the canonical error-shaped return dict (Req 9.3)."""
    return {
        "tool_name": tool_name,
        "duration_ms": duration_ms,
        "error_code": error_code,
        "error_message": error_message,
    }


def _log(
    *,
    tool_name: str,
    duration_ms: int,
    outcome: str,
    request_id: str | None,
) -> None:
    """Emit one structured log entry per wrapped call."""
    _logger.info(
        "mcp_tool_call",
        extra={
            "tool_name": tool_name,
            "duration_ms": duration_ms,
            "outcome": outcome,
            "request_id": request_id or "",
        },
    )


def timed(tool_name: str) -> Callable[[F], F]:
    """Wrap an MCP tool with timing, exception handling, and timeout.

    The wrapped function must accept a ``request_id`` keyword argument (it
    may also ignore it). The decorator:

    * Measures elapsed time in milliseconds.
    * On success, annotates the returned dict with ``tool_name`` and
      ``duration_ms`` (overwriting any caller-supplied values so the
      schema is canonical).
    * On raised exception, returns an error dict with
      ``error_code="TOOL_EXCEPTION"``.
    * On deadline overrun (:data:`TIMED_TOOL_TIMEOUT_SECONDS`), returns
      an error dict with ``error_code="TOOL_TIMEOUT"`` and
      ``duration_ms`` pinned to the deadline in ms so downstream reasoning
      sees a consistent value regardless of how long the thread was
      actually blocked.
    * Emits one structured log entry via :func:`src.logger.get_logger`
      with the fields ``{tool_name, duration_ms, outcome, request_id}``.
    """

    def decorator(fn: F) -> F:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            request_id = kwargs.get("request_id")
            # Read the timeout at call-time, not decorate-time, so tests
            # can monkeypatch TIMED_TOOL_TIMEOUT_SECONDS and see it take
            # effect against already-decorated functions.
            timeout = TIMED_TOOL_TIMEOUT_SECONDS
            start_ms = _now_ms()

            # ThreadPoolExecutor is cheap enough per-call. We deliberately
            # do not share a module-level executor to keep request
            # isolation tight and to avoid leaking threads between Lambda
            # invocations.
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(fn, *args, **kwargs)
                try:
                    result = future.result(timeout=timeout)
                except FuturesTimeout:
                    duration_ms = int(timeout * 1000)
                    _log(
                        tool_name=tool_name,
                        duration_ms=duration_ms,
                        outcome="timeout",
                        request_id=request_id,
                    )
                    return _error_dict(
                        tool_name,
                        duration_ms,
                        error_code="TOOL_TIMEOUT",
                        error_message=(
                            f"{tool_name} exceeded the {timeout:.1f}s soft deadline"
                        ),
                    )
                except Exception as exc:  # noqa: BLE001 — deliberate catch-all per Req 9.3
                    duration_ms = _now_ms() - start_ms
                    _log(
                        tool_name=tool_name,
                        duration_ms=duration_ms,
                        outcome="error",
                        request_id=request_id,
                    )
                    return _error_dict(
                        tool_name,
                        duration_ms,
                        error_code="TOOL_EXCEPTION",
                        error_message=str(exc),
                    )

            duration_ms = _now_ms() - start_ms

            if not isinstance(result, dict):
                # Tools must return dicts; if not, surface the schema
                # violation as a TOOL_EXCEPTION so the agent never sees a
                # non-conforming payload.
                _log(
                    tool_name=tool_name,
                    duration_ms=duration_ms,
                    outcome="error",
                    request_id=request_id,
                )
                return _error_dict(
                    tool_name,
                    duration_ms,
                    error_code="TOOL_EXCEPTION",
                    error_message=(
                        f"{tool_name} returned {type(result).__name__}, expected dict"
                    ),
                )

            # Req 9.2: annotate canonical fields, overwriting any stale
            # values the tool may have included itself.
            result["tool_name"] = tool_name
            result["duration_ms"] = duration_ms

            _log(
                tool_name=tool_name,
                duration_ms=duration_ms,
                outcome="success",
                request_id=request_id,
            )
            return result

        return wrapper  # type: ignore[return-value]

    return decorator
