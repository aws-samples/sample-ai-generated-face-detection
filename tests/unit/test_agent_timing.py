"""Unit tests for ``src.agent.tools._timing.timed``.

Covers the three contractual behaviours from Requirements 9.2, 9.3, 9.5:

1. Success path annotates ``tool_name`` and ``duration_ms`` and preserves
   the rest of the returned dict.
2. A raised exception is converted into the canonical error dict with
   ``error_code == "TOOL_EXCEPTION"``.
3. A call that exceeds the (test-overridden) soft deadline returns
   ``error_code == "TOOL_TIMEOUT"``.
"""

from __future__ import annotations

import time

import pytest

from src.agent.tools import _timing
from src.agent.tools._timing import timed


def test_success_path_annotates_tool_name_and_duration_and_preserves_keys() -> None:
    @timed("fake_tool")
    def fake_tool(*, request_id: str | None = None) -> dict:
        return {"has_exif": True, "make": "Pixel", "extra": 123}

    result = fake_tool(request_id="req-abc")

    assert result["tool_name"] == "fake_tool"
    assert isinstance(result["duration_ms"], int)
    assert result["duration_ms"] >= 0
    # Original keys survive.
    assert result["has_exif"] is True
    assert result["make"] == "Pixel"
    assert result["extra"] == 123


def test_exception_is_converted_to_tool_exception_error_dict() -> None:
    @timed("boom_tool")
    def boom_tool(*, request_id: str | None = None) -> dict:
        raise RuntimeError("something went wrong")

    result = boom_tool(request_id="req-xyz")

    assert result == {
        "tool_name": "boom_tool",
        "duration_ms": result["duration_ms"],  # just echo the recorded value
        "error_code": "TOOL_EXCEPTION",
        "error_message": "something went wrong",
    }
    assert isinstance(result["duration_ms"], int)
    assert result["duration_ms"] >= 0


def test_long_running_call_returns_tool_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    # Shrink the deadline so the test finishes in well under a second.
    monkeypatch.setattr(_timing, "TIMED_TOOL_TIMEOUT_SECONDS", 0.1)

    @timed("slow_tool")
    def slow_tool(*, request_id: str | None = None) -> dict:
        time.sleep(0.2)
        return {"should_never_be_seen": True}

    result = slow_tool(request_id="req-slow")

    assert result["tool_name"] == "slow_tool"
    assert result["error_code"] == "TOOL_TIMEOUT"
    assert "error_message" in result
    # duration_ms is pinned to the deadline (in ms) so the agent sees a
    # consistent, schema-valid value.
    assert result["duration_ms"] == 100
