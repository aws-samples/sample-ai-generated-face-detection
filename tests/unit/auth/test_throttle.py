"""Unit tests for ``src.auth.throttle.Throttle``.

The Throttle class is driven from a fake clock to remove wall-clock
flakiness from the tests.
"""

from __future__ import annotations

from src.auth.throttle import Throttle


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _make(threshold: int = 10, window_seconds: int = 60) -> tuple[Throttle, _FakeClock]:
    clk = _FakeClock()
    return Throttle(window_seconds=window_seconds, threshold=threshold, clock=clk), clk


def test_below_threshold_is_not_blocked() -> None:
    t, _ = _make()
    for _ in range(9):
        t.record_failure("1.2.3.4")
    assert t.is_blocked("1.2.3.4") is False


def test_at_threshold_is_blocked() -> None:
    t, _ = _make()
    for _ in range(10):
        t.record_failure("1.2.3.4")
    assert t.is_blocked("1.2.3.4") is True


def test_one_second_past_window_unblocks_once_entries_age_out() -> None:
    t, clk = _make()
    for _ in range(10):
        t.record_failure("1.2.3.4")
    assert t.is_blocked("1.2.3.4") is True
    # Advance one second past the window so all 10 entries are stale.
    clk.advance(61.0)
    assert t.is_blocked("1.2.3.4") is False


def test_reset_zeroes_the_counter() -> None:
    t, _ = _make()
    for _ in range(10):
        t.record_failure("1.2.3.4")
    t.reset("1.2.3.4")
    assert t.is_blocked("1.2.3.4") is False


def test_two_ips_do_not_interfere() -> None:
    t, _ = _make()
    for _ in range(10):
        t.record_failure("1.1.1.1")
    assert t.is_blocked("1.1.1.1") is True
    assert t.is_blocked("2.2.2.2") is False


def test_60_second_boundary_is_inclusive_on_the_recent_side() -> None:
    # An entry exactly 60s old is still within the window and counts.
    t, clk = _make()
    t.record_failure("1.2.3.4")  # at t=0
    clk.advance(60.0)             # now t=60.0, entry is exactly 60s old
    # One in-window failure, eight more bringing us to 9 total.
    for _ in range(8):
        t.record_failure("1.2.3.4")
    assert t.is_blocked("1.2.3.4") is False
    # The 10th tip us over.
    t.record_failure("1.2.3.4")
    assert t.is_blocked("1.2.3.4") is True


def test_reset_unknown_ip_is_a_no_op() -> None:
    # Defensive — reset() should not crash on an IP it has never seen.
    t, _ = _make()
    t.reset("never-seen")
    assert t.is_blocked("never-seen") is False


def test_record_failure_after_window_does_not_carry_old_state() -> None:
    t, clk = _make()
    for _ in range(5):
        t.record_failure("1.2.3.4")
    clk.advance(120.0)  # well past the window
    t.record_failure("1.2.3.4")
    assert t.is_blocked("1.2.3.4") is False
