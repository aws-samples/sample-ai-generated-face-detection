"""Property 8: throttle state matches rolling-window failure count.

# Feature: server-side-web-auth, Property 8: throttle rolling-window state

For all sequences of (t, ip, outcome) events delivered to Throttle,
after each event is_blocked(ip) equals
(count(failures from ip in [t-60, t]) >= 10), AND a successful
outcome zeroes the counter.
"""

from __future__ import annotations

from typing import List, Tuple

from hypothesis import given, settings, strategies as st

from src.auth.throttle import Throttle


_Event = Tuple[float, str, str]  # (timestamp, ip, outcome)


def _expected_blocked(events: List[_Event], at_idx: int) -> bool:
    """Reference: walk events up to at_idx and compute is_blocked for events[at_idx].ip."""
    t, ip, _ = events[at_idx]
    last_reset_t = -1.0
    for et, eip, eo in events[: at_idx + 1]:
        if eip == ip and eo == "success":
            last_reset_t = et
    failures_in_window = 0
    for et, eip, eo in events[: at_idx + 1]:
        if eip != ip or eo != "failure":
            continue
        if et <= last_reset_t:
            continue
        if t - 60.0 <= et <= t:
            failures_in_window += 1
    return failures_in_window >= 10


@settings(max_examples=100, deadline=None)
@given(
    deltas=st.lists(
        st.floats(min_value=0.0, max_value=120.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=30,
    ),
    ips=st.lists(
        st.sampled_from(["1.1.1.1", "2.2.2.2", "3.3.3.3"]), min_size=1, max_size=30
    ),
    outcomes=st.lists(
        st.sampled_from(["failure", "success"]), min_size=1, max_size=30
    ),
)
def test_throttle_state_matches_reference(
    deltas: List[float], ips: List[str], outcomes: List[str]
) -> None:
    n = min(len(deltas), len(ips), len(outcomes))
    if n == 0:
        return

    timestamps = [0.0]
    for d in deltas[:n]:
        timestamps.append(timestamps[-1] + d)

    events: List[_Event] = list(
        zip(timestamps[1 : n + 1], ips[:n], outcomes[:n])
    )

    # Drive the throttle off a fake clock so each event lands at its
    # own deterministic monotonic timestamp.
    current_time = [0.0]

    def clock() -> float:
        return current_time[0]

    throttle = Throttle(window_seconds=60, threshold=10, clock=clock)

    for i, (t, ip, outcome) in enumerate(events):
        current_time[0] = t
        if outcome == "failure":
            throttle.record_failure(ip)
        elif outcome == "success":
            throttle.reset(ip)

        # Compare to the reference implementation.
        expected = _expected_blocked(events, i)
        assert throttle.is_blocked(ip) == expected, (
            f"event {i}: t={t}, ip={ip}, outcome={outcome} -> "
            f"expected={expected}, actual={throttle.is_blocked(ip)}"
        )
