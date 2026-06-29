"""Property 7: Password_Cache call-count under timestamp sequences.

# Feature: server-side-web-auth, Property 7: password-cache call count

For all sequences of n request timestamps t_1 < t_2 < ... < t_n
against a single Lambda execution environment, the count of
secretsmanager:GetSecretValue calls equals
1 + |{i : t_i - t_last_fetch >= 300s}|.
"""

from __future__ import annotations

import json
from typing import List
from unittest.mock import MagicMock

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

import lambda_handlers.session_check_handler as handler


def _expected_fetch_count(timestamps: List[float], ttl: float = 300.0) -> int:
    """Reference implementation: count fetches a perfect cache would issue.

    Boundary: an entry exactly ``ttl`` seconds old is treated as
    expired (matches the handler's strict ``< ttl`` check).
    """
    if not timestamps:
        return 0
    fetches = 1
    last_fetch = timestamps[0]
    for t in timestamps[1:]:
        if (t - last_fetch) >= ttl:
            fetches += 1
            last_fetch = t
    return fetches


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    deltas=st.lists(
        st.floats(min_value=0.0, max_value=600.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=20,
    )
)
def test_cache_call_count_matches_ttl_window(
    monkeypatch: pytest.MonkeyPatch, deltas: List[float]
) -> None:
    from src.auth.throttle import Throttle

    handler._PASSWORD_CACHE.clear()
    monkeypatch.setattr(handler, "_THROTTLE", Throttle(window_seconds=60, threshold=10))
    monkeypatch.setenv("WEB_UI_PASSWORD_SECRET_ARN", "arn:test")

    # Build monotonically-increasing timestamps from the delta sequence.
    timestamps = [0.0]
    for d in deltas:
        timestamps.append(timestamps[-1] + d)

    sm = MagicMock()
    sm.get_secret_value.return_value = {
        "SecretString": json.dumps({"users": {"ravi": "p"}})
    }
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_secretsmanager_client", lambda: sm
    )

    cw = MagicMock()
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_cloudwatch_client", lambda: cw
    )

    # Patch time.monotonic to advance only when ``handler._load_secret``
    # checks the cache. The handler also calls ``time.monotonic`` for
    # the ``started`` timer and for the duration log; we want all those
    # extra calls inside one request to read the same timestamp so the
    # cache-check value is deterministic.
    request_idx = [0]
    fixed_per_request = list(timestamps)

    def _fake_monotonic() -> float:
        # ``request_idx`` advances explicitly between requests below.
        return fixed_per_request[request_idx[0]]

    monkeypatch.setattr(
        "lambda_handlers.session_check_handler.time.monotonic",
        _fake_monotonic,
    )

    body = json.dumps({"username": "ravi", "password": "p"})
    event_template = {
        "httpMethod": "POST",
        "body": body,
        "requestContext": {
            "requestId": "req-cache",
            "identity": {"sourceIp": "203.0.113.13"},
            "httpMethod": "POST",
        },
    }

    for i in range(len(timestamps)):
        request_idx[0] = i
        handler.lambda_handler(event_template, None)

    expected = _expected_fetch_count(timestamps, ttl=300.0)
    assert sm.get_secret_value.call_count == expected, (
        f"timestamps={timestamps!r} expected={expected} "
        f"actual={sm.get_secret_value.call_count}"
    )
