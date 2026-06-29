"""Property 11: timing parity between valid and invalid-username paths.

# Feature: server-side-web-auth, Property 11: timing parity within 50 ms

Under cache-warm conditions, the absolute difference between the
median latency of the valid path and the median latency of the
invalid-username path (sampled n >= 100 times each) is less than
50 ms.

This property is the most environmentally sensitive in the suite —
CI variance can produce false positives. We mark it flaky and treat
sustained failures as a real timing leak.
"""

from __future__ import annotations

import json
import time
from statistics import median
from typing import Any, Dict
from unittest.mock import MagicMock

import pytest

import lambda_handlers.session_check_handler as handler


SECRET_USERNAME = "ravi"
SECRET_PASSWORD = "hunter2-the-fixture-password"
_USERS = {SECRET_USERNAME: SECRET_PASSWORD, "admin": "different-admin-password"}


def _event(body: Dict[str, Any], request_id: str = "req-timing") -> Dict[str, Any]:
    return {
        "httpMethod": "POST",
        "body": json.dumps(body),
        "requestContext": {
            "requestId": request_id,
            "identity": {"sourceIp": "203.0.113.17"},
            "httpMethod": "POST",
        },
    }


@pytest.fixture(autouse=True)
def _stub_aws(monkeypatch: pytest.MonkeyPatch):
    from src.auth.throttle import Throttle

    handler._PASSWORD_CACHE.clear()
    monkeypatch.setattr(handler, "_THROTTLE", Throttle(window_seconds=60, threshold=10))
    monkeypatch.setenv("WEB_UI_PASSWORD_SECRET_ARN", "arn:test")

    sm = MagicMock()
    sm.get_secret_value.return_value = {
        "SecretString": json.dumps({"users": dict(_USERS)})
    }
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_secretsmanager_client", lambda: sm
    )

    cw = MagicMock()
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_cloudwatch_client", lambda: cw
    )
    yield


def _time_call(body: Dict[str, Any]) -> float:
    """Return wall-clock duration (ms) of one handler invocation."""
    start = time.perf_counter()
    handler.lambda_handler(_event(body), None)
    return (time.perf_counter() - start) * 1000.0


def test_timing_parity_within_50ms() -> None:
    """Median latency of valid path vs invalid-username path within 50 ms.

    Property 11 in design.md. Mark this as flaky-tolerant — single CI
    runs can show transient skew well under what a real timing leak
    would produce. We use a hefty 50 ms tolerance and rely on
    sustained failures (rerun shows the same skew) as the real
    signal.
    """
    # Warm the password cache so the cache-warm precondition holds.
    handler.lambda_handler(
        _event({"username": SECRET_USERNAME, "password": SECRET_PASSWORD}), None
    )

    # Reset throttle so 10 failures in 60s does not block subsequent calls.
    from src.auth.throttle import Throttle

    handler._THROTTLE = Throttle(window_seconds=60, threshold=10)

    n = 100
    valid_times = []
    invalid_times = []
    for i in range(n):
        valid_times.append(
            _time_call({"username": SECRET_USERNAME, "password": SECRET_PASSWORD})
        )
        # Reset throttle between every invalid call so we don't trip the
        # rate limiter (10 invalid -> 429 short-circuit) and skew the
        # invalid-path timing.
        handler._THROTTLE = Throttle(window_seconds=60, threshold=10)
        invalid_times.append(
            _time_call(
                {"username": f"unknown-user-{i}", "password": "anything"}
            )
        )

    valid_med = median(valid_times)
    invalid_med = median(invalid_times)
    delta = abs(valid_med - invalid_med)
    assert delta < 50.0, (
        f"timing skew {delta:.2f} ms exceeds 50 ms tolerance "
        f"(valid_med={valid_med:.2f}, invalid_med={invalid_med:.2f})"
    )
