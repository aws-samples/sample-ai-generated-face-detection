"""Property 10: log + metric correctness, no secret material in logs.

# Feature: server-side-web-auth, Property 10: log + metric correctness, no secret leakage

Every handler invocation emits exactly one structured JSON log line
with the required fields and exactly one CloudWatch metric data
point, and the log line contains no substring equal to the submitted
password, the secret password, or SESSION_SECRET (when each is
non-empty).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

import lambda_handlers.session_check_handler as handler
from src.auth.session_secret import SESSION_SECRET


SECRET_USERNAME = "ravi"
SECRET_PASSWORD = "hunter2-the-fixture-password"

_VALID_OUTCOMES = {
    "success",
    "invalid_credentials",
    "rate_limited",
    "malformed_request",
    "secret_unavailable",
}


def _event(body: Any) -> Dict[str, Any]:
    if isinstance(body, (dict, list)):
        body = json.dumps(body)
    return {
        "httpMethod": "POST",
        "body": body,
        "requestContext": {
            "requestId": "req-log",
            "identity": {"sourceIp": "203.0.113.15"},
            "httpMethod": "POST",
        },
    }


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    body=st.one_of(
        # Valid creds.
        st.just({"username": SECRET_USERNAME, "password": SECRET_PASSWORD}),
        # Wrong password.
        st.fixed_dictionaries(
            {
                "username": st.just(SECRET_USERNAME),
                "password": st.text(min_size=8, max_size=32).filter(
                    lambda s: s != SECRET_PASSWORD
                ),
            }
        ),
        # Unknown username.
        st.fixed_dictionaries(
            {
                "username": st.text(min_size=2, max_size=16).filter(
                    lambda s: s not in (SECRET_USERNAME, "admin")
                ),
                "password": st.text(min_size=8, max_size=32),
            }
        ),
        # Malformed body.
        st.text(min_size=1, max_size=32),
    ),
)
def test_log_and_metric_correctness(
    monkeypatch: pytest.MonkeyPatch,
    body: Any,
) -> None:
    from src.auth.throttle import Throttle

    handler._PASSWORD_CACHE.clear()
    monkeypatch.setattr(handler, "_THROTTLE", Throttle(window_seconds=60, threshold=10))
    monkeypatch.setenv("WEB_UI_PASSWORD_SECRET_ARN", "arn:test")

    sm = MagicMock()
    sm.get_secret_value.return_value = {
        "SecretString": json.dumps(
            {"users": {SECRET_USERNAME: SECRET_PASSWORD, "admin": SECRET_PASSWORD}}
        )
    }
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_secretsmanager_client", lambda: sm
    )

    cw_calls: List[Dict[str, Any]] = []

    def _spy_put_metric_data(**kwargs: Any) -> None:
        cw_calls.append(kwargs)

    cw = MagicMock()
    cw.put_metric_data.side_effect = _spy_put_metric_data
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_cloudwatch_client", lambda: cw
    )

    # Capture log records directly via a dedicated handler — Hypothesis
    # iterations share the caplog fixture across the whole test
    # function, and clearing it does not always settle to a single
    # record under fast iteration.
    captured: List[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.name == "lambda_handlers.session_check_handler":
                captured.append(record)

    cap = _Capture()
    cap.setLevel(logging.INFO)
    handler._logger.addHandler(cap)
    try:
        handler.lambda_handler(_event(body), None)
    finally:
        handler._logger.removeHandler(cap)

    records = [r for r in captured if r.getMessage() == "session_check"]
    assert len(records) == 1, f"expected exactly 1 log line, got {len(records)}"
    rec = records[0]
    for field in ("event", "request_id", "source_ip", "username", "outcome", "duration_ms"):
        assert hasattr(rec, field), f"log record missing field {field!r}"
    assert rec.outcome in _VALID_OUTCOMES

    # Exactly one CloudWatch metric data point.
    assert len(cw_calls) == 1
    payload = cw_calls[0]
    assert payload["Namespace"] == "sample-ai-generated-face-detection/Auth"
    metric_data = payload["MetricData"]
    assert len(metric_data) == 1
    assert metric_data[0]["MetricName"] == "SessionCheckOutcome"
    dims = metric_data[0]["Dimensions"]
    assert {"Name": "Outcome", "Value": rec.outcome} in dims

    submitted_user = ""
    submitted_pass = ""
    if isinstance(body, dict):
        submitted_user = body.get("username") or ""
        submitted_pass = body.get("password") or ""

    # The handler legitimately logs ``username`` (Req 11.1) and a
    # bounded set of ``outcome`` literals (Req 11.1). If the property
    # test happens to generate a password that is a substring of the
    # username or one of those outcome literals, the field will trip
    # the check tautologically. Exclude those edge cases — they are
    # not the leak we are guarding against.
    _NEUTRAL_LITERALS = (
        submitted_user,
        "success",
        "invalid_credentials",
        "rate_limited",
        "malformed_request",
        "secret_unavailable",
        "session_check",
    )

    def _is_unlikely_to_be_in_logs(secret: str) -> bool:
        if not secret:
            return False
        for lit in _NEUTRAL_LITERALS:
            if lit and secret in lit:
                return False
        return True

    forbidden = [
        s
        for s in (submitted_pass, SECRET_PASSWORD, SESSION_SECRET)
        if _is_unlikely_to_be_in_logs(s)
    ]

    inspectable_fields: List[str] = []
    for field in ("request_id", "source_ip", "username", "outcome", "event"):
        v = getattr(rec, field, None)
        if isinstance(v, str):
            inspectable_fields.append(v)
    inspectable_fields.append(rec.getMessage())
    rendered = "\n".join(inspectable_fields)
    for f in forbidden:
        assert f not in rendered, (
            f"log fields contain forbidden substring: {f!r} in {rendered!r}"
        )
