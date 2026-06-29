"""Property 4: every response carries the CORS triplet.

# Feature: server-side-web-auth, Property 4: CORS triplet on every response
"""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import MagicMock

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

import lambda_handlers.session_check_handler as handler


SECRET_USERNAME = "ravi"
SECRET_PASSWORD = "hunter2"


@pytest.fixture(autouse=True)
def _stub_cw(monkeypatch: pytest.MonkeyPatch):
    cw = MagicMock()
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_cloudwatch_client", lambda: cw
    )
    yield


def _event(method: str, body: Any) -> Dict[str, Any]:
    if isinstance(body, (dict, list)):
        body = json.dumps(body)
    return {
        "httpMethod": method,
        "body": body,
        "requestContext": {
            "requestId": "req-cors",
            "identity": {"sourceIp": "203.0.113.9"},
            "httpMethod": method,
        },
    }


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    method=st.sampled_from(["POST", "OPTIONS"]),
    body=st.one_of(
        # Valid body.
        st.fixed_dictionaries(
            {
                "username": st.text(min_size=1, max_size=32),
                "password": st.text(min_size=1, max_size=32),
            }
        ),
        # Missing field.
        st.fixed_dictionaries(
            {"password": st.text(min_size=1, max_size=32)}
        ),
        # Non-JSON.
        st.text(min_size=1, max_size=32),
        # Empty.
        st.just(None),
    ),
    secret_state=st.sampled_from(["present", "malformed"]),
)
def test_every_response_carries_cors_triplet(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    body: Any,
    secret_state: str,
) -> None:
    from src.auth.throttle import Throttle

    handler._PASSWORD_CACHE.clear()
    monkeypatch.setattr(handler, "_THROTTLE", Throttle(window_seconds=60, threshold=10))
    monkeypatch.setenv("WEB_UI_PASSWORD_SECRET_ARN", "arn:test")

    sm = MagicMock()
    if secret_state == "present":
        sm.get_secret_value.return_value = {
            "SecretString": json.dumps(
                {"username": SECRET_USERNAME, "password": SECRET_PASSWORD}
            )
        }
    else:
        sm.get_secret_value.return_value = {"SecretString": "not-json"}
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_secretsmanager_client", lambda: sm
    )

    resp = handler.lambda_handler(_event(method, body), None)

    headers_lower = {k.lower(): v for k, v in resp["headers"].items()}
    assert "access-control-allow-origin" in headers_lower
    assert headers_lower.get("access-control-allow-credentials") == "true"
    assert "access-control-allow-methods" in headers_lower
