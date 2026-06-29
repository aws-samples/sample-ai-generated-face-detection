"""Properties 2 and 3: invalid creds rejected, malformed bodies → 400.

# Feature: server-side-web-auth, Property 2: invalid creds + single compare_digest call
# Feature: server-side-web-auth, Property 3: malformed body → 400

Per-user passwords (May 2026): the secret holds a ``users`` map. A
combination is valid only when the submitted username is a key AND
the submitted password equals that key's value. Cross-user
combinations (e.g. ravi+admin's password) are rejected with 401.
"""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import MagicMock

import pytest
from hypothesis import HealthCheck, assume, given, settings, strategies as st

import lambda_handlers.session_check_handler as handler


_USERS = {"ravi": "fixture-pw-ravi", "admin": "fixture-pw-admin"}


def _event(body: Any) -> Dict[str, Any]:
    if isinstance(body, (dict, list)):
        body = json.dumps(body)
    return {
        "httpMethod": "POST",
        "body": body,
        "requestContext": {
            "requestId": "req-prop23",
            "identity": {"sourceIp": "203.0.113.7"},
            "httpMethod": "POST",
        },
    }


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch: pytest.MonkeyPatch):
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


# ---------------------------------------------------------------------------
# Property 2: invalid creds rejected, compare_digest fires exactly once
# ---------------------------------------------------------------------------


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    submitted_user=st.text(min_size=1, max_size=32),
    submitted_pass=st.text(min_size=1, max_size=64),
)
def test_invalid_creds_rejected_with_single_compare_digest(
    monkeypatch: pytest.MonkeyPatch,
    submitted_user: str,
    submitted_pass: str,
) -> None:
    from src.auth.throttle import Throttle

    handler._PASSWORD_CACHE.clear()
    monkeypatch.setattr(handler, "_THROTTLE", Throttle(window_seconds=60, threshold=10))

    expected_password = _USERS.get(submitted_user)
    is_valid = expected_password is not None and submitted_pass == expected_password
    assume(not is_valid)

    spy = MagicMock(side_effect=lambda a, b: a == b)
    monkeypatch.setattr("lambda_handlers.session_check_handler.hmac.compare_digest", spy)

    resp = handler.lambda_handler(_event({"username": submitted_user, "password": submitted_pass}), None)

    assert resp["statusCode"] == 401
    assert json.loads(resp["body"]) == {"error_code": "INVALID_CREDENTIALS"}
    assert "Set-Cookie" not in resp["headers"]
    # Property 2 core: dummy compare must fire exactly once on every
    # invalid path, including unknown-username (Req 5.5).
    assert spy.call_count == 1


def test_cross_user_password_rejected() -> None:
    """ravi's username with admin's password MUST fail (and vice versa)."""
    resp = handler.lambda_handler(
        _event({"username": "ravi", "password": "fixture-pw-admin"}), None
    )
    assert resp["statusCode"] == 401
    assert "Set-Cookie" not in resp["headers"]

    resp = handler.lambda_handler(
        _event({"username": "admin", "password": "fixture-pw-ravi"}), None
    )
    assert resp["statusCode"] == 401
    assert "Set-Cookie" not in resp["headers"]


# ---------------------------------------------------------------------------
# Property 3: malformed bodies → 400
# ---------------------------------------------------------------------------


def _malformed_bodies():
    """Build malformed-body strategies and return them as a single union."""
    return st.one_of(
        # Garbage strings.
        st.text(min_size=1, max_size=64).filter(_is_not_valid_json_object),
        # JSON missing username.
        st.fixed_dictionaries({"password": st.text(min_size=1, max_size=32)}).map(
            json.dumps
        ),
        # JSON missing password.
        st.fixed_dictionaries({"username": st.text(min_size=1, max_size=32)}).map(
            json.dumps
        ),
        # JSON with non-string username.
        st.fixed_dictionaries(
            {
                "username": st.one_of(st.integers(), st.booleans(), st.none()),
                "password": st.text(min_size=1, max_size=32),
            }
        ).map(json.dumps),
        # JSON with non-string password.
        st.fixed_dictionaries(
            {
                "username": st.text(min_size=1, max_size=32),
                "password": st.one_of(st.integers(), st.booleans(), st.none()),
            }
        ).map(json.dumps),
        # JSON arrays / scalars / null.
        st.sampled_from(["[]", '"plain string"', "42", "null", "true"]),
    )


def _is_not_valid_json_object(s: str) -> bool:
    """Filter out strings that happen to parse to a valid {username, password} object."""
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return True
    if not isinstance(obj, dict):
        return True
    return not (
        isinstance(obj.get("username"), str) and isinstance(obj.get("password"), str)
    )


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(body=_malformed_bodies())
def test_malformed_bodies_return_400(monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    from src.auth.throttle import Throttle

    handler._PASSWORD_CACHE.clear()
    monkeypatch.setattr(handler, "_THROTTLE", Throttle(window_seconds=60, threshold=10))

    resp = handler.lambda_handler(_event(body), None)
    assert resp["statusCode"] == 400, f"body {body!r} should have been rejected"
    assert json.loads(resp["body"]) == {"error_code": "MALFORMED_REQUEST"}
    assert "Set-Cookie" not in resp["headers"]


def test_empty_body_returns_400() -> None:
    """Empty body is the simplest malformed input."""
    resp = handler.lambda_handler(_event(None), None)
    assert resp["statusCode"] == 400
