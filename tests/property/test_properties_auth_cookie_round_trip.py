"""Property 1: cross-component cookie round-trip.

# Feature: server-side-web-auth, Property 1: cross-component cookie round-trip

For all (u, p) where u is an Allowed_Username (= secret.username or
"admin") and u contains none of '.', ';', '=', or whitespace, and
p == secret.password, the Set-Cookie value returned by
Session_Check_Lambda for input (u, p) is accepted by Edge_Verifier
on any subsequent request to a non-public path.

Validates: Requirements 2.4, 3.1, 3.2, 3.3, 4.2, 5.1, 5.2, 5.4, 12.4,
           12.6, 13.1
"""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import MagicMock

import pytest
from hypothesis import given, settings, strategies as st

import lambda_handlers.session_check_handler as handler
from infrastructure.edge import basic_auth


# Username strategy: valid Allowed_Username characters only.
# Excludes '.', ';', '=', whitespace per Req 12.6.
_USERNAME_ALPHABET = st.characters(
    min_codepoint=0x21,  # '!'
    max_codepoint=0x7E,  # '~'
    blacklist_characters=".;=",
)
_username_strat = st.text(alphabet=_USERNAME_ALPHABET, min_size=1, max_size=32).filter(
    lambda s: not any(c.isspace() for c in s)
)
_password_strat = st.text(min_size=1, max_size=64)
_uri_strat = st.sampled_from(["/", "/index.html", "/admin/dashboard", "/api/detect"])


def _post_event(username: str, password: str) -> Dict[str, Any]:
    return {
        "httpMethod": "POST",
        "body": json.dumps({"username": username, "password": password}),
        "requestContext": {
            "requestId": "req-prop1",
            "identity": {"sourceIp": "203.0.113.5"},
            "httpMethod": "POST",
        },
    }


def _edge_event(uri: str, cookie: str) -> Dict[str, Any]:
    return {
        "Records": [
            {
                "cf": {
                    "request": {
                        "uri": uri,
                        "querystring": "",
                        "headers": {"cookie": [{"key": "Cookie", "value": cookie}]},
                    }
                }
            }
        ]
    }


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch: pytest.MonkeyPatch):
    """Reset password cache + throttle + AWS client mocks per test."""
    from src.auth.throttle import Throttle

    handler._PASSWORD_CACHE.clear()
    monkeypatch.setattr(handler, "_THROTTLE", Throttle(window_seconds=60, threshold=10))
    monkeypatch.setenv("WEB_UI_PASSWORD_SECRET_ARN", "arn:test")

    cw = MagicMock()
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_cloudwatch_client", lambda: cw
    )
    yield


def _patch_secret(monkeypatch: pytest.MonkeyPatch, username: str, password: str) -> None:
    sm = MagicMock()
    # Per-user passwords (May 2026): build a users map. We include
    # both the secret's primary username and "admin" so the property
    # can branch on use_admin without needing a separate fixture.
    users = {username: password}
    if username != "admin":
        users["admin"] = password
    sm.get_secret_value.return_value = {
        "SecretString": json.dumps({"users": users})
    }
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_secretsmanager_client", lambda: sm
    )


@settings(max_examples=100, deadline=None)
@given(
    secret_username=_username_strat,
    password=_password_strat,
    use_admin=st.booleans(),
    target_uri=_uri_strat,
)
def test_cookie_issued_by_handler_is_accepted_by_edge(
    monkeypatch: pytest.MonkeyPatch,
    secret_username: str,
    password: str,
    use_admin: bool,
    target_uri: str,
) -> None:
    # Reset between Hypothesis iterations.
    from src.auth.throttle import Throttle

    handler._PASSWORD_CACHE.clear()
    monkeypatch.setattr(handler, "_THROTTLE", Throttle(window_seconds=60, threshold=10))

    _patch_secret(monkeypatch, secret_username, password)

    # Pick the username submitted: either the secret's username, or the
    # Allowed_Username "admin" (Req 5.2).
    submitted_user = "admin" if use_admin else secret_username

    # Issue the cookie via the handler.
    resp = handler.lambda_handler(_post_event(submitted_user, password), None)
    assert resp["statusCode"] == 200, (
        f"handler did not issue cookie: {resp.get('body')!r}"
    )
    set_cookie = resp["headers"]["Set-Cookie"]

    # Replay the cookie at the edge for a non-public URI.
    edge_resp = basic_auth.lambda_handler(
        _edge_event(target_uri, set_cookie), None
    )

    # /api/session-check is itself a public path so the edge would
    # forward it regardless of cookie. Restrict the property assertion
    # to truly protected URIs.
    if target_uri == "/api/session-check":
        # Public path: forward unconditionally.
        assert "status" not in edge_resp
    else:
        # Non-public path: the cookie must be the reason it was forwarded.
        assert "status" not in edge_resp, (
            f"edge rejected handler-issued cookie for {target_uri!r}: {edge_resp!r}"
        )
