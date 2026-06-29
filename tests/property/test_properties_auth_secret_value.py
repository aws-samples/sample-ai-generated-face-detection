"""Properties 5 and 6: secret-string round-trip + malformed → 503.

# Feature: server-side-web-auth, Property 5: secret round-trip with extra fields
# Feature: server-side-web-auth, Property 6: malformed secret → 503

Per-user passwords (May 2026): the secret carries
``{"users": {<username>: <password>, ...}}`` rather than a single
``username``/``password`` pair. The properties below generate a
``users`` map and check the same round-trip + extra-field tolerance
the original schema enforced.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping
from unittest.mock import MagicMock

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

import lambda_handlers.session_check_handler as handler
from src.auth.secret_value import SecretValue, format_secret, parse_secret


# ---------------------------------------------------------------------------
# Property 5: secret-string round-trip + extra-field tolerance
# ---------------------------------------------------------------------------


_users_strat = st.dictionaries(
    keys=st.text(min_size=1, max_size=32),
    values=st.text(min_size=0, max_size=64),
    min_size=1,
    max_size=4,
)
_extra_value_strat = st.one_of(
    st.text(max_size=32),
    st.integers(),
    st.booleans(),
    st.none(),
    st.lists(st.text(max_size=8), max_size=4),
)
_extra_dict_strat = st.dictionaries(
    keys=st.text(min_size=1, max_size=16).filter(lambda k: k != "users"),
    values=_extra_value_strat,
    max_size=4,
)


@settings(max_examples=100, deadline=None)
@given(users=_users_strat, extra=_extra_dict_strat)
def test_parse_secret_round_trip_and_extra_fields(
    users: Mapping[str, str], extra: Dict[str, Any]
) -> None:
    v = SecretValue(users=dict(users))
    # Round-trip via format_secret.
    rt = parse_secret(format_secret(v))
    assert rt == v

    # Round-trip with extra top-level fields - must still equal v.
    augmented = {"users": dict(users), **extra}
    parsed = parse_secret(json.dumps(augmented, ensure_ascii=False))
    assert parsed == v


# ---------------------------------------------------------------------------
# Property 6: malformed secret → 503
# ---------------------------------------------------------------------------


def _malformed_secret_strings():
    return st.one_of(
        # Non-JSON garbage (filtered to actually be invalid).
        st.text(min_size=1, max_size=64).filter(_is_unparseable_secret),
        # JSON arrays / scalars / null.
        st.sampled_from(["[]", '"plain"', "42", "null", "true"]),
        # JSON object missing 'users'.
        st.fixed_dictionaries({"username": st.text(min_size=1, max_size=32)}).map(
            json.dumps
        ),
        st.fixed_dictionaries(
            {"password": st.text(min_size=1, max_size=32)}
        ).map(json.dumps),
        # 'users' is the wrong type.
        st.fixed_dictionaries({"users": st.text(min_size=1, max_size=32)}).map(
            json.dumps
        ),
        st.fixed_dictionaries(
            {"users": st.lists(st.text(max_size=4), max_size=4)}
        ).map(json.dumps),
        # 'users' is empty.
        st.just(json.dumps({"users": {}})),
        # 'users' value is not a string.
        st.fixed_dictionaries(
            {
                "users": st.fixed_dictionaries(
                    {
                        "ravi": st.one_of(
                            st.integers(), st.booleans(), st.none()
                        ),
                    }
                )
            }
        ).map(json.dumps),
    )


def _is_unparseable_secret(s: str) -> bool:
    try:
        parse_secret(s)
        return False
    except Exception:
        return True


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(secret_string=_malformed_secret_strings())
def test_malformed_secret_returns_503(
    monkeypatch: pytest.MonkeyPatch, secret_string: str
) -> None:
    from src.auth.throttle import Throttle

    handler._PASSWORD_CACHE.clear()
    monkeypatch.setattr(handler, "_THROTTLE", Throttle(window_seconds=60, threshold=10))
    monkeypatch.setenv("WEB_UI_PASSWORD_SECRET_ARN", "arn:test")

    sm = MagicMock()
    sm.get_secret_value.return_value = {"SecretString": secret_string}
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_secretsmanager_client", lambda: sm
    )

    cw = MagicMock()
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_cloudwatch_client", lambda: cw
    )

    body = json.dumps({"username": "ravi", "password": "anything"})
    event = {
        "httpMethod": "POST",
        "body": body,
        "requestContext": {
            "requestId": "req-prop6",
            "identity": {"sourceIp": "203.0.113.11"},
            "httpMethod": "POST",
        },
    }

    resp = handler.lambda_handler(event, None)
    assert resp["statusCode"] == 503
    assert json.loads(resp["body"]) == {"error_code": "SECRET_UNAVAILABLE"}
    assert "Set-Cookie" not in resp["headers"]
