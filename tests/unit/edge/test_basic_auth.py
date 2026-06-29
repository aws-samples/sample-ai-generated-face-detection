"""Unit tests for the rewritten ``infrastructure.edge.basic_auth``."""

from __future__ import annotations

from typing import Any, Dict, Optional
from urllib.parse import unquote

from infrastructure.edge import basic_auth
from src.auth.cookie import hex_hmac_sha256
from src.auth.session_secret import SESSION_SECRET


def _event(
    *,
    uri: str,
    querystring: str = "",
    cookie: Optional[str] = None,
) -> Dict[str, Any]:
    headers: Dict[str, Any] = {}
    if cookie is not None:
        headers["cookie"] = [{"key": "Cookie", "value": cookie}]
    return {
        "Records": [
            {
                "cf": {
                    "request": {
                        "uri": uri,
                        "querystring": querystring,
                        "headers": headers,
                    }
                }
            }
        ]
    }


def _is_redirect(resp: Dict[str, Any]) -> bool:
    return isinstance(resp, dict) and resp.get("status") == "302"


def test_login_page_is_public() -> None:
    resp = basic_auth.lambda_handler(_event(uri="/login.html"), None)
    # Forwarded request: returns the request dict (not a redirect).
    assert "status" not in resp


def test_login_js_is_public() -> None:
    resp = basic_auth.lambda_handler(_event(uri="/login.js"), None)
    assert "status" not in resp


def test_well_known_prefix_is_public() -> None:
    resp = basic_auth.lambda_handler(_event(uri="/.well-known/anything.txt"), None)
    assert "status" not in resp


def test_session_check_endpoint_is_public() -> None:
    """Req 4.5: /api/session-check forwards without a cookie."""
    resp = basic_auth.lambda_handler(_event(uri="/api/session-check"), None)
    assert "status" not in resp


def test_valid_cookie_forwards_for_any_username() -> None:
    """Req 4.2: any well-formed token-matching cookie is accepted."""
    for user in ("ravi", "admin", "alice", "some-new-user"):
        token = hex_hmac_sha256(user, SESSION_SECRET)
        resp = basic_auth.lambda_handler(
            _event(uri="/", cookie=f"session={user}.{token}"), None
        )
        assert "status" not in resp, f"forwarded for {user}"


def test_invalid_cookie_redirects_to_login() -> None:
    bad_token = "0" * 64
    resp = basic_auth.lambda_handler(
        _event(uri="/", cookie=f"session=ravi.{bad_token}"), None
    )
    assert _is_redirect(resp)


def test_missing_cookie_redirects_to_login() -> None:
    resp = basic_auth.lambda_handler(_event(uri="/"), None)
    assert _is_redirect(resp)


def test_malformed_cookie_redirects_to_login() -> None:
    # No '.' separator between user and token.
    resp = basic_auth.lambda_handler(_event(uri="/", cookie="session=garbage"), None)
    assert _is_redirect(resp)


def test_querystring_preserved_in_next_param() -> None:
    resp = basic_auth.lambda_handler(
        _event(uri="/admin/panel", querystring="page=2&sort=desc"), None
    )
    assert _is_redirect(resp)
    location = resp["headers"]["location"][0]["value"]
    # Location is /login.html?next=<url-encoded original>
    next_value = location.split("next=", 1)[1]
    assert unquote(next_value) == "/admin/panel?page=2&sort=desc"


def test_no_allowed_users_constant_remains() -> None:
    """Req 4.1, 9.4: ALLOWED_USERS is gone."""
    assert not hasattr(basic_auth, "ALLOWED_USERS")


def test_session_secret_is_imported_not_redefined() -> None:
    """Req 3.4: edge function shares the regional Lambda's SESSION_SECRET."""
    assert basic_auth.SESSION_SECRET is SESSION_SECRET


def test_redacted_string_is_absent_from_source() -> None:
    """Req 9.4: the placeholder pattern is gone from the edge source."""
    import inspect

    src = inspect.getsource(basic_auth)
    assert "REDACTED" not in src


def test_cookie_with_extra_attributes_still_parses() -> None:
    """Real browser cookie headers carry extra attributes; ensure parse is lenient."""
    user = "ravi"
    token = hex_hmac_sha256(user, SESSION_SECRET)
    cookie_str = f"other=foo; session={user}.{token}; another=bar"
    resp = basic_auth.lambda_handler(_event(uri="/", cookie=cookie_str), None)
    assert "status" not in resp
