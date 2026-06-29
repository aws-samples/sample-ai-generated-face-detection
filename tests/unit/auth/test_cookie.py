"""Unit tests for ``src.auth.cookie``."""

from __future__ import annotations

import hashlib
import hmac
import re

from src.auth.cookie import (
    SESSION_COOKIE_MAX_AGE_SECONDS,
    format_session_cookie,
    hex_hmac_sha256,
)


def test_hex_hmac_sha256_matches_reference_vector() -> None:
    # Hand-computed reference: HMAC-SHA-256("ravi", "key")
    expected = hmac.new(b"key", b"ravi", hashlib.sha256).hexdigest()
    assert hex_hmac_sha256("ravi", "key") == expected


def test_hex_output_is_lowercase_length_64() -> None:
    out = hex_hmac_sha256("anything", "any-secret")
    assert len(out) == 64
    assert out == out.lower()
    assert re.fullmatch(r"[0-9a-f]{64}", out) is not None


def test_format_session_cookie_includes_required_attributes() -> None:
    cookie = format_session_cookie("ravi", "key")
    for required in ("Path=/", "Secure", "HttpOnly", "SameSite=Lax", "Max-Age=43200"):
        assert required in cookie, f"missing attribute: {required!r}"


def test_format_session_cookie_value_segment_is_session_user_dot_hex() -> None:
    cookie = format_session_cookie("ravi", "key")
    # The first attribute (before "; ") is the cookie value.
    value_segment = cookie.split(";", 1)[0]
    expected = f"session=ravi.{hex_hmac_sha256('ravi', 'key')}"
    assert value_segment == expected


def test_max_age_constant_is_12_hours() -> None:
    assert SESSION_COOKIE_MAX_AGE_SECONDS == 43200


def test_format_session_cookie_uses_max_age_constant() -> None:
    cookie = format_session_cookie("u", "s")
    assert f"Max-Age={SESSION_COOKIE_MAX_AGE_SECONDS}" in cookie
