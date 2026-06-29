"""Unit tests for ``src.auth.session_secret``.

The single constant ``SESSION_SECRET`` is bundled into both Lambda
zips. These tests are defensive guards against the constant being
deleted, blanked, or accidentally replaced with whitespace-bearing
junk that would break cookie HMAC computation at the edge.
"""

from __future__ import annotations

from src.auth.session_secret import SESSION_SECRET


def test_session_secret_is_a_string() -> None:
    assert isinstance(SESSION_SECRET, str)


def test_session_secret_is_non_empty() -> None:
    assert SESSION_SECRET, "SESSION_SECRET must be non-empty"


def test_session_secret_is_long_enough_for_hmac_key_use() -> None:
    # 32 chars is the working minimum for the edge HMAC scheme; values
    # below this are almost certainly placeholder typos.
    assert len(SESSION_SECRET) >= 32, (
        f"SESSION_SECRET length {len(SESSION_SECRET)} is below the 32-char floor"
    )


def test_session_secret_contains_no_whitespace() -> None:
    # Whitespace inside the secret would not break HMAC but would make
    # cookie debugging miserable and is almost always a copy-paste
    # accident. Reject it.
    assert not any(c.isspace() for c in SESSION_SECRET), (
        "SESSION_SECRET must not contain whitespace"
    )
