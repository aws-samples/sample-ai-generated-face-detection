"""Unit tests for ``src.auth.secret_value``.

Per-user passwords (May 2026): the secret is now a JSON object with
shape ``{"users": {<username>: <password>, ...}}``. Each username has
its own password.
"""

from __future__ import annotations

import json

import pytest

from src.auth.secret_value import (
    SecretParseError,
    SecretValue,
    format_secret,
    parse_secret,
)


def _v(users: dict[str, str]) -> SecretValue:
    """Helper: build a SecretValue from a plain dict."""
    return SecretValue(users=users)


def test_round_trip_simple_ascii() -> None:
    v = _v({"ravi": "hunter2"})
    assert parse_secret(format_secret(v)) == v


def test_round_trip_multiple_users() -> None:
    v = _v({"ravi": "fixture-pw-ravi", "admin": "fixture-pw-admin"})
    assert parse_secret(format_secret(v)) == v


def test_round_trip_unicode() -> None:
    v = _v({"名前": "пароль🔑"})
    assert parse_secret(format_secret(v)) == v


def test_extra_top_level_fields_ignored_on_parse() -> None:
    payload = json.dumps(
        {
            "users": {"ravi": "p"},
            "rotated_at": "2026-05-17",
            "extra": [1, 2],
        }
    )
    assert parse_secret(payload) == _v({"ravi": "p"})


def test_password_for_returns_password_for_known_user() -> None:
    v = _v({"ravi": "fixture-pw-ravi", "admin": "fixture-pw-admin"})
    assert v.password_for("ravi") == "fixture-pw-ravi"
    assert v.password_for("admin") == "fixture-pw-admin"


def test_password_for_returns_none_for_unknown_user() -> None:
    v = _v({"ravi": "fixture-pw-ravi"})
    assert v.password_for("stranger") is None
    assert v.password_for("") is None


def test_password_for_is_case_sensitive() -> None:
    v = _v({"ravi": "fixture-pw-ravi"})
    assert v.password_for("Ravi") is None
    assert v.password_for("RAVI") is None


def test_usernames_returns_immutable_set() -> None:
    v = _v({"ravi": "p1", "admin": "p2"})
    names = v.usernames()
    assert names == frozenset({"ravi", "admin"})
    # frozenset is immutable; mutating attempts raise.
    with pytest.raises(AttributeError):
        names.add("attacker")  # type: ignore[attr-defined]


def test_users_mapping_is_frozen_against_mutation_after_parse() -> None:
    """Parsed secrets are wrapped in MappingProxyType so they can't be mutated."""
    v = parse_secret(json.dumps({"users": {"ravi": "p"}}))
    with pytest.raises(TypeError):
        v.users["attacker"] = "x"  # type: ignore[index]


def test_non_json_raises() -> None:
    with pytest.raises(SecretParseError):
        parse_secret("not json at all")


def test_non_object_root_raises() -> None:
    for body in ("[]", '"just a string"', "42", "null", "true"):
        with pytest.raises(SecretParseError):
            parse_secret(body)


def test_missing_users_field_raises() -> None:
    with pytest.raises(SecretParseError):
        parse_secret(json.dumps({"username": "ravi", "password": "p"}))


def test_users_must_be_object() -> None:
    with pytest.raises(SecretParseError):
        parse_secret(json.dumps({"users": "ravi"}))
    with pytest.raises(SecretParseError):
        parse_secret(json.dumps({"users": ["ravi", "p"]}))


def test_empty_users_raises() -> None:
    with pytest.raises(SecretParseError):
        parse_secret(json.dumps({"users": {}}))


def test_non_string_password_value_raises() -> None:
    with pytest.raises(SecretParseError):
        parse_secret(json.dumps({"users": {"ravi": 42}}))
    with pytest.raises(SecretParseError):
        parse_secret(json.dumps({"users": {"ravi": None}}))
    with pytest.raises(SecretParseError):
        parse_secret(json.dumps({"users": {"ravi": True}}))


def test_format_secret_is_canonical() -> None:
    # sort_keys + tight separators -> deterministic output.
    v = _v({"ravi": "p1", "admin": "p2"})
    assert (
        format_secret(v)
        == '{"users":{"admin":"p2","ravi":"p1"}}'
    )


def test_secret_parse_error_is_value_error_subclass() -> None:
    # Handler catches ValueError as a fallback safety net; preserve
    # the subclass relationship so a direct ValueError catch also
    # catches SecretParseError.
    assert issubclass(SecretParseError, ValueError)
