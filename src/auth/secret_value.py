"""Typed model + parser for the Web_Ui_Password_Secret JSON.

The secret in Secrets Manager (``sample-ai-generated-face-detection/web-ui-password``) holds a
JSON object of shape ``{"users": {<username>: <password>, ...}}``.
``parse_secret`` parses that JSON defensively and ``format_secret``
emits the canonical inverse — together they form the round-trip
property checked by Property 5 (Req 12.3, 13.4).

Per-user passwords (since May 2026)
-----------------------------------
The original schema was a single shared password
(``{"username": ..., "password": ...}``) that ``Session_Check_Lambda``
matched against any submitted username from the
``ADDITIONAL_USERNAMES`` env var. That contradicted the spec's
intent of letting operators give different passwords to different
people. The new schema makes the username → password map explicit
in the secret itself, removing the need for the
``ADDITIONAL_USERNAMES`` env var entirely.

The parser tolerates additional top-level fields by ignoring them
(Req 6.2) so operators can extend the secret schema in future
without breaking auth on the upgrade path.

All failure modes raise ``SecretParseError`` so the handler can map a
single exception type to HTTP 503 ``SECRET_UNAVAILABLE`` (Req 6.6,
13.5).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional


class SecretParseError(ValueError):
    """Raised when a Secrets Manager secret string cannot be parsed."""


@dataclass(frozen=True)
class SecretValue:
    """Frozen, hashable record of the credentials we care about.

    ``users`` is an immutable mapping of username → password. The
    map is wrapped in ``MappingProxyType`` so callers can't mutate
    cached secrets accidentally.
    """

    users: Mapping[str, str]

    def password_for(self, username: str) -> Optional[str]:
        """Return the password for ``username`` or ``None`` if unknown."""
        return self.users.get(username)

    def usernames(self) -> frozenset[str]:
        """Return the set of usernames that can sign in."""
        return frozenset(self.users.keys())


def parse_secret(s: str) -> SecretValue:
    """Parse a Secrets Manager secret string into a ``SecretValue``.

    The input is the raw ``SecretString`` from
    ``secretsmanager:GetSecretValue``. The expected shape is::

        {"users": {"<username>": "<password>", ...}}

    The ``users`` map must be a non-empty object whose values are all
    strings. Additional top-level fields are ignored (Req 6.2). Every
    failure mode raises ``SecretParseError`` (a subclass of
    ``ValueError``) so the handler can route a single exception type
    to HTTP 503.
    """
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as exc:
        raise SecretParseError(f"secret is not JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise SecretParseError("secret root must be a JSON object")
    users = obj.get("users")
    if not isinstance(users, dict):
        raise SecretParseError("secret 'users' must be a JSON object")
    if not users:
        raise SecretParseError("secret 'users' must not be empty")
    for key, value in users.items():
        if not isinstance(key, str):
            raise SecretParseError("secret 'users' keys must be strings")
        if not isinstance(value, str):
            raise SecretParseError(
                f"secret 'users' value for {key!r} must be a string"
            )
    # Freeze the dict so callers can't mutate cached secrets.
    return SecretValue(users=MappingProxyType(dict(users)))


def format_secret(v: SecretValue) -> str:
    """Emit canonical JSON for round-trip use (Req 12.2).

    Uses ``sort_keys=True`` and ``separators=(",", ":")`` so the
    output is byte-deterministic for any given ``SecretValue``.
    """
    return json.dumps(
        {"users": dict(v.users)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
