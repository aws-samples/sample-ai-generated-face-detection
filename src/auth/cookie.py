"""HMAC and Set-Cookie helpers for the web-UI session cookie.

The cookie format is intentionally identical to the value Lambda@Edge
already validates (Req 3.1). Issuer side: ``format_session_cookie``
in this module. Verifier side: ``infrastructure/edge/basic_auth.py``
calls ``hex_hmac_sha256`` from this module so the two ends share one
primitive (Req 3.4).

Cookie value: ``session=<username>.<hex_hmac_sha256(username, secret)>``
Cookie attrs: ``Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=43200``
              (Req 3.2)
"""

from __future__ import annotations

import hashlib
import hmac

# 12 hours in seconds. Long enough that legitimate users do not
# re-sign-in mid-day, short enough that a stolen cookie ages out
# without a manual revocation step (we have no revocation store).
SESSION_COOKIE_MAX_AGE_SECONDS: int = 12 * 60 * 60  # 43200


def hex_hmac_sha256(message: str, secret: str) -> str:
    """Return lowercase hex of HMAC-SHA-256 of ``message`` keyed by ``secret``.

    The output is exactly 64 lowercase hex characters (Req 3.3). Both
    arguments are encoded as UTF-8 before the HMAC computation.
    """
    return hmac.new(
        secret.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def format_session_cookie(username: str, secret: str) -> str:
    """Return the full ``Set-Cookie`` header value carrying Session_Cookie.

    The caller is expected to set the response header
    ``Set-Cookie: <return value>``. ``username`` MUST be free of the
    cookie metacharacters ``.`` (separator), ``;`` (attribute sep),
    ``=`` (kv sep), and whitespace; the issuer side restricts inputs
    to Allowed_Username strings that have already passed validation
    (Req 12.6 input domain), so no escaping is performed here.
    """
    token = hex_hmac_sha256(username, secret)
    return (
        f"session={username}.{token}; "
        f"Path=/; "
        f"Secure; "
        f"HttpOnly; "
        f"SameSite=Lax; "
        f"Max-Age={SESSION_COOKIE_MAX_AGE_SECONDS}"
    )
