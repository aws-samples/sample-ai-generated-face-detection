"""Lambda@Edge viewer-request auth for the web UI (cookie-based).

Verifies the ``session`` cookie on every request to a non-public path
and 302's to ``/login.html`` when no valid cookie is present.

The cookie is issued by the regional ``Session_Check_Lambda``
(``lambda_handlers/session_check_handler.py``) which alone holds the
authority to mint cookies. This function only verifies — it has no
``ALLOWED_USERS`` map and no per-user passwords. Any well-formed
cookie whose token matches the HMAC of its embedded user against
``SESSION_SECRET`` is accepted, because the only way to obtain such a
token is to have submitted credentials that passed the regional
Lambda's ``Allowed_Username`` + ``compare_digest`` checks.

Lambda@Edge constraints we work within:

- No environment variables on viewer-request triggers.
- 5-second timeout, 128 MB memory.
- Restricted runtime — synchronous Secrets Manager fetches at edge
  request time are not feasible inside the latency budget.

That is why ``SESSION_SECRET`` lives as a literal in
``src.auth.session_secret``; the CDK edge-asset bundling step copies
the ``src/auth/`` modules next to this file so the import resolves at
edge runtime without ``sys.path`` gymnastics.
"""

from __future__ import annotations

import hmac
from urllib.parse import quote

from src.auth.cookie import hex_hmac_sha256
from src.auth.session_secret import SESSION_SECRET

# Paths that never require auth (so the login page can load and submit).
PUBLIC_PATHS = frozenset({
    "/login.html",
    "/login.css",
    "/login.js",
    # Server-side credential check; this is itself the auth gate.
    "/api/session-check",
})

# Static prefixes we let through (favicons, etc.).
PUBLIC_PREFIXES = ("/.well-known/",)


def _expected_token(user: str) -> str:
    """Return the HMAC token expected for ``user``.

    Delegates to ``src.auth.cookie.hex_hmac_sha256`` so the issuer
    (regional Lambda) and the verifier (this function) share one
    primitive.
    """
    return hex_hmac_sha256(user, SESSION_SECRET)


def _parse_session_cookie(cookie_header_value: str):
    """Return ``(user, token)`` if a well-formed ``session`` cookie is present.

    Preserved byte-for-byte from the previous implementation so any
    cookie issued before this refactor still parses.
    """
    for part in cookie_header_value.split(";"):
        name, _, value = part.strip().partition("=")
        if name == "session" and "." in value:
            user, _, token = value.partition(".")
            if user and token:
                return user, token
    return None


def _is_public(uri: str) -> bool:
    return uri in PUBLIC_PATHS or any(uri.startswith(p) for p in PUBLIC_PREFIXES)


def _redirect_to_login(uri: str, querystring: str):
    next_target = uri + (f"?{querystring}" if querystring else "")
    location = f"/login.html?next={quote(next_target, safe='')}"
    return {
        "status": "302",
        "statusDescription": "Found",
        "headers": {
            "location": [{"key": "Location", "value": location}],
            "cache-control": [{"key": "Cache-Control", "value": "no-store"}],
        },
    }


def lambda_handler(event, _context):
    request = event["Records"][0]["cf"]["request"]
    uri = request.get("uri", "/")
    querystring = request.get("querystring", "") or ""

    # Allow the login page, its static assets, and the session-check
    # endpoint through unauthenticated.
    if _is_public(uri):
        return request

    headers = request.get("headers", {})
    cookies = headers.get("cookie", [])
    cookie_str = ";".join(c.get("value", "") for c in cookies) if cookies else ""
    parsed = _parse_session_cookie(cookie_str) if cookie_str else None

    if parsed is not None:
        user, token = parsed
        # Cookie-only acceptance: any well-formed (user, token) whose
        # HMAC verifies is accepted, regardless of `user`. The
        # regional Lambda is the sole cookie issuer and enforces the
        # Allowed_Username discipline at sign-in time (Req 4.2).
        # Compare via UTF-8 bytes — ``hmac.compare_digest`` raises
        # on str inputs containing non-ASCII characters.
        if hmac.compare_digest(token.encode("utf-8"), _expected_token(user).encode("utf-8")):
            return request

    return _redirect_to_login(uri, querystring)
