"""Property 9: edge routing public/cookie/redirect.

# Feature: server-side-web-auth, Property 9: edge routing public/cookie/redirect

For all (uri, cookie_header, querystring) inputs, the edge response
is forwarded when uri ∈ PUBLIC_PATHS ∪ {x : x starts with a
PUBLIC_PREFIX}, forwarded when the cookie parses to (user, token)
and token == hex_hmac_sha256(user, SESSION_SECRET), otherwise a 302
with Location starting with /login.html?next=<URL-encoded uri[+?qs]>.
"""

from __future__ import annotations

import hmac
from typing import Any, Dict, Optional
from urllib.parse import quote

from hypothesis import given, settings, strategies as st

from infrastructure.edge import basic_auth
from src.auth.cookie import hex_hmac_sha256
from src.auth.session_secret import SESSION_SECRET


_uri_strat = st.one_of(
    st.sampled_from(
        list(basic_auth.PUBLIC_PATHS)
        + ["/.well-known/apple-app-site-association", "/", "/index.html", "/admin/x"]
    ),
    st.text(
        alphabet=st.characters(
            min_codepoint=0x21, max_codepoint=0x7E, blacklist_characters="?# "
        ),
        min_size=1,
        max_size=24,
    ).map(lambda s: f"/{s}"),
)

_username_strat = st.text(
    alphabet=st.characters(
        min_codepoint=0x21,
        max_codepoint=0x7E,
        blacklist_characters=".;= ",
    ),
    min_size=1,
    max_size=16,
)


def _cookie_strat():
    """Cookies cover: None, malformed, well-formed-wrong-hmac, well-formed-correct-hmac."""
    return st.one_of(
        st.none(),
        st.just("session=garbage"),
        st.just(""),
        st.tuples(_username_strat, st.text(min_size=64, max_size=64)).map(
            lambda t: f"session={t[0]}.{t[1]}"
        ),
        _username_strat.map(
            lambda u: f"session={u}.{hex_hmac_sha256(u, SESSION_SECRET)}"
        ),
    )


def _event(uri: str, querystring: str, cookie: Optional[str]) -> Dict[str, Any]:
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


def _is_public(uri: str) -> bool:
    return uri in basic_auth.PUBLIC_PATHS or any(
        uri.startswith(p) for p in basic_auth.PUBLIC_PREFIXES
    )


def _expected_forward(uri: str, cookie: Optional[str]) -> bool:
    if _is_public(uri):
        return True
    if not cookie:
        return False
    parsed = basic_auth._parse_session_cookie(cookie)
    if parsed is None:
        return False
    user, token = parsed
    return hmac.compare_digest(
        token.encode("utf-8"), hex_hmac_sha256(user, SESSION_SECRET).encode("utf-8")
    )


@settings(max_examples=100, deadline=None)
@given(
    uri=_uri_strat,
    querystring=st.text(
        alphabet=st.characters(
            min_codepoint=0x21, max_codepoint=0x7E, blacklist_characters=" #"
        ),
        max_size=24,
    ),
    cookie=_cookie_strat(),
)
def test_edge_routing_matches_spec(
    uri: str, querystring: str, cookie: Optional[str]
) -> None:
    resp = basic_auth.lambda_handler(_event(uri, querystring, cookie), None)

    if _expected_forward(uri, cookie):
        # Forwarded request: the edge returns the request dict unchanged.
        assert "status" not in resp, (
            f"expected forward for uri={uri!r} cookie={cookie!r}, got {resp!r}"
        )
    else:
        # 302 to /login.html?next=...
        assert resp.get("status") == "302"
        location = resp["headers"]["location"][0]["value"]
        next_target = uri + (f"?{querystring}" if querystring else "")
        expected_prefix = f"/login.html?next={quote(next_target, safe='')}"
        assert location.startswith(expected_prefix), (
            f"expected Location startswith {expected_prefix!r}, got {location!r}"
        )
