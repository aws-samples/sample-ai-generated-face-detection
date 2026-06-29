"""Static guards for the rewritten ``web/login.js``.

The project does not have a jsdom harness yet, so this file mirrors
the pattern in ``test_render_result_shape.py``: read the JS source as
text and assert on what is (and isn't) present.

Property 1 (cross-component cookie round-trip) covers the runtime
behaviour at the protocol level. The static checks here guard against
regressions that would re-introduce the placeholder pattern.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


LOGIN_JS = Path(__file__).resolve().parents[2] / "web" / "login.js"


@pytest.fixture(scope="module")
def login_js_text() -> str:
    return LOGIN_JS.read_text(encoding="utf-8")


def test_no_redacted_placeholder(login_js_text: str) -> None:
    """Req 1.5, 9.4: the "REDACTED" placeholder is gone."""
    assert "REDACTED" not in login_js_text


def test_no_allowed_users_constant(login_js_text: str) -> None:
    """Req 8.1: ALLOWED_USERS is not defined client-side."""
    assert "ALLOWED_USERS" not in login_js_text


def test_no_session_secret_constant(login_js_text: str) -> None:
    """Req 8.1: SESSION_SECRET is not present client-side."""
    assert "SESSION_SECRET" not in login_js_text


def test_no_crypto_subtle_calls(login_js_text: str) -> None:
    """Req 1.4, 8.7: client-side HMAC computation is gone."""
    assert "crypto.subtle" not in login_js_text
    assert "importKey" not in login_js_text


def test_no_document_cookie_write(login_js_text: str) -> None:
    """Req 8.7: the page never writes the cookie itself."""
    assert "document.cookie" not in login_js_text


def test_fetches_session_check_endpoint(login_js_text: str) -> None:
    """Req 8.2: the form submits to /api/session-check."""
    assert '"/api/session-check"' in login_js_text or "'/api/session-check'" in login_js_text
    # And the fetch call is built with credentials: 'include' so the cookie
    # is honored on subsequent navigations.
    assert re.search(r"credentials:\s*[\"']include[\"']", login_js_text), (
        "fetch must be called with credentials: 'include'"
    )


def test_status_code_to_error_string_mapping(login_js_text: str) -> None:
    """Req 8.3-8.6: each documented status maps to its expected message."""
    # 200 -> location.replace(safeNextTarget())
    assert re.search(r"res\.status\s*===\s*200", login_js_text)
    assert "location.replace(safeNextTarget())" in login_js_text

    # 401 -> "Incorrect username or password."
    assert re.search(r"res\.status\s*===\s*401", login_js_text)
    assert "Incorrect username or password." in login_js_text

    # 429 -> "Too many attempts. Wait a minute and try again."
    assert re.search(r"res\.status\s*===\s*429", login_js_text)
    assert "Too many attempts. Wait a minute and try again." in login_js_text

    # 503 -> "Sign-in is temporarily unavailable. Try again in a moment."
    assert re.search(r"res\.status\s*===\s*503", login_js_text)
    assert "Sign-in is temporarily unavailable. Try again in a moment." in login_js_text


def test_preserves_existing_ui_helpers(login_js_text: str) -> None:
    """Req 14.5: existing UI contracts (helpers users already know) are kept."""
    assert re.search(r"function\s+safeNextTarget\s*\(", login_js_text)
    assert re.search(r"function\s+setSubmitting\s*\(", login_js_text)
    assert re.search(r"function\s+showError\s*\(", login_js_text)
    assert re.search(r"function\s+clearFields\s*\(", login_js_text)
    # Show/hide-password toggle wiring is preserved (binds to #toggle-password).
    assert "toggle-password" in login_js_text


def test_form_submit_handler_runs_on_submit_event(login_js_text: str) -> None:
    """Req 8.2: the submit listener exists and prevents the default GET."""
    assert re.search(
        r"form\.addEventListener\(\s*[\"']submit[\"']",
        login_js_text,
    )
    assert "preventDefault()" in login_js_text


def test_thrown_error_path_renders_network_message(login_js_text: str) -> None:
    """A thrown fetch error renders the connection-error copy."""
    assert "Sign-in failed. Check your connection and try again." in login_js_text
