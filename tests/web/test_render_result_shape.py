"""Static smoke checks for ``web/app.js`` agent-path rendering.

This is intentionally a text-level contract test, not a DOM test. A proper
DOM test would require a JS harness (jsdom, Playwright, or similar) that
this repo does not yet have; setting one up is out of scope for v1 and is
tracked by the end-to-end smoke scripts in Tasks 23 and 24.

Until then, these assertions guard the key structural contracts of the
agent-path rendering refactor (Task 15): the helper functions exist, the
``hasAgentEvidence`` branch is in place, the legacy breakdown is gated
behind its negation, and the new detector-note wording is present. If
anyone renames or inlines those pieces, this file fails and forces a
revisit.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


APP_JS = Path(__file__).resolve().parents[2] / "web" / "app.js"


@pytest.fixture(scope="module")
def app_js_text() -> str:
    """Read ``web/app.js`` once per module — it's tiny and doesn't change
    during a test run."""
    return APP_JS.read_text(encoding="utf-8")


def test_render_evidence_list_helper_is_defined(app_js_text: str) -> None:
    """``renderEvidenceList`` must be a module-scope function (not nested
    inside ``renderResult``) so it can be unit-tested in isolation once a
    JS harness lands."""
    assert re.search(
        r"^function\s+renderEvidenceList\s*\(",
        app_js_text,
        re.MULTILINE,
    ), "renderEvidenceList helper not found at module scope"


def test_render_signals_timeline_helper_is_defined(app_js_text: str) -> None:
    assert re.search(
        r"^function\s+renderSignalsTimeline\s*\(",
        app_js_text,
        re.MULTILINE,
    ), "renderSignalsTimeline helper not found at module scope"


def test_format_duration_helper_is_defined(app_js_text: str) -> None:
    assert re.search(
        r"^function\s+formatDuration\s*\(",
        app_js_text,
        re.MULTILINE,
    ), "formatDuration helper not found at module scope"


def test_has_agent_evidence_branch_is_present(app_js_text: str) -> None:
    """The agent-path branch must be gated on ``if (hasAgentEvidence)`` so
    the dual rendering modes are mutually exclusive (Req 10.4, 10.5)."""
    assert re.search(
        r"if\s*\(\s*hasAgentEvidence\s*\)",
        app_js_text,
    ), "missing `if (hasAgentEvidence)` branch in renderResult"


def test_model_scores_block_is_gated_to_legacy_path(app_js_text: str) -> None:
    """The per-model breakdown must live inside an ``if (!hasAgentEvidence)``
    guard so it only renders for legacy SageMaker responses (Req 10.4).

    We assert the guard appears somewhere *before* the first reference to
    ``model_scores`` in the file so a well-meaning refactor can't slip the
    block back out from under it.
    """
    guard_match = re.search(r"if\s*\(\s*!\s*hasAgentEvidence\s*\)", app_js_text)
    assert guard_match, "missing `if (!hasAgentEvidence)` legacy-path guard"

    model_scores_match = re.search(r"model_scores", app_js_text)
    assert model_scores_match, "model_scores reference unexpectedly missing"

    assert guard_match.start() < model_scores_match.start(), (
        "`if (!hasAgentEvidence)` guard must appear before the model_scores block"
    )


def test_agent_detector_note_wording_is_present(app_js_text: str) -> None:
    """The new agent-path honesty note must use the agreed wording so the
    UI copy stays consistent with the design document."""
    assert "Verdict produced by a Bedrock agent" in app_js_text, (
        "agent-path detector-note wording missing from web/app.js"
    )
