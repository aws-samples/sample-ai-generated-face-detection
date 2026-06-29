"""Property-based tests for the Detection_Agent decision tree.

Feature: agentic-image-detection
Property 1: Recent-EXIF images are never classified as AI_GENERATED (Req 12.1)
Property 2: C2PA Ai_Claim images are never classified as NATURAL     (Req 12.2)

We drive the decision logic directly through ``combine_evidence``: the
Strands agent loop itself is not under test — the decision tree that
governs "given these tool outcomes, what is the final classification?"
lives in ``combine_evidence`` and that's what Properties 1 and 2
constrain.

``combine_evidence`` writes to DynamoDB on every call (Req 8.2), so
every test patches ``boto3.resource`` on the combiner module. The
pattern mirrors ``tests/unit/test_combine_evidence.py::ddb_spy`` —
re-declared here so the property tests stay self-contained instead of
cross-importing test fixtures.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.agent.tools.combine_evidence import combine_evidence
from tests.property._agent_helpers import (
    any_c2pa,
    any_claude,
    any_nova,
    c2pa_success,
    exif_success,
)

# Pull the actual submodule so we can monkeypatch its ``boto3`` and
# ``time`` import sites. ``src.agent.tools.__init__`` re-exports the
# ``combine_evidence`` callable under the same name as the submodule,
# which shadows the module attribute on ``src.agent.tools``.
ce_module = importlib.import_module("src.agent.tools.combine_evidence")


# ---------------------------------------------------------------------------
# Shared DDB-spy fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def ddb_spy(monkeypatch: pytest.MonkeyPatch) -> List[Dict[str, Any]]:
    """Patch ``boto3.resource`` with a MagicMock that records put_item calls.

    Yields the captured list of ``Item=`` payloads so individual tests
    can inspect what was written. The retry backoff is also stubbed to
    zero so repeated Hypothesis examples don't sit on ``time.sleep``.
    """
    spy_items: List[Dict[str, Any]] = []

    fake_table = MagicMock()
    fake_table.put_item = MagicMock(
        side_effect=lambda *, Item: spy_items.append(Item)
    )
    fake_resource = MagicMock()
    fake_resource.Table.return_value = fake_table

    monkeypatch.setattr(
        ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
    )
    monkeypatch.setattr(ce_module.time, "sleep", lambda _s: None)
    return spy_items


# ---------------------------------------------------------------------------
# Property 1
# ---------------------------------------------------------------------------


class TestProperty1_RecentExifNeverAiGenerated:
    """Recent_Exif → classification != AI_GENERATED (Req 12.1).

    Validates: Requirements 12.1
    """

    # Feature: agentic-image-detection, Property 1: recent-EXIF images are never AI_GENERATED
    @given(
        exif_recent=exif_success(is_recent_exif=True),  # force True on every draw
        c2pa=any_c2pa(),
        nova=any_nova(),
        claude=any_claude(),
    )
    @settings(
        max_examples=15,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_recent_exif_never_ai_generated(
        self,
        ddb_spy: List[Dict[str, Any]],
        exif_recent: Dict[str, Any],
        c2pa: Any,
        nova: Any,
        claude: Any,
    ) -> None:
        """With ``is_recent_exif=True`` the EXIF fast path must fire.

        Regardless of what Nova, Claude, or C2PA say, the combiner is
        obligated to return a ``NATURAL`` classification anchored at
        0.05 — and in particular, *never* ``AI_GENERATED``.
        """
        result = combine_evidence(
            image_id="prop-1",
            tenant_id="t",
            request_id="r",
            exif=exif_recent,
            c2pa=c2pa,
            nova=nova,
            claude=claude,
        )
        assert result["classification"] != "AI_GENERATED"


# ---------------------------------------------------------------------------
# Property 2
# ---------------------------------------------------------------------------


class TestProperty2_C2paAiClaimNeverNatural:
    """C2PA Ai_Claim → classification != NATURAL (Req 12.2).

    Validates: Requirements 12.2

    Design reminder: when *both* a recent-EXIF signal *and* a C2PA
    Ai_Claim are present, the combiner resolves the conflict in favour
    of EXIF (priority 1 in ``_decide``). To actually exercise
    Property 2 we therefore have to constrain EXIF to *not* be a
    recent-EXIF signal; otherwise the property would be trivially
    ``NATURAL`` in some draws and we'd accidentally be verifying the
    EXIF fast path instead.
    """

    # Feature: agentic-image-detection, Property 2: C2PA Ai_Claim images are never NATURAL
    @given(
        # EXIF must not trigger the fast-path override; either absent or
        # present-but-not-recent.
        exif=st.one_of(st.none(), exif_success(is_recent_exif=False)),
        c2pa_claim=c2pa_success(ai_claim=True, sig_valid=True),
        nova=any_nova(),
        claude=any_claude(),
    )
    @settings(
        max_examples=15,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_c2pa_ai_claim_never_natural(
        self,
        ddb_spy: List[Dict[str, Any]],
        exif: Any,
        c2pa_claim: Dict[str, Any],
        nova: Any,
        claude: Any,
    ) -> None:
        """With a valid AI-claim and no EXIF fast-path the result is
        ``AI_GENERATED``; it must never be ``NATURAL``.
        """
        result = combine_evidence(
            image_id="prop-2",
            tenant_id="t",
            request_id="r",
            exif=exif,
            c2pa=c2pa_claim,
            nova=nova,
            claude=claude,
        )
        assert result["classification"] != "NATURAL"
