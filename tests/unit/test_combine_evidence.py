"""Unit tests for ``src.agent.tools.combine_evidence``.

Covers the eight cases called out in the Task 7 brief:

1. EXIF-positive branch  → NATURAL @ 0.05.
2. C2PA Ai-claim branch  → AI_GENERATED @ 0.98.
3. Nova-only below band  → NATURAL.
4. Nova-only above band  → AI_GENERATED.
5. Nova + Claude averaging → mean in uncertain band → UNCERTAIN.
6. DDB put_item succeeds on attempt 2 (one retry).
7. DDB put_item fails 3× → TOOL_EXCEPTION dict mentioning DynamoWriteError.
8. ``parse_evidence_record(format_evidence_record(r)) == r`` round-trip.

Validates: Requirements 7.4, 8.1, 8.2, 8.3, 8.4, 8.5, 11.1, 11.3, 11.4, 11.5

Notes on mocking strategy:

* ``combine_evidence`` opens a DynamoDB resource locally every call
  (``boto3.resource("dynamodb", region_name=...).Table(...)``) instead
  of routing through ``AWSClientsFactory``. That lets us patch
  ``src.agent.tools.combine_evidence.boto3.resource`` per-test with a
  ``MagicMock`` and never involve moto at all. The test-side plumbing
  stays a one-liner.
* We monkeypatch the backoff sleeps on the retry path to 0 so the
  retry-succeeds-on-attempt-2 test doesn't sit on a real ``time.sleep``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

import importlib

from src.agent.tools.combine_evidence import (
    DynamoWriteError,
    _classify,
    combine_evidence,
    format_evidence_record,
    parse_evidence_record,
)
# ``src.agent.tools.__init__`` re-exports the ``combine_evidence`` callable
# under the same name as the submodule, which shadows the module attribute
# on ``src.agent.tools``. Pull the actual module via ``importlib`` so
# monkeypatch can reach the boto3 / time import sites inside the tool.
ce_module = importlib.import_module("src.agent.tools.combine_evidence")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _exif_success(
    *,
    is_recent: bool = False,
    make: str = "Google",
    model: str = "Pixel 8",
    gps: bool = True,
    age_days: int = 120,
) -> Dict[str, Any]:
    """Build a well-shaped exif_check success dict."""
    return {
        "tool_name": "exif_check",
        "duration_ms": 42,
        "has_exif": True,
        "make": make,
        "model": model,
        "gps_present": gps,
        "datetime_original": "2025-05-01T12:00:00",
        "age_days": age_days,
        "is_recent_exif": is_recent,
    }


def _c2pa_success(
    *,
    has_metadata: bool = True,
    signature_valid: bool = True,
    ai_claim: bool = False,
) -> Dict[str, Any]:
    return {
        "tool_name": "c2pa_check",
        "duration_ms": 187,
        "has_metadata": has_metadata,
        "signature_valid": signature_valid,
        "ai_generated_claim": ai_claim,
        "confidence_level": 0.95,
        "error": None,
    }


def _nova_success(
    prob: float,
    *,
    rationale: str = "Nova sees SDXL fingerprints.",
    model_id: str = "eu.amazon.nova-pro-v1:0",
) -> Dict[str, Any]:
    return {
        "tool_name": "nova_pro_vision",
        "duration_ms": 2834,
        "probability_score": prob,
        "rationale": rationale,
        "model_id": model_id,
    }


def _claude_success(
    prob: float,
    *,
    rationale: str = "Claude second opinion.",
    model_id: str = "eu.anthropic.claude-sonnet-4-6",
) -> Dict[str, Any]:
    return {
        "tool_name": "claude_vision",
        "duration_ms": 8412,
        "probability_score": prob,
        "rationale": rationale,
        "model_id": model_id,
    }


def _tool_error(
    tool_name: str,
    error_code: str = "TOOL_EXCEPTION",
    message: str = "boom",
) -> Dict[str, Any]:
    return {
        "tool_name": tool_name,
        "duration_ms": 7,
        "error_code": error_code,
        "error_message": message,
    }


class _DdbTableSpy:
    """A stand-in for ``boto3.resource("dynamodb").Table(...)``.

    Captures every ``put_item`` call. ``side_effects`` (if set) is drained
    per attempt: an entry of ``None`` means "succeed", anything else is
    raised. After the list is exhausted put_item starts succeeding
    silently, which keeps the happy path from double-firing an exception
    if the test ran out of programmed failures.
    """

    def __init__(self, side_effects: List[Any] | None = None) -> None:
        self.items: List[Dict[str, Any]] = []
        self._effects = list(side_effects or [])
        self.call_count = 0

    def put_item(self, *, Item: Dict[str, Any]) -> Dict[str, Any]:  # noqa: N803 (boto3 shape)
        self.call_count += 1
        self.items.append(Item)
        if self._effects:
            effect = self._effects.pop(0)
            if effect is not None:
                raise effect
        return {"ResponseMetadata": {"HTTPStatusCode": 200}}


@pytest.fixture
def ddb_spy(monkeypatch: pytest.MonkeyPatch):
    """Patch ``boto3.resource`` on the combine_evidence module with a spy.

    Yields the ``_DdbTableSpy`` so tests can inspect what was written.
    Also nukes the retry backoff sleeps so tests stay fast.
    """
    spy = _DdbTableSpy()

    fake_resource = MagicMock()
    fake_resource.Table.return_value = spy

    monkeypatch.setattr(ce_module.boto3, "resource", MagicMock(return_value=fake_resource))
    # Kill the backoff so tests don't actually sleep.
    monkeypatch.setattr(ce_module.time, "sleep", lambda _s: None)
    yield spy


# ---------------------------------------------------------------------------
# 1. EXIF-positive branch
# ---------------------------------------------------------------------------


def test_exif_positive_branch_classifies_as_natural(ddb_spy: _DdbTableSpy) -> None:
    """Req 4.2, 12.1 — recent EXIF pins classification to NATURAL @ 0.05."""
    result = combine_evidence(
        image_id="img-1",
        tenant_id="t1",
        request_id="r1",
        exif=_exif_success(is_recent=True, make="Google", model="Pixel 8"),
        c2pa=_tool_error("c2pa_check"),
        nova=None,
        claude=None,
    )

    assert result["classification"] == "NATURAL"
    assert result["probability_score"] == pytest.approx(0.05)
    # No vision call was made, so no model_ids should be listed.
    assert result["model_ids_used"] == []
    # Evidence bullet for EXIF must mention "Recent" / "recent".
    assert any("recent" in line.lower() for line in result["evidence"])
    # A summary bullet was appended.
    assert any(
        line.startswith("Final: NATURAL via recent EXIF") for line in result["evidence"]
    )
    # The DDB write happened exactly once with the canonical fields.
    assert ddb_spy.call_count == 1
    item = ddb_spy.items[0]
    assert item["image_id"] == "img-1"
    assert item["tenant_id"] == "t1"
    assert item["classification"] == "NATURAL"
    # Persisted as Decimal (DynamoDB requirement); coerce for numeric compare.
    assert float(item["probability_score"]) == pytest.approx(0.05)
    assert isinstance(item["evidence"], list)
    assert isinstance(item["signals_consulted"], list)
    assert item["agent_model_id"] == "eu.anthropic.claude-sonnet-4-6"
    assert isinstance(item["ttl"], int)


# ---------------------------------------------------------------------------
# 2. C2PA AI-claim branch
# ---------------------------------------------------------------------------


def test_c2pa_ai_claim_branch_classifies_as_ai_generated(ddb_spy: _DdbTableSpy) -> None:
    """Req 5.2, 12.2 — C2PA valid signature + AI claim → AI_GENERATED @ 0.98."""
    result = combine_evidence(
        image_id="img-2",
        tenant_id="t1",
        request_id="r2",
        exif=_exif_success(is_recent=False),  # no recent-EXIF so we fall through
        c2pa=_c2pa_success(signature_valid=True, ai_claim=True),
        nova=None,
        claude=None,
    )

    assert result["classification"] == "AI_GENERATED"
    assert result["probability_score"] == pytest.approx(0.98)
    assert result["model_ids_used"] == []
    # Evidence list must include both the exif line and the c2pa line,
    # plus the summary bullet. That's three total here.
    assert len(result["evidence"]) == 3
    assert any("C2PA" in line for line in result["evidence"])
    # signals_consulted has exif and c2pa, both success.
    tools = [s["tool"] for s in result["signals_consulted"]]
    assert tools == ["exif_check", "c2pa_check"]
    assert all(s["outcome"] == "success" for s in result["signals_consulted"])


# ---------------------------------------------------------------------------
# 3. Nova-only below the band
# ---------------------------------------------------------------------------


def test_c2pa_library_unavailable_renders_honest_evidence_line(ddb_spy: _DdbTableSpy) -> None:
    """When the c2pa-python library isn't bundled, surface the truth.

    The verifier's neutral payload (has_metadata=False, error="c2pa
    library unavailable") used to render as "C2PA: metadata no, sig
    invalid, AI claim no" — visually indistinguishable from a real
    "checked and clean" verdict. The bullet builder now reads the
    error string and renders "C2PA: not checked (...)" instead so
    operators know the check didn't actually run.
    """
    library_unavailable_payload: Dict[str, Any] = {
        "tool_name": "c2pa_check",
        "duration_ms": 5,
        "has_metadata": False,
        "signature_valid": False,
        "ai_generated_claim": False,
        "confidence_level": 0.0,
        "error": "c2pa library unavailable",
    }
    result = combine_evidence(
        image_id="img-c2pa-unavail",
        tenant_id="t-c2pa",
        request_id="r-c2pa-unavail",
        exif=_exif_success(is_recent=False),
        c2pa=library_unavailable_payload,
        nova=_nova_success(0.45),
        claude=_claude_success(0.45),
    )
    assert any(
        "C2PA: not checked" in line and "library unavailable" in line
        for line in result["evidence"]
    ), f"expected honest 'not checked' bullet, got {result['evidence']!r}"
    # Critically, NO bullet should claim a clean check.
    assert not any(
        "C2PA: metadata no, sig invalid, AI claim no" in line
        for line in result["evidence"]
    ), "misleading clean-bill bullet must not render when library unavailable"


def test_nova_only_below_band_classifies_as_natural(ddb_spy: _DdbTableSpy) -> None:
    """Req 6.4 — prob < 0.35 → NATURAL, only Nova model id listed."""
    result = combine_evidence(
        image_id="img-3",
        tenant_id="t1",
        request_id="r3",
        exif=None,
        c2pa=_c2pa_success(ai_claim=False),
        nova=_nova_success(0.2),
        claude=None,
    )

    assert result["classification"] == "NATURAL"
    assert result["probability_score"] == pytest.approx(0.2)
    assert result["model_ids_used"] == ["eu.amazon.nova-pro-v1:0"]
    # The first-pass vision bullet uses the tool's actual tool_name
    # (post May 2026: "nova_pro_vision" if the test fixture happens
    # to use Nova; "claude_haiku_vision" in production).
    assert any("nova_pro_vision: 0.20" in line for line in result["evidence"])


# ---------------------------------------------------------------------------
# 4. Nova-only above the band
# ---------------------------------------------------------------------------


def test_nova_only_above_band_classifies_as_ai_generated(ddb_spy: _DdbTableSpy) -> None:
    """Req 6.5 — prob > 0.75 → AI_GENERATED."""
    result = combine_evidence(
        image_id="img-4",
        tenant_id="t1",
        request_id="r4",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.9),
        claude=None,
    )

    assert result["classification"] == "AI_GENERATED"
    assert result["probability_score"] == pytest.approx(0.9)
    assert result["model_ids_used"] == ["eu.amazon.nova-pro-v1:0"]


# ---------------------------------------------------------------------------
# 5. Nova + Claude averaging
# ---------------------------------------------------------------------------


def test_nova_and_claude_average_classifies_as_uncertain(ddb_spy: _DdbTableSpy) -> None:
    """Req 7.4 — when both are present, final = mean(nova, claude).

    mean(0.55, 0.65) = 0.60 ∈ [0.35, 0.75] inclusive → UNCERTAIN.
    """
    result = combine_evidence(
        image_id="img-5",
        tenant_id="t1",
        request_id="r5",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.55),
        claude=_claude_success(0.65),
    )

    assert result["classification"] == "UNCERTAIN"
    assert result["probability_score"] == pytest.approx(0.6)
    # Both vision model ids present, Nova first.
    assert result["model_ids_used"] == [
        "eu.amazon.nova-pro-v1:0",
        "eu.anthropic.claude-sonnet-4-6",
    ]


# ---------------------------------------------------------------------------
# 6. DDB retry succeeds on attempt 2
# ---------------------------------------------------------------------------


def test_ddb_put_item_retries_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Req 8.5 — first put_item raises ClientError, second succeeds.

    Verifies the tool does NOT surface the transient error to the agent
    and that ``put_item`` was called exactly twice.
    """
    throttle = ClientError(
        error_response={
            "Error": {
                "Code": "ProvisionedThroughputExceededException",
                "Message": "slow down",
            }
        },
        operation_name="PutItem",
    )
    spy = _DdbTableSpy(side_effects=[throttle, None])
    fake_resource = MagicMock()
    fake_resource.Table.return_value = spy
    monkeypatch.setattr(
        ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
    )
    monkeypatch.setattr(ce_module.time, "sleep", lambda _s: None)

    result = combine_evidence(
        image_id="img-6",
        tenant_id="t1",
        request_id="r6",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.5),
        claude=None,
    )

    # Tool returned a normal success dict (tool_name/duration_ms added by @timed).
    assert result["classification"] == "UNCERTAIN"
    assert "error_code" not in result
    assert spy.call_count == 2


# ---------------------------------------------------------------------------
# 7. DDB retry exhausted
# ---------------------------------------------------------------------------


def test_ddb_put_item_retries_exhausted_surface_as_tool_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req 8.5 — three failures → DynamoWriteError → TOOL_EXCEPTION via @timed."""
    throttle = ClientError(
        error_response={
            "Error": {
                "Code": "ProvisionedThroughputExceededException",
                "Message": "slow down",
            }
        },
        operation_name="PutItem",
    )
    spy = _DdbTableSpy(side_effects=[throttle, throttle, throttle])
    fake_resource = MagicMock()
    fake_resource.Table.return_value = spy
    monkeypatch.setattr(
        ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
    )
    monkeypatch.setattr(ce_module.time, "sleep", lambda _s: None)

    result = combine_evidence(
        image_id="img-7",
        tenant_id="t1",
        request_id="r7",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.5),
        claude=None,
    )

    # @timed converts the raised DynamoWriteError into a TOOL_EXCEPTION dict.
    assert result["tool_name"] == "combine_evidence"
    assert result["error_code"] == "TOOL_EXCEPTION"
    assert "DynamoWriteError" in result["error_message"] or "put_item failed" in result["error_message"]
    assert spy.call_count == 3


# ---------------------------------------------------------------------------
# 8. Round-trip serializer
# ---------------------------------------------------------------------------


def test_format_and_parse_evidence_record_is_round_trip() -> None:
    """Req 11.3, 11.5 — parse(format(r)) == r for a handcrafted record."""
    record: Dict[str, Any] = {
        "image_id": "img-rt",
        "tenant_id": "t1",
        "detection_timestamp": "2025-11-20T10:00:00Z",
        "classification": "UNCERTAIN",
        "probability_score": 0.6,
        "evidence": [
            "EXIF: Google/Pixel 8, GPS present, age 120d (recent, within 730 days)",
            "Final: NATURAL via recent EXIF from Google/Pixel 8",
        ],
        "signals_consulted": [
            {"tool": "exif_check", "duration_ms": 42, "outcome": "success"},
            {"tool": "c2pa_check", "duration_ms": 187, "outcome": "success"},
        ],
        "reasoning": "handcrafted.",
        "agent_model_id": "eu.anthropic.claude-sonnet-4-6",
        "model_ids_used": ["eu.amazon.nova-pro-v1:0"],
        "ttl": 1_800_000_000,
    }
    text = format_evidence_record(record)
    # Canonical form: sorted keys, 2-space indent.
    assert "\n" in text
    # The first top-level key in the formatted text must be the lexicographically
    # smallest one ("agent_model_id"), proving sort_keys=True is in effect.
    first_key_line = [ln for ln in text.splitlines() if ln.startswith("  \"")][0]
    assert first_key_line.strip().startswith('"agent_model_id"')

    parsed = parse_evidence_record(text)
    assert parsed == record


def test_parse_evidence_record_rejects_non_object() -> None:
    """Strict parser: arrays and scalars must raise ValueError."""
    with pytest.raises(ValueError):
        parse_evidence_record("[1, 2, 3]")
    with pytest.raises(ValueError):
        parse_evidence_record("42")


# ---------------------------------------------------------------------------
# Classifier helper sanity check (covers the band boundaries)
# ---------------------------------------------------------------------------


def test_classify_helper_boundaries() -> None:
    """Uncertain band tightened to [0.40, 0.65] inclusive in May 2026.

    Cuts the UNCERTAIN-verdict frequency without changing the cascade
    or paying for an extra model. NATURAL/AI_GENERATED gains are
    drawn from the [0.35, 0.40) and (0.65, 0.75] slices.
    """
    assert _classify(0.0) == "NATURAL"
    assert _classify(0.399999) == "NATURAL"
    assert _classify(0.40) == "UNCERTAIN"
    assert _classify(0.5) == "UNCERTAIN"
    assert _classify(0.65) == "UNCERTAIN"
    assert _classify(0.650001) == "AI_GENERATED"
    assert _classify(1.0) == "AI_GENERATED"


# ---------------------------------------------------------------------------
# 8a. Pixel-blend behaviour (May 2026)
# ---------------------------------------------------------------------------


def _pixel_success(prob: float) -> Dict[str, Any]:
    return {
        "tool_name": "sagemaker_pixel_check",
        "duration_ms": 380,
        "probability_score": prob,
        "rationale": "pixel-level signal",
        "model_id": "ai-image-detector",
    }


def test_pixel_blends_when_same_side_pulls_natural(ddb_spy: _DdbTableSpy) -> None:
    """Same-side blend pulls a borderline natural verdict further natural.

    Vision mean 0.42 (UNCERTAIN under [0.40, 0.65]) blended with
    pixel 0.05 at 20% weight = 0.346 -> NATURAL.

    Uses ``deep_analysis=True`` to match the live UI path — without it
    the pre-existing pixel short-circuit fires before the vision
    branch can reach the blend.
    """
    result = combine_evidence(
        image_id="img-blend-natural",
        tenant_id="t-blend",
        request_id="r-blend-1",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.40),
        claude=_claude_success(0.44),
        pixel=_pixel_success(0.05),
        deep_analysis=True,
    )
    assert result["classification"] == "NATURAL"
    assert result["probability_score"] == pytest.approx(0.346, abs=0.001)


def test_pixel_blends_when_same_side_pulls_ai(ddb_spy: _DdbTableSpy) -> None:
    """Same-side blend pulls a borderline AI verdict further AI.

    Vision mean 0.62 (UNCERTAIN) blended with pixel 0.95 at 20%
    weight = 0.686 -> AI_GENERATED.
    """
    result = combine_evidence(
        image_id="img-blend-ai",
        tenant_id="t-blend",
        request_id="r-blend-2",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.60),
        claude=_claude_success(0.64),
        pixel=_pixel_success(0.95),
        deep_analysis=True,
    )
    assert result["classification"] == "AI_GENERATED"
    assert result["probability_score"] == pytest.approx(0.686, abs=0.001)


def test_pixel_does_not_blend_when_disagreeing(ddb_spy: _DdbTableSpy) -> None:
    """Pixel and vision on opposite sides of 0.5 → blend is suppressed.

    Disagreement is preserved as signal. Vision mean 0.62 with
    pixel 0.10 (disagreeing) MUST land at 0.62 not 0.516.
    """
    result = combine_evidence(
        image_id="img-blend-disagree",
        tenant_id="t-blend",
        request_id="r-blend-3",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.60),
        claude=_claude_success(0.64),
        pixel=_pixel_success(0.10),
        deep_analysis=True,
    )
    assert result["classification"] == "UNCERTAIN"
    assert result["probability_score"] == pytest.approx(0.62, abs=0.001)


def test_pixel_error_does_not_break_blend(ddb_spy: _DdbTableSpy) -> None:
    """Pixel error dict means no blend, no exceptions, vision wins alone."""
    result = combine_evidence(
        image_id="img-blend-err",
        tenant_id="t-blend",
        request_id="r-blend-4",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.60),
        claude=_claude_success(0.64),
        pixel=_tool_error("sagemaker_pixel_check"),
        deep_analysis=True,
    )
    # Vision-only branch (no pixel blend); falls in UNCERTAIN.
    assert result["classification"] == "UNCERTAIN"
    assert result["probability_score"] == pytest.approx(0.62, abs=0.001)


# ---------------------------------------------------------------------------
# 8b. Face-forensics elevation (May 2026)
# ---------------------------------------------------------------------------


def _face_forensics_success(max_face_prob: float, n_faces: int = 1) -> Dict[str, Any]:
    """Build a face_forensics_check success payload (May 2026 shape).

    The face-forensics tool now uses face-presence as a gate and
    runs the AIGC-detector on the whole image. The shape is
    {has_faces, num_faces, max_face_probability, model_id}.
    """
    return {
        "tool_name": "face_forensics_check",
        "duration_ms": 800,
        "has_faces": True,
        "num_faces": n_faces,
        "max_face_probability": max_face_prob,
        "model_id": "ai-aigc-ensemble",
    }


def test_face_forensics_high_prob_elevates_to_ai_generated(
    ddb_spy: _DdbTableSpy,
) -> None:
    """A high face-region probability must override a NATURAL verdict.

    Whole-image cascade says NATURAL @ 0.30, face-forensics says
    0.99 on the suspicious face → final verdict elevated to
    AI_GENERATED. This is the face-swap case the cascade was
    failing on before May 2026. Vision scores are above the
    vision-veto threshold (0.20) so face-forensics wins.
    """
    result = combine_evidence(
        image_id="img-faceswap",
        tenant_id="t-faceswap",
        request_id="r-faceswap",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.30),  # whole-image: borderline but above veto
        claude=_claude_success(0.30),  # whole-image: borderline but above veto
        face_forensics=_face_forensics_success(0.99),
        deep_analysis=True,
    )
    assert result["classification"] == "AI_GENERATED"
    assert result["probability_score"] >= 0.85
    assert any(
        "face-forensics" in line.lower() for line in result["evidence"]
    )


def test_face_forensics_mid_prob_elevates_natural_to_uncertain(
    ddb_spy: _DdbTableSpy,
) -> None:
    """A mid face-region probability (0.6 <= p < 0.85) elevates to
    UNCERTAIN, not AI_GENERATED."""
    result = combine_evidence(
        image_id="img-faceswap-uncertain",
        tenant_id="t-faceswap",
        request_id="r-faceswap-2",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.05),
        claude=_claude_success(0.05),
        face_forensics=_face_forensics_success(0.70),
        deep_analysis=True,
    )
    assert result["classification"] == "UNCERTAIN"
    assert result["probability_score"] >= 0.60


def test_face_forensics_low_prob_does_not_change_verdict(
    ddb_spy: _DdbTableSpy,
) -> None:
    """When all faces score below the threshold, the cascade verdict stands."""
    result = combine_evidence(
        image_id="img-faceswap-clean",
        tenant_id="t-faceswap",
        request_id="r-faceswap-3",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.05),
        claude=_claude_success(0.05),
        face_forensics=_face_forensics_success(0.20),
        deep_analysis=True,
    )
    # No elevation: NATURAL stands.
    assert result["classification"] == "NATURAL"


def test_face_forensics_vetoed_by_vision_consensus(
    ddb_spy: _DdbTableSpy,
) -> None:
    """When both vision LLMs strongly say real (< 0.20), face-forensics
    elevation is downgraded to UNCERTAIN instead of AI_GENERATED.
    This prevents false positives on WhatsApp-compressed images."""
    result = combine_evidence(
        image_id="img-whatsapp-fp",
        tenant_id="t-whatsapp",
        request_id="r-whatsapp",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.08),  # vision: strongly real
        claude=_claude_success(0.04),  # vision: strongly real
        face_forensics=_face_forensics_success(0.99),
        deep_analysis=True,
    )
    assert result["classification"] == "NATURAL"
    assert any("vetoed" in line.lower() or "vision" in line.lower()
               for line in result["evidence"])


def test_face_forensics_no_faces_does_not_elevate(
    ddb_spy: _DdbTableSpy,
) -> None:
    """When no faces detected, the face-forensics signal is silent."""
    no_faces_payload: Dict[str, Any] = {
        "tool_name": "face_forensics_check",
        "duration_ms": 500,
        "has_faces": False,
        "num_faces": 0,
        "max_face_probability": 0.0,
        "model_id": "ai-aigc-ensemble",
    }
    result = combine_evidence(
        image_id="img-no-faces",
        tenant_id="t-faceswap",
        request_id="r-faceswap-4",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.05),
        claude=_claude_success(0.05),
        face_forensics=no_faces_payload,
        deep_analysis=True,
    )
    assert result["classification"] == "NATURAL"
    # Bullet should still mention "no faces detected".
    assert any("no faces" in line.lower() for line in result["evidence"])


def test_face_forensics_does_not_downgrade_existing_ai_verdict(
    ddb_spy: _DdbTableSpy,
) -> None:
    """A weak face-forensics signal must not pull AI_GENERATED → UNCERTAIN."""
    result = combine_evidence(
        image_id="img-strong-ai-weak-face",
        tenant_id="t-faceswap",
        request_id="r-faceswap-5",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.95),
        claude=_claude_success(0.95),
        face_forensics=_face_forensics_success(0.40),  # below threshold
        deep_analysis=True,
    )
    # Whole-image cascade said AI_GENERATED at 0.95; face-forensics
    # at 0.40 is below the 0.60 threshold so the verdict stands.
    assert result["classification"] == "AI_GENERATED"


# ---------------------------------------------------------------------------
# 9. Content-hash idempotency (Req 15) — put_item ConditionExpression
# ---------------------------------------------------------------------------


def test_put_item_carries_condition_expression_when_content_hash_supplied(
    ddb_spy: _DdbTableSpy, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Req 15.7 — conditional write is set when a content_hash is given."""
    # The DdbSpy stores only the Item on put_item; swap in a richer spy
    # that captures all kwargs so we can assert ConditionExpression.
    captured: List[Dict[str, Any]] = []

    class _FullSpy:
        def put_item(self, **kwargs: Any) -> Dict[str, Any]:
            captured.append(kwargs)
            return {"ResponseMetadata": {"HTTPStatusCode": 200}}

    fake_resource = MagicMock()
    fake_resource.Table.return_value = _FullSpy()
    monkeypatch.setattr(
        ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
    )

    combine_evidence(
        image_id="img-9",
        tenant_id="tenant-a",
        request_id="r9",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.9),
        claude=None,
        content_hash="d" * 64,
    )

    assert len(captured) == 1
    kwargs = captured[0]
    assert "ConditionExpression" in kwargs
    assert "attribute_not_exists(content_hash_pk)" in kwargs["ConditionExpression"]
    assert "detection_timestamp < :cutoff" in kwargs["ConditionExpression"]
    assert ":cutoff" in kwargs["ExpressionAttributeValues"]
    # Item carries both the hash and the GSI partition-key attribute.
    item = kwargs["Item"]
    assert item["content_hash"] == "d" * 64
    assert item["content_hash_pk"] == "tenant-a#" + "d" * 64


def test_put_item_has_no_condition_expression_without_content_hash(
    ddb_spy: _DdbTableSpy, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backward compat — legacy callers without content_hash keep old semantics."""
    captured: List[Dict[str, Any]] = []

    class _FullSpy:
        def put_item(self, **kwargs: Any) -> Dict[str, Any]:
            captured.append(kwargs)
            return {"ResponseMetadata": {"HTTPStatusCode": 200}}

    fake_resource = MagicMock()
    fake_resource.Table.return_value = _FullSpy()
    monkeypatch.setattr(
        ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
    )

    combine_evidence(
        image_id="img-10",
        tenant_id="tenant-a",
        request_id="r10",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.5),
        claude=None,
    )

    assert len(captured) == 1
    kwargs = captured[0]
    assert "ConditionExpression" not in kwargs
    # And the GSI attribute is absent when no hash was supplied.
    assert "content_hash" not in kwargs["Item"]
    assert "content_hash_pk" not in kwargs["Item"]


# ---------------------------------------------------------------------------
# 10. ConditionalCheckFailedException → one re-lookup returns winner's row
# ---------------------------------------------------------------------------


def test_conditional_check_failure_triggers_relookup_and_returns_winner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req 15.7, 15.8 — a race-loser re-queries the GSI and returns the winner.

    The combiner's return must be the winner's verdict, not the loser's
    fresh analysis, so both requests see the same answer.
    """
    cond_fail = ClientError(
        error_response={
            "Error": {
                "Code": "ConditionalCheckFailedException",
                "Message": "already exists",
            }
        },
        operation_name="PutItem",
    )

    # Winner's Evidence_Record as DynamoDB would return it from a GSI Query.
    winner_row = {
        "image_id": "img-winner",
        "tenant_id": "tenant-a",
        "detection_timestamp": "2025-11-20T12:00:00Z",
        "classification": "NATURAL",
        "probability_score": 0.05,
        "evidence": ["winner bullet"],
        "signals_consulted": [
            {"tool": "exif_check", "duration_ms": 42, "outcome": "success"}
        ],
        "reasoning": "EXIF.",
        "model_ids_used": [],
        "content_hash": "e" * 64,
        "content_hash_pk": "tenant-a#" + "e" * 64,
    }

    calls = {"put_item": 0, "query": 0}

    class _RaceTable:
        def put_item(self, **_kw: Any) -> Dict[str, Any]:
            calls["put_item"] += 1
            raise cond_fail

        def query(self, **_kw: Any) -> Dict[str, Any]:
            calls["query"] += 1
            return {"Items": [winner_row]}

    fake_resource = MagicMock()
    fake_resource.Table.return_value = _RaceTable()
    monkeypatch.setattr(
        ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
    )

    result = combine_evidence(
        image_id="img-loser",
        tenant_id="tenant-a",
        request_id="r-race",
        exif=None,
        c2pa=None,
        # Loser's fresh verdict would be AI_GENERATED @ 0.9; winner wins.
        nova=_nova_success(0.9),
        claude=None,
        content_hash="e" * 64,
    )

    # Loser must surface the winner's verdict verbatim.
    assert result["classification"] == "NATURAL"
    assert result["probability_score"] == pytest.approx(0.05)
    assert result["evidence"] == ["winner bullet"]
    # One put_item (failed) + one query (re-lookup).
    assert calls == {"put_item": 1, "query": 1}


def test_conditional_check_failure_without_winner_row_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the re-lookup also comes back empty, raise — something is wrong."""
    cond_fail = ClientError(
        error_response={
            "Error": {
                "Code": "ConditionalCheckFailedException",
                "Message": "???",
            }
        },
        operation_name="PutItem",
    )

    class _StrangeTable:
        def put_item(self, **_kw: Any) -> Dict[str, Any]:
            raise cond_fail

        def query(self, **_kw: Any) -> Dict[str, Any]:
            return {"Items": []}

    fake_resource = MagicMock()
    fake_resource.Table.return_value = _StrangeTable()
    monkeypatch.setattr(
        ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
    )

    result = combine_evidence(
        image_id="img-weird",
        tenant_id="t",
        request_id="rw",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.5),
        claude=None,
        content_hash="f" * 64,
    )

    # @timed converts DynamoWriteError to TOOL_EXCEPTION.
    assert result.get("error_code") == "TOOL_EXCEPTION"


# ---------------------------------------------------------------------------
# Decimal coercion (DynamoDB "Float types are not supported" guard)
# ---------------------------------------------------------------------------


def test_to_ddb_safe_converts_floats_to_decimal():
    """``probability_score`` and every nested float must become Decimal.

    The DynamoDB resource client rejects `float` on writes. If this
    coercion regresses, every detection request fails and the UI shows
    UNCERTAIN@0.5 across the board (which is how we caught it in prod).
    """
    from decimal import Decimal
    from src.agent.tools.combine_evidence import _to_ddb_safe

    item = {
        "probability_score": 0.91,
        "signals_consulted": [
            {"tool": "nova", "duration_ms": 2834, "outcome": "success"},
        ],
        "nested": {"a_float": 0.333, "an_int": 7, "a_str": "hi"},
        "a_bool": True,
        "a_none": None,
    }
    safe = _to_ddb_safe(item)

    assert isinstance(safe["probability_score"], Decimal)
    assert safe["probability_score"] == Decimal("0.91")
    # bool must stay bool (bool is subclass of int; don't let it become Decimal).
    assert safe["a_bool"] is True
    assert safe["a_none"] is None
    # Ints pass through unchanged.
    assert safe["signals_consulted"][0]["duration_ms"] == 2834
    assert isinstance(safe["signals_consulted"][0]["duration_ms"], int)
    # Nested float is coerced; nested non-floats are not.
    assert isinstance(safe["nested"]["a_float"], Decimal)
    assert safe["nested"]["a_float"] == Decimal("0.333")
    assert safe["nested"]["an_int"] == 7
    assert safe["nested"]["a_str"] == "hi"


def test_to_ddb_safe_handles_nan_and_inf():
    """NaN / inf can't be stored in DynamoDB — coerce to the UNCERTAIN anchor."""
    from decimal import Decimal
    from src.agent.tools.combine_evidence import _to_ddb_safe

    assert _to_ddb_safe(float("nan")) == Decimal("0.5")
    assert _to_ddb_safe(float("inf")) == Decimal("0.5")
    assert _to_ddb_safe(float("-inf")) == Decimal("0.5")


def test_put_item_receives_decimal_not_float(monkeypatch):
    """End-to-end guard: ``boto3`` Table.put_item sees no ``float`` values."""
    from decimal import Decimal

    monkeypatch.setattr(ce_module, "_DDB_BACKOFF_SECONDS", (0.0, 0.0))

    captured_items: List[Dict[str, Any]] = []

    def _fake_put_item(**kwargs):
        captured_items.append(kwargs["Item"])
        return {}

    fake_table = MagicMock()
    fake_table.put_item.side_effect = _fake_put_item
    fake_resource = MagicMock()
    fake_resource.Table.return_value = fake_table
    monkeypatch.setattr(
        ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
    )

    combine_evidence(
        image_id="img-dec",
        tenant_id="t",
        request_id="rd",
        exif=None,
        c2pa=None,
        nova=_nova_success(0.91),
        claude=None,
    )

    assert len(captured_items) == 1
    item = captured_items[0]
    # Walk the persisted Item and assert nothing is a ``float``.
    def _no_floats(v):
        if isinstance(v, float):
            return False
        if isinstance(v, dict):
            return all(_no_floats(x) for x in v.values())
        if isinstance(v, (list, tuple)):
            return all(_no_floats(x) for x in v)
        return True

    assert _no_floats(item), f"found float in persisted Item: {item!r}"
    assert isinstance(item["probability_score"], Decimal)
    assert item["probability_score"] == Decimal("0.91")
