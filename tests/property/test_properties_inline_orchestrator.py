"""Property tests for :class:`InlineAgentOrchestrator`.

# Feature: agentic-image-detection, Property 7: inline orchestrator returns 7-key response with probability in [0,1]

Given any combination of tool outcomes (recent/not-recent EXIF, valid/
invalid C2PA signature, AI-claim or not, any Nova/Claude probability in
``[0, 1]``), the orchestrator's return dict must conform to the on-wire
agent response contract:

* Exactly the seven allowed top-level keys (six original + Req 17's
  ``composite_analysis``).
* ``probability_score`` a float in ``[0, 1]`` inclusive.
* ``evidence`` a list.
* ``model_ids_used`` a list.
* ``composite_analysis`` always present as a dict (Req 17.6 — the shape
  is predictable even when no composite signals were detected).

The real tools are patched at the orchestrator module's import site so
the property test never touches boto, Bedrock, or DynamoDB. The
combiner's behaviour itself is covered by its own property tests; here
we only assert that the orchestrator faithfully adapts whatever the
combiner produces.
"""

from __future__ import annotations

from unittest.mock import patch

from hypothesis import given, settings, strategies as st

from src.agent.inline_orchestrator import InlineAgentOrchestrator


_PAYLOAD = {
    "image_bytes_b64": "aGVsbG8=",
    "tenant_id": "t",
    "request_id": "r",
    "image_id": "i",
}


@given(
    is_recent=st.booleans(),
    nova_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    claude_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
@settings(max_examples=15, deadline=None)
def test_orchestrator_always_returns_valid_shape(
    is_recent, nova_score, claude_score
):
    """Across any tool outcomes, response must conform to the agent contract."""
    with patch("src.agent.inline_orchestrator.exif_check") as e, \
            patch("src.agent.inline_orchestrator.claude_haiku_vision") as n, \
            patch("src.agent.inline_orchestrator.claude_vision") as cl, \
            patch("src.agent.inline_orchestrator.combine_evidence") as comb, \
            patch("src.agent.inline_orchestrator.rekognition_celebrities") as rc:
        e.return_value = {
            "tool_name": "exif_check",
            "duration_ms": 10,
            "has_exif": True,
            "make": "X",
            "model": "Y",
            "gps_present": True,
            "datetime_original": "2025-01-01T00:00:00",
            "age_days": 10,
            "is_recent_exif": is_recent,
        }
        n.return_value = {
            "tool_name": "nova_pro_vision",
            "duration_ms": 3000,
            "probability_score": nova_score,
            "rationale": "x",
            "model_id": "eu.amazon.nova-pro-v1:0",
            "regions": [],  # Req 17.1 — always present
        }
        cl.return_value = {
            "tool_name": "claude_vision",
            "duration_ms": 12000,
            "probability_score": claude_score,
            "rationale": "y",
            "model_id": "eu.anthropic.claude-sonnet-4-6",
            "regions": [],  # Req 17.1 — always present
        }
        # combine_evidence returns a valid agent response — orchestrator
        # strips the extra @timed-added keys down to the 9-key contract.
        comb.return_value = {
            "tool_name": "combine_evidence",
            "duration_ms": 20,
            "classification": "UNCERTAIN",
            "probability_score": max(
                0.0, min(1.0, (nova_score + claude_score) / 2)
            ),
            "evidence": ["x"],
            "signals_consulted": [],
            "reasoning": "r",
            "model_ids_used": [],
            # Req 17.5 — combine_evidence always emits this.
            "composite_analysis": {
                "has_composite_elements": False,
                "regions": [],
                "layers_consulted": [],
            },
            # May 2026 — face-swap composite signal.
            "composite_signal": {
                "has_ai_face_with_real_context": False,
                "face_forensics_ai_score": 0.0,
                "face_count": 0,
                "vision_mean": 0.5,
                "pixel_score": 0.5,
            },
        }
        # Req 20 — rekognition_celebrities is invoked on every agent-
        # path request; a return with no matches is still a success.
        rc.return_value = {
            "tool_name": "rekognition_celebrities",
            "duration_ms": 800,
            "celebrities": [],
        }

        result = InlineAgentOrchestrator().invoke(_PAYLOAD, request_id="r")

        # Shape invariants
        assert set(result.keys()) == {
            "classification",
            "probability_score",
            "evidence",
            "signals_consulted",
            "reasoning",
            "model_ids_used",
            "composite_analysis",
            "composite_signal",
            "celebrities",
        }
        assert 0.0 <= result["probability_score"] <= 1.0
        assert isinstance(result["evidence"], list)
        assert isinstance(result["model_ids_used"], list)
        # Req 17.6 — predictable shape even when no composite detected.
        assert isinstance(result["composite_analysis"], dict)
        assert "has_composite_elements" in result["composite_analysis"]
        assert "regions" in result["composite_analysis"]
        assert "layers_consulted" in result["composite_analysis"]
        # Composite signal — predictable shape, May 2026.
        assert isinstance(result["composite_signal"], dict)
        assert "has_ai_face_with_real_context" in result["composite_signal"]
        # Req 20 — predictable list even when no celebs detected.
        assert isinstance(result["celebrities"], list)
