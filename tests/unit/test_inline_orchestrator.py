"""Tests for :class:`InlineAgentOrchestrator` decision-tree behaviour.

Covers the cases called out in the Task 19a brief, post May 2026
removal of C2PA from the cascade:

a. Recent EXIF short-circuits — no vision tools.
b. Nova decisive outside ``[0.40, 0.65]`` → no Claude call.
c. Nova in the uncertain band → Claude also runs.
d. Nova error → Claude still runs (Nova was inconclusive).
e. Every tool errors → combiner still produces a safe UNCERTAIN result.
f. Return dict carries exactly the 8 allowed top-level keys
   (Req 11.2 / parity with :class:`AgentRuntimeClient`).

Tool calls are patched at the orchestrator module's import site so the
real tools never touch boto / Bedrock / DynamoDB during the unit run.
"""

from __future__ import annotations

from unittest.mock import patch

from src.agent.inline_orchestrator import InlineAgentOrchestrator


# ---------------------------------------------------------------------------
# Fixture builders (mirror the real tool return shapes from src/agent/tools)
# ---------------------------------------------------------------------------


def _success_exif(is_recent_exif: bool = False):
    """Shape matches the real ``exif_check`` tool's success return."""
    return {
        "tool_name": "exif_check",
        "duration_ms": 10,
        "has_exif": True,
        "make": "Google",
        "model": "Pixel 8",
        "gps_present": True,
        "datetime_original": "2025-01-01T12:00:00",
        "age_days": 30,
        "is_recent_exif": is_recent_exif,
    }


def _success_nova(prob: float, regions=None):
    """Nova success return.

    ``regions`` is the Phase A structured output added for Req 17. A
    test opting in passes a list of ``{label, ai_likelihood, ...}``
    dicts; the default is an empty list (no composite signal) so the
    existing non-Phase-17 tests stay unaffected.
    """
    return {
        "tool_name": "nova_pro_vision",
        "duration_ms": 3000,
        "probability_score": prob,
        "rationale": "Nova says so.",
        "model_id": "eu.amazon.nova-pro-v1:0",
        "regions": regions or [],
    }


def _success_claude(prob: float, regions=None):
    """Claude success return — same Phase-17 ``regions`` treatment as Nova."""
    return {
        "tool_name": "claude_vision",
        "duration_ms": 12000,
        "probability_score": prob,
        "rationale": "Claude says so.",
        "model_id": "eu.anthropic.claude-sonnet-4-6",
        "regions": regions or [],
    }


def _error(tool_name: str):
    """Canonical error-dict shape emitted by ``@timed`` on any failure."""
    return {
        "tool_name": tool_name,
        "duration_ms": 100,
        "error_code": "TOOL_EXCEPTION",
        "error_message": "simulated",
    }


def _combine_return(classification: str, prob: float, evidence=None, model_ids=None):
    """Shape returned by ``combine_evidence`` after the ``@timed`` wrapper."""
    return {
        "tool_name": "combine_evidence",
        "duration_ms": 20,
        "classification": classification,
        "probability_score": prob,
        "evidence": evidence or ["summary"],
        "signals_consulted": [],
        "reasoning": "because reasons",
        "model_ids_used": model_ids or [],
        # Req 17.6 — combine_evidence always emits this block, even when
        # no composite elements were detected. The orchestrator passes
        # it through unchanged.
        "composite_analysis": {
            "has_composite_elements": False,
            "regions": [],
            "layers_consulted": [],
        },
    }


# Minimal valid payload. ``image_bytes_b64`` is the base64 of ``b"hello"``
# — the orchestrator itself doesn't decode it; the patched tools never
# see a real image.
PAYLOAD = {
    "image_bytes_b64": "aGVsbG8=",
    "tenant_id": "t1",
    "request_id": "r1",
    "image_id": "img-1",
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestInlineAgentOrchestrator:
    """The orchestrator's decision tree: EXIF → pixel → Nova → (maybe) Claude → combine."""

    def test_exif_only_short_circuits(self):
        """Case (a): recent EXIF skips all vision tools."""
        with patch("src.agent.inline_orchestrator.exif_check") as e, \
                patch("src.agent.inline_orchestrator.claude_haiku_vision") as n, \
                patch("src.agent.inline_orchestrator.claude_vision") as cl, \
                patch("src.agent.inline_orchestrator.combine_evidence") as comb:
            e.return_value = _success_exif(is_recent_exif=True)
            comb.return_value = _combine_return("NATURAL", 0.05)

            result = InlineAgentOrchestrator().invoke(PAYLOAD, request_id="r1")

            e.assert_called_once()
            n.assert_not_called()
            cl.assert_not_called()
            comb.assert_called_once()

            # Combine was called with exif populated, everything else None.
            combine_kwargs = comb.call_args.kwargs
            assert combine_kwargs["exif"] is not None
            assert combine_kwargs["c2pa"] is None
            assert combine_kwargs["nova"] is None
            assert combine_kwargs["claude"] is None
            assert result["classification"] == "NATURAL"

    def test_nova_decisive_skips_claude(self):
        """Case (b): Nova outside uncertain band → no Claude call."""
        with patch("src.agent.inline_orchestrator.exif_check") as e, \
                patch("src.agent.inline_orchestrator.claude_haiku_vision") as n, \
                patch("src.agent.inline_orchestrator.claude_vision") as cl, \
                patch("src.agent.inline_orchestrator.combine_evidence") as comb:
            e.return_value = _success_exif(is_recent_exif=False)
            n.return_value = _success_nova(0.95)  # clearly AI
            comb.return_value = _combine_return(
                "AI_GENERATED",
                0.95,
                model_ids=["eu.amazon.nova-pro-v1:0"],
            )

            result = InlineAgentOrchestrator().invoke(PAYLOAD, request_id="r1")

            n.assert_called_once()
            cl.assert_not_called()
            assert result["classification"] == "AI_GENERATED"
            assert "eu.amazon.nova-pro-v1:0" in result["model_ids_used"]

    def test_nova_uncertain_triggers_claude(self):
        """Case (c): Nova in [0.40, 0.65] band → Claude runs, mean taken."""
        with patch("src.agent.inline_orchestrator.exif_check") as e, \
                patch("src.agent.inline_orchestrator.claude_haiku_vision") as n, \
                patch("src.agent.inline_orchestrator.claude_vision") as cl, \
                patch("src.agent.inline_orchestrator.combine_evidence") as comb:
            e.return_value = _success_exif(is_recent_exif=False)
            n.return_value = _success_nova(0.55)
            cl.return_value = _success_claude(0.55)
            comb.return_value = _combine_return(
                "UNCERTAIN",
                0.55,
                model_ids=["eu.amazon.nova-pro-v1:0", "eu.anthropic.claude-sonnet-4-6"],
            )

            result = InlineAgentOrchestrator().invoke(PAYLOAD, request_id="r1")

            n.assert_called_once()
            cl.assert_called_once()
            assert "eu.anthropic.claude-sonnet-4-6" in result["model_ids_used"]

    def test_nova_error_still_calls_claude(self):
        """Case (d): Nova returned error dict → Claude runs because Nova was inconclusive."""
        with patch("src.agent.inline_orchestrator.exif_check") as e, \
                patch("src.agent.inline_orchestrator.claude_haiku_vision") as n, \
                patch("src.agent.inline_orchestrator.claude_vision") as cl, \
                patch("src.agent.inline_orchestrator.combine_evidence") as comb:
            e.return_value = _success_exif(is_recent_exif=False)
            n.return_value = _error("nova_pro_vision")
            cl.return_value = _success_claude(0.9)
            comb.return_value = _combine_return("AI_GENERATED", 0.9)

            InlineAgentOrchestrator().invoke(PAYLOAD, request_id="r1")

            cl.assert_called_once()

    def test_all_tools_error_returns_uncertain(self):
        """Case (e): every tool errored → combine_evidence returns UNCERTAIN."""
        with patch("src.agent.inline_orchestrator.exif_check") as e, \
                patch("src.agent.inline_orchestrator.claude_haiku_vision") as n, \
                patch("src.agent.inline_orchestrator.claude_vision") as cl, \
                patch("src.agent.inline_orchestrator.combine_evidence") as comb:
            e.return_value = _error("exif_check")
            n.return_value = _error("nova_pro_vision")
            cl.return_value = _error("claude_vision")
            comb.return_value = _combine_return("UNCERTAIN", 0.5)

            result = InlineAgentOrchestrator().invoke(PAYLOAD, request_id="r1")

            assert result["classification"] == "UNCERTAIN"

    def test_return_has_only_nine_keys(self):
        """Case (f): return dict exactly matches the agent response contract.

        Nine top-level keys: six original, plus ``composite_analysis``
        (Req 17.5), ``composite_signal`` (May 2026 face-swap signal),
        and ``celebrities`` (Req 20). The runtime-client strict-parser
        allowlist mirrors this set — any drift here will surface as
        AGENT_RESPONSE_MALFORMED.
        """
        with patch("src.agent.inline_orchestrator.exif_check") as e, \
                patch("src.agent.inline_orchestrator.claude_haiku_vision") as n, \
                patch("src.agent.inline_orchestrator.claude_vision") as cl, \
                patch("src.agent.inline_orchestrator.combine_evidence") as comb, \
                patch("src.agent.inline_orchestrator.rekognition_celebrities") as rc:
            e.return_value = _success_exif(is_recent_exif=True)
            # combine_evidence returns extra keys (tool_name, duration_ms)
            # — orchestrator strips them to honour Req 11.2.
            comb.return_value = _combine_return("NATURAL", 0.05)
            rc.return_value = {
                "tool_name": "rekognition_celebrities",
                "duration_ms": 500,
                "celebrities": [],
            }

            result = InlineAgentOrchestrator().invoke(PAYLOAD, request_id="r1")

            expected_keys = {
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
            assert set(result.keys()) == expected_keys



# ---------------------------------------------------------------------------
# Composite-detection cascade (Req 17)
# ---------------------------------------------------------------------------


class TestCompositeCascade:
    """Req 17 Phase A / B / C: composite detection cascade.

    The orchestrator runs the cascade only when a whole-image vision
    tool flags a region with ``ai_likelihood > 0.60``. Cost-control:
    the Rekognition / per-crop-Nova / specialist calls must NOT fire
    on clean images.
    """

    def _patch_all(self):
        """Context-manager chain for the tool patches the cascade touches."""
        return {
            "exif": patch("src.agent.inline_orchestrator.exif_check"),
            "nova": patch("src.agent.inline_orchestrator.claude_haiku_vision"),
            "claude": patch("src.agent.inline_orchestrator.claude_vision"),
            "rek": patch("src.agent.inline_orchestrator.rekognition_regions"),
            "specialist": patch(
                "src.agent.inline_orchestrator.specialist_composite_check"
            ),
            "combine": patch("src.agent.inline_orchestrator.combine_evidence"),
        }

    def test_cascade_skipped_when_no_regions(self):
        """No region > 0.60 → Rekognition and specialist never called."""
        patches = self._patch_all()
        with patches["exif"] as e, \
                patches["nova"] as n, patches["claude"] as cl, \
                patches["rek"] as rek, patches["specialist"] as spec, \
                patches["combine"] as comb:
            e.return_value = _success_exif(is_recent_exif=False)
            # Nova decisive → no Claude.
            n.return_value = _success_nova(0.92)
            comb.return_value = _combine_return("AI_GENERATED", 0.92)

            InlineAgentOrchestrator().invoke(PAYLOAD, request_id="r1")

            assert rek.call_count == 0, (
                "Rekognition must not run when no region was flagged"
            )
            assert spec.call_count == 0, (
                "Specialist must not run when no region was flagged"
            )

    def test_cascade_triggered_by_nova_region(self):
        """A Nova region with ai_likelihood > 0.60 triggers Phase B."""
        patches = self._patch_all()
        # Also patch ``_crop_region`` so the test doesn't need a real
        # image. The orchestrator's Pillow-backed cropper would fail on
        # the tiny PAYLOAD fixture — the behaviour we're testing is the
        # control flow, not Pillow's decode path.
        with patches["exif"] as e, \
                patches["nova"] as n, patches["claude"] as cl, \
                patches["rek"] as rek, patches["specialist"] as spec, \
                patches["combine"] as comb, \
                patch(
                    "src.agent.inline_orchestrator._crop_region",
                    return_value=b"fakejpegbytes",
                ):
            e.return_value = _success_exif(is_recent_exif=False)
            # Overall probability is uncertain → Claude runs too. Nova
            # flags a single region with ai_likelihood 0.91 → cascade
            # must fire.
            whole_image_nova = _success_nova(
                0.55,
                regions=[
                    {
                        "label": "woman in gold dress",
                        "bbox": [0.2, 0.1, 0.4, 0.8],
                        "ai_likelihood": 0.91,
                        "rationale": "SDXL smoothness",
                        "analyzed_by": "nova_pro_vision",
                    }
                ],
            )
            per_crop_nova = {
                "tool_name": "nova_pro_vision",
                "duration_ms": 3000,
                "probability_score": 0.92,
                "rationale": "crop is AI",
                "model_id": "eu.amazon.nova-pro-v1:0",
                "regions": [],
            }
            # First call returns the whole-image nova result; subsequent
            # calls are per-crop Nova invocations.
            n.side_effect = [whole_image_nova, per_crop_nova]
            cl.return_value = _success_claude(0.52)
            rek.return_value = {
                "tool_name": "rekognition_regions",
                "duration_ms": 400,
                "regions": [
                    {
                        "label": "person",
                        "bbox": [0.2, 0.1, 0.4, 0.8],
                        "confidence": 0.99,
                    }
                ],
            }
            spec.return_value = {
                "tool_name": "specialist_composite_check",
                "duration_ms": 2500,
                "ai_likelihood": 0.93,
                "rationale": "spec says AI",
                "model_id": "ai-composite-specialist",
            }
            comb.return_value = _combine_return("AI_GENERATED", 0.91)

            InlineAgentOrchestrator().invoke(PAYLOAD, request_id="r1")

            assert rek.call_count == 1, "Phase B Rekognition must run"
            # Nova called once for whole image + once per crop.
            assert n.call_count == 2
            # Phase C runs because per-crop Nova returned 0.92 > 0.85.
            assert spec.call_count == 1, "Phase C specialist must run"

            # combine_evidence must receive the extra_regions kwarg
            # carrying Phase B + C findings.
            _, kwargs = comb.call_args
            assert kwargs.get("extra_regions"), (
                "combine_evidence called without extra_regions from cascade"
            )
            # Two entries: one from per-crop Nova (analyzed_by contains
            # 'crop'), one from the specialist.
            sources = {r["analyzed_by"] for r in kwargs["extra_regions"]}
            assert "claude_haiku_vision (crop)" in sources
            assert "specialist_composite_check" in sources
