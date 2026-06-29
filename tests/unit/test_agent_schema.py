"""Unit tests for src.agent.tools._schema.

Exercises four contracts:

1. Every per-tool schema is itself a valid JSON Schema in the Draft
   2020-12 dialect (``Draft202012Validator.check_schema`` must not raise).
2. A handcrafted success example validates for every tool.
3. A handcrafted error example validates for every tool.
4. A malformed payload (missing ``tool_name``) fails validation for every
   tool.

These are the assertions the task brief spells out. Keeping them tight
means the schema module can be iterated on safely when the success
shapes evolve in later tasks.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest
from jsonschema import Draft202012Validator, ValidationError

from src.agent.tools._schema import SCHEMA_FOR


# ---------------------------------------------------------------------------
# Handcrafted success examples per tool (Req 9 success shapes)
# ---------------------------------------------------------------------------

_SUCCESS_EXAMPLES: Dict[str, Dict[str, Any]] = {
    "exif_check": {
        "tool_name": "exif_check",
        "duration_ms": 42,
        "has_exif": True,
        "make": "Google",
        "model": "Pixel 8",
        "gps_present": True,
        "datetime_original": "2025-06-15T10:12:00",
        "age_days": 120,
        "is_recent_exif": True,
    },
    "c2pa_check": {
        "tool_name": "c2pa_check",
        "duration_ms": 187,
        "has_metadata": True,
        "signature_valid": True,
        "ai_generated_claim": True,
        "confidence_level": 0.95,
        "error": None,
    },
    "nova_pro_vision": {
        "tool_name": "nova_pro_vision",
        "duration_ms": 2834,
        "probability_score": 0.91,
        "rationale": "Characteristic SDXL stylistic signature detected.",
        "model_id": "eu.amazon.nova-pro-v1:0",
        # Req 17.1 — regions array is now required (empty = no composite
        # signal found). The schema demands the key exist.
        "regions": [],
    },
    "claude_vision": {
        "tool_name": "claude_vision",
        "duration_ms": 15230,
        "probability_score": 0.62,
        "rationale": "Texture inconsistencies around foliage edges.",
        "model_id": "eu.anthropic.claude-sonnet-4-6",
        "regions": [],
    },
    "combine_evidence": {
        "tool_name": "combine_evidence",
        "duration_ms": 31,
        "classification": "AI_GENERATED",
        "probability_score": 0.91,
        "evidence": [
            "No EXIF present on the uploaded image.",
            "No C2PA manifest present.",
            "Nova Pro flagged AI signature with probability 0.91.",
        ],
        "signals_consulted": [
            {"tool": "exif_check", "duration_ms": 42, "outcome": "success"},
            {"tool": "c2pa_check", "duration_ms": 187, "outcome": "success"},
            {"tool": "nova_pro_vision", "duration_ms": 2834, "outcome": "success"},
            {"tool": "combine_evidence", "duration_ms": 31, "outcome": "success"},
        ],
        "reasoning": (
            "EXIF absent and no C2PA manifest; Nova Pro returned 0.91 "
            "which exceeds the 0.75 AI threshold."
        ),
        "model_ids_used": ["eu.amazon.nova-pro-v1:0"],
        # Req 17.5 — composite_analysis block is required. Shown here
        # with no composite elements detected — the common path.
        "composite_analysis": {
            "has_composite_elements": False,
            "regions": [],
            "layers_consulted": ["whole_image"],
        },
        # May 2026 — composite_signal for the face-swap variant.
        # Neutral default here (no AI face detected).
        "composite_signal": {
            "has_ai_face_with_real_context": False,
            "face_forensics_ai_score": 0.0,
            "face_count": 0,
            "vision_mean": 0.5,
            "pixel_score": 0.5,
        },
    },
    "rekognition_regions": {
        "tool_name": "rekognition_regions",
        "duration_ms": 430,
        "regions": [
            {
                "label": "face",
                "bbox": [0.2, 0.1, 0.3, 0.4],
                "confidence": 0.99,
            }
        ],
    },
    "specialist_composite_check": {
        "tool_name": "specialist_composite_check",
        "duration_ms": 2500,
        "ai_likelihood": 0.87,
        "rationale": "Specialist model flagged region as likely AI-generated.",
        "model_id": "ai-composite-specialist",
    },
    "sagemaker_pixel_check": {
        "tool_name": "sagemaker_pixel_check",
        "duration_ms": 340,
        "probability_score": 0.12,
        "rationale": "Pixel detector is confident this is a natural image.",
        "model_id": "ai-image-detector",
    },
    "claude_opus_tiebreaker": {
        "tool_name": "claude_opus_tiebreaker",
        "duration_ms": 18420,
        "probability_score": 0.88,
        "rationale": "Opus says this is AI-generated based on texture signatures.",
        "model_id": "eu.anthropic.claude-opus-4-7",
        "regions": [],
    },
    "rekognition_celebrities": {
        "tool_name": "rekognition_celebrities",
        "duration_ms": 830,
        "celebrities": [
            {
                "name": "Some Public Figure",
                "confidence": 0.98,
                "bbox": [0.1, 0.1, 0.3, 0.4],
            }
        ],
    },
}


def _error_example(tool_name: str) -> Dict[str, Any]:
    """Canonical error-shape example used across all tool tests."""
    return {
        "tool_name": tool_name,
        "duration_ms": 17,
        "error_code": "TOOL_EXCEPTION",
        "error_message": "x",
    }


# Sanity check: SCHEMA_FOR must cover every tool in the agent's toolkit.
# Req 3.5 originally defined five tools; Req 17 added two more
# (``rekognition_regions`` and ``specialist_composite_check``) for the
# composite cascade. The cascade's Layer 3 adds one more
# (``sagemaker_pixel_check``) — a cheap pixel-level detector that
# runs before Nova / Claude.
_EXPECTED_TOOL_NAMES = {
    "exif_check",
    "c2pa_check",
    "nova_pro_vision",
    "claude_vision",
    "combine_evidence",
    "rekognition_regions",
    "specialist_composite_check",
    "sagemaker_pixel_check",
    "claude_opus_tiebreaker",
    "rekognition_celebrities",
}


def test_schema_for_exposes_every_mcp_tool() -> None:
    assert set(SCHEMA_FOR.keys()) == _EXPECTED_TOOL_NAMES


# ---------------------------------------------------------------------------
# Assertion 1: every schema is itself a valid JSON Schema
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool_name", sorted(_EXPECTED_TOOL_NAMES))
def test_schema_is_valid_json_schema(tool_name: str) -> None:
    # ``check_schema`` raises if the schema itself doesn't conform to the
    # Draft 2020-12 meta-schema. No raise = pass.
    Draft202012Validator.check_schema(SCHEMA_FOR[tool_name])


# ---------------------------------------------------------------------------
# Assertion 2: handcrafted success example validates per tool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool_name", sorted(_EXPECTED_TOOL_NAMES))
def test_success_example_validates(tool_name: str) -> None:
    validator = Draft202012Validator(SCHEMA_FOR[tool_name])
    validator.validate(_SUCCESS_EXAMPLES[tool_name])


# ---------------------------------------------------------------------------
# Assertion 3: handcrafted error example validates per tool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool_name", sorted(_EXPECTED_TOOL_NAMES))
def test_error_example_validates(tool_name: str) -> None:
    validator = Draft202012Validator(SCHEMA_FOR[tool_name])
    validator.validate(_error_example(tool_name))


# ---------------------------------------------------------------------------
# Assertion 4: malformed payload (missing tool_name) is rejected per tool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool_name", sorted(_EXPECTED_TOOL_NAMES))
def test_missing_tool_name_fails_validation(tool_name: str) -> None:
    validator = Draft202012Validator(SCHEMA_FOR[tool_name])

    # Start from the known-good success example, drop ``tool_name``, and
    # confirm the resulting payload is rejected. Because the schema is a
    # oneOf(success, error), both branches must fail for the overall
    # validation to fail — and both branches require ``tool_name``.
    malformed = dict(_SUCCESS_EXAMPLES[tool_name])
    malformed.pop("tool_name")

    with pytest.raises(ValidationError):
        validator.validate(malformed)
