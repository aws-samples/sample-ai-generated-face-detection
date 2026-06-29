"""JSON Schemas (Draft 2020-12) for every MCP tool return value.

Requirements 9.1, 9.2, 9.3, and 11.1 pin the exact shape of every dict an
MCP tool may return. This module encodes those shapes as
``jsonschema``-compatible dicts so:

* Property 5 (see ``tests/property/test_properties_agent_response_schema.py``
  — landing in Task 18) can validate arbitrary tool outputs without
  duplicating the contract.
* Unit tests can confirm that handcrafted success and error examples
  validate and that malformed payloads are rejected.
* The agent runtime layer has a single source of truth for the response
  envelope, so drift between the tool implementations and the docs is
  caught the moment a tool returns something off-shape.

Each tool-level schema is a ``oneOf`` between its success shape and the
shared error shape, so a tool is allowed to return either — but nothing
else. ``additionalProperties: false`` on every branch keeps validation
strict (Req 9 says the tools must not leak arbitrary fields, notably no
binary image bytes per Req 9.4).

The schemas intentionally stay in plain dicts rather than leaning on
Python-level TypedDicts: ``jsonschema`` can only validate dicts, and the
agent runtime is the one consumer that cares.
"""

from __future__ import annotations

from typing import Any, Dict

# The ``$schema`` URI pins the Draft 2020-12 dialect. The jsonschema
# library picks a validator off this value, and our tests call
# ``Draft202012Validator.check_schema`` to prove the schemas themselves
# are well-formed meta-schema-wise.
_DRAFT = "https://json-schema.org/draft/2020-12/schema"


# ---------------------------------------------------------------------------
# Shared fragments
# ---------------------------------------------------------------------------

# Every success dict must carry a string ``tool_name`` and a non-negative
# integer ``duration_ms`` (Req 9.2). We keep the definition here so each
# per-tool schema stays readable.
_TOOL_NAME_SCHEMA: Dict[str, Any] = {"type": "string", "minLength": 1}
_DURATION_MS_SCHEMA: Dict[str, Any] = {"type": "integer", "minimum": 0}


def _error_schema(tool_name: str) -> Dict[str, Any]:
    """Return the canonical error-dict schema for a specific tool.

    Pinning ``tool_name`` to the string literal means that even the error
    branch has to self-identify correctly — a C2PA tool cannot return an
    error payload claiming to be from the Nova tool.
    """
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["tool_name", "duration_ms", "error_code", "error_message"],
        "properties": {
            "tool_name": {"type": "string", "const": tool_name},
            "duration_ms": _DURATION_MS_SCHEMA,
            "error_code": {"type": "string", "minLength": 1},
            "error_message": {"type": "string"},
        },
    }


def _nullable(type_name: str, **extra: Any) -> Dict[str, Any]:
    """Helper: ``{"type": [<type>, "null"]}`` plus any extra keywords."""
    return {"type": [type_name, "null"], **extra}


# ---------------------------------------------------------------------------
# Tool-specific success schemas
# ---------------------------------------------------------------------------

# Req 4.4 — exif_check success shape.
_EXIF_SUCCESS: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "tool_name",
        "duration_ms",
        "has_exif",
        "make",
        "model",
        "gps_present",
        "datetime_original",
        "age_days",
        "is_recent_exif",
    ],
    "properties": {
        "tool_name": {"type": "string", "const": "exif_check"},
        "duration_ms": _DURATION_MS_SCHEMA,
        "has_exif": {"type": "boolean"},
        "make": _nullable("string"),
        "model": _nullable("string"),
        "gps_present": {"type": "boolean"},
        # The requirement doesn't pin a regex on the ISO-8601 string, and
        # tightening that here would risk rejecting otherwise-valid
        # payloads. ``format: date-time`` would only run with a
        # format-checker attached anyway, so we keep it permissive.
        "datetime_original": _nullable("string"),
        # ``age_days`` can be negative when DateTimeOriginal is in the
        # future (phone clock skew, faked metadata, etc). Don't clamp.
        "age_days": _nullable("integer"),
        "is_recent_exif": {"type": "boolean"},
    },
}

# Req 5.4 — c2pa_check success shape.
_C2PA_SUCCESS: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "tool_name",
        "duration_ms",
        "has_metadata",
        "signature_valid",
        "ai_generated_claim",
        "confidence_level",
        "error",
    ],
    "properties": {
        "tool_name": {"type": "string", "const": "c2pa_check"},
        "duration_ms": _DURATION_MS_SCHEMA,
        "has_metadata": {"type": "boolean"},
        "signature_valid": {"type": "boolean"},
        "ai_generated_claim": {"type": "boolean"},
        # ``number`` covers both int and float so we don't reject a
        # perfectly-fine 0 or 1 that boto3 hands back as an ``int``.
        "confidence_level": {"type": "number", "minimum": 0, "maximum": 1},
        "error": _nullable("string"),
    },
}


# A region emitted by Nova / Claude during Phase A of the composite
# cascade (Req 17.1). ``bbox`` is optional because the model isn't
# always able to localise a region precisely; the UI falls back to a
# textual entry when bbox is missing.
_REGION_RECORD: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "ai_likelihood", "rationale", "analyzed_by"],
    "properties": {
        "label": {"type": "string"},
        "ai_likelihood": {"type": "number", "minimum": 0, "maximum": 1},
        "rationale": {"type": "string"},
        "analyzed_by": {"type": "string", "minLength": 1},
        "bbox": {
            "type": "array",
            "prefixItems": [
                {"type": "number", "minimum": 0, "maximum": 1},
                {"type": "number", "minimum": 0, "maximum": 1},
                {"type": "number", "minimum": 0, "maximum": 1},
                {"type": "number", "minimum": 0, "maximum": 1},
            ],
            "minItems": 4,
            "maxItems": 4,
        },
    },
}


def _vision_success(tool_name: str) -> Dict[str, Any]:
    """Reusable schema for Nova / Claude vision tools.

    Req 6.3 and Req 7.3 define the exact same shape for the two vision
    tools. ``model_id`` stays free-form ``string`` on purpose — the task
    brief is explicit that we must not hard-code the allowed model IDs
    here.

    Req 17.1 added the ``regions`` array for composite-detection
    Phase A. It's required (an empty list signals "no composite signal
    found") so the downstream combiner can rely on the key existing.
    """
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "tool_name",
            "duration_ms",
            "probability_score",
            "rationale",
            "model_id",
            "regions",
        ],
        "properties": {
            "tool_name": {"type": "string", "const": tool_name},
            "duration_ms": _DURATION_MS_SCHEMA,
            "probability_score": {"type": "number", "minimum": 0, "maximum": 1},
            "rationale": {"type": "string"},
            "model_id": {"type": "string", "minLength": 1},
            "regions": {
                "type": "array",
                "items": _REGION_RECORD,
            },
        },
    }


_NOVA_SUCCESS: Dict[str, Any] = _vision_success("nova_pro_vision")
_CLAUDE_SUCCESS: Dict[str, Any] = _vision_success("claude_vision")
# Opus 4.7 tiebreaker returns the same shape as Nova / Claude Sonnet
# so the combiner can merge it without a special case.
_OPUS_TIEBREAKER_SUCCESS: Dict[str, Any] = _vision_success("claude_opus_tiebreaker")

# One entry in the ``signals_consulted`` array (Req 8.3).
_SIGNAL_RECORD: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["tool", "duration_ms", "outcome"],
    "properties": {
        "tool": {"type": "string", "minLength": 1},
        "duration_ms": _DURATION_MS_SCHEMA,
        # Matches the Literal in design.md's SignalRecord TypedDict.
        "outcome": {
            "type": "string",
            "enum": ["success", "error", "timeout", "skipped"],
        },
    },
}

# Req 8.3 + design — combine_evidence success shape.
# Req 17.5 added the ``composite_analysis`` block. It is required on
# every combine_evidence return so the UI can rely on the key existing
# (Req 17.6 — predictable shape even when no composite signals found).
_COMPOSITE_ANALYSIS: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["has_composite_elements", "regions", "layers_consulted"],
    "properties": {
        "has_composite_elements": {"type": "boolean"},
        "regions": {"type": "array", "items": _REGION_RECORD},
        "layers_consulted": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["whole_image", "per_region", "specialist"],
            },
        },
    },
}

# Face-swap composite signal (May 2026). Pre-computed by combine_evidence
# so the UI can render the "real photo with an AI-generated face"
# verdict without needing access to the cascade's internal thresholds.
_COMPOSITE_SIGNAL: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "has_ai_face_with_real_context",
        "face_forensics_ai_score",
        "face_count",
        "vision_mean",
        "pixel_score",
    ],
    "properties": {
        "has_ai_face_with_real_context": {"type": "boolean"},
        "face_forensics_ai_score": {"type": "number", "minimum": 0, "maximum": 1},
        "face_count": {"type": "integer", "minimum": 0},
        "vision_mean": {"type": "number", "minimum": 0, "maximum": 1},
        "pixel_score": {"type": "number", "minimum": 0, "maximum": 1},
    },
}

_COMBINE_SUCCESS: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "tool_name",
        "duration_ms",
        "classification",
        "probability_score",
        "evidence",
        "signals_consulted",
        "reasoning",
        "model_ids_used",
        "composite_analysis",
        "composite_signal",
    ],
    "properties": {
        "tool_name": {"type": "string", "const": "combine_evidence"},
        "duration_ms": _DURATION_MS_SCHEMA,
        "classification": {
            "type": "string",
            "enum": ["AI_GENERATED", "NATURAL", "UNCERTAIN"],
        },
        "probability_score": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "signals_consulted": {"type": "array", "items": _SIGNAL_RECORD},
        "reasoning": {"type": "string"},
        "model_ids_used": {"type": "array", "items": {"type": "string"}},
        "composite_analysis": _COMPOSITE_ANALYSIS,
        "composite_signal": _COMPOSITE_SIGNAL,
    },
}


# ---------------------------------------------------------------------------
# Public API: top-level schema per tool (success OR error)
# ---------------------------------------------------------------------------

def _tool_schema(tool_name: str, success_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Compose the oneOf(success, error) wrapper for one tool."""
    return {
        "$schema": _DRAFT,
        "title": f"{tool_name}_result",
        # ``oneOf`` (vs ``anyOf``) is deliberate: the success and error
        # shapes are mutually exclusive because they share only
        # ``tool_name`` + ``duration_ms`` and have non-overlapping
        # required-field sets.
        "oneOf": [success_schema, _error_schema(tool_name)],
    }


# Req 17.2 — rekognition_regions success shape.
_REK_REGIONS_SUCCESS: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["tool_name", "duration_ms", "regions"],
    "properties": {
        "tool_name": {"type": "string", "const": "rekognition_regions"},
        "duration_ms": _DURATION_MS_SCHEMA,
        "regions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "bbox", "confidence"],
                "properties": {
                    "label": {"type": "string"},
                    "bbox": {
                        "type": "array",
                        "prefixItems": [
                            {"type": "number"},
                            {"type": "number"},
                            {"type": "number"},
                            {"type": "number"},
                        ],
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
            },
        },
    },
}

# Req 17.3 — specialist_composite_check success shape.
_SPECIALIST_SUCCESS: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["tool_name", "duration_ms", "ai_likelihood", "rationale", "model_id"],
    "properties": {
        "tool_name": {"type": "string", "const": "specialist_composite_check"},
        "duration_ms": _DURATION_MS_SCHEMA,
        "ai_likelihood": {"type": "number", "minimum": 0, "maximum": 1},
        "rationale": {"type": "string"},
        "model_id": {"type": "string", "minLength": 1},
    },
}

# Cascade Layer 3 — sagemaker_pixel_check success shape. Same
# ``probability_score + rationale + model_id`` trio as the vision
# tools so the combiner can consume it uniformly. Kept separate from
# ``_vision_success`` because ``model_id`` here is a SageMaker
# endpoint name, not a Bedrock model ARN.
_PIXEL_CHECK_SUCCESS: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["tool_name", "duration_ms", "probability_score", "rationale", "model_id"],
    "properties": {
        "tool_name": {"type": "string", "const": "sagemaker_pixel_check"},
        "duration_ms": _DURATION_MS_SCHEMA,
        "probability_score": {"type": "number", "minimum": 0, "maximum": 1},
        "rationale": {"type": "string"},
        "model_id": {"type": "string", "minLength": 1},
    },
}

# Req 20 — rekognition_celebrities success shape. The ``celebrities``
# array is flat, sorted by confidence, capped by the tool to keep
# the UI from exploding on group shots. ``bbox`` is optional for
# parity with other region outputs in the pipeline — Rekognition
# returns it on every match today but we don't require it in the
# schema so a future Rekognition shape change doesn't break validation.
_CELEBRITIES_SUCCESS: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["tool_name", "duration_ms", "celebrities"],
    "properties": {
        "tool_name": {"type": "string", "const": "rekognition_celebrities"},
        "duration_ms": _DURATION_MS_SCHEMA,
        "celebrities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "confidence"],
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "bbox": {
                        "type": "array",
                        "prefixItems": [
                            {"type": "number", "minimum": 0, "maximum": 1},
                            {"type": "number", "minimum": 0, "maximum": 1},
                            {"type": "number", "minimum": 0, "maximum": 1},
                            {"type": "number", "minimum": 0, "maximum": 1},
                        ],
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
            },
        },
    },
}


SCHEMA_FOR: Dict[str, Dict[str, Any]] = {
    "exif_check": _tool_schema("exif_check", _EXIF_SUCCESS),
    "c2pa_check": _tool_schema("c2pa_check", _C2PA_SUCCESS),
    "nova_pro_vision": _tool_schema("nova_pro_vision", _NOVA_SUCCESS),
    "claude_vision": _tool_schema("claude_vision", _CLAUDE_SUCCESS),
    "combine_evidence": _tool_schema("combine_evidence", _COMBINE_SUCCESS),
    "rekognition_regions": _tool_schema(
        "rekognition_regions", _REK_REGIONS_SUCCESS
    ),
    "specialist_composite_check": _tool_schema(
        "specialist_composite_check", _SPECIALIST_SUCCESS
    ),
    "sagemaker_pixel_check": _tool_schema(
        "sagemaker_pixel_check", _PIXEL_CHECK_SUCCESS
    ),
    "claude_opus_tiebreaker": _tool_schema(
        "claude_opus_tiebreaker", _OPUS_TIEBREAKER_SUCCESS
    ),
    "rekognition_celebrities": _tool_schema(
        "rekognition_celebrities", _CELEBRITIES_SUCCESS
    ),
}


__all__ = ["SCHEMA_FOR"]
