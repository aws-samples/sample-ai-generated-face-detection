"""Unit tests for ``src.agent.tools.claude_haiku_vision``.

Mirrors ``tests/unit/test_claude_vision.py`` because the two tools
share an Anthropic Messages-API envelope on purpose — the only
material difference is the model ID. A divergent test suite would
defeat the point of keeping them in lockstep; instead we parameterise
the shared behaviour and assert on Haiku's model ID attribution.
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from src.agent.tools import claude_haiku_vision as module_under_test
from src.agent.tools.claude_haiku_vision import (
    HAIKU_MODEL_ID,
    claude_haiku_vision,
)


# Small 1x1 JPEG, valid base64. Chosen over a bare "AA==" so the
# media-type sniff returns ``image/jpeg`` rather than falling back.
_JPEG_HEADER = b"\xff\xd8\xff\xe0" + b"\x00" * 100
_JPEG_B64 = base64.b64encode(_JPEG_HEADER).decode("ascii")


def _bedrock_response(inner_json: Dict[str, Any]) -> Dict[str, Any]:
    """Shape the boto3 ``invoke_model`` return to match Haiku's envelope.

    Haiku returns ``content[0].text`` carrying a JSON string — the
    ``_parse_response`` helper unwraps exactly that.
    """
    body_bytes = json.dumps(
        {"content": [{"type": "text", "text": json.dumps(inner_json)}]}
    ).encode("utf-8")
    return {"body": io.BytesIO(body_bytes)}


def _patch_bedrock(monkeypatch, response=None, side_effect=None):
    """Patch ``boto3.client`` to return a fake Bedrock client."""
    fake = MagicMock()
    if side_effect is not None:
        fake.invoke_model.side_effect = side_effect
    else:
        fake.invoke_model.return_value = response or {}
    monkeypatch.setattr(
        module_under_test.boto3, "client", MagicMock(return_value=fake)
    )
    return fake


def test_happy_path_returns_haiku_model_id(monkeypatch):
    """Clean response → probability + rationale + Haiku model ID."""
    fake = _patch_bedrock(
        monkeypatch,
        response=_bedrock_response(
            {
                "ai_probability": 0.42,
                "verdict": "UNCERTAIN",
                "reasoning": "subtle artifacts near hairline",
            }
        ),
    )
    result = claude_haiku_vision(_JPEG_B64, request_id="r1")

    assert result["probability_score"] == 0.42
    assert result["rationale"] == "subtle artifacts near hairline"
    assert result["model_id"] == HAIKU_MODEL_ID
    assert result["regions"] == []

    # Verify the model ID on the wire is Haiku, not Sonnet / Opus.
    fake.invoke_model.assert_called_once()
    call_kwargs = fake.invoke_model.call_args.kwargs
    assert call_kwargs["modelId"] == HAIKU_MODEL_ID


def test_probability_clamped_above_one(monkeypatch):
    """Haiku's occasional over-1.0 scores are clamped (Req 8.4)."""
    _patch_bedrock(
        monkeypatch,
        response=_bedrock_response(
            {"ai_probability": 1.8, "verdict": "AI_GENERATED", "reasoning": "x"}
        ),
    )
    assert claude_haiku_vision(_JPEG_B64, request_id="r1")["probability_score"] == 1.0


def test_probability_clamped_below_zero(monkeypatch):
    """Negative scores clamp to 0.0."""
    _patch_bedrock(
        monkeypatch,
        response=_bedrock_response(
            {"ai_probability": -0.2, "verdict": "NATURAL", "reasoning": "x"}
        ),
    )
    assert claude_haiku_vision(_JPEG_B64, request_id="r1")["probability_score"] == 0.0


def test_throttling_returns_error_dict(monkeypatch):
    """ThrottlingException surfaces as BEDROCK_THROTTLED, not TOOL_EXCEPTION."""
    _patch_bedrock(
        monkeypatch,
        side_effect=ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "slow down"}},
            "InvokeModel",
        ),
    )
    result = claude_haiku_vision(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "BEDROCK_THROTTLED"
    # @timed still annotates tool_name + duration_ms on the error path.
    assert result["tool_name"] == "claude_haiku_vision"
    assert "duration_ms" in result


def test_malformed_json_maps_to_tool_exception(monkeypatch):
    """Haiku returning non-JSON text surfaces as TOOL_EXCEPTION via @timed."""
    _patch_bedrock(
        monkeypatch,
        response={"body": io.BytesIO(b"this is not json")},
    )
    result = claude_haiku_vision(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "TOOL_EXCEPTION"


def test_missing_ai_probability_key(monkeypatch):
    """Response missing the required key raises → TOOL_EXCEPTION."""
    _patch_bedrock(
        monkeypatch,
        response=_bedrock_response({"verdict": "UNCERTAIN"}),
    )
    result = claude_haiku_vision(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "TOOL_EXCEPTION"
    assert "ai_probability" in result.get("error_message", "")


def test_non_throttle_client_error_raises(monkeypatch):
    """A ValidationException (non-throttle) surfaces as TOOL_EXCEPTION."""
    _patch_bedrock(
        monkeypatch,
        side_effect=ClientError(
            {"Error": {"Code": "ValidationException", "Message": "bad input"}},
            "InvokeModel",
        ),
    )
    result = claude_haiku_vision(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "TOOL_EXCEPTION"


def test_regions_parsed_when_present(monkeypatch):
    """Well-formed regions in the response flow through to the result."""
    _patch_bedrock(
        monkeypatch,
        response=_bedrock_response(
            {
                "ai_probability": 0.55,
                "verdict": "UNCERTAIN",
                "reasoning": "x",
                "regions": [
                    {
                        "label": "face",
                        "bbox": [0.1, 0.1, 0.4, 0.4],
                        "ai_likelihood": 0.8,
                        "rationale": "smoothed skin",
                    }
                ],
            }
        ),
    )
    result = claude_haiku_vision(_JPEG_B64, request_id="r1")
    assert len(result["regions"]) == 1
    assert result["regions"][0]["label"] == "face"
