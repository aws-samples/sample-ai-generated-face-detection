"""Unit tests for ``src.agent.tools.nova_pro_vision.nova_pro_vision``.

The tool delegates to ``bedrock-runtime.invoke_model`` in ``eu-west-1``
with model id ``eu.amazon.nova-pro-v1:0`` and parses Nova's strict-JSON
reply. Every test here patches ``boto3.client`` on the tool module and
hands in a fake client so we exercise the parsing, clamping, and error
mapping without talking to Bedrock.

Covers the six cases called out in the Task 5 brief:

1. Happy path — correct ``modelId``, parsed ``probability_score``,
   constant ``model_id`` on the returned dict.
2. Upper-bound clamp — ``ai_probability=1.5`` → ``probability_score==1.0``.
3. Lower-bound clamp — ``ai_probability=-0.3`` → ``probability_score==0.0``.
4. Malformed inner text (not JSON) → ``error_code="TOOL_EXCEPTION"``.
5. Bedrock throttling → ``error_code="BEDROCK_THROTTLED"``.
6. Request body contains the full ``FORENSIC_PROMPT`` text (prompt wiring).

Validates: Requirements 6.2, 6.3, 8.4, 9.1, 9.2, 9.3
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from src.agent.tools._prompts import FORENSIC_PROMPT
from src.agent.tools.nova_pro_vision import (
    BEDROCK_REGION,
    NOVA_MODEL_ID,
    nova_pro_vision,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _jpeg_b64() -> str:
    """A minimal JPEG header, base64-encoded.

    The tool only peeks at the first bytes to pick a format; the rest
    never leaves our process because the boto client is mocked. We give
    it a valid JPEG magic so ``_detect_format`` picks ``"jpeg"``.
    """
    # FF D8 FF E0 .. JPEG SOI + APP0 marker is fine as a sniff target.
    return base64.b64encode(b"\xff\xd8\xff\xe0" + b"\x00" * 16).decode("ascii")


def _png_b64() -> str:
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode("ascii")


def _nova_envelope(inner_json: Any) -> Dict[str, Any]:
    """Wrap an inner JSON payload in the shape Nova returns.

    Nova responses hand back ``output.message.content[0].text`` where
    ``text`` is a strict-JSON string. If ``inner_json`` is already a
    string we pass it through verbatim (useful for the malformed-JSON
    test); otherwise we serialise via ``json.dumps``.
    """
    text = inner_json if isinstance(inner_json, str) else json.dumps(inner_json)
    return {"output": {"message": {"content": [{"text": text}]}}}


def _fake_invoke_model(envelope: Dict[str, Any]) -> MagicMock:
    """Build a mock ``invoke_model`` that returns ``envelope`` as the body."""
    body_stream = MagicMock()
    body_stream.read.return_value = json.dumps(envelope).encode("utf-8")
    invoke = MagicMock(return_value={"body": body_stream})
    return invoke


@pytest.fixture
def mocked_boto_client():
    """Patch ``boto3.client`` on the tool module and yield the fake client.

    Tests configure ``fake_client.invoke_model`` with a ``MagicMock`` /
    ``side_effect`` per-case. The ``boto3.client`` constructor itself is
    also mocked so we can assert on the region it was called with.
    """
    with patch("src.agent.tools.nova_pro_vision.boto3.client") as ctor:
        fake_client = MagicMock()
        ctor.return_value = fake_client
        yield ctor, fake_client


# ---------------------------------------------------------------------------
# 1. Happy path
# ---------------------------------------------------------------------------


def test_happy_path_returns_parsed_probability(mocked_boto_client) -> None:
    ctor, fake_client = mocked_boto_client
    envelope = _nova_envelope(
        {
            "verdict": "AI_GENERATED",
            "ai_probability": 0.87,
            "evidence": ["overly smooth skin", "SDXL-style background"],
            "reasoning": "I see SDXL fingerprints throughout the frame.",
        }
    )
    fake_client.invoke_model = _fake_invoke_model(envelope)

    result = nova_pro_vision(_jpeg_b64(), request_id="req-happy")

    # The tool MUST target the right boto service + region.
    ctor.assert_called_once_with("bedrock-runtime", region_name=BEDROCK_REGION)
    # ...and the right model id.
    assert fake_client.invoke_model.call_args.kwargs["modelId"] == NOVA_MODEL_ID

    assert result["tool_name"] == "nova_pro_vision"
    assert isinstance(result["duration_ms"], int)
    assert result["probability_score"] == pytest.approx(0.87)
    assert result["model_id"] == NOVA_MODEL_ID
    assert "SDXL fingerprints" in result["rationale"]


# ---------------------------------------------------------------------------
# 2. Upper-bound clamp
# ---------------------------------------------------------------------------


def test_probability_clamped_to_one(mocked_boto_client) -> None:
    _, fake_client = mocked_boto_client
    envelope = _nova_envelope(
        {
            "verdict": "AI_GENERATED",
            "ai_probability": 1.5,  # nonsense, must clamp to 1.0
            "evidence": [],
            "reasoning": "",
        }
    )
    fake_client.invoke_model = _fake_invoke_model(envelope)

    result = nova_pro_vision(_png_b64(), request_id="req-clamp-high")

    assert result["probability_score"] == 1.0
    assert result["model_id"] == NOVA_MODEL_ID


# ---------------------------------------------------------------------------
# 3. Lower-bound clamp
# ---------------------------------------------------------------------------


def test_probability_clamped_to_zero(mocked_boto_client) -> None:
    _, fake_client = mocked_boto_client
    envelope = _nova_envelope(
        {
            "verdict": "NATURAL",
            "ai_probability": -0.3,  # nonsense, must clamp to 0.0
            "evidence": [],
            "reasoning": "looks real",
        }
    )
    fake_client.invoke_model = _fake_invoke_model(envelope)

    result = nova_pro_vision(_jpeg_b64(), request_id="req-clamp-low")

    assert result["probability_score"] == 0.0
    assert result["rationale"] == "looks real"


# ---------------------------------------------------------------------------
# 4. Malformed response → TOOL_EXCEPTION
# ---------------------------------------------------------------------------


def test_malformed_inner_text_surfaces_as_tool_exception(mocked_boto_client) -> None:
    _, fake_client = mocked_boto_client
    # Inner "text" is NOT valid JSON — Nova sometimes drifts under load.
    envelope = _nova_envelope("this is not json at all {")
    fake_client.invoke_model = _fake_invoke_model(envelope)

    result = nova_pro_vision(_jpeg_b64(), request_id="req-malformed")

    assert result["tool_name"] == "nova_pro_vision"
    assert result["error_code"] == "TOOL_EXCEPTION"
    assert "nova inner text is not valid JSON" in result["error_message"]
    # Success-shape fields must not leak into the error dict.
    assert "probability_score" not in result
    assert "model_id" not in result


# ---------------------------------------------------------------------------
# 5. Throttling → BEDROCK_THROTTLED
# ---------------------------------------------------------------------------


def test_throttling_surfaces_as_bedrock_throttled(mocked_boto_client) -> None:
    _, fake_client = mocked_boto_client
    fake_client.invoke_model = MagicMock(
        side_effect=ClientError(
            error_response={
                "Error": {"Code": "ThrottlingException", "Message": "rate limit"}
            },
            operation_name="InvokeModel",
        )
    )

    result = nova_pro_vision(_jpeg_b64(), request_id="req-throttle")

    assert result["tool_name"] == "nova_pro_vision"
    assert result["error_code"] == "BEDROCK_THROTTLED"
    assert "rate limit" in result["error_message"] or "Throttling" in result["error_message"]
    assert isinstance(result["duration_ms"], int)


# ---------------------------------------------------------------------------
# 6. Request body carries the FORENSIC_PROMPT
# ---------------------------------------------------------------------------


def test_request_body_contains_forensic_prompt(mocked_boto_client) -> None:
    _, fake_client = mocked_boto_client
    envelope = _nova_envelope(
        {"verdict": "NATURAL", "ai_probability": 0.1, "evidence": [], "reasoning": "ok"}
    )
    fake_client.invoke_model = _fake_invoke_model(envelope)

    nova_pro_vision(_jpeg_b64(), request_id="req-prompt")

    # The body is a JSON string; decode it back and walk to the text
    # content entry so we assert against structured data rather than
    # substring-matching a raw JSON blob (which would false-positive if
    # the prompt happened to appear somewhere else in the payload).
    body_kw = fake_client.invoke_model.call_args.kwargs["body"]
    body = json.loads(body_kw)
    content = body["messages"][0]["content"]
    text_entries = [entry["text"] for entry in content if "text" in entry]

    assert FORENSIC_PROMPT in text_entries

    # The image entry must carry the base64 payload and a detected format.
    image_entries = [entry["image"] for entry in content if "image" in entry]
    assert len(image_entries) == 1
    assert image_entries[0]["format"] in {"jpeg", "png", "webp"}
    assert image_entries[0]["source"]["bytes"] == _jpeg_b64()
