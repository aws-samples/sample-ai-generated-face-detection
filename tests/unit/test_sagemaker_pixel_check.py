"""Unit tests for ``src.agent.tools.sagemaker_pixel_check``.

Covers the cascade Layer 3 pixel-detector wrapper:

* HuggingFace DLC on-endpoint wrapping ``[json_string, content_type]``
  — the actual shape the ``ai-image-detector`` endpoint on this account
  emits today. Regression-testing this one explicitly so a future
  endpoint swap doesn't silently break the parser.
* The three fallback shapes (framework-mode, HF pipeline list, custom
  ``probability``).
* ``ENDPOINT_NOT_FOUND`` when the endpoint is missing.
* ``BEDROCK_THROTTLED`` on service-side throttling.
* ``IMAGE_BYTES_MISSING`` on malformed base64.
* Clamping into ``[0, 1]``.
* Rationale text differs below / in-band / above the short-circuit
  thresholds.
"""

from __future__ import annotations

import base64
import importlib
import json
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

sp_module = importlib.import_module("src.agent.tools.sagemaker_pixel_check")
from src.agent.tools.sagemaker_pixel_check import (
    PIXEL_AI_THRESHOLD,
    PIXEL_CHECK_ENDPOINT_NAME,
    PIXEL_NATURAL_THRESHOLD,
    sagemaker_pixel_check,
)


_JPEG_B64 = base64.b64encode(b"fakejpeg").decode("ascii")


def _make_stream(body: bytes):
    stream = MagicMock()
    stream.read.return_value = body
    return {"Body": stream}


def _install_mock(monkeypatch, body: bytes = b"", *, side_effect=None):
    fake_client = MagicMock()
    if side_effect is not None:
        fake_client.invoke_endpoint.side_effect = side_effect
    else:
        fake_client.invoke_endpoint.return_value = _make_stream(body)
    monkeypatch.setattr(
        sp_module.boto3, "client", MagicMock(return_value=fake_client)
    )
    return fake_client


# ---------------------------------------------------------------------------
# Response-shape parsers
# ---------------------------------------------------------------------------


def test_huggingface_dlc_wrapping(monkeypatch):
    """The real endpoint wraps JSON as [json_string, content_type]."""
    inner = json.dumps(
        {
            "ai_generated_probability": 0.0009,
            "real_probability": 0.9991,
            "model_id": "Organika/sdxl-detector",
        }
    )
    body = json.dumps([inner, "application/json"]).encode()
    _install_mock(monkeypatch, body=body)

    result = sagemaker_pixel_check(_JPEG_B64, request_id="r1")

    # Confident natural → rationale reflects that.
    assert result["probability_score"] == pytest.approx(0.0009)
    assert result["model_id"] == PIXEL_CHECK_ENDPOINT_NAME
    assert "natural image" in result["rationale"]


def test_custom_probability_response(monkeypatch):
    """{'probability': 0.42} — in-band, so rationale says inconclusive."""
    _install_mock(monkeypatch, body=json.dumps({"probability": 0.42}).encode())
    result = sagemaker_pixel_check(_JPEG_B64, request_id="r1")
    assert result["probability_score"] == pytest.approx(0.42)
    assert "inconclusive" in result["rationale"]


def test_framework_mode_response(monkeypatch):
    """{'predictions': [[p_nat, p_ai]]}."""
    _install_mock(
        monkeypatch, body=json.dumps({"predictions": [[0.08, 0.92]]}).encode()
    )
    result = sagemaker_pixel_check(_JPEG_B64, request_id="r1")
    assert result["probability_score"] == pytest.approx(0.92)
    assert "AI-generated" in result["rationale"]


def test_hf_pipeline_list(monkeypatch):
    """[{'label': 'ai_generated', 'score': ...}, ...]."""
    body = json.dumps(
        [{"label": "ai_generated", "score": 0.93}, {"label": "real", "score": 0.07}]
    ).encode()
    _install_mock(monkeypatch, body=body)
    result = sagemaker_pixel_check(_JPEG_B64, request_id="r1")
    assert result["probability_score"] == pytest.approx(0.93)


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_endpoint_not_found(monkeypatch):
    """ValidationError → ENDPOINT_NOT_FOUND so the cascade skips Layer 3."""
    _install_mock(
        monkeypatch,
        side_effect=ClientError(
            {
                "Error": {
                    "Code": "ValidationError",
                    "Message": f"Could not find endpoint '{PIXEL_CHECK_ENDPOINT_NAME}'",
                }
            },
            "InvokeEndpoint",
        ),
    )
    result = sagemaker_pixel_check(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "ENDPOINT_NOT_FOUND"
    assert PIXEL_CHECK_ENDPOINT_NAME in result["error_message"]


def test_throttle(monkeypatch):
    """ThrottlingException → BEDROCK_THROTTLED."""
    _install_mock(
        monkeypatch,
        side_effect=ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "slow"}},
            "InvokeEndpoint",
        ),
    )
    result = sagemaker_pixel_check(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "BEDROCK_THROTTLED"


def test_malformed_base64():
    """Bad base64 → IMAGE_BYTES_MISSING, no SageMaker call."""
    result = sagemaker_pixel_check("!!not b64!!", request_id="r1")
    assert result["error_code"] == "IMAGE_BYTES_MISSING"


# ---------------------------------------------------------------------------
# Clamping + thresholds
# ---------------------------------------------------------------------------


def test_above_threshold_rationale(monkeypatch):
    """Above the AI threshold → rationale says AI-generated."""
    _install_mock(
        monkeypatch,
        body=json.dumps({"probability": PIXEL_AI_THRESHOLD + 0.01}).encode(),
    )
    result = sagemaker_pixel_check(_JPEG_B64, request_id="r1")
    assert "AI-generated" in result["rationale"]


def test_below_threshold_rationale(monkeypatch):
    """Below the NATURAL threshold → rationale says natural."""
    _install_mock(
        monkeypatch,
        body=json.dumps({"probability": PIXEL_NATURAL_THRESHOLD - 0.01}).encode(),
    )
    result = sagemaker_pixel_check(_JPEG_B64, request_id="r1")
    assert "natural" in result["rationale"]


def test_probability_clamped(monkeypatch):
    """Out-of-range probabilities clamp into [0, 1]."""
    _install_mock(monkeypatch, body=json.dumps({"probability": 1.5}).encode())
    assert sagemaker_pixel_check(_JPEG_B64, request_id="r1")["probability_score"] == 1.0

    _install_mock(monkeypatch, body=json.dumps({"probability": -0.2}).encode())
    assert sagemaker_pixel_check(_JPEG_B64, request_id="r1")["probability_score"] == 0.0



def test_read_timeout_returns_endpoint_cold(monkeypatch):
    """Client read timeout surfaces as ENDPOINT_COLD, not TOOL_EXCEPTION.

    This is the mobile-timeout guard: SageMaker Serverless can cold
    start up to ~30 s, which collides with the 29 s API Gateway REST
    integration ceiling. Surfacing cold starts as a typed error lets
    the orchestrator skip Layer 3 and fall through to Nova.
    """
    from botocore.exceptions import ReadTimeoutError

    _install_mock(
        monkeypatch,
        side_effect=ReadTimeoutError(endpoint_url="https://runtime.sagemaker"),
    )
    result = sagemaker_pixel_check(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "ENDPOINT_COLD"
    assert "cold-start" in result["error_message"].lower()


def test_boto_client_uses_short_read_timeout(monkeypatch):
    """The SageMaker client is configured with a short read timeout.

    Regression guard — if someone removes the ``BotoConfig`` the
    timeout guard silently stops working and mobile breaks again.
    """
    from botocore.config import Config as BotoConfig
    from src.agent.tools.sagemaker_pixel_check import SAGEMAKER_READ_TIMEOUT_SECONDS

    captured = {}

    def fake_client(service, **kwargs):
        captured["service"] = service
        captured["config"] = kwargs.get("config")
        return MagicMock(invoke_endpoint=MagicMock(return_value=_make_stream(
            json.dumps({"probability": 0.1}).encode()
        )))

    monkeypatch.setattr(sp_module.boto3, "client", fake_client)
    sagemaker_pixel_check(_JPEG_B64, request_id="r1")

    assert captured["service"] == "sagemaker-runtime"
    assert isinstance(captured["config"], BotoConfig)
    assert captured["config"].read_timeout == SAGEMAKER_READ_TIMEOUT_SECONDS
    assert captured["config"].retries == {"max_attempts": 0}
