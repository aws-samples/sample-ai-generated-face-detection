"""Unit tests for ``src.agent.tools.specialist_composite_check``.

Covers:
* SageMaker framework-mode response shape.
* Hugging Face pipeline response shape.
* Single-probability custom response shape.
* Endpoint-not-found → ENDPOINT_NOT_FOUND error dict.
* Throttle → BEDROCK_THROTTLED error dict.
* Malformed base64 → IMAGE_BYTES_MISSING.
* Probability clamping.
* Rationale text differs above / below the positive threshold.

Validates: Requirements 17.3, 17.10
"""

from __future__ import annotations

import base64
import importlib
import io
import json
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

sc_module = importlib.import_module("src.agent.tools.specialist_composite_check")
from src.agent.tools.specialist_composite_check import (
    SPECIALIST_ENDPOINT_NAME,
    specialist_composite_check,
)


# 8 bytes base64-encoded so the input validator sees a valid payload.
# The Sagemaker mock is always the one being called; the bytes never
# reach a real endpoint.
_JPEG_B64 = base64.b64encode(b"fakejpeg").decode("ascii")


def _make_stream(body: bytes) -> MagicMock:
    """Return a mock SageMaker response with a ``Body`` StreamingBody."""
    stream = MagicMock()
    stream.read.return_value = body
    return {"Body": stream}


def _install_sagemaker_mock(monkeypatch, body: bytes = b"", *, side_effect=None):
    """Patch sagemaker-runtime.invoke_endpoint on the tool module."""
    fake_client = MagicMock()
    if side_effect is not None:
        fake_client.invoke_endpoint.side_effect = side_effect
    else:
        fake_client.invoke_endpoint.return_value = _make_stream(body)
    monkeypatch.setattr(
        sc_module.boto3, "client", MagicMock(return_value=fake_client)
    )
    return fake_client


# ---------------------------------------------------------------------------
# Response shape parsers
# ---------------------------------------------------------------------------


def test_framework_mode_response(monkeypatch):
    """SageMaker PyTorch/TF framework JSON: {'predictions': [[p_nat, p_ai]]}."""
    _install_sagemaker_mock(
        monkeypatch,
        body=json.dumps({"predictions": [[0.09, 0.91]]}).encode(),
    )
    result = specialist_composite_check(_JPEG_B64, request_id="r1")
    assert result["ai_likelihood"] == pytest.approx(0.91)
    assert result["model_id"] == SPECIALIST_ENDPOINT_NAME
    assert "likely AI-generated" in result["rationale"]


def test_huggingface_pipeline_response(monkeypatch):
    """Hugging Face list-of-labels response: [{'label': 'fake', 'score': ...}]."""
    _install_sagemaker_mock(
        monkeypatch,
        body=json.dumps(
            [{"label": "fake", "score": 0.87}, {"label": "real", "score": 0.13}]
        ).encode(),
    )
    result = specialist_composite_check(_JPEG_B64, request_id="r1")
    assert result["ai_likelihood"] == pytest.approx(0.87)


def test_custom_probability_response(monkeypatch):
    """Custom single-field: {'probability': 0.42}."""
    _install_sagemaker_mock(
        monkeypatch,
        body=json.dumps({"probability": 0.42}).encode(),
    )
    result = specialist_composite_check(_JPEG_B64, request_id="r1")
    assert result["ai_likelihood"] == pytest.approx(0.42)
    # Below the positive threshold → rationale reflects non-flagged.
    assert "did not flag" in result["rationale"]


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_endpoint_not_found_returns_error_dict(monkeypatch):
    """ValidationError / EndpointNotFound → ENDPOINT_NOT_FOUND."""
    _install_sagemaker_mock(
        monkeypatch,
        side_effect=ClientError(
            {
                "Error": {
                    "Code": "ValidationError",
                    "Message": (
                        f"Could not find endpoint '{SPECIALIST_ENDPOINT_NAME}'. Please try one of"
                    ),
                }
            },
            "InvokeEndpoint",
        ),
    )
    result = specialist_composite_check(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "ENDPOINT_NOT_FOUND"
    assert SPECIALIST_ENDPOINT_NAME in result["error_message"]


def test_throttle_returns_error_dict(monkeypatch):
    """ThrottlingException → BEDROCK_THROTTLED."""
    _install_sagemaker_mock(
        monkeypatch,
        side_effect=ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "slow"}},
            "InvokeEndpoint",
        ),
    )
    result = specialist_composite_check(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "BEDROCK_THROTTLED"


def test_malformed_base64():
    """Bad base64 → IMAGE_BYTES_MISSING, no SageMaker call."""
    result = specialist_composite_check("!!not b64!!", request_id="r1")
    assert result["error_code"] == "IMAGE_BYTES_MISSING"


# ---------------------------------------------------------------------------
# Clamping
# ---------------------------------------------------------------------------


def test_probability_clamped_above_one(monkeypatch):
    """Probabilities above 1.0 are clamped down to 1.0."""
    _install_sagemaker_mock(
        monkeypatch,
        body=json.dumps({"probability": 1.3}).encode(),
    )
    result = specialist_composite_check(_JPEG_B64, request_id="r1")
    assert result["ai_likelihood"] == 1.0


def test_probability_clamped_below_zero(monkeypatch):
    """Negative probabilities are clamped up to 0.0."""
    _install_sagemaker_mock(
        monkeypatch,
        body=json.dumps({"probability": -0.2}).encode(),
    )
    result = specialist_composite_check(_JPEG_B64, request_id="r1")
    assert result["ai_likelihood"] == 0.0
