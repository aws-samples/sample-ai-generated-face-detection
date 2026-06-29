"""Unit tests for the ``USE_AGENT`` branch in :mod:`lambda_handlers.detection_handler`.

Covers the eight cases called out in the Task 11 brief:

1. Default (flag unset) → legacy :class:`DetectionPipeline` is instantiated.
2. ``USE_AGENT=false`` → legacy :class:`DetectionPipeline` is instantiated.
3. ``USE_AGENT=true`` → :class:`AgentDetectionPipeline` is instantiated.
4. ``USE_AGENT=TRUE`` (case-insensitive) → same as 3.
5. ``USE_AGENT=true`` + ``AgentInvocationError("AGENT_TIMEOUT")`` →
   HTTP 504, body ``error_code == "AGENT_TIMEOUT"``, no SageMaker call.
6. ``USE_AGENT=true`` + ``AGENT_RESPONSE_MALFORMED`` → HTTP 502.
7. ``USE_AGENT=true`` + ``AGENT_THROTTLED`` → HTTP 429.
8. ``USE_AGENT=true`` + ``AGENT_INVOCATION_FAILED`` → HTTP 502.

Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from lambda_handlers import detection_handler
from src.agent.runtime_client import AgentInvocationError
from src.detection import DetectionResponse, Layer1Result, Layer2Result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _event() -> Dict[str, Any]:
    """A minimal API Gateway v2-shaped detect request."""
    return {
        "httpMethod": "POST",
        "rawPath": "/api/detect",
        "headers": {"X-Tenant-ID": "tenant-a", "X-Request-ID": "req-branch-1"},
        "body": json.dumps(
            {
                "s3_bucket": "ai-images-to-analyze-test",
                "s3_key": "uploads/2025/11/img.png",
                "image_id": "img-1",
            }
        ),
    }


def _ok_response() -> DetectionResponse:
    """A well-formed :class:`DetectionResponse` returned by a happy-path pipeline mock."""
    return DetectionResponse(
        image_id="img-1",
        detection_timestamp=datetime(2025, 11, 1, 12, 0, 0),
        layer1_result=Layer1Result(False, False, None),
        layer2_result=Layer2Result(probability_score=0.1, classification="NATURAL"),
        overall_confidence=0.1,
        recommendation="ACCEPT",
        request_id="req-branch-1",
    )


def _legacy_pipeline_stub() -> MagicMock:
    """Return a ``DetectionPipeline`` stub whose ``detect_image`` succeeds."""
    stub = MagicMock(name="DetectionPipelineInstance")
    stub.detect_image = AsyncMock(return_value=_ok_response())
    return stub


def _agent_pipeline_stub(*, side_effect: Exception | None = None) -> MagicMock:
    """Return an ``AgentDetectionPipeline`` stub.

    If ``side_effect`` is provided, ``detect_image`` raises it; otherwise it
    resolves to a valid :class:`DetectionResponse`.
    """
    stub = MagicMock(name="AgentDetectionPipelineInstance")
    if side_effect is not None:
        stub.detect_image = AsyncMock(side_effect=side_effect)
    else:
        stub.detect_image = AsyncMock(return_value=_ok_response())
    return stub


# ---------------------------------------------------------------------------
# Pipeline-selection tests (flag → which class is instantiated)
# ---------------------------------------------------------------------------


def test_default_flag_unset_uses_legacy_pipeline(monkeypatch):
    """Flag completely unset → legacy SageMaker pipeline."""
    monkeypatch.delenv("USE_AGENT", raising=False)

    legacy_ctor = MagicMock(return_value=_legacy_pipeline_stub())
    agent_ctor = MagicMock(return_value=_agent_pipeline_stub())

    with patch.object(detection_handler, "DetectionPipeline", legacy_ctor), patch.object(
        detection_handler, "AgentDetectionPipeline", agent_ctor
    ):
        result = detection_handler.lambda_handler(_event(), None)

    assert result["statusCode"] == 200
    legacy_ctor.assert_called_once()
    agent_ctor.assert_not_called()


def test_flag_false_uses_legacy_pipeline(monkeypatch):
    """``USE_AGENT=false`` → legacy SageMaker pipeline."""
    monkeypatch.setenv("USE_AGENT", "false")

    legacy_ctor = MagicMock(return_value=_legacy_pipeline_stub())
    agent_ctor = MagicMock(return_value=_agent_pipeline_stub())

    with patch.object(detection_handler, "DetectionPipeline", legacy_ctor), patch.object(
        detection_handler, "AgentDetectionPipeline", agent_ctor
    ):
        result = detection_handler.lambda_handler(_event(), None)

    assert result["statusCode"] == 200
    legacy_ctor.assert_called_once()
    agent_ctor.assert_not_called()


def test_flag_true_uses_agent_pipeline(monkeypatch):
    """``USE_AGENT=true`` → :class:`AgentDetectionPipeline`."""
    monkeypatch.setenv("USE_AGENT", "true")
    # Route through AgentCore Runtime (not the inline orchestrator).
    monkeypatch.setenv("AGENTCORE_RUNTIME_ARN", "arn:aws:bedrock-agentcore:us-east-1:000000000000:runtime/x")

    legacy_ctor = MagicMock(return_value=_legacy_pipeline_stub())
    agent_ctor = MagicMock(return_value=_agent_pipeline_stub())
    from_env = MagicMock(return_value=MagicMock(name="runtime_client"))

    with patch.object(detection_handler, "DetectionPipeline", legacy_ctor), patch.object(
        detection_handler, "AgentDetectionPipeline", agent_ctor
    ), patch.object(detection_handler.AgentRuntimeClient, "from_env", from_env):
        result = detection_handler.lambda_handler(_event(), None)

    assert result["statusCode"] == 200
    agent_ctor.assert_called_once()
    legacy_ctor.assert_not_called()
    from_env.assert_called_once()


def test_flag_true_case_insensitive(monkeypatch):
    """``USE_AGENT=TRUE`` → agent pipeline (case-insensitive per Req 2.3)."""
    monkeypatch.setenv("USE_AGENT", "TRUE")
    monkeypatch.setenv("AGENTCORE_RUNTIME_ARN", "arn:aws:bedrock-agentcore:us-east-1:000000000000:runtime/x")

    legacy_ctor = MagicMock(return_value=_legacy_pipeline_stub())
    agent_ctor = MagicMock(return_value=_agent_pipeline_stub())
    from_env = MagicMock(return_value=MagicMock(name="runtime_client"))

    with patch.object(detection_handler, "DetectionPipeline", legacy_ctor), patch.object(
        detection_handler, "AgentDetectionPipeline", agent_ctor
    ), patch.object(detection_handler.AgentRuntimeClient, "from_env", from_env):
        result = detection_handler.lambda_handler(_event(), None)

    assert result["statusCode"] == 200
    agent_ctor.assert_called_once()
    legacy_ctor.assert_not_called()


# ---------------------------------------------------------------------------
# AgentInvocationError → HTTP status mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error_code,expected_status",
    [
        ("AGENT_TIMEOUT", 504),
        ("AGENT_RESPONSE_MALFORMED", 502),
        ("AGENT_THROTTLED", 429),
        ("AGENT_INVOCATION_FAILED", 502),
    ],
)
def test_agent_error_maps_to_status(monkeypatch, error_code, expected_status):
    """Each ``AgentInvocationError`` variant maps to the documented HTTP code
    and never triggers a SageMaker fallback (Req 2.5)."""
    monkeypatch.setenv("USE_AGENT", "true")
    monkeypatch.setenv("AGENTCORE_RUNTIME_ARN", "arn:aws:bedrock-agentcore:us-east-1:000000000000:runtime/x")

    legacy_ctor = MagicMock(return_value=_legacy_pipeline_stub())
    agent_ctor = MagicMock(
        return_value=_agent_pipeline_stub(
            side_effect=AgentInvocationError(error_code, f"simulated {error_code}")
        )
    )
    from_env = MagicMock(return_value=MagicMock(name="runtime_client"))

    with patch.object(detection_handler, "DetectionPipeline", legacy_ctor), patch.object(
        detection_handler, "AgentDetectionPipeline", agent_ctor
    ), patch.object(detection_handler.AgentRuntimeClient, "from_env", from_env):
        result = detection_handler.lambda_handler(_event(), None)

    assert result["statusCode"] == expected_status
    body = json.loads(result["body"])
    assert body["error_code"] == error_code

    # No silent fallback: the legacy SageMaker pipeline must not have been
    # instantiated or invoked after the agent failure.
    legacy_ctor.assert_not_called()
    agent_ctor.assert_called_once()
