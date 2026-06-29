"""Unit tests for :mod:`src.agent.runtime_client`.

Every test patches ``boto3.client`` on the runtime-client module so the
real ``bedrock-agentcore`` SDK is never contacted. We exercise the
parsing, error mapping, and client construction against the real API
shape (``agentRuntimeArn`` / ``payload`` bytes / ``response`` stream).

Validates: Requirements 3.4, 11.2, 2.5
"""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError

from src.agent.runtime_client import (
    DEFAULT_READ_TIMEOUT_SECONDS,
    AgentInvocationError,
    AgentRuntimeClient,
    AgentRuntimeConfig,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


_VALID_AGENT_RESPONSE: Dict[str, Any] = {
    "classification": "NATURAL",
    "probability_score": 0.05,
    "evidence": [],
    "signals_consulted": [],
    "reasoning": "x",
    "model_ids_used": [],
}


def _fake_stream(body_bytes: bytes) -> MagicMock:
    """Return a mock object whose ``.read()`` yields ``body_bytes``."""
    stream = MagicMock()
    stream.read.return_value = body_bytes
    return stream


def _fake_agent_response(body: Any, *, status: int = 200) -> Dict[str, Any]:
    """Build the dict shape ``invoke_agent_runtime`` returns.

    ``body`` may be a dict (serialised to JSON) or raw bytes (pass-through,
    used for the malformed-JSON case).
    """
    if isinstance(body, (bytes, bytearray)):
        raw = bytes(body)
    else:
        raw = json.dumps(body).encode("utf-8")
    return {"statusCode": status, "response": _fake_stream(raw)}


def _make_client(
    *,
    runtime_arn: str = "arn:aws:bedrock-agentcore:us-east-1:123:runtime/ai-detection-agent",
    region: str = "us-east-1",
) -> AgentRuntimeClient:
    return AgentRuntimeClient(
        AgentRuntimeConfig(runtime_arn=runtime_arn, region=region)
    )


@pytest.fixture
def mocked_boto_client():
    """Patch ``boto3.client`` on the runtime_client module.

    Yields ``(ctor, fake_client)`` so each test can configure
    ``fake_client.invoke_agent_runtime`` and assert on the ctor args.
    """
    with patch("src.agent.runtime_client.boto3.client") as ctor:
        fake = MagicMock()
        ctor.return_value = fake
        yield ctor, fake


# ---------------------------------------------------------------------------
# (a) Happy path
# ---------------------------------------------------------------------------


def test_happy_path_returns_parsed_response(mocked_boto_client) -> None:
    ctor, fake = mocked_boto_client
    fake.invoke_agent_runtime.return_value = _fake_agent_response(
        _VALID_AGENT_RESPONSE
    )

    client = _make_client()
    result = client.invoke({"image_id": "abc"}, request_id="req-happy")

    # Parsed result matches what we fed in.
    assert result == _VALID_AGENT_RESPONSE

    # Service + region on the ctor.
    ctor.assert_called_once()
    ctor_args, ctor_kwargs = ctor.call_args
    assert ctor_args == ("bedrock-agentcore",)
    assert ctor_kwargs["region_name"] == "us-east-1"

    # Wire shape: arn, payload as bytes matching our dict, content types,
    # and traceId == request_id.
    call_kwargs = fake.invoke_agent_runtime.call_args.kwargs
    assert call_kwargs["agentRuntimeArn"] == (
        "arn:aws:bedrock-agentcore:us-east-1:123:runtime/ai-detection-agent"
    )
    assert isinstance(call_kwargs["payload"], bytes)
    assert json.loads(call_kwargs["payload"]) == {"image_id": "abc"}
    assert call_kwargs["contentType"] == "application/json"
    assert call_kwargs["accept"] == "application/json"
    assert call_kwargs["traceId"] == "req-happy"


# ---------------------------------------------------------------------------
# (i) Boto client config asserted
# ---------------------------------------------------------------------------


def test_boto_client_config_has_45s_read_timeout_and_no_retries(
    mocked_boto_client,
) -> None:
    ctor, fake = mocked_boto_client
    fake.invoke_agent_runtime.return_value = _fake_agent_response(
        _VALID_AGENT_RESPONSE
    )

    client = _make_client()
    client.invoke({"ping": "pong"}, request_id="req-cfg")

    # The Config object is passed as the ``config`` kwarg. botocore
    # stores read_timeout / retries as attributes / dict on the instance.
    cfg_obj = ctor.call_args.kwargs["config"]
    assert cfg_obj.read_timeout == DEFAULT_READ_TIMEOUT_SECONDS == 45
    assert cfg_obj.retries == {"max_attempts": 0}


# ---------------------------------------------------------------------------
# (b) Read-timeout → AGENT_TIMEOUT
# ---------------------------------------------------------------------------


def test_read_timeout_surfaces_as_agent_timeout(mocked_boto_client) -> None:
    _, fake = mocked_boto_client
    fake.invoke_agent_runtime.side_effect = ReadTimeoutError(
        endpoint_url="https://bedrock-agentcore.us-east-1.amazonaws.com"
    )

    client = _make_client()
    with pytest.raises(AgentInvocationError) as exc_info:
        client.invoke({"image_id": "abc"}, request_id="req-timeout")

    assert exc_info.value.error_code == "AGENT_TIMEOUT"


# ---------------------------------------------------------------------------
# (c) ThrottlingException → AGENT_THROTTLED
# ---------------------------------------------------------------------------


def test_throttling_exception_surfaces_as_agent_throttled(mocked_boto_client) -> None:
    _, fake = mocked_boto_client
    fake.invoke_agent_runtime.side_effect = ClientError(
        error_response={
            "Error": {"Code": "ThrottlingException", "Message": "slow down"}
        },
        operation_name="InvokeAgentRuntime",
    )

    client = _make_client()
    with pytest.raises(AgentInvocationError) as exc_info:
        client.invoke({"image_id": "abc"}, request_id="req-throttle")

    assert exc_info.value.error_code == "AGENT_THROTTLED"


# ---------------------------------------------------------------------------
# (d) Other ClientError → AGENT_INVOCATION_FAILED
# ---------------------------------------------------------------------------


def test_other_client_error_surfaces_as_agent_invocation_failed(
    mocked_boto_client,
) -> None:
    _, fake = mocked_boto_client
    fake.invoke_agent_runtime.side_effect = ClientError(
        error_response={
            "Error": {"Code": "ValidationException", "Message": "bad arn"}
        },
        operation_name="InvokeAgentRuntime",
    )

    client = _make_client()
    with pytest.raises(AgentInvocationError) as exc_info:
        client.invoke({"image_id": "abc"}, request_id="req-validation")

    assert exc_info.value.error_code == "AGENT_INVOCATION_FAILED"


# ---------------------------------------------------------------------------
# (e) Non-2xx status → AGENT_INVOCATION_FAILED
# ---------------------------------------------------------------------------


def test_non_2xx_status_surfaces_as_agent_invocation_failed(
    mocked_boto_client,
) -> None:
    _, fake = mocked_boto_client
    fake.invoke_agent_runtime.return_value = _fake_agent_response(
        b"server error", status=500
    )

    client = _make_client()
    with pytest.raises(AgentInvocationError) as exc_info:
        client.invoke({"image_id": "abc"}, request_id="req-500")

    assert exc_info.value.error_code == "AGENT_INVOCATION_FAILED"
    assert "HTTP 500" in str(exc_info.value)


# ---------------------------------------------------------------------------
# (f) Malformed JSON body → AGENT_RESPONSE_MALFORMED
# ---------------------------------------------------------------------------


def test_malformed_json_body_surfaces_as_agent_response_malformed(
    mocked_boto_client,
) -> None:
    _, fake = mocked_boto_client
    fake.invoke_agent_runtime.return_value = _fake_agent_response(
        b"not json at all", status=200
    )

    client = _make_client()
    with pytest.raises(AgentInvocationError) as exc_info:
        client.invoke({"image_id": "abc"}, request_id="req-malformed")

    assert exc_info.value.error_code == "AGENT_RESPONSE_MALFORMED"
    assert "not valid JSON" in str(exc_info.value)


# ---------------------------------------------------------------------------
# (g) Unknown extra top-level key → AGENT_RESPONSE_MALFORMED
# ---------------------------------------------------------------------------


def test_unknown_extra_top_level_key_rejected_strictly(mocked_boto_client) -> None:
    _, fake = mocked_boto_client
    body = {**_VALID_AGENT_RESPONSE, "secret_field": "evil"}
    fake.invoke_agent_runtime.return_value = _fake_agent_response(body)

    client = _make_client()
    with pytest.raises(AgentInvocationError) as exc_info:
        client.invoke({"image_id": "abc"}, request_id="req-extra-key")

    assert exc_info.value.error_code == "AGENT_RESPONSE_MALFORMED"
    assert "secret_field" in str(exc_info.value)


# ---------------------------------------------------------------------------
# (h) from_env without AGENTCORE_RUNTIME_ARN set
# ---------------------------------------------------------------------------


def test_from_env_without_runtime_arn_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTCORE_RUNTIME_ARN", raising=False)

    with pytest.raises(AgentInvocationError) as exc_info:
        AgentRuntimeClient.from_env()

    assert exc_info.value.error_code == "AGENT_INVOCATION_FAILED"
    assert "AGENTCORE_RUNTIME_ARN" in str(exc_info.value)
