"""Unit tests for ``src.agent.tools.claude_opus_tiebreaker``.

Covers:

* Tiebreaker-mode prompt selection (default).
* Composite-zoom mode prompt selection (explicit ``mode="composite_zoom"``).
* Correct model id (``eu.anthropic.claude-opus-4-7``).
* Regions array parsed from the response.
* ``BotoConfig`` has a short read timeout and zero retries — regression
  guard so a future refactor doesn't silently remove the API-Gateway
  safety net.
* Bedrock throttle → ``BEDROCK_THROTTLED``.
* Malformed JSON → raises (becomes TOOL_EXCEPTION via ``@timed``).
* Tiebreaker prompt embeds the prior scores so Opus sees what it's
  resolving.
"""

from __future__ import annotations

import base64
import importlib
import json
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

ct_module = importlib.import_module("src.agent.tools.claude_opus_tiebreaker")
from src.agent.tools.claude_opus_tiebreaker import (
    OPUS_MODEL_ID,
    claude_opus_tiebreaker,
)

_JPEG_B64 = base64.b64encode(b"fakejpeg").decode("ascii")


def _claude_body(
    verdict: str = "AI_GENERATED",
    probability: float = 0.88,
    regions=None,
) -> bytes:
    """Mimic the Anthropic-on-Bedrock response envelope with inner JSON."""
    inner = {
        "verdict": verdict,
        "ai_probability": probability,
        "evidence": ["texture signature", "warped hands"],
        "reasoning": "Opus thinks this is AI based on skin texture.",
        "regions": regions or [],
    }
    outer = {
        "content": [{"type": "text", "text": json.dumps(inner)}],
    }
    return json.dumps(outer).encode()


def _install_mock(monkeypatch, body: bytes = b"", *, side_effect=None):
    fake_client = MagicMock()
    if side_effect is not None:
        fake_client.invoke_model.side_effect = side_effect
    else:
        fake_stream = MagicMock()
        fake_stream.read.return_value = body
        fake_client.invoke_model.return_value = {"body": fake_stream}
    monkeypatch.setattr(ct_module.boto3, "client", MagicMock(return_value=fake_client))
    return fake_client


def test_default_mode_is_tiebreaker(monkeypatch):
    """Without an explicit mode, the tool uses the tiebreaker prompt."""
    client = _install_mock(monkeypatch, body=_claude_body())
    result = claude_opus_tiebreaker(
        _JPEG_B64, request_id="r1", nova_score=0.5, claude_score=0.6
    )

    assert result["model_id"] == OPUS_MODEL_ID
    assert result["probability_score"] == pytest.approx(0.88)
    # Prompt must mention the prior scores so Opus knows what it's
    # resolving. Check the InvokeModel body for the tiebreaker lead-in.
    call_body = json.loads(client.invoke_model.call_args.kwargs["body"])
    text_parts = [
        c["text"]
        for c in call_body["messages"][0]["content"]
        if c.get("type") == "text"
    ]
    assert any("previous two vision models" in t for t in text_parts)


def test_composite_zoom_mode_uses_composite_prompt(monkeypatch):
    """Explicit mode='composite_zoom' selects the region-separation prompt."""
    client = _install_mock(
        monkeypatch,
        body=_claude_body(
            regions=[
                {
                    "label": "woman's face",
                    "bbox": [0.2, 0.1, 0.3, 0.4],
                    "ai_likelihood": 0.92,
                    "rationale": "face-swap signature",
                }
            ]
        ),
    )
    result = claude_opus_tiebreaker(
        _JPEG_B64, request_id="r1", mode="composite_zoom"
    )

    call_body = json.loads(client.invoke_model.call_args.kwargs["body"])
    text_parts = [
        c["text"]
        for c in call_body["messages"][0]["content"]
        if c.get("type") == "text"
    ]
    # The composite prompt has distinctive wording about separating
    # real from AI parts.
    assert any("COMPOSITE" in t for t in text_parts)
    # Regions parsed through.
    assert len(result["regions"]) == 1
    assert result["regions"][0]["label"] == "woman's face"
    assert result["regions"][0]["analyzed_by"] == "claude_opus_tiebreaker"


def test_correct_model_id_used(monkeypatch):
    """Regression guard: invoke_model must be called with the Opus 4.7 id."""
    client = _install_mock(monkeypatch, body=_claude_body())
    claude_opus_tiebreaker(_JPEG_B64, request_id="r1")
    assert client.invoke_model.call_args.kwargs["modelId"] == OPUS_MODEL_ID


def test_boto_config_has_read_timeout(monkeypatch):
    """The BotoConfig must enforce a read timeout so the 29s API Gateway ceiling is safe."""
    from botocore.config import Config as BotoConfig

    captured = {}

    def fake_client(service, **kwargs):
        captured["service"] = service
        captured["config"] = kwargs.get("config")
        fake_stream = MagicMock()
        fake_stream.read.return_value = _claude_body()
        client = MagicMock()
        client.invoke_model.return_value = {"body": fake_stream}
        return client

    monkeypatch.setattr(ct_module.boto3, "client", fake_client)
    claude_opus_tiebreaker(_JPEG_B64, request_id="r1")

    assert captured["service"] == "bedrock-runtime"
    cfg = captured["config"]
    assert isinstance(cfg, BotoConfig)
    # Any read_timeout > 0 and < 29 keeps us safe inside the API Gateway
    # ceiling. The module's default is 26; we check it's been set at all.
    assert 0 < cfg.read_timeout < 29
    assert cfg.retries == {"max_attempts": 0}


def test_throttling_returns_error_dict(monkeypatch):
    _install_mock(
        monkeypatch,
        side_effect=ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "slow"}},
            "InvokeModel",
        ),
    )
    result = claude_opus_tiebreaker(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "BEDROCK_THROTTLED"


def test_missing_ai_probability_raises(monkeypatch):
    """A malformed inner JSON without ai_probability becomes TOOL_EXCEPTION."""
    inner = {"verdict": "UNCERTAIN", "reasoning": "hmm"}
    outer = {"content": [{"type": "text", "text": json.dumps(inner)}]}
    _install_mock(monkeypatch, body=json.dumps(outer).encode())
    result = claude_opus_tiebreaker(_JPEG_B64, request_id="r1")
    # @timed converts the ValueError to TOOL_EXCEPTION
    assert result["error_code"] == "TOOL_EXCEPTION"
    assert "ai_probability" in result["error_message"]
