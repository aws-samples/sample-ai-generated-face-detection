"""Thin wrapper around Bedrock AgentCore Runtime's ``/invocations`` API.

This module insulates the rest of the codebase from the
``boto3.client("bedrock-agentcore")`` preview SDK surface. Detection_Lambda
calls :meth:`AgentRuntimeClient.invoke`; every non-2xx, timeout, throttle,
or malformed-JSON outcome surfaces as an :class:`AgentInvocationError`
carrying one of four well-known ``error_code`` values that the handler
maps directly to HTTP status codes (Req 2.5, Req 11.2).

Design notes worth flagging:

* The ``bedrock-agentcore`` SDK shape was introspected against the
  installed boto3: ``invoke_agent_runtime`` takes ``agentRuntimeArn``,
  ``payload`` (a ``bytes`` blob — NOT a dict), ``contentType``,
  ``accept``, ``traceId``, and an optional ``runtimeSessionId``. The
  response ships the body under the ``response`` key as a streaming
  blob (read with ``.read()``) and surfaces the HTTP status via
  ``statusCode``. This differs from the earlier design draft which
  assumed a ``payload`` key on the response; the real API is used here.
* Retries are pinned to zero (``max_attempts=0``) because the combiner
  tool owns its own DynamoDB retry loop (Req 8.5) and the agent itself
  owns sub-step retries. Re-invoking the whole agent on a SDK-level
  retry would be wasteful and risk duplicate DDB writes.
* The ``read_timeout`` is set to 45 s — comfortably above the 30 s
  tool-timeout budget (Req 9.5) plus slack for the agent's own framing.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import (
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from src.logger import get_logger


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Client-side read timeout on the /invocations call. Exceeds the max tool
# timeout (30 s per Req 9.5) with buffer so the SDK never tears down a
# legitimately slow agent response.
DEFAULT_READ_TIMEOUT_SECONDS = 45


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentRuntimeConfig:
    """Static configuration for :class:`AgentRuntimeClient`.

    Attributes:
        runtime_arn: The AgentCore runtime ARN (env var
            ``AGENTCORE_RUNTIME_ARN``).
        region: AWS region hosting the runtime. Defaults to ``us-east-1``
            (Req 3.1).
        timeout_seconds: Client-side read timeout in seconds.
    """

    runtime_arn: str
    region: str = "us-east-1"
    timeout_seconds: int = DEFAULT_READ_TIMEOUT_SECONDS


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class AgentInvocationError(Exception):
    """Raised by :class:`AgentRuntimeClient` on any non-success outcome.

    The ``error_code`` attribute is one of:

    * ``AGENT_INVOCATION_FAILED`` — generic failure (non-2xx, connection
      error, unexpected ClientError). Handler maps to HTTP 502.
    * ``AGENT_TIMEOUT`` — SDK-level read/connect timeout. Handler maps
      to HTTP 504.
    * ``AGENT_RESPONSE_MALFORMED`` — body was not valid JSON, or not a
      JSON object, or contained unexpected top-level keys. Handler maps
      to HTTP 502.
    * ``AGENT_THROTTLED`` — upstream ``ThrottlingException``. Handler
      may choose to surface as 429 or 502.
    """

    def __init__(self, error_code: str, message: str):
        super().__init__(message)
        self.error_code = error_code


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class AgentRuntimeClient:
    """Synchronous client for Bedrock AgentCore Runtime."""

    # Top-level keys permitted on the agent response (Req 11.2). Any key
    # outside this set trips a strict-parse failure — we'd rather a
    # schema drift surface loudly than silently be forwarded to callers.
    _ALLOWED_RESPONSE_KEYS = frozenset({
        "classification",
        "probability_score",
        "evidence",
        "signals_consulted",
        "reasoning",
        "model_ids_used",
        # Phase A/B/C composite detection output (Req 17.5). Always
        # present when the agent ran the composite cascade; absent for
        # legacy responses that predate Req 17.
        "composite_analysis",
        # Req 20 — celebrity matches from Rekognition
        # RecognizeCelebrities. Always present when the agent path
        # ran: an empty list means no public figure detected, which
        # is a success not an error.
        "celebrities",
    })

    def __init__(self, cfg: AgentRuntimeConfig):
        self._cfg = cfg
        self._log = get_logger(__name__)

    # -- factories -----------------------------------------------------------

    @classmethod
    def from_env(cls) -> "AgentRuntimeClient":
        """Build a client from ``AGENTCORE_RUNTIME_ARN`` + ``AGENTCORE_REGION``.

        Raises:
            AgentInvocationError: if ``AGENTCORE_RUNTIME_ARN`` is unset or
                empty. We raise rather than quietly defaulting so misconfig
                fails fast at Lambda cold-start instead of on the first
                production request.
        """
        runtime_arn = os.environ.get("AGENTCORE_RUNTIME_ARN", "")
        if not runtime_arn:
            raise AgentInvocationError(
                "AGENT_INVOCATION_FAILED",
                "AGENTCORE_RUNTIME_ARN env var is not set",
            )
        region = os.environ.get("AGENTCORE_REGION", "us-east-1")
        return cls(AgentRuntimeConfig(runtime_arn=runtime_arn, region=region))

    # -- invocation ----------------------------------------------------------

    def invoke(self, payload: Dict[str, Any], *, request_id: str) -> Dict[str, Any]:
        """Invoke the agent runtime synchronously and return its parsed JSON.

        Args:
            payload: JSON-serialisable request body. Serialised to UTF-8
                bytes and forwarded verbatim as the ``payload`` blob.
            request_id: Propagated to AgentCore via ``traceId`` so the
                same ID threads through runtime + tool CloudWatch logs.

        Returns:
            The agent's response dict (already strict-parsed against
            :data:`_ALLOWED_RESPONSE_KEYS`).

        Raises:
            AgentInvocationError: on timeout, throttling, non-2xx status,
                connection failure, or malformed response body.
        """
        client = boto3.client(
            "bedrock-agentcore",
            region_name=self._cfg.region,
            config=BotoConfig(
                read_timeout=self._cfg.timeout_seconds,
                retries={"max_attempts": 0},  # retries handled upstream
            ),
        )

        body_bytes = json.dumps(payload).encode("utf-8")
        try:
            resp = client.invoke_agent_runtime(
                agentRuntimeArn=self._cfg.runtime_arn,
                payload=body_bytes,
                contentType="application/json",
                accept="application/json",
                traceId=request_id,
            )
        except (ReadTimeoutError, ConnectTimeoutError) as exc:
            raise AgentInvocationError("AGENT_TIMEOUT", str(exc)) from exc
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code == "ThrottlingException":
                raise AgentInvocationError("AGENT_THROTTLED", str(exc)) from exc
            raise AgentInvocationError("AGENT_INVOCATION_FAILED", str(exc)) from exc
        except EndpointConnectionError as exc:
            raise AgentInvocationError("AGENT_INVOCATION_FAILED", str(exc)) from exc

        # Body lives under ``response`` as a streaming blob; statusCode is
        # a top-level int. The boto3 docs call this out but it's easy to
        # confuse with bedrock-runtime's ``body`` key, hence the comment.
        status = resp.get("statusCode", 200)
        raw = resp["response"].read()

        if status >= 300:
            raise AgentInvocationError(
                "AGENT_INVOCATION_FAILED",
                f"agent returned HTTP {status}: {raw[:500]!r}",
            )

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AgentInvocationError(
                "AGENT_RESPONSE_MALFORMED",
                f"agent body is not valid JSON: {exc}",
            ) from exc

        if not isinstance(parsed, dict):
            raise AgentInvocationError(
                "AGENT_RESPONSE_MALFORMED",
                f"agent body must be a JSON object, got {type(parsed).__name__}",
            )

        extra_keys = set(parsed.keys()) - self._ALLOWED_RESPONSE_KEYS
        if extra_keys:
            raise AgentInvocationError(
                "AGENT_RESPONSE_MALFORMED",
                f"agent response has unexpected keys: {sorted(extra_keys)}",
            )

        # Success path — log a structured line. duration_ms is left 0
        # because boto3 doesn't expose client-side wall-clock timing
        # cheaply; upstream callers already time the whole handler.
        self._log.info(
            "agent_runtime_invoke",
            extra={
                "runtime_arn": self._cfg.runtime_arn,
                "request_id": request_id,
                "status": status,
                "duration_ms": 0,
            },
        )
        return parsed


__all__ = [
    "DEFAULT_READ_TIMEOUT_SECONDS",
    "AgentRuntimeConfig",
    "AgentInvocationError",
    "AgentRuntimeClient",
]
