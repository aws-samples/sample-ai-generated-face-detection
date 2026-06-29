"""Lambda handler for POST /api/detect and /api/detect/batch."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict

from src.agent.pipeline import AgentDetectionPipeline
from src.agent.runtime_client import AgentInvocationError, AgentRuntimeClient
from src.config import Config
from src.detection import DetectionPipeline
from src.exceptions import PipelineException, ValidationError
from src.logger import ContextLogger, get_logger
from src.utils import RequestTracer

logger = get_logger(__name__, Config.LOG_LEVEL)
context_logger = ContextLogger(logger)


_CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type,X-Tenant-ID,X-Request-ID",
    "Access-Control-Allow-Methods": "POST,OPTIONS",
    "Access-Control-Max-Age": "300",
}


# Maps AgentInvocationError error_code values onto the HTTP status codes
# the handler returns. Unknown error codes (or any future additions the
# runtime client might invent) fall back to HTTP 502 via the ``.get`` below.
_AGENT_ERROR_STATUS: Dict[str, int] = {
    "AGENT_TIMEOUT": 504,
    "AGENT_RESPONSE_MALFORMED": 502,
    "AGENT_THROTTLED": 429,
    "AGENT_INVOCATION_FAILED": 502,
}


def _pick_pipeline():
    """Choose the detection pipeline per request.

    Reads ``USE_AGENT`` on every call so flag flips take effect without a
    redeploy (Req 2.4). Default behaviour — flag unset or anything other
    than case-insensitive ``"true"`` — is the legacy SageMaker ensemble,
    so shipping this code is zero behaviour change.

    When ``USE_AGENT=true`` and ``AGENTCORE_RUNTIME_ARN`` is set, we use
    :class:`AgentRuntimeClient` to route through Bedrock AgentCore
    Runtime. When ``USE_AGENT=true`` but ``AGENTCORE_RUNTIME_ARN`` is
    unset, we fall back to
    :class:`~src.agent.inline_orchestrator.InlineAgentOrchestrator` —
    same five MCP tools, same decision tree, but the orchestration
    runs in this Lambda process instead of a container (Task 19a). No
    ECR, no Docker, no separate deployment.

    ``AgentRuntimeClient.from_env()`` may raise
    :class:`AgentInvocationError` with error_code ``AGENT_INVOCATION_FAILED``
    when ``AGENTCORE_RUNTIME_ARN`` is unset. The inline path skips that
    check entirely so it is safe to deploy without touching env vars.
    """
    if os.getenv("USE_AGENT", "false").lower() != "true":
        return DetectionPipeline()

    # Agent path. Prefer AgentCore Runtime if the ARN env var is set;
    # otherwise fall back to the inline orchestrator which runs the
    # tools directly in this Lambda process.
    if os.getenv("AGENTCORE_RUNTIME_ARN"):
        return AgentDetectionPipeline(AgentRuntimeClient.from_env())

    # Deferred import so the container doesn't incur the cost of
    # pulling the tools package in on non-agent requests.
    from src.agent.inline_orchestrator import InlineAgentOrchestrator

    return AgentDetectionPipeline(InlineAgentOrchestrator.from_env())


def lambda_handler(event: Dict[str, Any], _context: Any) -> Dict[str, Any]:
    # CORS preflight
    method = event.get("httpMethod") or event.get("requestContext", {}).get("http", {}).get("method")
    if method == "OPTIONS":
        return {"statusCode": 204, "headers": _CORS, "body": ""}

    request_id = RequestTracer.get_request_id_from_headers(event.get("headers", {}))
    context_logger.set_context(request_id=request_id)

    try:
        body = json.loads(event.get("body") or "{}")
        headers = event.get("headers") or {}

        tenant_id = headers.get("X-Tenant-ID") or headers.get("x-tenant-id") or "default"

        pipeline = _pick_pipeline()
        path = event.get("rawPath") or event.get("path") or ""
        is_batch = bool(body.get("batch_mode")) or path.endswith("/batch")

        if is_batch:
            images = body.get("images")
            if not isinstance(images, list):
                raise ValidationError("'images' must be a list for batch mode", field="images")
            results = asyncio.run(pipeline.detect_batch(images, tenant_id, request_id))
            return _ok(request_id, {"results": [r.to_dict() for r in results]})

        s3_bucket = body.get("s3_bucket")
        s3_key = body.get("s3_key")
        if not s3_bucket or not s3_key:
            raise ValidationError("s3_bucket and s3_key are required")

        # ``force_fresh`` opts out of the content-hash idempotency
        # cache. Accept either a body field (preferred; matches the
        # request schema) or an X-Force-Fresh header (for quick
        # experimentation from curl / Postman).
        force_fresh = bool(body.get("force_fresh")) or (
            str(headers.get("X-Force-Fresh") or headers.get("x-force-fresh") or "")
            .lower()
            == "true"
        )

        # ``deep_analysis`` forces the full vision cascade: Nova + Claude
        # Sonnet on every request regardless of whether earlier layers
        # already short-circuited. Users toggle this from the web UI
        # when they want a forensic cross-check on a confident-looking
        # fast-path verdict. Short-circuits still skip Claude when deep
        # mode is off — same defaults as always — so normal uploads
        # stay cheap and fast.
        deep_analysis = bool(body.get("deep_analysis")) or (
            str(headers.get("X-Deep-Analysis") or headers.get("x-deep-analysis") or "")
            .lower()
            == "true"
        )

        # ``fast_mode`` keeps Phase A (Nova + Claude) but skips Opus
        # tiebreaker + Phase B/C composite cascade. Used by the UI
        # client to stay under API Gateway's 29s integration timeout.
        # Async paths (S3-event handler) leave it False.
        fast_mode = bool(body.get("fast_mode")) or (
            str(headers.get("X-Fast-Mode") or headers.get("x-fast-mode") or "")
            .lower()
            == "true"
        )

        response = asyncio.run(
            pipeline.detect_image(
                s3_bucket=s3_bucket,
                s3_key=s3_key,
                image_id=body.get("image_id"),
                tenant_id=tenant_id,
                request_id=request_id,
                force_fresh=force_fresh,
                deep_analysis=deep_analysis,
                fast_mode=fast_mode,
            )
        )
        return _ok(request_id, response.to_dict())

    except PipelineException as exc:
        context_logger.error(f"Pipeline error: {exc.message}")
        return {
            "statusCode": exc.http_status,
            "headers": {"Content-Type": "application/json", "X-Request-ID": request_id, **_CORS},
            "body": json.dumps(exc.to_dict(request_id)),
        }
    except AgentInvocationError as exc:
        # Do NOT catch-and-fall-back to the legacy pipeline (Req 2.5).
        # Surface the agent's error_code as-is so operators can tell
        # timeouts from throttling from malformed responses in logs.
        error_code = exc.error_code or "AGENT_INVOCATION_FAILED"
        status = _AGENT_ERROR_STATUS.get(error_code, 502)
        context_logger.error(f"Agent invocation error [{error_code}]: {exc}")
        return {
            "statusCode": status,
            "headers": {"Content-Type": "application/json", "X-Request-ID": request_id, **_CORS},
            "body": json.dumps(
                {
                    "error_code": error_code,
                    "error_message": str(exc),
                    "request_id": request_id,
                }
            ),
        }
    except json.JSONDecodeError as exc:
        context_logger.warning(f"Invalid JSON: {exc}")
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json", "X-Request-ID": request_id, **_CORS},
            "body": json.dumps(
                {
                    "error_code": "INVALID_JSON",
                    "error_message": "Request body is not valid JSON",
                    "request_id": request_id,
                }
            ),
        }
    except Exception as exc:  # noqa: BLE001
        context_logger.error(f"Unexpected error: {exc}")
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json", "X-Request-ID": request_id, **_CORS},
            "body": json.dumps(
                {
                    "error_code": "INTERNAL_SERVER_ERROR",
                    "error_message": "An unexpected error occurred",
                    "request_id": request_id,
                }
            ),
        }


def _ok(request_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json", "X-Request-ID": request_id, **_CORS},
        "body": json.dumps(payload, default=str),
    }
