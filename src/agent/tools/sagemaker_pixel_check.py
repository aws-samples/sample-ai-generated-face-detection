"""``sagemaker_pixel_check`` MCP tool — cheap pixel-level AI detector.

Runs as Layer 3 of the detection cascade, between C2PA and the
Bedrock vision models. The endpoint (``ai-image-detector`` by
default — the Organika/sdxl-detector deployed to SageMaker
Serverless on this account) returns a single pixel-level probability
that the image is AI-generated.

Why a separate MCP tool rather than reusing the
``specialist_composite_check`` tool:

* Different intent. ``specialist_composite_check`` runs *inside the
  composite cascade* on pre-cropped regions (Phase C of Req 17);
  ``sagemaker_pixel_check`` runs on the *whole image* up-front as a
  cheap first-pass pixel signal.
* Different thresholds / cost model. The cheap pixel check short-
  circuits on strong confidence (NATURAL < 0.15, AI > 0.85) so Nova
  and Claude don't get invoked on obvious cases — that's the whole
  point of putting it before the LLMs. The specialist is a second
  opinion, not a gate.
* Different error fallthrough. If this tool errors the cascade must
  still call Nova / Claude (they're our trusted signal); if the
  specialist errors it just drops out of the composite regions list.

Returned regions are bounded to the top-3 by bbox area (Req 17.7)
because:

* Three is the published cap in Req 17.2.
* The orchestrator pays for N extra Nova invocations where N ==
  len(regions). Keeping it bounded keeps the worst-case cost
  predictable.
* Three is enough for the "person + object + background" split that
  composite images typically present.

The `_timed` decorator handles duration stamping and exception → error
dict conversion, same as every other MCP tool.

Cold-start guard (mobile-timeout fix): SageMaker Serverless cold
starts on this endpoint can reach ~28 s, which collides with the
29 s API Gateway REST integration timeout and causes the browser
to see a gateway error (most visible on mobile where the detection
Lambda is rarely warm). We enforce a short client-side read timeout
via ``botocore.Config(read_timeout=SAGEMAKER_READ_TIMEOUT_SECONDS,
retries={"max_attempts": 0})`` so a cold endpoint surfaces as
``ENDPOINT_COLD`` and the orchestrator falls through to Nova (which
has its own reliable warm path). Warm pixel-check calls are
<500 ms and well inside the timeout.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
from typing import Any, Dict

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError, ReadTimeoutError

from src.agent.tools._timing import timed
from src.config import Config


# Default endpoint is the already-deployed Organika/sdxl-detector.
# Override via ``PIXEL_CHECK_ENDPOINT_NAME`` env var when a dedicated
# pixel-level model is provisioned. Kept overridable so the cascade
# gate can improve without touching the Python code.
PIXEL_CHECK_ENDPOINT_NAME = os.environ.get(
    "PIXEL_CHECK_ENDPOINT_NAME", "ai-image-detector"
)

# Region that hosts the endpoint. Same pattern as every other tool
# on this account.
_SAGEMAKER_REGION = Config.AWS_REGION or "us-east-1"

# Short-circuit thresholds. The orchestrator reads these constants
# so the tool and the cascade gate stay in sync. Deliberately wider
# than the Nova uncertain band [0.35, 0.75] — a cheap pixel model
# should only short-circuit on *confident* verdicts and pass the
# middle to the vision LLMs.
PIXEL_NATURAL_THRESHOLD = 0.15
PIXEL_AI_THRESHOLD = 0.85

# Client-side read timeout (seconds). Kept low because:
# - Warm calls on this endpoint are <500 ms p99.
# - A cold start can run 25-30 s; the orchestrator plus Nova needs
#   room inside the 29 s API Gateway ceiling.
# - Missing a single pixel signal is fine — Nova gives us a
#   trustworthy fallback. Missing Nova would degrade the verdict.
# 6 s is a safe default: it catches all warm-path jitter without
# letting a cold start eat the whole request budget.
SAGEMAKER_READ_TIMEOUT_SECONDS = 6

_ENDPOINT_MISSING_CODES = frozenset(
    {"ValidationError", "EndpointNotFound", "ResourceNotFound"}
)
_THROTTLED_ERROR_CODES = frozenset(
    {"ThrottlingException", "ModelStreamErrorException"}
)


def _validate_image_b64(image_bytes_b64: str) -> bool:
    """Cheap pre-flight that the payload is valid base64."""
    try:
        base64.b64decode(image_bytes_b64, validate=False)
        return True
    except (binascii.Error, ValueError, TypeError):
        return False


def _parse_prediction(raw: bytes) -> float:
    """Extract the AI-likelihood probability from a JSON response body.

    Reuses the same three response shapes we already support for
    the composite specialist tool, plus the ``ai_generated_probability``
    key emitted by the existing account endpoints.

    Also handles the Hugging Face DLC on-endpoint wrapping where the
    response is ``[inner_json_string, content_type_string]`` — the same
    shape ``src.detection.DetectionPipeline._invoke_endpoint`` unwraps.
    Without this the parser would try to treat the outer list as a
    Hugging Face pipeline JSON and fail to find a usable label.
    """
    payload = json.loads(raw)

    # Hugging Face DLC wrapping: ``[json_string, content_type]``.
    # Unwrap before any other shape detection so the ``dict`` shapes
    # below see the real payload.
    if (
        isinstance(payload, list)
        and len(payload) >= 1
        and isinstance(payload[0], str)
        and payload[0].lstrip().startswith("{")
    ):
        try:
            payload = json.loads(payload[0])
        except (TypeError, ValueError):
            pass

    if isinstance(payload, dict) and "ai_generated_probability" in payload:
        try:
            return float(payload["ai_generated_probability"])
        except (TypeError, ValueError):
            pass

    if isinstance(payload, dict) and "probability" in payload:
        try:
            return float(payload["probability"])
        except (TypeError, ValueError):
            pass

    if isinstance(payload, dict) and isinstance(payload.get("predictions"), list):
        preds = payload["predictions"]
        if preds and isinstance(preds[0], list) and len(preds[0]) == 2:
            try:
                return float(preds[0][1])
            except (TypeError, ValueError):
                pass

    if isinstance(payload, list):
        for item in payload:
            if (
                isinstance(item, dict)
                and str(item.get("label", "")).lower() in {"fake", "ai", "ai_generated"}
                and "score" in item
            ):
                try:
                    return float(item["score"])
                except (TypeError, ValueError):
                    pass

    raise ValueError(
        f"sagemaker pixel response shape not recognised: "
        f"keys={list(payload) if isinstance(payload, (dict, list)) else type(payload).__name__}"
    )


@timed("sagemaker_pixel_check")
def sagemaker_pixel_check(
    image_bytes_b64: str, *, request_id: str
) -> Dict[str, Any]:
    """Invoke the SageMaker pixel-level AI detector on the whole image.

    Args:
        image_bytes_b64: Base64-encoded JPEG / PNG / WebP.
        request_id: Propagated through ``@timed`` structured logs.

    Returns:
        On success: ``{probability_score, rationale, model_id}``.
        The orchestrator compares ``probability_score`` against
        :data:`PIXEL_NATURAL_THRESHOLD` and
        :data:`PIXEL_AI_THRESHOLD` to decide whether to short-circuit.

        On endpoint-not-deployed: ``error_code="ENDPOINT_NOT_FOUND"``
        so the orchestrator falls through to Nova / Claude without
        degrading the verdict.

        On throttle: ``error_code="BEDROCK_THROTTLED"``.

        Any other failure raises and ``@timed`` converts to
        ``error_code="TOOL_EXCEPTION"``.
    """
    if not _validate_image_b64(image_bytes_b64):
        return {
            "error_code": "IMAGE_BYTES_MISSING",
            "error_message": "sagemaker_pixel_check: base64 decode failed",
        }

    client = boto3.client(
        "sagemaker-runtime",
        region_name=_SAGEMAKER_REGION,
        # Aggressive client-side timeout so a cold endpoint surfaces
        # as ``ENDPOINT_COLD`` within seconds instead of taking 25-30 s
        # and blowing the API Gateway REST integration cap (29 s).
        # ``retries.max_attempts=0`` stops botocore from silently
        # retrying the slow call three times and tripling our
        # effective timeout.
        config=BotoConfig(
            read_timeout=SAGEMAKER_READ_TIMEOUT_SECONDS,
            connect_timeout=3,
            retries={"max_attempts": 0},
        ),
    )
    body = base64.b64decode(image_bytes_b64, validate=False)

    try:
        response = client.invoke_endpoint(
            EndpointName=PIXEL_CHECK_ENDPOINT_NAME,
            # ``application/x-image`` is the convention the existing
            # Hugging Face containers on this account expect — see
            # ``src.detection.DetectionPipeline._invoke_endpoint``.
            ContentType="application/x-image",
            Accept="application/json",
            Body=body,
        )
    except ReadTimeoutError:
        # Cold start took longer than the client read deadline. The
        # orchestrator treats this as a Layer 3 miss and falls
        # through to Nova / Claude — the mobile user sees a verdict
        # from the vision LLMs instead of a gateway timeout.
        return {
            "error_code": "ENDPOINT_COLD",
            "error_message": (
                f"pixel-check endpoint '{PIXEL_CHECK_ENDPOINT_NAME}' "
                f"did not respond within {SAGEMAKER_READ_TIMEOUT_SECONDS}s "
                "— likely cold-start; falling through to vision models"
            ),
        }
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _ENDPOINT_MISSING_CODES or "not found" in str(exc).lower():
            return {
                "error_code": "ENDPOINT_NOT_FOUND",
                "error_message": (
                    f"pixel-check endpoint '{PIXEL_CHECK_ENDPOINT_NAME}' "
                    "not deployed — Layer 3 skipped"
                ),
            }
        if code in _THROTTLED_ERROR_CODES:
            return {
                "error_code": "BEDROCK_THROTTLED",
                "error_message": str(exc),
            }
        raise

    raw_body = response["Body"].read()
    probability = _parse_prediction(raw_body)
    probability = max(0.0, min(1.0, probability))

    if probability < PIXEL_NATURAL_THRESHOLD:
        rationale = (
            f"SageMaker pixel detector is confident this is a natural image "
            f"(AI probability {probability:.2f})."
        )
    elif probability > PIXEL_AI_THRESHOLD:
        rationale = (
            f"SageMaker pixel detector is confident this image is AI-generated "
            f"(AI probability {probability:.2f})."
        )
    else:
        rationale = (
            f"SageMaker pixel detector was inconclusive "
            f"(AI probability {probability:.2f} — falling through to vision models)."
        )

    return {
        "probability_score": probability,
        "rationale": rationale,
        "model_id": PIXEL_CHECK_ENDPOINT_NAME,
    }


__all__ = [
    "sagemaker_pixel_check",
    "PIXEL_CHECK_ENDPOINT_NAME",
    "PIXEL_NATURAL_THRESHOLD",
    "PIXEL_AI_THRESHOLD",
]
