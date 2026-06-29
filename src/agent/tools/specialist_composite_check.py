"""``specialist_composite_check`` MCP tool — Phase C of the composite cascade (Req 17).

The specialist is a SageMaker Serverless endpoint serving a
deepfake / composite detection model (typically a ViT fine-tuned on
the Deepfake Detection Challenge dataset). Used only when Phase B
(Rekognition-guided per-crop Nova) has flagged a specific crop with
``ai_likelihood > 0.85`` — at that point we want a second, independent
model to confirm the finding so a single over-sensitive Nova call
can't drive a false AI_GENERATED verdict.

Endpoint name is fixed at ``ai-composite-specialist`` in
``Config.AWS_REGION``. The endpoint deployment is out-of-band (via
``scripts/deploy_specialist_endpoint.py``) so this tool doesn't own
endpoint lifecycle.

Error handling:

* Endpoint not deployed yet → returns ``error_code="ENDPOINT_NOT_FOUND"``
  so the orchestrator can log and move on (the cascade is additive;
  a missing specialist simply skips Phase C without degrading the
  base verdict).
* SageMaker service throttling → ``error_code="BEDROCK_THROTTLED"``
  (name kept in line with the other tools — it's a service throttle
  either way).
* Any other failure → raises, which ``@timed`` converts into
  ``error_code="TOOL_EXCEPTION"``.
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any, Dict

import boto3
from botocore.exceptions import ClientError

from src.agent.tools._timing import timed
from src.config import Config


# Endpoint name. Defaults to reusing the already-deployed generic
# AI detector (``ai-image-detector``) because it is proven on this
# account and a purpose-built composite/deepfake endpoint would
# require a JumpStart deploy that we can do later. Overrideable via
# the ``SPECIALIST_ENDPOINT_NAME`` env var so a dedicated model can
# be swapped in without a code change.
#
# Design note (Req 17.10): for a dedicated deepfake specialist, use
# prithivMLmods/Deep-Fake-Detector-v2-Model (Apache-2.0, ViT-based).
# Deploy it via sagemaker/package_and_deploy.py and set the
# SPECIALIST_ENDPOINT_NAME env var. The existing endpoint still adds
# value as a second model on the crop (independent of Nova) which is
# the whole point of Phase C — break a tie between Phase A/B vision
# models and a model trained on a different dataset.
import os

SPECIALIST_ENDPOINT_NAME = os.environ.get(
    "SPECIALIST_ENDPOINT_NAME", "ai-image-detector"
)

# Region for the SageMaker runtime. Same region as the intake bucket
# and the DynamoDB tables — keeps the specialist invocation on the
# in-region data plane.
_SAGEMAKER_REGION = Config.AWS_REGION or "us-east-1"

# Error codes that indicate the endpoint simply hasn't been created
# yet. Surfaced distinctly so the orchestrator can log a warning
# without treating it as a fatal error.
_ENDPOINT_MISSING_CODES = frozenset(
    {"ValidationError", "EndpointNotFound", "ResourceNotFound"}
)

# Service-throttle codes. Same taxonomy as the other tools.
_THROTTLED_ERROR_CODES = frozenset(
    {"ThrottlingException", "ModelStreamErrorException"}
)

# Probability threshold the model's own prediction must exceed to be
# returned as "composite-positive" in the rationale. Purely
# informational — the combiner's 0.60 threshold is the authoritative
# gate on flipping the verdict.
_POSITIVE_RATIONALE_THRESHOLD = 0.60


def _validate_image_b64(image_bytes_b64: str) -> bool:
    """Cheap pre-flight check that the payload is valid base64."""
    try:
        base64.b64decode(image_bytes_b64, validate=False)
        return True
    except (binascii.Error, ValueError, TypeError):
        return False


def _parse_prediction(raw: bytes) -> float:
    """Extract the AI-likelihood probability from a JSON response body.

    The JumpStart image-classification serving format is one of:

    * ``{"predictions": [[p_natural, p_ai]]}`` (SageMaker framework mode)
    * ``[{"label": "fake", "score": 0.91}, {"label": "real", "score": 0.09}]``
      (Hugging Face pipeline JSON)
    * ``{"probability": 0.91}`` (custom inference script — our own
      :mod:`sagemaker.inference` module style)

    The parser tries each in order and falls through to ``ValueError``
    if none match. Any failure is caught by ``@timed`` as
    ``TOOL_EXCEPTION``.
    """
    payload = json.loads(raw)

    # Hugging Face DLC on-endpoint wrapping: ``[json_string, content_type]``
    # — identical pattern to the pixel tool's parser. Unwrap first so
    # the dict-shape branches below see the real payload.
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

    # Shape 1: SageMaker PyTorch/TensorFlow framework mode.
    if isinstance(payload, dict) and isinstance(payload.get("predictions"), list):
        preds = payload["predictions"]
        if preds and isinstance(preds[0], list) and len(preds[0]) == 2:
            try:
                return float(preds[0][1])
            except (TypeError, ValueError):
                pass

    # Shape 2: Hugging Face pipeline JSON.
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

    # Shape 3: custom single-probability endpoint (our own
    # sagemaker/inference.py emits this).
    if isinstance(payload, dict) and "probability" in payload:
        try:
            return float(payload["probability"])
        except (TypeError, ValueError):
            pass

    # Shape 4: existing account endpoints (``ai-image-detector`` /
    # ``ai-image-detector-v2``) which predate the specialist and use
    # ``ai_generated_probability`` as the key. Keeping this branch
    # means we can run Phase C against those endpoints as a no-cost
    # starter specialist while the purpose-built deepfake model is
    # being provisioned.
    if isinstance(payload, dict) and "ai_generated_probability" in payload:
        try:
            return float(payload["ai_generated_probability"])
        except (TypeError, ValueError):
            pass

    raise ValueError(
        f"specialist response shape not recognised: keys={list(payload) if isinstance(payload, (dict, list)) else type(payload).__name__}"
    )


@timed("specialist_composite_check")
def specialist_composite_check(
    image_bytes_b64: str, *, request_id: str
) -> Dict[str, Any]:
    """Invoke the SageMaker specialist on a cropped region.

    Args:
        image_bytes_b64: Base64-encoded JPEG / PNG of the cropped
            region (not the full image).
        request_id: Propagated for structured logging via ``@timed``.

    Returns:
        On success: ``{ai_likelihood, rationale, model_id}``.
        ``@timed`` adds ``tool_name`` + ``duration_ms``.

        On endpoint-not-deployed: ``error_code="ENDPOINT_NOT_FOUND"``
        so the orchestrator skips Phase C without degrading the
        overall verdict.

        On throttle: ``error_code="BEDROCK_THROTTLED"``.

        Any other failure raises and becomes ``TOOL_EXCEPTION``.
    """
    if not _validate_image_b64(image_bytes_b64):
        return {
            "error_code": "IMAGE_BYTES_MISSING",
            "error_message": "specialist_composite_check: base64 decode failed",
        }

    client = boto3.client("sagemaker-runtime", region_name=_SAGEMAKER_REGION)
    body = base64.b64decode(image_bytes_b64, validate=False)

    try:
        response = client.invoke_endpoint(
            EndpointName=SPECIALIST_ENDPOINT_NAME,
            # ``application/x-image`` is the convention used by the
            # existing Hugging Face inference containers on this
            # account (see ``src.detection.DetectionPipeline``). Keep
            # it so a re-used endpoint Just Works; purpose-built
            # JumpStart models also accept this content-type.
            ContentType="application/x-image",
            Accept="application/json",
            Body=body,
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _ENDPOINT_MISSING_CODES or "not found" in str(exc).lower():
            return {
                "error_code": "ENDPOINT_NOT_FOUND",
                "error_message": (
                    f"specialist endpoint '{SPECIALIST_ENDPOINT_NAME}' not deployed "
                    "— Phase C skipped"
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
    # Clamp defensively — Req 8.4 applies to every probability in the
    # pipeline, not just the whole-image score.
    probability = max(0.0, min(1.0, probability))

    if probability > _POSITIVE_RATIONALE_THRESHOLD:
        rationale = (
            f"Specialist model flagged this region as likely AI-generated "
            f"(probability {probability:.2f})."
        )
    else:
        rationale = (
            f"Specialist model did not flag this region "
            f"(probability {probability:.2f})."
        )

    return {
        "ai_likelihood": probability,
        "rationale": rationale,
        "model_id": SPECIALIST_ENDPOINT_NAME,
    }


__all__ = ["specialist_composite_check", "SPECIALIST_ENDPOINT_NAME"]
