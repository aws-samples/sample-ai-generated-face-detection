"""``face_forensics_check`` MCP tool.

The face-swap blind spot that whole-image vision LLMs (Haiku, Sonnet,
Opus, Nova) consistently miss: a real photo with one AI-generated face
composited in. Whole-image classifiers see the surrounding real
context — proper lighting, real depth-of-field, recognizable people —
and average everything out to "real photo." The AI-generated face,
which is maybe 5-15% of the image, gets drowned out.

This tool fixes that by:

1. Calling Rekognition ``DetectFaces`` to confirm the image actually
   contains a face (the gate).
2. If at least one face is found, sending the **whole image** to the
   ``ai-aigc-ensemble`` SageMaker endpoint for a "this is AI-generated
   face content" verdict.
3. If no faces are found, returning ``has_faces=False`` and skipping
   the SageMaker call entirely.

Why whole-image instead of face crops:
   The face-region approach was tried first but the SageMaker
   endpoint turned out to be brittle to crop encoding details.
   Identical bbox values produced 0.999 AI on a developer's Mac
   and 0.05 AI in Lambda — same bytes, same crop, same endpoint.
   Whole-image input is stable across runtimes because the model
   sees the original JPEG bytes that came over the wire.

Why face-presence as the gate:
   ``ai-aigc-ensemble`` heavily false-positives on diagrams,
   illustrations, and other non-photographic content (it returned
   99.9% AI on a hand-drawn architecture diagram). Gating it on
   "at least one face was detected" filters those false positives
   without losing recall on actual face-swap composites.

Empirically (May 2026 evaluation):
   - Whole-image face-swap photo: 99.8% AI (correctly flagged)
   - Whole-image clean photo with faces: 0.04% AI (correctly cleared)
   - Whole-image architecture diagram: 99.9% AI (false positive,
     filtered by no-face gate)

Cost / latency
--------------
   - Rekognition DetectFaces: ~500 ms warm
   - SageMaker invocation (warm, PC=2): ~400 ms
   - Total wall clock: ~1 s; can be parallel with vision LLMs
"""

from __future__ import annotations

import base64
import binascii
from typing import Any, Dict, List, Optional

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from src.agent.tools._timing import timed
from src.aws_clients import AWSClientsFactory
from src.logger import get_logger


logger = get_logger(__name__)


# Endpoint for face-region forensics. ``ai-aigc-ensemble`` was chosen
# in May 2026 after evaluating four candidates against a face-swap
# test image. On whole-image input (gated by face presence) it
# correctly flags face-swap composites at 0.998+ and clears clean
# photos at <0.01.
FACE_FORENSICS_ENDPOINT = "ai-aigc-ensemble"

# AWS region for Rekognition + SageMaker. Same as the rest of the
# detection cascade.
_AWS_REGION = "us-east-1"


def _decode_image(image_bytes_b64: str) -> bytes:
    """Base64-decode the incoming payload. Raises on malformed input."""
    try:
        return base64.b64decode(image_bytes_b64, validate=False)
    except (binascii.Error, ValueError, TypeError) as exc:
        raise ValueError(f"invalid base64 payload: {exc}") from exc


def _detect_faces(image_bytes: bytes, request_id: str) -> List[Dict[str, Any]]:
    """Call Rekognition DetectFaces. Returns a list of bbox dicts.

    Each entry: ``{Width, Height, Left, Top}`` (all in [0, 1]).
    Returns an empty list if no faces are detected. Raises on API
    error (caller converts to TOOL_EXCEPTION via ``@timed``).
    """
    client = AWSClientsFactory.get_rekognition_client()
    response = client.detect_faces(Image={"Bytes": image_bytes})
    face_details = response.get("FaceDetails", []) or []
    bboxes = [fd.get("BoundingBox", {}) for fd in face_details]
    bboxes.sort(
        key=lambda b: b.get("Width", 0.0) * b.get("Height", 0.0), reverse=True
    )
    logger.info(
        f"face_forensics_check.detect_faces num_faces={len(face_details)} "
        f"request_id={request_id}"
    )
    return bboxes


def _classify_whole_image(image_bytes: bytes) -> Dict[str, Any]:
    """Send the whole image to the SageMaker forensics endpoint.

    Returns ``{ai_probability, raw_response}`` or an error dict.
    The endpoint occasionally wraps responses as
    ``[json_string, content_type]`` (the HuggingFace DLC format)
    rather than a bare object, so we handle both shapes.
    """
    client = boto3.client("sagemaker-runtime", region_name=_AWS_REGION)
    try:
        response = client.invoke_endpoint(
            EndpointName=FACE_FORENSICS_ENDPOINT,
            ContentType="application/x-image",
            Accept="application/json",
            Body=image_bytes,
        )
    except (ClientError, BotoCoreError) as exc:
        return {
            "error_code": "FACE_FORENSICS_FAILED",
            "error_message": str(exc),
        }

    import json
    raw_body = response["Body"].read()
    try:
        payload = json.loads(raw_body)
    except (json.JSONDecodeError, TypeError) as exc:
        return {
            "error_code": "FACE_FORENSICS_FAILED",
            "error_message": f"non-JSON response: {exc}",
        }

    # Some SageMaker HF DLC containers wrap responses as
    # ``[json_string, content_type]`` rather than the json directly.
    if isinstance(payload, list) and payload:
        try:
            payload = json.loads(payload[0]) if isinstance(payload[0], str) else payload[0]
        except (json.JSONDecodeError, TypeError):
            pass

    if not isinstance(payload, dict):
        return {
            "error_code": "FACE_FORENSICS_FAILED",
            "error_message": f"unexpected response shape: {type(payload).__name__}",
        }

    raw = payload.get("raw")
    ai_prob: Optional[float] = None
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label", "")).lower()
            score = item.get("score")
            if label in {"ai", "deepfake", "fake", "ai_generated", "sdxl_generated"}:
                try:
                    ai_prob = float(score)
                    break
                except (TypeError, ValueError):
                    pass

    if ai_prob is None:
        try:
            ai_prob = float(payload.get("ai_generated_probability", 0.0))
        except (TypeError, ValueError):
            ai_prob = 0.0

    ai_prob = max(0.0, min(1.0, ai_prob))
    return {
        "ai_probability": ai_prob,
        "raw_response": payload,
    }


@timed("face_forensics_check")
def face_forensics_check(
    image_bytes_b64: str, *, request_id: str
) -> Dict[str, Any]:
    """Run face-presence-gated AIGC detection on the image.

    Args:
        image_bytes_b64: Base64-encoded JPEG / PNG / WebP image.
        request_id: Propagated through ``@timed`` structured logs.

    Returns:
        On success::

            {
                "has_faces": bool,
                "num_faces": int,
                "max_face_probability": 0.0..1.0,  # whole-image AI
                                                    #  prob; 0.0 when
                                                    #  no faces
                "model_id": "ai-aigc-ensemble",
            }

        On Rekognition or top-level failure: an error dict with
        ``error_code`` (FACE_DETECT_FAILED / TOOL_EXCEPTION).
    """
    image_bytes = _decode_image(image_bytes_b64)

    try:
        bboxes = _detect_faces(image_bytes, request_id)
    except (ClientError, BotoCoreError) as exc:
        return {
            "error_code": "FACE_DETECT_FAILED",
            "error_message": str(exc),
        }

    if not bboxes:
        return {
            "has_faces": False,
            "num_faces": 0,
            "max_face_probability": 0.0,
            "model_id": FACE_FORENSICS_ENDPOINT,
        }

    # At least one face detected — run the AIGC-detector on the whole
    # image. The face-presence check is what filters out diagrams /
    # illustrations that the endpoint would false-positive on.
    result = _classify_whole_image(image_bytes)
    logger.info(
        f"face_forensics_check.classify_whole_image num_faces={len(bboxes)} "
        f"result={result.get('ai_probability') if 'error_code' not in result else result.get('error_code')} "
        f"request_id={request_id}"
    )

    if "error_code" in result:
        return {
            "has_faces": True,
            "num_faces": len(bboxes),
            "max_face_probability": 0.0,
            "model_id": FACE_FORENSICS_ENDPOINT,
            "error_code": result["error_code"],
            "error_message": result.get("error_message", ""),
        }

    return {
        "has_faces": True,
        "num_faces": len(bboxes),
        "max_face_probability": float(result["ai_probability"]),
        "model_id": FACE_FORENSICS_ENDPOINT,
    }


__all__ = ["face_forensics_check", "FACE_FORENSICS_ENDPOINT"]
