"""``rekognition_regions`` MCP tool — Phase B of the composite cascade (Req 17).

When Phase A (the whole-image vision models) flags a suspicious region
but the overall probability stays in the UNCERTAIN band, we don't
trust the model's self-reported bbox — language models are famously
shaky at localisation. Instead we hand the image to Amazon Rekognition,
which is a purpose-built object- and face-detection service, and use
its bounding boxes to target per-crop re-analysis with Nova Pro.

This tool only asks Rekognition for bounding boxes. The orchestrator
does the cropping and the per-crop Nova invocation, because both of
those steps belong to decision-tree logic, not to the tool itself.

Why separate this from the Phase A vision tools:

* Different cost model: Rekognition is pay-per-image and ~5× cheaper
  than a Bedrock vision call. Running it on every request would triple
  our cheap-path cost for no benefit, so it's conditional.
* Different error model: Rekognition failures shouldn't abort
  detection. We return an error dict the orchestrator can log and
  move on from — the specialist Phase C may still save the verdict.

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
"""

from __future__ import annotations

import base64
import binascii
from typing import Any, Dict, List, Optional

import boto3
from botocore.exceptions import ClientError

from src.agent.tools._timing import timed
from src.config import Config


# Rekognition is called in the same region as the intake bucket so the
# image doesn't cross regions for a detect call. Fallback to us-east-1
# preserves behaviour in environments where ``AWS_REGION`` isn't set.
_REKOGNITION_REGION = Config.AWS_REGION or "us-east-1"

# Req 17.2 / 17.7 — hard cap on returned regions.
_MAX_REGIONS = 3

# Minimum face detection confidence. Rekognition returns a confidence
# 0-100; 80 is a reasonable "I'm actually seeing a face" threshold that
# avoids Rekognition reporting every shadowy blob as a face.
_FACE_CONFIDENCE_THRESHOLD = 80.0

# Minimum label detection confidence. Slightly lower than faces because
# ``DetectLabels`` includes concept labels (e.g. "Clothing", "Sky")
# that Rekognition scores more conservatively.
_LABEL_CONFIDENCE_THRESHOLD = 70.0

# Boto error codes that indicate transient Rekognition back-pressure.
# These map to the canonical ``error_code=BEDROCK_THROTTLED``-style shape
# (slightly abusing the name — it's a service throttle either way).
_THROTTLED_ERROR_CODES = frozenset(
    {"ThrottlingException", "ProvisionedThroughputExceededException"}
)


def _decode_image(image_bytes_b64: str) -> Optional[bytes]:
    """Decode the base64 payload; return ``None`` when decoding fails.

    Rekognition takes raw bytes under the ``Image.Bytes`` key. Malformed
    base64 is surfaced as ``None`` so the caller can return a clean
    error dict rather than raising.
    """
    try:
        return base64.b64decode(image_bytes_b64, validate=False)
    except (binascii.Error, ValueError, TypeError):
        return None


def _bbox_area(bbox: Dict[str, float]) -> float:
    """Area of a Rekognition ``BoundingBox`` (``Width * Height``).

    Rekognition already normalises to [0, 1] so multiplying gives a
    comparable area across images. Guarded against missing keys / bad
    types so a malformed response item doesn't crash the whole batch.
    """
    try:
        return float(bbox.get("Width", 0.0)) * float(bbox.get("Height", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _normalise_bbox(bbox: Dict[str, float]) -> Optional[List[float]]:
    """Convert a Rekognition ``BoundingBox`` to our ``[x, y, w, h]`` format.

    Rekognition returns ``{Left, Top, Width, Height}`` already normalised
    to ``[0, 1]``; we just remap to the positional array convention the
    rest of the pipeline (and the UI overlay) already uses.
    """
    try:
        x = float(bbox["Left"])
        y = float(bbox["Top"])
        w = float(bbox["Width"])
        h = float(bbox["Height"])
    except (TypeError, ValueError, KeyError):
        return None
    # Reject degenerate boxes — a zero-width or zero-height box is
    # unusable for cropping and usually indicates malformed output.
    if w <= 0.0 or h <= 0.0:
        return None
    # Clamp to [0, 1] defensively. Rekognition occasionally returns
    # slightly-negative Top/Left for faces near the edge.
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    w = max(0.0, min(1.0 - x, w))
    h = max(0.0, min(1.0 - y, h))
    if w <= 0.0 or h <= 0.0:
        return None
    return [x, y, w, h]


def _faces_as_regions(detected: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Project Rekognition faces into our region dict format."""
    out: List[Dict[str, Any]] = []
    for face in detected:
        if face.get("Confidence", 0.0) < _FACE_CONFIDENCE_THRESHOLD:
            continue
        bbox = _normalise_bbox(face.get("BoundingBox", {}))
        if bbox is None:
            continue
        out.append(
            {
                "label": "face",
                "bbox": bbox,
                "confidence": float(face["Confidence"]) / 100.0,
                "area": _bbox_area(face["BoundingBox"]),
            }
        )
    return out


def _labels_as_regions(detected: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Project Rekognition labels (with bounding instances) into regions.

    ``DetectLabels`` returns each label with a list of ``Instances`` —
    one per bounding box the service found for that concept. We
    flatten them out so a "Person" label with 3 instances yields 3
    regions labelled "Person".
    """
    out: List[Dict[str, Any]] = []
    for label in detected:
        label_name = label.get("Name", "unknown")
        for instance in label.get("Instances") or []:
            if instance.get("Confidence", 0.0) < _LABEL_CONFIDENCE_THRESHOLD:
                continue
            bbox = _normalise_bbox(instance.get("BoundingBox", {}))
            if bbox is None:
                continue
            out.append(
                {
                    "label": label_name.lower(),
                    "bbox": bbox,
                    "confidence": float(instance["Confidence"]) / 100.0,
                    "area": _bbox_area(instance["BoundingBox"]),
                }
            )
    return out


@timed("rekognition_regions")
def rekognition_regions(image_bytes_b64: str, *, request_id: str) -> Dict[str, Any]:
    """Return the top-3 largest face / object bounding boxes for an image.

    Args:
        image_bytes_b64: Base64-encoded image bytes (JPEG / PNG / WebP).
        request_id: Propagated for structured logging via ``@timed``.

    Returns:
        On success, ``{"regions": [{label, bbox, confidence}, ...]}``
        (at most 3 entries, ordered by bbox area descending). ``@timed``
        adds ``tool_name`` and ``duration_ms``.

        On malformed base64 input, returns an error dict with
        ``error_code="IMAGE_BYTES_MISSING"`` so the orchestrator
        treats it identically to any other missing-input case.

        On Rekognition throttling, returns
        ``error_code="BEDROCK_THROTTLED"`` (name kept in line with the
        other vision tools — it's a service throttle either way).

        Any other failure raises and is converted to
        ``error_code="TOOL_EXCEPTION"`` by ``@timed``.
    """
    image_bytes = _decode_image(image_bytes_b64)
    if image_bytes is None:
        return {
            "error_code": "IMAGE_BYTES_MISSING",
            "error_message": "rekognition_regions: base64 decode failed",
        }

    client = boto3.client("rekognition", region_name=_REKOGNITION_REGION)

    regions: List[Dict[str, Any]] = []
    try:
        faces_resp = client.detect_faces(
            Image={"Bytes": image_bytes},
            Attributes=["DEFAULT"],
        )
        regions.extend(_faces_as_regions(faces_resp.get("FaceDetails") or []))

        labels_resp = client.detect_labels(
            Image={"Bytes": image_bytes},
            MaxLabels=20,
            MinConfidence=_LABEL_CONFIDENCE_THRESHOLD,
        )
        regions.extend(_labels_as_regions(labels_resp.get("Labels") or []))
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _THROTTLED_ERROR_CODES:
            return {
                "error_code": "BEDROCK_THROTTLED",
                "error_message": str(exc),
            }
        raise

    # Sort by bbox area descending and keep the top-3 (Req 17.2/17.7).
    regions.sort(key=lambda r: r.get("area", 0.0), reverse=True)
    top = regions[:_MAX_REGIONS]
    # Strip the internal ``area`` key before returning — callers don't
    # need it and it'd leak into Evidence_Record persistence otherwise.
    for r in top:
        r.pop("area", None)

    return {"regions": top}


__all__ = ["rekognition_regions"]
