"""``rekognition_celebrities`` MCP tool — identify public figures in images.

Wraps Amazon Rekognition's ``RecognizeCelebrities`` API. Called by the
inline orchestrator on every request that passes the EXIF fast-path,
so a user uploading a normal photo gets "X is in this image" as extra
context, and a user uploading an AI-generated composite of a public
figure gets the much more valuable "this appears to be an AI image of
X" finding.

Design decisions worth calling out:

* **Always runs (when the fast-path doesn't short-circuit).** The
  orchestrator call site does not gate this tool on a prior face
  detection because the Rekognition API itself handles "no face
  found" gracefully — an empty list back. Gating on a separate
  ``DetectFaces`` call would double the Rekognition cost for zero
  accuracy win.
* **Returns confidence-filtered matches only.** Below the default
  ``_CONFIDENCE_THRESHOLD`` (85) Rekognition's matches are noisy
  (character lookalikes, partial matches, stock-photo impersonators)
  and produce a worse UX than returning nothing. The threshold is
  module-level so tests / future tuning can lower it without
  touching the orchestrator.
* **Bounding boxes are included when present.** The whole-image call
  returns one bbox per detected celebrity face. The UI uses that
  bbox to draw a thumbnail overlay on the result card, identical
  shape to how ``composite_analysis.regions`` renders.
* **Ethical surface.** ``RecognizeCelebrities`` is scoped by AWS to
  legitimate public figures and is explicitly disallowed from
  general face recognition. Our use case (flagging possible
  deepfakes of public figures) is in scope; we don't expose the
  raw IDs or URLs to the UI, only name + confidence + bbox.
"""

from __future__ import annotations

import base64
import binascii
from typing import Any, Dict, List, Optional

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from src.agent.tools._timing import timed
from src.config import Config


# Region hosting the Rekognition call — same region as the intake
# bucket so the image doesn't cross regions for a stateless detect.
_REKOGNITION_REGION = Config.AWS_REGION or "us-east-1"

# Matches below this are discarded — Rekognition happily returns
# 60%-confidence matches on lookalikes, which produce a worse UX
# than returning nothing. Kept module-level so a test or future
# tune can bump it without touching the orchestrator.
_CONFIDENCE_THRESHOLD = 85.0

# Cap on returned celebrities. The UI renders a card per match so
# keeping this small avoids a wall of thumbnails on group photos.
# ``RecognizeCelebrities`` itself returns up to 64 matches; we
# display the top 5 by confidence.
_MAX_CELEBRITIES = 5

# Short client-side read timeout. RecognizeCelebrities p99 is
# under 2 s; 5 s gives headroom without letting a stuck call eat
# our API Gateway budget (29 s). ``max_attempts: 0`` prevents
# botocore's auto-retry from silently tripling the effective
# timeout on a slow call.
_READ_TIMEOUT_SECONDS = 5

_THROTTLED_ERROR_CODES = frozenset(
    {"ThrottlingException", "ProvisionedThroughputExceededException"}
)


def _decode_image(image_bytes_b64: str) -> Optional[bytes]:
    """Decode the base64 payload; return ``None`` on failure.

    Rekognition takes raw bytes under the ``Image.Bytes`` key.
    Surfacing malformed input as ``None`` lets the caller return
    a clean error dict instead of raising.
    """
    try:
        return base64.b64decode(image_bytes_b64, validate=False)
    except (binascii.Error, ValueError, TypeError):
        return None


def _normalise_bbox(bbox: Dict[str, float]) -> Optional[List[float]]:
    """Convert a Rekognition ``BoundingBox`` to our ``[x, y, w, h]`` format.

    Rekognition returns ``{Left, Top, Width, Height}`` normalised
    to ``[0, 1]``. We clamp defensively — Rekognition occasionally
    returns slightly-negative ``Top`` values for faces near the
    edge — and drop degenerate zero-area boxes.
    """
    try:
        x = float(bbox["Left"])
        y = float(bbox["Top"])
        w = float(bbox["Width"])
        h = float(bbox["Height"])
    except (TypeError, ValueError, KeyError):
        return None
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    w = max(0.0, min(1.0 - x, w))
    h = max(0.0, min(1.0 - y, h))
    if w <= 0.0 or h <= 0.0:
        return None
    return [x, y, w, h]


def _project_match(celeb: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Project a Rekognition celebrity match into our dict shape.

    Returns ``None`` for matches below the confidence threshold or
    with malformed bounding boxes — the caller filters those out.

    We intentionally do NOT surface Rekognition's ``Urls`` (IMDB /
    Wikipedia links) to keep the UI focused and avoid leaking
    third-party URLs that could change. If a downstream integration
    needs them later, a separate schema bump makes more sense than
    smuggling them through today.
    """
    name = celeb.get("Name")
    if not isinstance(name, str) or not name.strip():
        return None
    confidence = celeb.get("MatchConfidence")
    try:
        confidence = float(confidence) if confidence is not None else 0.0
    except (TypeError, ValueError):
        return None
    if confidence < _CONFIDENCE_THRESHOLD:
        return None

    # Rekognition returns a ``Face.BoundingBox`` for each match.
    face = celeb.get("Face") or {}
    bbox = _normalise_bbox(face.get("BoundingBox") or {})

    match: Dict[str, Any] = {
        "name": name.strip(),
        # Scale Rekognition's 0-100 confidence into the 0-1 range
        # we use everywhere else in the pipeline — keeps the UI's
        # percentage formatter consistent.
        "confidence": round(confidence / 100.0, 4),
    }
    if bbox is not None:
        match["bbox"] = bbox
    return match


@timed("rekognition_celebrities")
def rekognition_celebrities(
    image_bytes_b64: str, *, request_id: str
) -> Dict[str, Any]:
    """Identify public figures in an image via Rekognition.

    Args:
        image_bytes_b64: Base64-encoded JPEG / PNG / WebP.
        request_id: Propagated for structured logging via ``@timed``.

    Returns:
        On success, ``{"celebrities": [{name, confidence, bbox?}, ...]}``
        sorted by confidence descending, capped at
        :data:`_MAX_CELEBRITIES`. Empty list when no public figure
        is detected — this is a success, not an error; the absence
        of celebrities is itself a useful signal.

        On malformed base64: ``error_code="IMAGE_BYTES_MISSING"``.
        On Rekognition throttle: ``error_code="BEDROCK_THROTTLED"``
        (same taxonomy as the other vision tools — service throttle
        either way).
        Any other failure raises and ``@timed`` converts to
        ``error_code="TOOL_EXCEPTION"``.
    """
    image_bytes = _decode_image(image_bytes_b64)
    if image_bytes is None:
        return {
            "error_code": "IMAGE_BYTES_MISSING",
            "error_message": "rekognition_celebrities: base64 decode failed",
        }

    client = boto3.client(
        "rekognition",
        region_name=_REKOGNITION_REGION,
        config=BotoConfig(
            read_timeout=_READ_TIMEOUT_SECONDS,
            connect_timeout=3,
            retries={"max_attempts": 0},
        ),
    )

    try:
        response = client.recognize_celebrities(Image={"Bytes": image_bytes})
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _THROTTLED_ERROR_CODES:
            return {
                "error_code": "BEDROCK_THROTTLED",
                "error_message": str(exc),
            }
        raise

    raw_matches = response.get("CelebrityFaces") or []
    matches: List[Dict[str, Any]] = []
    for celeb in raw_matches:
        m = _project_match(celeb)
        if m is not None:
            matches.append(m)

    # Sort by confidence descending, cap at the configured max.
    matches.sort(key=lambda m: m["confidence"], reverse=True)
    matches = matches[:_MAX_CELEBRITIES]

    return {"celebrities": matches}


__all__ = [
    "rekognition_celebrities",
    "_CONFIDENCE_THRESHOLD",
    "_MAX_CELEBRITIES",
]
