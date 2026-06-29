"""``exif_check`` MCP tool.

Reads EXIF metadata from a base64-encoded image payload and decides
whether the image carries a "recent EXIF" fingerprint per Requirement 4.4
and the Glossary in ``requirements.md``:

* non-empty ``Make`` and ``Model`` tags
* GPS coordinates present (``GPSInfo`` with at least one lat/lon entry)
* ``DateTimeOriginal`` set and no more than 730 days old (measured
  against :func:`datetime.utcnow`)

The actual EXIF parsing and the ``is_recent_exif`` rule live in
:mod:`src.exif` so the legacy ``DetectionPipeline`` and this tool stay
in lockstep (Req 41.6). This module owns only the MCP-facing
boilerplate: base64 decoding, Pillow open, the ``@timed`` wrapper, and
shaping the success dict to match the ``exif_check`` schema in
:mod:`src.agent.tools._schema`.

Error handling is narrow on purpose. "No EXIF segment", "not a Pillow-
recognisable image", and a broken base64 payload are all *expected*
shapes of real-world input — they produce the safe all-negative dict
(``has_exif=False`` etc., ``is_recent_exif=False``). Anything else is a
genuinely unexpected failure and is allowed to propagate so the ``@timed``
wrapper can convert it into ``error_code="TOOL_EXCEPTION"`` per Req 9.3.
"""

from __future__ import annotations

import base64
import binascii
from io import BytesIO
from typing import Any, Dict

from PIL import Image, UnidentifiedImageError

from src.agent.tools._timing import timed
from src.exif import ExifInfo, extract_exif


def _safe_default() -> Dict[str, Any]:
    """Return the neutral "no usable EXIF" payload.

    This is what we return for every expected-but-empty case: unreadable
    bytes, non-image payloads, images with no EXIF segment. The ``@timed``
    wrapper will annotate ``tool_name`` and ``duration_ms``.
    """
    return {
        "has_exif": False,
        "make": None,
        "model": None,
        "gps_present": False,
        "datetime_original": None,
        "age_days": None,
        "is_recent_exif": False,
    }


def _info_to_dict(info: ExifInfo, image_format: str = "UNKNOWN") -> Dict[str, Any]:
    """Translate a :class:`ExifInfo` dataclass into the tool's success dict."""
    return {
        "has_exif": info.has_exif,
        "make": info.make,
        "model": info.model,
        "gps_present": info.gps_present,
        "datetime_original": info.datetime_original,
        "age_days": info.age_days,
        "is_recent_exif": info.is_recent_exif,
        "image_format": image_format,
    }


@timed("exif_check")
def exif_check(image_bytes_b64: str, *, request_id: str) -> Dict[str, Any]:
    """Inspect EXIF metadata on a base64-encoded image.

    Args:
        image_bytes_b64: The raw image payload, base64-encoded as a
            string. JPEG or PNG are both accepted; anything Pillow can
            open with :func:`PIL.Image.open` will be inspected.
        request_id: Propagated for structured logging via ``@timed``.

    Returns:
        A dict matching the ``exif_check`` success schema. On any
        expected "no EXIF here" case (invalid base64, unreadable image,
        missing EXIF segment) returns the safe default with
        ``has_exif=False`` and ``is_recent_exif=False``.
    """
    # 1. Base64 decode. If the payload is malformed we treat it as "no
    #    usable EXIF" rather than erroring out — the agent will learn
    #    nothing from EXIF and move on to C2PA. ``validate=False`` is the
    #    default; we still catch binascii.Error just to be safe.
    try:
        image_bytes = base64.b64decode(image_bytes_b64, validate=False)
    except (binascii.Error, ValueError, TypeError):
        return _safe_default()

    # 2. Open with Pillow. UnidentifiedImageError is the library's signal
    #    that the bytes aren't an image; everything else bubbles up so
    #    @timed can log it as TOOL_EXCEPTION.
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            # Force-load the EXIF segment while the file handle is still
            # open, so ``extract_exif`` can read it after the ``with``
            # block has exited.
            info = extract_exif(img)
            image_format = (img.format or "UNKNOWN").upper()
    except UnidentifiedImageError:
        return _safe_default()

    return _info_to_dict(info, image_format=image_format)


__all__ = ["exif_check"]
