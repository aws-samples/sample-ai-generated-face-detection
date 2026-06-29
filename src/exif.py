"""Shared EXIF extraction for Detection pipelines.

Both the legacy ``src/detection.py::DetectionPipeline`` and the agentic
``src/agent/tools/exif_check.py`` use the same ``is_recent_exif`` rule
(non-empty Make + Model, GPS present, DateTimeOriginal within 730 days).
Keeping the extraction in one place prevents the two paths from
silently diverging (Req 41.6).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

from PIL import ExifTags, Image, UnidentifiedImageError


# Recent_Exif upper bound, per the Glossary in
# ``.kiro/specs/ai-image-generation-detection/requirements.md``.
_RECENT_EXIF_MAX_AGE_DAYS = 730

# Cache the reverse-lookup tables once. ``PIL.ExifTags.TAGS`` maps tag id
# -> human name (e.g. 271 -> "Make"); ``GPSTAGS`` is its GPS equivalent.
_NAME_BY_TAG = ExifTags.TAGS
_NAME_BY_GPS_TAG = ExifTags.GPSTAGS


@dataclass(frozen=True)
class ExifInfo:
    """Structured view of the EXIF fields the detection pipelines consume.

    ``has_exif=False`` means no EXIF segment was readable on the image;
    all optional fields are ``None`` in that case. ``is_recent_exif``
    is the cached verdict of the Recent_Exif rule so callers don't have
    to re-implement it.
    """

    has_exif: bool
    make: Optional[str]
    model: Optional[str]
    gps_present: bool
    datetime_original: Optional[str]   # ISO-8601 naive UTC
    age_days: Optional[int]            # may be negative (future dates)
    is_recent_exif: bool


def _safe_default() -> "ExifInfo":
    """Return the neutral "no usable EXIF" :class:`ExifInfo`.

    Used for every expected-but-empty case: images with no EXIF segment,
    unreadable payloads, or EXIF that Pillow can't parse.
    """
    return ExifInfo(
        has_exif=False,
        make=None,
        model=None,
        gps_present=False,
        datetime_original=None,
        age_days=None,
        is_recent_exif=False,
    )


def _normalise_str(value: Any) -> Optional[str]:
    """Strip whitespace and null bytes; return ``None`` for empty/missing."""
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8", errors="replace")
        except Exception:  # pragma: no cover — decode with "replace" cannot raise
            return None
    if not isinstance(value, str):
        # EXIF sometimes carries numeric or tuple types for odd tags. Make /
        # Model are defined as ASCII in the spec, so a non-string here is
        # as good as missing.
        return None
    cleaned = value.strip().strip("\x00").strip()
    return cleaned or None


def _exif_as_named_dict(raw_exif: Dict[int, Any]) -> Dict[str, Any]:
    """Translate a tag-id-keyed EXIF dict to a name-keyed dict."""
    return {_NAME_BY_TAG.get(tag_id, tag_id): value for tag_id, value in raw_exif.items()}


def _gps_present(gps_info: Any) -> bool:
    """Return True iff at least one GPS lat/lon entry is populated."""
    if not gps_info:
        return False
    # Pillow hands back GPSInfo as a tag-id-keyed dict. Translate to names
    # so we can look for the canonical latitude/longitude pair.
    if isinstance(gps_info, dict):
        named = {
            _NAME_BY_GPS_TAG.get(tag_id, tag_id): value
            for tag_id, value in gps_info.items()
        }
        lat = named.get("GPSLatitude")
        lon = named.get("GPSLongitude")
        return bool(lat) and bool(lon)
    return False


def _parse_datetime_original(raw: Any) -> Optional[datetime]:
    """Parse an EXIF ``DateTimeOriginal`` value into a naive UTC datetime.

    Raw EXIF format is ``"YYYY:MM:DD HH:MM:SS"``. We tolerate ASCII-byte
    inputs too (some Pillow code paths hand them back as bytes).
    """
    if raw is None:
        return None
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("ascii", errors="strict")
        except UnicodeDecodeError:
            return None
    if not isinstance(raw, str):
        return None
    raw = raw.strip().strip("\x00").strip()
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def _iso8601_utc_naive(dt: datetime) -> str:
    """Format a naive UTC datetime as ISO-8601 without offset.

    The EXIF spec does not carry a timezone, so treating the value as
    UTC-naive is the right call.
    """
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def extract_exif(image: Image.Image, *, now: Optional[datetime] = None) -> ExifInfo:
    """Read EXIF from a PIL image and return :class:`ExifInfo`.

    On any EXIF read failure (no EXIF segment, malformed data) returns
    the neutral ``has_exif=False`` shape. Never raises for
    expected-but-empty inputs; anything surprising propagates so callers
    can decide whether to log or ignore.

    ``now`` is an injection point for tests — production always wants
    :func:`datetime.utcnow`.
    """
    now = now or datetime.utcnow()

    try:
        raw_exif = image._getexif()  # type: ignore[attr-defined]
    except (UnidentifiedImageError, AttributeError, OSError):
        # ``_getexif`` can raise on some lazy-loaded images or raster
        # backends; treat those the same as "no EXIF here".
        return _safe_default()

    if not raw_exif:
        # File was a valid image but carried no EXIF — common for PNGs
        # and anything that stripped metadata on upload.
        return _safe_default()

    named = _exif_as_named_dict(raw_exif)

    make = _normalise_str(named.get("Make"))
    model = _normalise_str(named.get("Model"))
    gps_present = _gps_present(named.get("GPSInfo"))
    dt_original = _parse_datetime_original(named.get("DateTimeOriginal"))

    datetime_original: Optional[str] = (
        _iso8601_utc_naive(dt_original) if dt_original is not None else None
    )
    age_days: Optional[int] = (
        (now - dt_original).days if dt_original is not None else None
    )

    is_recent_exif = bool(
        make
        and model
        and age_days is not None
        and 0 <= age_days <= _RECENT_EXIF_MAX_AGE_DAYS
    )

    return ExifInfo(
        has_exif=True,
        make=make,
        model=model,
        gps_present=gps_present,
        datetime_original=datetime_original,
        age_days=age_days,
        is_recent_exif=is_recent_exif,
    )


__all__ = ["ExifInfo", "extract_exif"]
