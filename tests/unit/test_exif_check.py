"""Unit tests for ``src.agent.tools.exif_check.exif_check``.

Covers the five cases called out in the task brief:

1. A PNG with no EXIF segment at all.
2. A JPEG with GPS + DateTimeOriginal but *no* Make tag.
3. A JPEG with Make + Model + DateTimeOriginal but *no* GPSInfo.
4. A JPEG with every field present but ``DateTimeOriginal`` older than
   the 730-day Recent_Exif cutoff.
5. A JPEG with every field present and a ``DateTimeOriginal`` within the
   last year — the only case that must yield ``is_recent_exif=True``.

The fixtures are synthesised in-memory with Pillow + ``piexif`` so the
tests never hit disk or network. All EXIF payloads are built with
``piexif.dump`` and handed to Pillow via ``Image.save(..., exif=...)``.

Validates: Requirement 4.4
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta
from io import BytesIO
from typing import Optional, Tuple

import piexif
import pytest
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _exif_datetime(dt: datetime) -> bytes:
    """Format a datetime the way EXIF wants it: ``YYYY:MM:DD HH:MM:SS``."""
    return dt.strftime("%Y:%m:%d %H:%M:%S").encode("ascii")


def _gps_ifd_for(lat: float, lon: float) -> dict:
    """Build a minimal but valid GPS IFD for the given decimal coords."""
    def _to_rational(value: float) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
        # piexif expects (deg, min, sec) as rational tuples ``(num, den)``.
        value = abs(value)
        deg = int(value)
        minutes_full = (value - deg) * 60
        minutes = int(minutes_full)
        seconds = round((minutes_full - minutes) * 60 * 100)  # 2 decimals
        return ((deg, 1), (minutes, 1), (seconds, 100))

    return {
        piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S",
        piexif.GPSIFD.GPSLatitude: _to_rational(lat),
        piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W",
        piexif.GPSIFD.GPSLongitude: _to_rational(lon),
    }


def _make_jpeg(
    *,
    make: Optional[str],
    model: Optional[str],
    datetime_original: Optional[datetime],
    include_gps: bool,
) -> bytes:
    """Synthesise a tiny JPEG with the requested EXIF tags set."""
    # A single-pixel image keeps the test fixtures well under 1 KB.
    img = Image.new("RGB", (4, 4), color=(128, 128, 128))

    zeroth_ifd: dict = {}
    if make is not None:
        zeroth_ifd[piexif.ImageIFD.Make] = make.encode("ascii")
    if model is not None:
        zeroth_ifd[piexif.ImageIFD.Model] = model.encode("ascii")

    exif_ifd: dict = {}
    if datetime_original is not None:
        exif_ifd[piexif.ExifIFD.DateTimeOriginal] = _exif_datetime(datetime_original)

    gps_ifd = _gps_ifd_for(37.7749, -122.4194) if include_gps else {}

    exif_bytes = piexif.dump(
        {
            "0th": zeroth_ifd,
            "Exif": exif_ifd,
            "GPS": gps_ifd,
            "1st": {},
            "thumbnail": None,
        }
    )

    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif_bytes)
    return buf.getvalue()


def _make_png_no_exif() -> bytes:
    """Synthesise a tiny PNG with absolutely no EXIF segment."""
    img = Image.new("RGB", (4, 4), color=(200, 200, 200))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


# ---------------------------------------------------------------------------
# Import the tool under test *after* the helpers so any import error shows
# up with a clear traceback at collection time.
# ---------------------------------------------------------------------------

from src.agent.tools.exif_check import exif_check  # noqa: E402


# ---------------------------------------------------------------------------
# 1. PNG with no EXIF segment
# ---------------------------------------------------------------------------


def test_no_exif_segment_yields_safe_default() -> None:
    png_bytes = _make_png_no_exif()

    result = exif_check(_b64(png_bytes), request_id="req-png")

    assert result["tool_name"] == "exif_check"
    assert isinstance(result["duration_ms"], int)
    # Either flavour is acceptable per the task brief, but in practice
    # Pillow returns ``None`` from ``_getexif()`` on a fresh PNG, so we
    # land on ``has_exif=False``.
    assert result["has_exif"] is False
    assert result["make"] is None
    assert result["model"] is None
    assert result["gps_present"] is False
    assert result["datetime_original"] is None
    assert result["age_days"] is None
    assert result["is_recent_exif"] is False


# ---------------------------------------------------------------------------
# 2. JPEG missing Make
# ---------------------------------------------------------------------------


def test_missing_make_is_not_recent_exif() -> None:
    recent = datetime.utcnow() - timedelta(days=30)
    jpeg_bytes = _make_jpeg(
        make=None,
        model="Pixel 8",
        datetime_original=recent,
        include_gps=True,
    )

    result = exif_check(_b64(jpeg_bytes), request_id="req-no-make")

    assert result["has_exif"] is True
    assert result["make"] is None
    assert result["model"] == "Pixel 8"
    assert result["gps_present"] is True
    assert result["datetime_original"] is not None
    assert result["age_days"] is not None
    assert result["is_recent_exif"] is False


# ---------------------------------------------------------------------------
# 3. JPEG missing GPS
# ---------------------------------------------------------------------------


def test_missing_gps_is_still_recent_exif() -> None:
    """Task 3.7 update: GPS is not required for the fast-path — many
    phone-photo share pipelines strip GPS while preserving camera
    Make/Model. As long as Make + Model + recent DateTimeOriginal are
    present, ``is_recent_exif`` stays ``True``."""
    recent = datetime.utcnow() - timedelta(days=10)
    jpeg_bytes = _make_jpeg(
        make="Google",
        model="Pixel 8",
        datetime_original=recent,
        include_gps=False,
    )

    result = exif_check(_b64(jpeg_bytes), request_id="req-no-gps")

    assert result["has_exif"] is True
    assert result["make"] == "Google"
    assert result["model"] == "Pixel 8"
    assert result["gps_present"] is False
    assert result["datetime_original"] is not None
    assert result["age_days"] is not None
    # Was False pre-Task-3.7; now True because the GPS requirement was dropped.
    assert result["is_recent_exif"] is True


# ---------------------------------------------------------------------------
# 4. Old DateTimeOriginal (> 730 days)
# ---------------------------------------------------------------------------


def test_old_datetime_original_is_not_recent_exif() -> None:
    ancient = datetime.utcnow() - timedelta(days=800)
    jpeg_bytes = _make_jpeg(
        make="Google",
        model="Pixel 8",
        datetime_original=ancient,
        include_gps=True,
    )

    result = exif_check(_b64(jpeg_bytes), request_id="req-old")

    assert result["has_exif"] is True
    assert result["make"] == "Google"
    assert result["model"] == "Pixel 8"
    assert result["gps_present"] is True
    assert result["datetime_original"] is not None
    assert result["age_days"] is not None
    assert result["age_days"] > 730
    assert result["is_recent_exif"] is False


# ---------------------------------------------------------------------------
# 5. Fully valid recent EXIF
# ---------------------------------------------------------------------------


def test_fully_valid_recent_exif_is_recent_exif_true() -> None:
    recent = datetime.utcnow() - timedelta(days=120)
    jpeg_bytes = _make_jpeg(
        make="Google",
        model="Pixel 8",
        datetime_original=recent,
        include_gps=True,
    )

    result = exif_check(_b64(jpeg_bytes), request_id="req-recent")

    assert result["has_exif"] is True
    assert result["make"] == "Google"
    assert result["model"] == "Pixel 8"
    assert result["gps_present"] is True
    assert result["datetime_original"] is not None
    assert result["age_days"] is not None
    assert 0 <= result["age_days"] <= 365
    assert result["is_recent_exif"] is True
