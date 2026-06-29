"""Unit tests for ``src.agent.tools.rekognition_celebrities``.

Covers:

* Happy-path projection from Rekognition's ``CelebrityFaces`` shape into
  our ``celebrities`` list with ``name``, ``confidence``, ``bbox``.
* Confidence threshold — matches below 85 are dropped.
* Top-N cap applied in confidence-descending order.
* Degenerate bbox (zero width/height) drops the bbox but keeps the match.
* ``IMAGE_BYTES_MISSING`` on malformed base64.
* ``BEDROCK_THROTTLED`` on service-side throttling.
* Empty response → empty list, not an error.
"""

from __future__ import annotations

import base64
import importlib
from unittest.mock import MagicMock
from botocore.exceptions import ClientError

import pytest

rc_module = importlib.import_module("src.agent.tools.rekognition_celebrities")
from src.agent.tools.rekognition_celebrities import (
    _CONFIDENCE_THRESHOLD,
    _MAX_CELEBRITIES,
    rekognition_celebrities,
)


_JPEG_B64 = base64.b64encode(b"fakejpeg").decode("ascii")


def _install_mock(monkeypatch, response=None, *, side_effect=None):
    fake = MagicMock()
    if side_effect is not None:
        fake.recognize_celebrities.side_effect = side_effect
    else:
        fake.recognize_celebrities.return_value = response or {}
    monkeypatch.setattr(rc_module.boto3, "client", MagicMock(return_value=fake))
    return fake


def test_happy_path_projects_matches(monkeypatch):
    """Rekognition happy-path response → cleaned list."""
    _install_mock(
        monkeypatch,
        response={
            "CelebrityFaces": [
                {
                    "Name": "Taylor Swift",
                    "MatchConfidence": 99.4,
                    "Face": {
                        "BoundingBox": {
                            "Left": 0.2, "Top": 0.1,
                            "Width": 0.3, "Height": 0.4,
                        }
                    },
                },
                {
                    "Name": "Barack Obama",
                    "MatchConfidence": 92.1,
                    "Face": {
                        "BoundingBox": {
                            "Left": 0.55, "Top": 0.2,
                            "Width": 0.25, "Height": 0.3,
                        }
                    },
                },
            ]
        },
    )
    result = rekognition_celebrities(_JPEG_B64, request_id="r1")
    celebs = result["celebrities"]
    # Sorted by confidence descending.
    assert [c["name"] for c in celebs] == ["Taylor Swift", "Barack Obama"]
    # Confidence scaled to [0, 1], rounded to 4dp.
    assert celebs[0]["confidence"] == pytest.approx(0.994, abs=1e-3)
    # bbox comes through as [x, y, w, h] in [0, 1].
    assert celebs[0]["bbox"] == [0.2, 0.1, 0.3, 0.4]


def test_low_confidence_dropped(monkeypatch):
    """Matches below the 85 threshold are filtered out."""
    _install_mock(
        monkeypatch,
        response={
            "CelebrityFaces": [
                {
                    "Name": "High Confidence",
                    "MatchConfidence": 99.0,
                    "Face": {"BoundingBox": {
                        "Left": 0.1, "Top": 0.1, "Width": 0.2, "Height": 0.2,
                    }},
                },
                {
                    "Name": "Too Low",
                    # Below threshold — must be dropped.
                    "MatchConfidence": _CONFIDENCE_THRESHOLD - 5,
                    "Face": {"BoundingBox": {
                        "Left": 0.5, "Top": 0.1, "Width": 0.2, "Height": 0.2,
                    }},
                },
            ]
        },
    )
    result = rekognition_celebrities(_JPEG_B64, request_id="r1")
    names = [c["name"] for c in result["celebrities"]]
    assert names == ["High Confidence"]


def test_top_n_cap_in_confidence_order(monkeypatch):
    """More than _MAX_CELEBRITIES returned → top-N kept in descending order."""
    # Build 7 matches; top-5 (by confidence) should come back.
    faces = [
        {
            "Name": f"Celeb {i}",
            "MatchConfidence": 99.0 - i,
            "Face": {"BoundingBox": {
                "Left": 0.1 * i, "Top": 0.1, "Width": 0.2, "Height": 0.2,
            }},
        }
        for i in range(7)
    ]
    _install_mock(monkeypatch, response={"CelebrityFaces": faces})
    result = rekognition_celebrities(_JPEG_B64, request_id="r1")
    celebs = result["celebrities"]
    assert len(celebs) == _MAX_CELEBRITIES
    # Confirm descending-by-confidence order.
    confs = [c["confidence"] for c in celebs]
    assert confs == sorted(confs, reverse=True)


def test_zero_bbox_match_kept_without_bbox(monkeypatch):
    """Degenerate bbox → match still returned but ``bbox`` key absent."""
    _install_mock(
        monkeypatch,
        response={
            "CelebrityFaces": [
                {
                    "Name": "Boxless Celeb",
                    "MatchConfidence": 99.0,
                    "Face": {"BoundingBox": {
                        "Left": 0.1, "Top": 0.1, "Width": 0.0, "Height": 0.0,
                    }},
                },
            ]
        },
    )
    result = rekognition_celebrities(_JPEG_B64, request_id="r1")
    assert len(result["celebrities"]) == 1
    # bbox was zero-area → projection dropped it.
    assert "bbox" not in result["celebrities"][0]


def test_malformed_base64_returns_error():
    """Bad base64 input → IMAGE_BYTES_MISSING without any AWS call."""
    result = rekognition_celebrities("not valid base64!!!", request_id="r1")
    assert result["error_code"] == "IMAGE_BYTES_MISSING"


def test_throttling_returns_error(monkeypatch):
    """Service throttle → BEDROCK_THROTTLED error dict."""
    _install_mock(
        monkeypatch,
        side_effect=ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "slow"}},
            "RecognizeCelebrities",
        ),
    )
    result = rekognition_celebrities(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "BEDROCK_THROTTLED"


def test_empty_response_is_empty_list(monkeypatch):
    """No matches found → empty ``celebrities`` list (not an error)."""
    _install_mock(monkeypatch, response={"CelebrityFaces": []})
    result = rekognition_celebrities(_JPEG_B64, request_id="r1")
    assert result["celebrities"] == []
