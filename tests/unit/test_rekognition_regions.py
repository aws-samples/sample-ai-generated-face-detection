"""Unit tests for ``src.agent.tools.rekognition_regions``.

Covers:
* Top-3 ordering by bbox area.
* Face-only detections.
* Label-only detections (with Instances arrays).
* Both faces and labels merged.
* Neither present → empty list.
* Malformed base64 → IMAGE_BYTES_MISSING error dict.
* Rekognition throttle → BEDROCK_THROTTLED error dict.
* Confidence-threshold filtering.
* Degenerate bounding boxes dropped.

Validates: Requirements 17.2, 17.7
"""

from __future__ import annotations

import base64
import importlib
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

# Importing via ``importlib`` like the other tool tests — the tools
# package ``__init__`` re-exports the function, shadowing the
# module-level attribute when patching ``src.agent.tools.rekognition_regions``
# directly.
rr_module = importlib.import_module("src.agent.tools.rekognition_regions")
from src.agent.tools.rekognition_regions import rekognition_regions

# Tiny valid JPEG byte sequence (1x1 red pixel). Rekognition is
# patched in every test so the actual content doesn't matter, but we
# need something that base64-decodes cleanly for the input validator.
_JPEG_1X1 = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707"
    "07090908"
    "0a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c1c28372"
    "92c30313434"
    "1f27393d38323c2e333432ffdb0043010909090c0b0c180d0d1832211c2132323232"
    "323232323"
    "2323232323232323232323232323232323232323232323232323232323232323232"
    "323232323"
    "232323232ffc00011080001000103012200021101031101ffc4001f000001050101"
    "010101010000000000000000010203040506070809"
    "0a0bffc400b5100002010303020403050504040000017d01020300041105122131"
    "410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a"
    "25262728292a3435363738393a434445464748494a535455565758595a6364656667"
    "68696a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7"
    "a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4"
    "e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffc4001f010003010101010101010101000"
    "00000000000010203040506070809"
    "0a0bffc400b5110002010204040304070504040001027700010203110405213106"
    "1241510761711322328108144291a1b1c109233352f0156272d10a162434e125f11"
    "71718191a262728292a35363738393a434445464748494a535455565758595a6364"
    "65666768696a737475767778797a82838485868788898a92939495969798999aa2a"
    "3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9"
    "dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c03010002110311003f00"
    "fbfca28a2800ffd9"
)
_JPEG_B64 = base64.b64encode(_JPEG_1X1).decode("ascii")


def _mk_rek_response(faces=None, labels=None) -> Dict[str, Any]:
    """Helper to stand up the two-call Rekognition response pair."""
    return {
        "detect_faces": {"FaceDetails": faces or []},
        "detect_labels": {"Labels": labels or []},
    }


def _install_rek_mock(monkeypatch, responses: Dict[str, Any]):
    """Patch ``rekognition_regions.boto3.client`` to return a mock."""
    fake_client = MagicMock()
    fake_client.detect_faces.return_value = responses["detect_faces"]
    fake_client.detect_labels.return_value = responses["detect_labels"]
    monkeypatch.setattr(
        rr_module.boto3, "client", MagicMock(return_value=fake_client)
    )
    return fake_client


def test_top3_by_area_ordering(monkeypatch):
    """Regions returned in order of bbox area, capped at 3."""
    _install_rek_mock(
        monkeypatch,
        _mk_rek_response(
            faces=[
                {
                    "Confidence": 99.0,
                    "BoundingBox": {"Left": 0.1, "Top": 0.1, "Width": 0.2, "Height": 0.2},
                }
            ],
            labels=[
                {
                    "Name": "Person",
                    "Instances": [
                        {
                            "Confidence": 99.0,
                            # area = 0.5 * 0.4 = 0.20 — largest
                            "BoundingBox": {"Left": 0.1, "Top": 0.1, "Width": 0.5, "Height": 0.4},
                        },
                        {
                            "Confidence": 99.0,
                            # area = 0.1 * 0.1 = 0.01 — smallest
                            "BoundingBox": {"Left": 0.0, "Top": 0.0, "Width": 0.1, "Height": 0.1},
                        },
                    ],
                },
                {
                    "Name": "Clothing",
                    "Instances": [
                        {
                            "Confidence": 99.0,
                            # area = 0.3 * 0.3 = 0.09
                            "BoundingBox": {"Left": 0.2, "Top": 0.2, "Width": 0.3, "Height": 0.3},
                        }
                    ],
                },
            ],
        ),
    )

    result = rekognition_regions(_JPEG_B64, request_id="r1")

    regions: List[Dict[str, Any]] = result["regions"]
    assert len(regions) == 3
    # Largest first. The "person" (area 0.20) beats everything.
    assert regions[0]["label"] == "person"
    # Bounds sanity — normalised [x, y, w, h] in [0, 1].
    for r in regions:
        assert len(r["bbox"]) == 4
        assert all(0.0 <= v <= 1.0 for v in r["bbox"])
        assert r["bbox"][2] > 0.0 and r["bbox"][3] > 0.0
    # internal ``area`` key must be stripped before return.
    assert all("area" not in r for r in regions)


def test_face_only(monkeypatch):
    """DetectFaces returns data but DetectLabels is empty."""
    _install_rek_mock(
        monkeypatch,
        _mk_rek_response(
            faces=[
                {
                    "Confidence": 95.0,
                    "BoundingBox": {"Left": 0.1, "Top": 0.1, "Width": 0.3, "Height": 0.4},
                }
            ],
        ),
    )
    result = rekognition_regions(_JPEG_B64, request_id="r1")
    assert len(result["regions"]) == 1
    assert result["regions"][0]["label"] == "face"


def test_label_only(monkeypatch):
    """DetectLabels returns instances but no faces."""
    _install_rek_mock(
        monkeypatch,
        _mk_rek_response(
            labels=[
                {
                    "Name": "Dog",
                    "Instances": [
                        {
                            "Confidence": 92.0,
                            "BoundingBox": {"Left": 0.2, "Top": 0.2, "Width": 0.3, "Height": 0.3},
                        }
                    ],
                }
            ]
        ),
    )
    result = rekognition_regions(_JPEG_B64, request_id="r1")
    assert len(result["regions"]) == 1
    assert result["regions"][0]["label"] == "dog"


def test_neither_returns_empty(monkeypatch):
    """No faces and no label instances → empty regions list."""
    _install_rek_mock(monkeypatch, _mk_rek_response())
    result = rekognition_regions(_JPEG_B64, request_id="r1")
    assert result["regions"] == []


def test_malformed_base64_returns_error_dict():
    """Bad base64 input → IMAGE_BYTES_MISSING, not an exception."""
    result = rekognition_regions("!!not valid base64!!", request_id="r1")
    # ``@timed`` still annotates tool_name/duration_ms.
    assert result["tool_name"] == "rekognition_regions"
    assert result["error_code"] == "IMAGE_BYTES_MISSING"


def test_throttling_returns_error_dict(monkeypatch):
    """Rekognition throttle → BEDROCK_THROTTLED error dict."""
    fake_client = MagicMock()
    fake_client.detect_faces.side_effect = ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "slow down"}},
        "DetectFaces",
    )
    monkeypatch.setattr(
        rr_module.boto3, "client", MagicMock(return_value=fake_client)
    )
    result = rekognition_regions(_JPEG_B64, request_id="r1")
    assert result["error_code"] == "BEDROCK_THROTTLED"


def test_low_confidence_filtered(monkeypatch):
    """Faces below the confidence threshold are dropped."""
    _install_rek_mock(
        monkeypatch,
        _mk_rek_response(
            faces=[
                {
                    "Confidence": 50.0,  # below 80 threshold
                    "BoundingBox": {"Left": 0.1, "Top": 0.1, "Width": 0.3, "Height": 0.3},
                },
                {
                    "Confidence": 95.0,
                    "BoundingBox": {"Left": 0.4, "Top": 0.4, "Width": 0.2, "Height": 0.2},
                },
            ]
        ),
    )
    result = rekognition_regions(_JPEG_B64, request_id="r1")
    assert len(result["regions"]) == 1
    assert result["regions"][0]["confidence"] == 0.95


def test_degenerate_bbox_dropped(monkeypatch):
    """Zero-width or zero-height bboxes are rejected."""
    _install_rek_mock(
        monkeypatch,
        _mk_rek_response(
            faces=[
                {
                    "Confidence": 99.0,
                    "BoundingBox": {"Left": 0.1, "Top": 0.1, "Width": 0.0, "Height": 0.5},
                },
                {
                    "Confidence": 99.0,
                    "BoundingBox": {"Left": 0.4, "Top": 0.4, "Width": 0.2, "Height": 0.2},
                },
            ]
        ),
    )
    result = rekognition_regions(_JPEG_B64, request_id="r1")
    assert len(result["regions"]) == 1
