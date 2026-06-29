"""Unit tests for the EXIF + C2PA short-circuits in
``src.detection.DetectionPipeline.detect_image`` (Req 41.1–41.8).

The goal of every test here is to isolate the short-circuit branching
from the real AWS dependencies. We replace:

* ``self._storage.retrieve_image``   — returns an in-memory PIL image
* ``self._storage.store_detection_result`` — records the write so we can
  assert exactly one row per request
* ``self._provenance.verify_provenance`` — returns a fabricated
  :class:`~src.provenance.ProvenanceVerificationResult`
* ``self._sagemaker.invoke_endpoint`` — counted, never called on the
  fast-paths
* ``self._alerts.publish`` — recorded to assert the HIGH_CONFIDENCE alert
* ``src.detection.extract_exif`` — mocked to return a prefabricated
  :class:`~src.exif.ExifInfo`

This keeps the tests fast (no boto3 round-trips, no moto) and focused
on the branching logic itself.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from src.detection import DetectionPipeline
from src.exif import ExifInfo
from src.provenance import ProvenanceVerificationResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _blank_image() -> Image.Image:
    """Synthesise a tiny RGB image. Shape doesn't matter — validation
    inside ``detect_image`` only checks format + dimensions + size."""
    return Image.new("RGB", (8, 8), color=(200, 200, 200))


def _exif_recent() -> ExifInfo:
    """The EXIF fast-path trigger: Pixel 8 + GPS + 30 days old."""
    return ExifInfo(
        has_exif=True,
        make="Google",
        model="Pixel 8",
        gps_present=True,
        datetime_original="2025-01-01T12:00:00",
        age_days=30,
        is_recent_exif=True,
    )


def _exif_empty() -> ExifInfo:
    """No usable EXIF — neither short-circuit fires from here."""
    return ExifInfo(
        has_exif=False,
        make=None,
        model=None,
        gps_present=False,
        datetime_original=None,
        age_days=None,
        is_recent_exif=False,
    )


def _provenance_ai() -> ProvenanceVerificationResult:
    """C2PA says: valid signature + AI claim asserted."""
    return ProvenanceVerificationResult(
        has_metadata=True,
        signature_valid=True,
        ai_generated_claim=True,
        confidence_level=1.0,
    )


def _provenance_empty() -> ProvenanceVerificationResult:
    """No C2PA metadata at all — ensemble should run."""
    return ProvenanceVerificationResult(has_metadata=False)


def _build_pipeline(
    *,
    exif: ExifInfo,
    provenance: ProvenanceVerificationResult,
    sagemaker_probability: float = 0.5,
):
    """Construct a :class:`DetectionPipeline` with every external
    dependency replaced by a cheap mock.

    Returns a tuple ``(pipeline, handles)`` where ``handles`` is a
    namespace of the individual mocks so tests can assert on them.
    """
    pipeline = DetectionPipeline.__new__(DetectionPipeline)

    # -- storage: retrieve returns a PIL image; store records calls
    image = _blank_image()
    storage = MagicMock()
    storage.retrieve_image = AsyncMock(return_value=image)
    storage.store_detection_result = AsyncMock(return_value=None)
    pipeline._storage = storage

    # -- provenance verifier
    provenance_verifier = MagicMock()
    provenance_verifier.verify_provenance = AsyncMock(return_value=provenance)
    pipeline._provenance = provenance_verifier

    # -- alerts
    alerts = MagicMock()
    alerts.publish = MagicMock(return_value=True)
    pipeline._alerts = alerts

    # -- SageMaker runtime client. The ensemble path reads
    #    ``response["Body"].read()`` and parses JSON. We only get here
    #    on the "neither fires" test; for the fast-paths we simply
    #    assert it was never called.
    import json as _json
    sagemaker = MagicMock()
    body = MagicMock()
    body.read.return_value = _json.dumps(
        {"ai_generated_probability": sagemaker_probability}
    ).encode()
    sagemaker.invoke_endpoint.return_value = {"Body": body}
    pipeline._sagemaker = sagemaker

    # -- rate limiter: no-op. Only invoked on the ensemble path.
    rate_limiter = MagicMock()
    rate_limiter.check = MagicMock(return_value=None)
    pipeline._rate_limiter = rate_limiter

    handles = MagicMock()
    handles.storage = storage
    handles.provenance = provenance_verifier
    handles.alerts = alerts
    handles.sagemaker = sagemaker
    handles.rate_limiter = rate_limiter
    handles.exif = exif

    return pipeline, handles


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestExifFastPath:
    """Req 41.1, 41.2, 41.7, 41.8 — EXIF fast-path."""

    @pytest.mark.asyncio
    async def test_returns_natural_and_skips_sagemaker(self):
        pipeline, h = _build_pipeline(
            exif=_exif_recent(),
            provenance=_provenance_empty(),
        )

        with patch("src.detection.extract_exif", return_value=h.exif):
            response = await pipeline.detect_image(
                s3_bucket="bkt",
                s3_key="tenant-1/img.png",
                image_id="img-1",
                tenant_id="tenant-1",
                request_id="req-1",
            )

        assert response.layer2_result.classification == "NATURAL"
        assert response.layer2_result.probability_score == 0.05
        assert response.recommendation == "ACCEPT"
        # Req 41.7 — evidence bullet identifies the signal.
        assert response.layer2_result.evidence is not None
        assert any(
            "EXIF fast-path" in line for line in response.layer2_result.evidence
        )
        # Req 41.2 — no SageMaker invocation.
        assert h.sagemaker.invoke_endpoint.call_count == 0
        # Req 41.8 — exactly one DDB write.
        assert h.storage.store_detection_result.await_count == 1
        # EXIF fast-path must NOT consult C2PA either (avoids the
        # SIGNATURE_VERIFICATION_FAILED alert from ``_layer1``).
        assert h.provenance.verify_provenance.await_count == 0


class TestC2paFastPath:
    """Req 41.3, 41.4, 41.7, 41.8 — C2PA fast-path."""

    @pytest.mark.asyncio
    async def test_returns_ai_generated_and_publishes_alert(self):
        pipeline, h = _build_pipeline(
            exif=_exif_empty(),
            provenance=_provenance_ai(),
        )

        with patch("src.detection.extract_exif", return_value=h.exif):
            response = await pipeline.detect_image(
                s3_bucket="bkt",
                s3_key="tenant-1/img.png",
                image_id="img-2",
                tenant_id="tenant-1",
                request_id="req-2",
            )

        assert response.layer2_result.classification == "AI_GENERATED"
        assert response.layer2_result.probability_score == 0.98
        assert response.recommendation == "REJECT"
        # Req 41.7 — evidence bullet.
        assert response.layer2_result.evidence is not None
        assert any(
            "C2PA fast-path" in line for line in response.layer2_result.evidence
        )
        # Req 41.4 — no SageMaker invocation.
        assert h.sagemaker.invoke_endpoint.call_count == 0
        # HIGH_CONFIDENCE_AI_GENERATED alert published exactly once.
        assert h.alerts.publish.call_count == 1
        alert = h.alerts.publish.call_args.args[0]
        assert alert.alert_type == "HIGH_CONFIDENCE_AI_GENERATED"
        assert alert.probability_score == 0.98
        # Req 41.8 — DDB write.
        assert h.storage.store_detection_result.await_count == 1


class TestNeitherFires:
    """Req 41.5 — fall through to the ensemble when no fast-path fires."""

    @pytest.mark.asyncio
    async def test_ensemble_is_called(self):
        pipeline, h = _build_pipeline(
            exif=_exif_empty(),
            provenance=_provenance_empty(),
            sagemaker_probability=0.92,
        )

        with patch("src.detection.extract_exif", return_value=h.exif):
            response = await pipeline.detect_image(
                s3_bucket="bkt",
                s3_key="tenant-1/img.png",
                image_id="img-3",
                tenant_id="tenant-1",
                request_id="req-3",
            )

        # SageMaker was invoked (at least the primary endpoint).
        assert h.sagemaker.invoke_endpoint.call_count >= 1
        # Classification came from the ensemble (prob 0.92 > 0.75 => AI_GENERATED).
        assert response.layer2_result.classification == "AI_GENERATED"
        # Evidence is NOT populated on the legacy ensemble path (stays
        # None — only the fast-paths and the agent path write it).
        assert response.layer2_result.evidence is None


class TestPriority:
    """When both signals would fire, EXIF wins (it runs first)."""

    @pytest.mark.asyncio
    async def test_exif_wins_over_c2pa(self):
        pipeline, h = _build_pipeline(
            exif=_exif_recent(),
            provenance=_provenance_ai(),
        )

        with patch("src.detection.extract_exif", return_value=h.exif):
            response = await pipeline.detect_image(
                s3_bucket="bkt",
                s3_key="tenant-1/img.png",
                image_id="img-4",
                tenant_id="tenant-1",
                request_id="req-4",
            )

        # EXIF decided — NATURAL, not AI_GENERATED.
        assert response.layer2_result.classification == "NATURAL"
        assert response.layer2_result.probability_score == 0.05
        # C2PA verification must not even have been consulted.
        assert h.provenance.verify_provenance.await_count == 0
        assert h.sagemaker.invoke_endpoint.call_count == 0


class TestEvidenceContent:
    """Req 41.7 — the EXIF evidence bullet embeds make, model, and age."""

    @pytest.mark.asyncio
    async def test_exif_bullet_includes_make_and_model(self):
        pipeline, h = _build_pipeline(
            exif=_exif_recent(),
            provenance=_provenance_empty(),
        )

        with patch("src.detection.extract_exif", return_value=h.exif):
            response = await pipeline.detect_image(
                s3_bucket="bkt",
                s3_key="tenant-1/img.png",
                image_id="img-5",
                tenant_id="tenant-1",
                request_id="req-5",
            )

        assert response.layer2_result.evidence is not None
        bullet = response.layer2_result.evidence[0]
        assert "Google" in bullet
        assert "Pixel 8" in bullet
        assert "GPS present" in bullet
        assert "30d" in bullet

    @pytest.mark.asyncio
    async def test_exif_bullet_notes_absent_gps(self):
        """Req 41.2 — GPS is optional; when absent, the bullet says so."""
        exif_no_gps = ExifInfo(
            has_exif=True,
            make="Google",
            model="Pixel 8",
            gps_present=False,
            datetime_original="2025-02-01T12:00:00",
            age_days=42,
            is_recent_exif=True,  # Make+Model+recent DateTimeOriginal is enough
        )
        pipeline, h = _build_pipeline(
            exif=exif_no_gps,
            provenance=_provenance_empty(),
        )

        with patch("src.detection.extract_exif", return_value=h.exif):
            response = await pipeline.detect_image(
                s3_bucket="bkt",
                s3_key="tenant-1/img.png",
                image_id="img-5b",
                tenant_id="tenant-1",
                request_id="req-5b",
            )

        assert response.layer2_result.classification == "NATURAL"
        assert response.layer2_result.evidence is not None
        bullet = response.layer2_result.evidence[0]
        assert "Google" in bullet
        assert "Pixel 8" in bullet
        assert "GPS absent" in bullet
        assert h.sagemaker.invoke_endpoint.call_count == 0


class TestPersistedRowShape:
    """Req 41.8 — the stored row carries the chosen classification."""

    @pytest.mark.asyncio
    async def test_exif_fast_path_stored_row_is_natural(self):
        pipeline, h = _build_pipeline(
            exif=_exif_recent(),
            provenance=_provenance_empty(),
        )

        with patch("src.detection.extract_exif", return_value=h.exif):
            await pipeline.detect_image(
                s3_bucket="bkt",
                s3_key="tenant-1/img.png",
                image_id="img-6",
                tenant_id="tenant-1",
                request_id="req-6",
            )

        # The second positional arg to store_detection_result is the dict.
        call = h.storage.store_detection_result.await_args
        stored = call.args[1]
        assert stored["layer2_result"]["classification"] == "NATURAL"
        assert stored["layer2_result"]["probability_score"] == 0.05
        assert stored["recommendation"] == "ACCEPT"
        assert stored["alert_published"] is False

    @pytest.mark.asyncio
    async def test_c2pa_fast_path_stored_row_is_ai_generated(self):
        pipeline, h = _build_pipeline(
            exif=_exif_empty(),
            provenance=_provenance_ai(),
        )

        with patch("src.detection.extract_exif", return_value=h.exif):
            await pipeline.detect_image(
                s3_bucket="bkt",
                s3_key="tenant-1/img.png",
                image_id="img-7",
                tenant_id="tenant-1",
                request_id="req-7",
            )

        call = h.storage.store_detection_result.await_args
        stored = call.args[1]
        assert stored["layer2_result"]["classification"] == "AI_GENERATED"
        assert stored["layer2_result"]["probability_score"] == 0.98
        assert stored["recommendation"] == "REJECT"
        assert stored["alert_published"] is True
