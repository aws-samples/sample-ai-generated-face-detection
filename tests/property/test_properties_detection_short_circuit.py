"""Property-based tests for the EXIF + C2PA short-circuits in
``src.detection.DetectionPipeline.detect_image`` (Req 41.2, 41.4).

Both properties patch out the real AWS dependencies and the
``extract_exif`` helper so Hypothesis can sweep the decision space
without synthesising real EXIF bytes on every example. The contract
we're validating is strictly behavioural:

* Property 26 — for any image where ``extract_exif`` returns
  ``is_recent_exif=True``, ``detect_image`` must return
  ``classification != "AI_GENERATED"``. In other words, the EXIF
  fast-path always wins over any downstream signal.
* Property 27 — for any image where the EXIF fast-path does NOT fire
  and C2PA returns both ``signature_valid=True`` and
  ``ai_generated_claim=True``, ``detect_image`` must return
  ``classification != "NATURAL"``. The C2PA AI-claim fast-path always
  wins over a natural ensemble verdict.

SageMaker is configured with a probability drawn from a wide range so
Hypothesis explores every ensemble outcome; neither property allows the
ensemble to override the fast-path.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from src.detection import DetectionPipeline
from src.exif import ExifInfo
from src.provenance import ProvenanceVerificationResult


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _blank_image() -> Image.Image:
    return Image.new("RGB", (8, 8), color=(180, 180, 180))


def _make_pipeline(
    *,
    exif: ExifInfo,
    provenance: ProvenanceVerificationResult,
    sagemaker_probability: float,
) -> DetectionPipeline:
    """Build a DetectionPipeline with every external dep mocked.

    ``sagemaker_probability`` is what the ensemble would return if it
    were called — the property tests deliberately let Hypothesis pick
    values across 0.0–1.0 to make sure neither fast-path is influenced
    by the ensemble outcome.
    """
    pipeline = DetectionPipeline.__new__(DetectionPipeline)

    storage = MagicMock()
    storage.retrieve_image = AsyncMock(return_value=_blank_image())
    storage.store_detection_result = AsyncMock(return_value=None)
    pipeline._storage = storage

    provenance_verifier = MagicMock()
    provenance_verifier.verify_provenance = AsyncMock(return_value=provenance)
    pipeline._provenance = provenance_verifier

    alerts = MagicMock()
    alerts.publish = MagicMock(return_value=True)
    pipeline._alerts = alerts

    sagemaker = MagicMock()
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"ai_generated_probability": sagemaker_probability}
    ).encode()
    sagemaker.invoke_endpoint.return_value = {"Body": body}
    pipeline._sagemaker = sagemaker

    rate_limiter = MagicMock()
    rate_limiter.check = MagicMock(return_value=None)
    pipeline._rate_limiter = rate_limiter

    return pipeline


# A broadly permissive strategy for non-empty make / model strings. We
# constrain to printable characters so the evidence bullet stays
# readable — the fast-path itself doesn't care about the content.
_TEXT = st.text(
    alphabet=st.characters(min_codepoint=32, max_codepoint=126),
    min_size=1,
    max_size=20,
).map(lambda s: s.strip() or "X")


# ---------------------------------------------------------------------------
# Feature: ai-image-generation-detection, Property 26: EXIF fast-path NOT AI_GENERATED
# ---------------------------------------------------------------------------


class TestProperty26_RecentExifNotAiGenerated:
    """For any image where ``extract_exif`` returns ``is_recent_exif=True``,
    ``DetectionPipeline.detect_image`` returns
    ``classification != "AI_GENERATED"``.

    Validates: Requirement 41.2.
    """

    @given(
        make=_TEXT,
        model=_TEXT,
        age_days=st.integers(min_value=0, max_value=730),
        # Let C2PA freely vary — even when it would assert AI, EXIF wins.
        c2pa_has_metadata=st.booleans(),
        c2pa_sig_valid=st.booleans(),
        c2pa_ai_claim=st.booleans(),
        # Let SageMaker freely vary too — it should never be consulted.
        sagemaker_probability=st.floats(
            min_value=0.0, max_value=1.0, allow_nan=False
        ),
    )
    @settings(
        max_examples=15,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_recent_exif_never_ai_generated(
        self,
        make,
        model,
        age_days,
        c2pa_has_metadata,
        c2pa_sig_valid,
        c2pa_ai_claim,
        sagemaker_probability,
    ):
        exif = ExifInfo(
            has_exif=True,
            make=make,
            model=model,
            gps_present=True,
            datetime_original="2025-01-01T00:00:00",
            age_days=age_days,
            is_recent_exif=True,
        )
        provenance = ProvenanceVerificationResult(
            has_metadata=c2pa_has_metadata,
            signature_valid=c2pa_sig_valid,
            ai_generated_claim=c2pa_ai_claim,
        )
        pipeline = _make_pipeline(
            exif=exif,
            provenance=provenance,
            sagemaker_probability=sagemaker_probability,
        )

        with patch("src.detection.extract_exif", return_value=exif):
            response = asyncio.run(
                pipeline.detect_image(
                    s3_bucket="bkt",
                    s3_key="tenant-1/img.png",
                    image_id="img-prop26",
                    tenant_id="tenant-1",
                    request_id="req-prop26",
                )
            )

        assert response.layer2_result.classification != "AI_GENERATED"
        # SageMaker must not be invoked when the EXIF fast-path decides.
        assert pipeline._sagemaker.invoke_endpoint.call_count == 0


# ---------------------------------------------------------------------------
# Feature: ai-image-generation-detection, Property 27: C2PA Ai-claim fast-path NOT NATURAL
# ---------------------------------------------------------------------------


class TestProperty27_C2paAiClaimNotNatural:
    """For any image where C2PA returns ``signature_valid=True`` AND
    ``ai_generated_claim=True`` AND the EXIF fast-path does NOT fire,
    ``DetectionPipeline.detect_image`` returns
    ``classification != "NATURAL"``.

    Validates: Requirement 41.4.
    """

    @given(
        # ``is_recent_exif=False`` is the pre-condition — the EXIF
        # fast-path must not fire. We still randomise every other EXIF
        # field so Hypothesis can explore partial signals.
        make=st.one_of(st.none(), _TEXT),
        model=st.one_of(st.none(), _TEXT),
        gps_present=st.booleans(),
        age_days=st.one_of(
            st.none(),
            # Out-of-range ages so ``is_recent_exif`` would stay False
            # even if it were recomputed from the fields.
            st.integers(min_value=731, max_value=5000),
            st.integers(min_value=-100, max_value=-1),
        ),
        has_exif=st.booleans(),
        # SageMaker freely varies — it should never be consulted.
        sagemaker_probability=st.floats(
            min_value=0.0, max_value=1.0, allow_nan=False
        ),
    )
    @settings(
        max_examples=15,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_c2pa_ai_claim_never_natural(
        self,
        make,
        model,
        gps_present,
        age_days,
        has_exif,
        sagemaker_probability,
    ):
        exif = ExifInfo(
            has_exif=has_exif,
            make=make,
            model=model,
            gps_present=gps_present,
            datetime_original=None if age_days is None else "2020-01-01T00:00:00",
            age_days=age_days,
            is_recent_exif=False,  # pre-condition
        )
        provenance = ProvenanceVerificationResult(
            has_metadata=True,
            signature_valid=True,
            ai_generated_claim=True,
            confidence_level=1.0,
        )
        pipeline = _make_pipeline(
            exif=exif,
            provenance=provenance,
            sagemaker_probability=sagemaker_probability,
        )

        with patch("src.detection.extract_exif", return_value=exif):
            response = asyncio.run(
                pipeline.detect_image(
                    s3_bucket="bkt",
                    s3_key="tenant-1/img.png",
                    image_id="img-prop27",
                    tenant_id="tenant-1",
                    request_id="req-prop27",
                )
            )

        assert response.layer2_result.classification != "NATURAL"
        # SageMaker must not be invoked when C2PA fast-path decides.
        assert pipeline._sagemaker.invoke_endpoint.call_count == 0
