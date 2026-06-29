"""Property-based tests: detection response completeness + Layer1→Layer2 fallback.

Feature: ai-image-generation-detection
Property 14: DetectionResponse contains all required fields (Req 14.1)
Property 21: valid C2PA manifest => layer1_valid; invalid => falls through to Layer 2 (Req 12.2-12.5)
Property 22: Layer 2 always invoked when Layer 1 does not succeed (Req 22)
Property 23: Detection result TTL ≈ now + 180d (Req 14.4)
"""

import time
from datetime import datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from src.config import Config
from src.detection import (
    DetectionResponse,
    Layer1Result,
    Layer2Result,
    _combine,
    _is_ai_claim,
)
from src.utils import calculate_ttl


class TestResponseSchemaProperty:
    @given(
        prob=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        l1_valid=st.booleans(),
        l1_sig_ok=st.booleans(),
    )
    @settings(max_examples=15, deadline=None)
    def test_response_dict_has_required_keys(self, prob, l1_valid, l1_sig_ok):
        l1 = Layer1Result(provenance_valid=l1_valid, signature_verified=l1_sig_ok, c2pa_claim=None)
        classification = (
            "AI_GENERATED" if prob > Config.AI_GENERATED_THRESHOLD
            else "UNCERTAIN" if prob >= Config.UNCERTAIN_THRESHOLD_LOW
            else "NATURAL"
        )
        l2 = Layer2Result(probability_score=prob, classification=classification)

        response = DetectionResponse(
            image_id="img",
            detection_timestamp=datetime.utcnow(),
            layer1_result=l1,
            layer2_result=l2,
            overall_confidence=prob,
            recommendation="ACCEPT",
            request_id="r",
        )

        d = response.to_dict()
        for key in (
            "image_id", "detection_timestamp",
            "layer1_result", "layer2_result",
            "overall_confidence", "recommendation", "request_id",
        ):
            assert key in d
        # Layer 1 and 2 sub-dicts have their own required keys
        for key in ("provenance_valid", "signature_verified", "c2pa_claim"):
            assert key in d["layer1_result"]
        for key in ("probability_score", "classification"):
            assert key in d["layer2_result"]


class TestLayerFallbackProperty:
    """Property 22: when Layer 1 does not report valid + signed provenance,
    the combined result must use Layer 2 probability.
    """

    @given(
        l1_valid=st.booleans(),
        l1_sig_ok=st.booleans(),
        prob=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @settings(max_examples=15, deadline=None)
    def test_fallback_to_layer2_when_layer1_not_both_valid(self, l1_valid, l1_sig_ok, prob):
        l1 = Layer1Result(provenance_valid=l1_valid, signature_verified=l1_sig_ok, c2pa_claim=None)
        l2 = Layer2Result(probability_score=prob, classification="UNCERTAIN")
        confidence, _rec = _combine(l1, l2)

        if l1_valid and l1_sig_ok:
            assert confidence == 0.95  # Layer 1 used
        else:
            assert confidence == prob  # Layer 2 used


class TestClaimDetection:
    @given(claim=st.one_of(
        st.none(),
        st.just("AI Generated"),
        st.just("ai generated"),
        st.just("AI-Generated"),
        st.text(min_size=1, max_size=30).filter(lambda s: "ai" not in s.lower()),
    ))
    @settings(max_examples=15, deadline=None)
    def test_claim_predicate_matches_design(self, claim):
        expected = bool(claim) and "ai" in claim.lower()
        assert _is_ai_claim(claim) == expected


class TestDetectionTtlProperty:
    """Property 23: detection TTL ≈ now + DETECTION_RETENTION_DAYS (180d default)."""

    def test_ttl_is_detection_retention(self):
        now = int(time.time())
        ttl = calculate_ttl(Config.DETECTION_RETENTION_DAYS)
        expected = now + Config.DETECTION_RETENTION_DAYS * 86400
        assert abs(ttl - expected) < 5
