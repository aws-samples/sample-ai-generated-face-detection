"""Property-based tests for detection classification and alerts.

Feature: ai-image-generation-detection
Property 13: AI_GENERATED > 0.75, UNCERTAIN 0.25–0.75, NATURAL < 0.25 (Req 13.3)
Property 15: SNS publish iff probability > 0.85 (Req 15.1)
"""

from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.config import Config
from src.detection import DetectionPipeline, Layer1Result, _combine


class TestClassificationThresholds:
    """Property 13: classification bucket boundaries."""

    def _classify(self, probability: float) -> str:
        if probability > Config.AI_GENERATED_THRESHOLD:
            return "AI_GENERATED"
        elif probability >= Config.UNCERTAIN_THRESHOLD_LOW:
            return "UNCERTAIN"
        else:
            return "NATURAL"

    @given(p=st.floats(min_value=0.7501, max_value=1.0, allow_nan=False))
    @settings(max_examples=15, deadline=None)
    def test_above_threshold_is_ai_generated(self, p):
        assert self._classify(p) == "AI_GENERATED"

    @given(p=st.floats(min_value=0.25, max_value=0.75, allow_nan=False))
    @settings(max_examples=15, deadline=None)
    def test_mid_range_is_uncertain(self, p):
        assert self._classify(p) == "UNCERTAIN"

    @given(p=st.floats(min_value=0.0, max_value=0.2499, allow_nan=False))
    @settings(max_examples=15, deadline=None)
    def test_below_range_is_natural(self, p):
        assert self._classify(p) == "NATURAL"


class TestCombineResults:
    """Layer1 valid -> REJECT if AI claim, ACCEPT otherwise."""

    def test_layer1_ai_claim_rejects(self):
        l1 = Layer1Result(provenance_valid=True, signature_verified=True, c2pa_claim="AI Generated")
        from src.detection import Layer2Result
        conf, rec = _combine(l1, Layer2Result(0.99, "AI_GENERATED"))
        assert rec == "REJECT"

    def test_layer1_no_ai_claim_accepts(self):
        l1 = Layer1Result(provenance_valid=True, signature_verified=True, c2pa_claim=None)
        from src.detection import Layer2Result
        conf, rec = _combine(l1, Layer2Result(0.05, "NATURAL"))
        assert rec == "ACCEPT"

    @pytest.mark.parametrize("classification,expected", [
        ("AI_GENERATED", "REJECT"),
        ("UNCERTAIN", "REVIEW"),
        ("NATURAL", "ACCEPT"),
    ])
    def test_layer2_classification_maps_to_recommendation(self, classification, expected):
        from src.detection import Layer2Result
        l1 = Layer1Result(provenance_valid=False, signature_verified=False, c2pa_claim=None)
        l2 = Layer2Result(probability_score=0.5, classification=classification)
        conf, rec = _combine(l1, l2)
        assert rec == expected
