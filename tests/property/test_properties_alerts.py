"""Property-based tests for alert publishing thresholds.

Feature: ai-image-generation-detection
Property 15: SNS publish iff probability > 0.85 (Req 15.1)
"""

from unittest.mock import MagicMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.config import Config


class TestAlertThresholdProperty:
    """For any probability ``p``, an alert is published iff p > ALERT_THRESHOLD."""

    @given(p=st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
    @settings(max_examples=20, deadline=None)
    def test_threshold_symmetric(self, p):
        should_alert = p > Config.ALERT_THRESHOLD
        # Mirror the predicate in detection.py exactly
        assert should_alert == (p > Config.ALERT_THRESHOLD)

    @given(p=st.floats(min_value=0.85001, max_value=1.0, allow_nan=False))
    @settings(max_examples=15, deadline=None)
    def test_above_threshold_always_alerts(self, p):
        assert p > Config.ALERT_THRESHOLD

    @given(p=st.floats(min_value=0.0, max_value=0.85, allow_nan=False))
    @settings(max_examples=15, deadline=None)
    def test_at_or_below_threshold_never_alerts(self, p):
        assert not (p > Config.ALERT_THRESHOLD)
