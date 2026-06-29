"""Unit tests for src.alerts"""

from unittest.mock import MagicMock, patch

import pytest

from src.alerts import Alert, AlertPublisher


class TestAlertPublisher:
    def test_publish_success(self):
        pub = AlertPublisher()
        pub._sns = MagicMock()
        alert = Alert(
            image_id="img-1", s3_uri="s3://b/k",
            alert_type="HIGH_CONFIDENCE_AI_GENERATED",
            probability_score=0.9,
        )
        assert pub.publish(alert, request_id="r1") is True
        pub._sns.publish.assert_called_once()

    def test_publish_never_raises_on_failure(self):
        pub = AlertPublisher()
        pub._sns = MagicMock()
        pub._sns.publish.side_effect = RuntimeError("SNS down")
        alert = Alert(
            image_id="img-1", s3_uri="s3://b/k",
            alert_type="SIGNATURE_VERIFICATION_FAILED",
        )
        # Must return False but not raise
        assert pub.publish(alert, request_id="r1") is False

    def test_subject_mapped_by_type(self):
        pub = AlertPublisher()
        pub._sns = MagicMock()
        pub.publish(
            Alert(image_id="i", s3_uri="s", alert_type="HIGH_CONFIDENCE_AI_GENERATED"),
            request_id="r",
        )
        args, kwargs = pub._sns.publish.call_args
        assert "High-Risk" in kwargs["Subject"]

        pub._sns.reset_mock()
        pub.publish(
            Alert(image_id="i", s3_uri="s", alert_type="SIGNATURE_VERIFICATION_FAILED"),
            request_id="r",
        )
        args, kwargs = pub._sns.publish.call_args
        assert "C2PA" in kwargs["Subject"]
