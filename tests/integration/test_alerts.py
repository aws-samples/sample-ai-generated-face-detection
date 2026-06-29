"""Integration tests for AlertPublisher against moto SNS (Property 15)."""

import pytest

from src.alerts import Alert, AlertPublisher


@pytest.mark.integration
class TestAlertPublisherIntegration:
    def test_publish_real_sns(self, aws_setup):
        pub = AlertPublisher()
        result = pub.publish(
            Alert(
                image_id="img-1",
                s3_uri="s3://bucket/key",
                alert_type="HIGH_CONFIDENCE_AI_GENERATED",
                probability_score=0.95,
                tenant_id="tenant-1",
            ),
            request_id="r1",
        )
        assert result is True
