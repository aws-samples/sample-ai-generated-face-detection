"""SNS alert publisher for the detection pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional

from src.aws_clients import AWSClientsFactory
from src.config import Config
from src.logger import get_logger
from src.utils import retry_with_backoff

logger = get_logger(__name__)


@dataclass
class Alert:
    image_id: str
    s3_uri: str
    alert_type: str  # "HIGH_CONFIDENCE_AI_GENERATED" | "SIGNATURE_VERIFICATION_FAILED"
    probability_score: float = 0.0
    recommended_action: str = "REVIEW_AND_REMOVE"
    tenant_id: str = "default"
    detection_timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    extra: Dict[str, Any] = field(default_factory=dict)


class AlertPublisher:
    def __init__(self) -> None:
        self._sns = AWSClientsFactory.get_sns_client()

    @retry_with_backoff(max_retries=3, base_delay=1, max_delay=8)
    def _publish_raw(self, subject: str, payload: Dict[str, Any]) -> None:
        if not Config.SNS_TOPIC_ARN:
            raise RuntimeError("SNS_TOPIC_ARN not configured")
        self._sns.publish(
            TopicArn=Config.SNS_TOPIC_ARN,
            Subject=subject[:100],
            Message=json.dumps(payload, indent=2, default=str),
        )

    def publish(self, alert: Alert, request_id: Optional[str] = None) -> bool:
        """Publish ``alert`` to SNS. Returns True on success, False on failure.

        Never raises — the detection result is still returned even if alerting
        fails (see Req 15.5 / 24.4 graceful degradation).
        """
        subject = {
            "HIGH_CONFIDENCE_AI_GENERATED": "High-Risk AI-Generated Image Detected",
            "SIGNATURE_VERIFICATION_FAILED": "C2PA Signature Verification Failed",
        }.get(alert.alert_type, "AI Image Detection Alert")

        try:
            self._publish_raw(subject, asdict(alert))
            logger.info(
                f"SNS alert published: {alert.alert_type} image={alert.image_id}",
                extra={"request_id": request_id, "image_id": alert.image_id,
                       "tenant_id": alert.tenant_id},
            )
            return True
        except Exception as exc:  # noqa: BLE001 - best effort
            logger.error(
                f"SNS publish failed after retries: {exc}",
                extra={"request_id": request_id, "image_id": alert.image_id,
                       "tenant_id": alert.tenant_id},
            )
            return False
