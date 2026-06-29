"""Storage module — detection-only surface.

Original file carried both generation-side methods (``store_image``,
``store_metadata``) and detection-side methods. The generation path is
gone (see the Req 22 teardown in ``design.md``), so this module now
only exposes what detection actually calls: ``retrieve_image`` (read
from the intake bucket) and ``store_detection_result`` (write the
Evidence_Record to DynamoDB).

Keeping ``StorageManager`` as a class rather than free functions
because the agent pipeline construction paths already instantiate it
and swapping to module-level would ripple through a dozen call sites
for zero functional win.
"""

from __future__ import annotations

import io
from datetime import datetime
from decimal import Decimal
from typing import Dict

from PIL import Image

from src.aws_clients import AWSClientsFactory
from src.config import Config
from src.exceptions import StorageError
from src.logger import get_logger
from src.utils import calculate_ttl

logger = get_logger(__name__)


def _to_dynamodb_safe(value):
    """Recursively convert Python floats to Decimal for DynamoDB.

    DynamoDB's SDK rejects ``float``; attribute values must be
    ``Decimal``. NaN/Inf collapse to 0 — they're bugs in the
    caller's data either way, but DynamoDB would reject them with
    a less informative error.
    """
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return Decimal("0")
        return Decimal(str(value))
    if isinstance(value, dict):
        return {k: _to_dynamodb_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_dynamodb_safe(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_dynamodb_safe(v) for v in value)
    return value


class StorageManager:
    """Detection-side S3 + DynamoDB surface.

    Two methods:

    * :meth:`retrieve_image` — fetch an uploaded image from S3 for
      analysis. Accepts any bucket/key pair; the intake bucket is the
      expected source but the method itself is bucket-agnostic so
      re-analysing a past upload from a different bucket still works.
    * :meth:`store_detection_result` — write one Evidence_Record row
      to the ``ai-detection-results`` table.

    The generation-era ``store_image`` and ``store_metadata`` methods
    were removed in the Req 22 teardown. If future work needs a
    StorageManager.put path, prefer a new explicit method (e.g.
    ``store_intake_image``) rather than resurrecting those names —
    they had a lot of generation-specific metadata baked in.
    """

    def __init__(self):
        self.s3_client = AWSClientsFactory.get_s3_client()
        self.dynamodb_resource = AWSClientsFactory.get_dynamodb_resource()
        self.detection_table_name = Config.DYNAMODB_DETECTION_TABLE

    async def retrieve_image(
        self, s3_uri: str, tenant_id: str, request_id: str
    ) -> Image.Image:
        """Download an image from S3 and return a decoded Pillow handle.

        The input ``s3_uri`` is any standard ``s3://bucket/key`` form.
        We deliberately don't constrain it to the intake bucket so the
        re-analyze UI path (which can point at arbitrary S3 URIs a
        user has already uploaded) keeps working.
        """

        try:
            parts = s3_uri.replace("s3://", "").split("/", 1)
            bucket = parts[0]
            key = parts[1]

            response = self.s3_client.get_object(Bucket=bucket, Key=key)
            image_bytes = response["Body"].read()

            image = Image.open(io.BytesIO(image_bytes))

            logger.info(
                f"Image retrieved from S3: {s3_uri}",
                extra={"request_id": request_id, "tenant_id": tenant_id},
            )

            return image

        except Exception as e:
            logger.error(
                f"Failed to retrieve image from S3: {str(e)}",
                extra={"request_id": request_id},
            )
            raise StorageError(f"Failed to retrieve image from S3: {str(e)}")

    async def store_detection_result(
        self,
        image_id: str,
        detection_result: Dict,
        tenant_id: str,
        request_id: str,
    ) -> None:
        """Persist one Evidence_Record to the detection-results table.

        The agent's combiner owns its own write path with the content-
        hash idempotency guard (Req 15). This method is reserved for
        the legacy detection pipeline's write path — kept functional
        because ``src/detection.py::DetectionPipeline`` still calls it
        when ``USE_AGENT`` is off.
        """

        try:
            table = self.dynamodb_resource.Table(self.detection_table_name)

            timestamp = datetime.utcnow()
            ttl = calculate_ttl(Config.DETECTION_RETENTION_DAYS)

            item = {
                "image_id": image_id,
                "tenant_id": tenant_id,
                "detection_timestamp": timestamp.isoformat(),
                "layer1_result": detection_result.get("layer1_result", {}),
                "layer2_result": detection_result.get("layer2_result", {}),
                "overall_confidence": detection_result.get("overall_confidence", 0.0),
                "recommendation": detection_result.get("recommendation", "ACCEPT"),
                "alert_published": detection_result.get("alert_published", False),
                "ttl": ttl,
            }

            table.put_item(Item=_to_dynamodb_safe(item))

            logger.info(
                f"Detection result stored in DynamoDB for image {image_id}",
                extra={
                    "request_id": request_id,
                    "image_id": image_id,
                    "tenant_id": tenant_id,
                },
            )

        except Exception as e:
            logger.error(
                f"Failed to store detection result in DynamoDB: {str(e)}",
                extra={"request_id": request_id, "image_id": image_id},
            )
            raise StorageError(
                f"Failed to store detection result in DynamoDB: {str(e)}"
            )
