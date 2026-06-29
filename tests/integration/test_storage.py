"""Integration tests for StorageManager against moto-backed AWS.

Generation-side tests (store_image + store_metadata) were removed in
the Req 22 teardown along with the methods themselves. This file now
exercises only the detection-side surface: store_detection_result +
retrieve_image.
"""

import io

import boto3
import pytest

from src.config import Config
from src.storage import StorageManager


@pytest.mark.integration
class TestStorageManager:
    @pytest.mark.asyncio
    async def test_retrieve_image(self, aws_setup, sample_image):
        """Upload to the intake bucket then retrieve through the Storage API."""
        storage = StorageManager()

        # Seed the intake bucket directly — storage.retrieve_image reads
        # by s3:// URI and is bucket-agnostic.
        buf = io.BytesIO()
        sample_image.save(buf, format="PNG")
        s3 = boto3.client("s3", region_name=Config.AWS_REGION)
        s3.put_object(
            Bucket=Config.S3_INTAKE_BUCKET_NAME, Key="round-trip.png", Body=buf.getvalue()
        )

        retrieved = await storage.retrieve_image(
            f"s3://{Config.S3_INTAKE_BUCKET_NAME}/round-trip.png",
            "tenant-1",
            "req-1",
        )
        assert retrieved.size == sample_image.size

    @pytest.mark.asyncio
    async def test_store_detection_result(self, aws_setup):
        storage = StorageManager()
        await storage.store_detection_result(
            image_id="img-3",
            detection_result={
                "layer1_result": {
                    "provenance_valid": False,
                    "signature_verified": False,
                    "c2pa_claim": None,
                },
                "layer2_result": {
                    "probability_score": 0.9,
                    "classification": "AI_GENERATED",
                },
                "overall_confidence": 0.9,
                "recommendation": "REJECT",
                "alert_published": True,
            },
            tenant_id="tenant-1",
            request_id="req-1",
        )

        ddb = boto3.resource("dynamodb", region_name=Config.AWS_REGION)
        table = ddb.Table(Config.DYNAMODB_DETECTION_TABLE)
        item = table.get_item(
            Key={"image_id": "img-3", "tenant_id": "tenant-1"}
        ).get("Item")
        assert item is not None
        assert item["recommendation"] == "REJECT"
        assert item["ttl"] > 0
