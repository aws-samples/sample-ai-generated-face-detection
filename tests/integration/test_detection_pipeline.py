"""End-to-end detection pipeline test with mocked SageMaker."""

import io
import json
from unittest.mock import MagicMock

import boto3
import pytest

from src.config import Config
from src.detection import DetectionPipeline


@pytest.mark.integration
class TestDetectionPipelineE2E:
    @pytest.mark.asyncio
    async def test_layer2_ai_generated(self, aws_setup, sample_image):
        # Upload image first
        buf = io.BytesIO()
        sample_image.save(buf, format="PNG")
        buf.seek(0)
        s3 = boto3.client("s3", region_name=Config.AWS_REGION)
        s3.put_object(Bucket=Config.S3_BUCKET_NAME, Key="tenant-1/img-1.png", Body=buf.getvalue())

        pipeline = DetectionPipeline()
        sagemaker_mock = MagicMock()
        body = MagicMock()
        body.read.return_value = json.dumps({"ai_generated_probability": 0.92}).encode()
        sagemaker_mock.invoke_endpoint.return_value = {"Body": body}
        pipeline._sagemaker = sagemaker_mock

        response = await pipeline.detect_image(
            s3_bucket=Config.S3_BUCKET_NAME,
            s3_key="tenant-1/img-1.png",
            image_id="img-1",
            tenant_id="tenant-1",
            request_id="req-1",
        )
        assert response.layer2_result.classification == "AI_GENERATED"
        assert response.recommendation == "REJECT"
        # Result stored
        ddb = boto3.resource("dynamodb", region_name=Config.AWS_REGION)
        item = ddb.Table(Config.DYNAMODB_DETECTION_TABLE).get_item(
            Key={"image_id": "img-1", "tenant_id": "tenant-1"}
        )["Item"]
        assert item["recommendation"] == "REJECT"

    @pytest.mark.asyncio
    async def test_batch_partial_failure(self, aws_setup, sample_image):
        buf = io.BytesIO()
        sample_image.save(buf, format="PNG")
        buf.seek(0)
        s3 = boto3.client("s3", region_name=Config.AWS_REGION)
        s3.put_object(Bucket=Config.S3_BUCKET_NAME, Key="good.png", Body=buf.getvalue())

        pipeline = DetectionPipeline()
        sagemaker_mock = MagicMock()
        body = MagicMock()
        body.read.return_value = json.dumps({"ai_generated_probability": 0.1}).encode()
        sagemaker_mock.invoke_endpoint.return_value = {"Body": body}
        pipeline._sagemaker = sagemaker_mock

        results = await pipeline.detect_batch(
            images=[
                {"s3_bucket": Config.S3_BUCKET_NAME, "s3_key": "good.png", "image_id": "g1"},
                {"s3_bucket": Config.S3_BUCKET_NAME, "s3_key": "missing.png", "image_id": "m1"},
            ],
            tenant_id="tenant-1",
            request_id="req-1",
        )
        assert len(results) == 2
        # First should succeed, second should have error_status populated
        statuses = sorted([(r.image_id, r.error_status is None) for r in results])
        assert statuses == [("g1", True), ("m1", False)]
