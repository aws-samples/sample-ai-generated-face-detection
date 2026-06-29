"""Performance / latency tests (task 5.5).

Runs the detection pipeline end-to-end against moto-mocked AWS,
measuring wall-clock time. This isn't a production load test — it's a
guard-rail that catches accidental regressions (e.g. someone adds a
blocking sleep into the orchestrator).

Generation latency tests were removed in the Req 22 teardown.

Thresholds are generous relative to design targets:
  - Detection:  design target < 25s (Req 21); test threshold 3s against mocks
  - Batch:      20 images in < 5s against mocks
"""

import io
import json
import time
from unittest.mock import MagicMock

import boto3
import pytest

from src.config import Config


@pytest.mark.integration
@pytest.mark.slow
class TestDetectionLatency:
    @pytest.mark.asyncio
    async def test_under_3_seconds_with_mocks(self, aws_setup, sample_image):
        from src.detection import DetectionPipeline

        # Upload image to the intake bucket
        buf = io.BytesIO()
        sample_image.save(buf, format="PNG")
        s3 = boto3.client("s3", region_name=Config.AWS_REGION)
        s3.put_object(
            Bucket=Config.S3_INTAKE_BUCKET_NAME, Key="perf.png", Body=buf.getvalue()
        )

        pipeline = DetectionPipeline()
        sm = MagicMock()
        body = MagicMock()
        body.read.return_value = json.dumps(
            {"ai_generated_probability": 0.5}
        ).encode()
        sm.invoke_endpoint.return_value = {"Body": body}
        pipeline._sagemaker = sm

        t0 = time.perf_counter()
        await pipeline.detect_image(
            s3_bucket=Config.S3_INTAKE_BUCKET_NAME,
            s3_key="perf.png",
            image_id="perf-1",
            tenant_id="perf",
            request_id="perf-r1",
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 3.0, f"Detection took {elapsed:.2f}s (threshold 3.0s)"


@pytest.mark.integration
@pytest.mark.slow
class TestBatchDetectionLatency:
    @pytest.mark.asyncio
    async def test_20_images_under_5_seconds(self, aws_setup, sample_image):
        from src.detection import DetectionPipeline

        s3 = boto3.client("s3", region_name=Config.AWS_REGION)
        buf = io.BytesIO()
        sample_image.save(buf, format="PNG")
        content = buf.getvalue()
        keys = [f"batch/{i}.png" for i in range(20)]
        for key in keys:
            s3.put_object(
                Bucket=Config.S3_INTAKE_BUCKET_NAME, Key=key, Body=content
            )

        pipeline = DetectionPipeline()
        sm = MagicMock()
        body = MagicMock()
        body.read.return_value = json.dumps(
            {"ai_generated_probability": 0.3}
        ).encode()
        sm.invoke_endpoint.return_value = {"Body": body}
        pipeline._sagemaker = sm

        items = [
            {"s3_bucket": Config.S3_INTAKE_BUCKET_NAME, "s3_key": k, "image_id": k}
            for k in keys
        ]

        t0 = time.perf_counter()
        results = await pipeline.detect_batch(
            items, tenant_id="perf", request_id="batch-r1"
        )
        elapsed = time.perf_counter() - t0

        assert len(results) == 20
        assert elapsed < 5.0, f"Batch of 20 took {elapsed:.2f}s (threshold 5.0s)"
