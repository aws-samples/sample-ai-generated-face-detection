"""Shared fixtures for the test suite."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

# Make sure the package root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# -- Hypothesis profiles --------------------------------------------------
#
# Register three profiles so the same property tests can run with
# different example budgets:
#
#   fast     (default) -- 15 examples, for tight dev-loop iteration.
#   default            -- 50 examples, a middle ground.
#   ci                 -- 200 examples, used in the CI `pytest --hypothesis-profile=ci` run.
#
# Individual tests that already pass ``max_examples`` below the profile's
# budget stay as-is -- ``settings.derive`` picks the *minimum* of the
# decorator value and the parent-profile value, so
# ``@settings(max_examples=10)`` still runs 10 examples under the ``ci``
# profile. That's why per-test decorators can keep small numbers for
# expensive setup cases (e.g. watermarking 256x256 images) without being
# overridden to 200.
settings.register_profile(
    "fast",
    max_examples=15,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
settings.register_profile(
    "default",
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
settings.register_profile(
    "ci",
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "fast"))

# Set required env vars BEFORE importing src.config
os.environ.setdefault("AWS_REGION", "us-east-1")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")
os.environ.setdefault("AWS_SESSION_TOKEN", "testing")
os.environ.setdefault("BEDROCK_GUARDRAIL_ID", "test-guardrail")
os.environ.setdefault("SNS_TOPIC_ARN", "arn:aws:sns:us-east-1:000000000000:ai-detection-alerts")
os.environ.setdefault("KMS_SIGNING_KEY_ARN", "arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000")
os.environ.setdefault("S3_INTAKE_BUCKET_NAME", "ai-images-to-analyze-test")
os.environ.setdefault("DYNAMODB_DETECTION_TABLE", "ai-detection-results-test")
os.environ.setdefault("DYNAMODB_RATE_LIMIT_TABLE", "generation-rate-limits-test")


@pytest.fixture
def sample_image():
    """A deterministic 256x256 RGB PIL image."""
    from PIL import Image
    import numpy as np

    rng = np.random.default_rng(seed=42)
    arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


@pytest.fixture
def sample_image_bytes(sample_image):
    buf = io.BytesIO()
    sample_image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _reset_aws_clients_factory():
    """Clear the AWS client singleton between tests so moto mocks take effect."""
    from src.aws_clients import AWSClientsFactory

    AWSClientsFactory._clients = {}
    yield
    AWSClientsFactory._clients = {}


@pytest.fixture
def moto_aws():
    """Spin up moto mocks for the AWS services we use. Requires moto>=5."""
    from moto import mock_aws

    with mock_aws():
        yield


@pytest.fixture
def aws_setup(moto_aws):
    """Create the buckets + tables the pipeline expects, in mocked AWS."""
    import boto3

    from src.config import Config

    s3 = boto3.client("s3", region_name=Config.AWS_REGION)
    s3.create_bucket(Bucket=Config.S3_INTAKE_BUCKET_NAME)

    ddb = boto3.client("dynamodb", region_name=Config.AWS_REGION)

    ddb.create_table(
        TableName=Config.DYNAMODB_DETECTION_TABLE,
        AttributeDefinitions=[
            {"AttributeName": "image_id", "AttributeType": "S"},
            {"AttributeName": "tenant_id", "AttributeType": "S"},
        ],
        KeySchema=[
            {"AttributeName": "image_id", "KeyType": "HASH"},
            {"AttributeName": "tenant_id", "KeyType": "RANGE"},
        ],
        BillingMode="PAY_PER_REQUEST",
    )
    ddb.create_table(
        TableName=Config.DYNAMODB_RATE_LIMIT_TABLE,
        AttributeDefinitions=[{"AttributeName": "rate_pk", "AttributeType": "S"}],
        KeySchema=[{"AttributeName": "rate_pk", "KeyType": "HASH"}],
        BillingMode="PAY_PER_REQUEST",
    )

    sns = boto3.client("sns", region_name=Config.AWS_REGION)
    topic = sns.create_topic(Name="ai-detection-alerts")
    os.environ["SNS_TOPIC_ARN"] = topic["TopicArn"]
    Config.SNS_TOPIC_ARN = topic["TopicArn"]

    yield
