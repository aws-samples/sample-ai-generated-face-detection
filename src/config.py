"""Configuration singleton for the detection pipeline.

History note: this file previously carried generation-side settings
(``NOVA_CANVAS_MODEL_ID``, ``TITAN_MODEL_ID``, ``S3_BUCKET_NAME`` for
generated images, ``DYNAMODB_IMAGES_TABLE``, ``DYNAMODB_IDEMPOTENCY_
TABLE``, ``DYNAMODB_RATE_LIMIT_TABLE``, ``MAX_PROMPT_LENGTH``). The
generation path was removed (Req 22 teardown), so this module now
carries only detection + agent + rate-limit settings. Keeping keys as
class attributes rather than a dict because existing code accesses
them as ``Config.XYZ``.
"""

import os
from typing import List, Optional

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Configuration singleton for the pipeline"""

    # AWS Configuration
    AWS_REGION: str = os.getenv("AWS_REGION", "us-east-1")
    # Bedrock vision + guardrail region. Nova Pro, Claude Sonnet,
    # Opus, and Haiku inference profiles all live here.
    BEDROCK_REGION: str = os.getenv("BEDROCK_REGION", "eu-west-1")
    AWS_ACCESS_KEY_ID: Optional[str] = os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: Optional[str] = os.getenv("AWS_SECRET_ACCESS_KEY")
    AWS_SESSION_TOKEN: Optional[str] = os.getenv("AWS_SESSION_TOKEN")

    # Bedrock Guardrail applied to the detection vision-model
    # invocations. Retained post-teardown because the verifier still
    # runs model output through it.
    BEDROCK_GUARDRAIL_ID: str = os.getenv("BEDROCK_GUARDRAIL_ID", "")

    # KMS Configuration — public-key fetch for C2PA verification.
    # The signing ARN is kept here so operators don't have to rename
    # the env var; the ``kms:Sign`` permission is gone from the IAM
    # policy (only ``kms:GetPublicKey`` / ``kms:Verify`` remain).
    KMS_SIGNING_KEY_ARN: str = os.getenv("KMS_SIGNING_KEY_ARN", "")

    # SageMaker Configuration
    SAGEMAKER_ENDPOINT_NAME: str = os.getenv(
        "SAGEMAKER_ENDPOINT_NAME", "ai-image-detector"
    )
    # Optional: second detector for ensemble voting. If empty, only
    # the primary endpoint is invoked.
    SAGEMAKER_ENDPOINT_NAME_2: str = os.getenv("SAGEMAKER_ENDPOINT_NAME_2", "")

    # Storage Configuration — detection intake bucket + results table.
    # The old ``S3_BUCKET_NAME`` (for generated images) and
    # ``DYNAMODB_IMAGES_TABLE`` (for generation metadata) were
    # removed alongside the generation teardown.
    S3_INTAKE_BUCKET_NAME: str = os.getenv(
        "S3_INTAKE_BUCKET_NAME", f"ai-images-to-analyze-{AWS_REGION}"
    )
    DYNAMODB_DETECTION_TABLE: str = os.getenv(
        "DYNAMODB_DETECTION_TABLE", "ai-detection-results"
    )
    # Per-tenant rate-limit table. Detection's SageMaker calls use
    # this, so the table stays (only generation-specific tables were
    # removed).
    DYNAMODB_RATE_LIMIT_TABLE: str = os.getenv(
        "DYNAMODB_RATE_LIMIT_TABLE", "generation-rate-limits"
    )

    # SNS Configuration
    SNS_TOPIC_ARN: str = os.getenv("SNS_TOPIC_ARN", "")

    # Service Configuration
    BEDROCK_TIMEOUT_SECONDS: int = int(os.getenv("BEDROCK_TIMEOUT_SECONDS", "30"))
    REKOGNITION_TIMEOUT_SECONDS: int = int(
        os.getenv("REKOGNITION_TIMEOUT_SECONDS", "10")
    )
    SAGEMAKER_TIMEOUT_SECONDS: int = int(
        os.getenv("SAGEMAKER_TIMEOUT_SECONDS", "55")
    )
    MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "3"))
    RETRY_BASE_DELAY: int = int(os.getenv("RETRY_BASE_DELAY", "1"))
    RETRY_MAX_DELAY: int = int(os.getenv("RETRY_MAX_DELAY", "8"))

    # Rate Limiting
    BEDROCK_RATE_LIMIT: int = int(os.getenv("BEDROCK_RATE_LIMIT", "100"))  # req/min
    REKOGNITION_RATE_LIMIT: int = int(
        os.getenv("REKOGNITION_RATE_LIMIT", "1000")
    )  # req/sec
    SAGEMAKER_RATE_LIMIT: int = int(os.getenv("SAGEMAKER_RATE_LIMIT", "500"))  # req/min

    # Image Constraints
    MAX_IMAGE_SIZE_MB: int = int(os.getenv("MAX_IMAGE_SIZE_MB", "50"))
    MAX_IMAGE_DIMENSIONS: int = int(os.getenv("MAX_IMAGE_DIMENSIONS", "4096"))
    SUPPORTED_IMAGE_FORMATS: List[str] = os.getenv(
        "SUPPORTED_IMAGE_FORMATS", "PNG,JPEG,WebP"
    ).split(",")

    # Detection Thresholds
    AI_GENERATED_THRESHOLD: float = float(
        os.getenv("AI_GENERATED_THRESHOLD", "0.75")
    )
    UNCERTAIN_THRESHOLD_LOW: float = float(
        os.getenv("UNCERTAIN_THRESHOLD_LOW", "0.25")
    )
    UNCERTAIN_THRESHOLD_HIGH: float = float(
        os.getenv("UNCERTAIN_THRESHOLD_HIGH", "0.75")
    )
    ALERT_THRESHOLD: float = float(os.getenv("ALERT_THRESHOLD", "0.85"))

    # Data Retention
    DETECTION_RETENTION_DAYS: int = int(
        os.getenv("DETECTION_RETENTION_DAYS", "180")
    )
    AUDIT_LOG_RETENTION_DAYS: int = int(
        os.getenv("AUDIT_LOG_RETENTION_DAYS", "365")
    )

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # Agentic detection (Bedrock AgentCore Runtime)
    USE_AGENT: bool = os.getenv("USE_AGENT", "false").lower() == "true"
    AGENTCORE_RUNTIME_ARN: str = os.getenv("AGENTCORE_RUNTIME_ARN", "")
    AGENTCORE_REGION: str = os.getenv("AGENTCORE_REGION", "us-east-1")

    @classmethod
    def validate(cls) -> None:
        """Validate configuration."""
        missing_vars: List[str] = []

        # Check required variables
        if not cls.BEDROCK_GUARDRAIL_ID:
            missing_vars.append("BEDROCK_GUARDRAIL_ID")
        if not cls.SNS_TOPIC_ARN:
            missing_vars.append("SNS_TOPIC_ARN")

        if missing_vars:
            raise ValueError(
                f"Missing required configuration variables: {', '.join(missing_vars)}"
            )

    @classmethod
    def to_dict(cls) -> dict:
        """Convert configuration to dictionary (excluding secrets)."""
        return {
            "AWS_REGION": cls.AWS_REGION,
            "BEDROCK_GUARDRAIL_ID": "***" if cls.BEDROCK_GUARDRAIL_ID else "",
            "SAGEMAKER_ENDPOINT_NAME": cls.SAGEMAKER_ENDPOINT_NAME,
            "S3_INTAKE_BUCKET_NAME": cls.S3_INTAKE_BUCKET_NAME,
            "DYNAMODB_DETECTION_TABLE": cls.DYNAMODB_DETECTION_TABLE,
            "SNS_TOPIC_ARN": "***" if cls.SNS_TOPIC_ARN else "",
            "LOG_LEVEL": cls.LOG_LEVEL,
            "USE_AGENT": cls.USE_AGENT,
            "AGENTCORE_RUNTIME_ARN": "***" if cls.AGENTCORE_RUNTIME_ARN else "",
            "AGENTCORE_REGION": cls.AGENTCORE_REGION,
        }
