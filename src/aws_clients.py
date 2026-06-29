"""AWS service clients factory"""

import boto3
from typing import Optional
from botocore.config import Config as BotoConfig
from src.config import Config
from src.logger import get_logger

logger = get_logger(__name__)


class AWSClientsFactory:
    """Factory for creating AWS service clients"""

    _clients = {}

    @classmethod
    def get_bedrock_client(cls):
        """Get Bedrock Runtime client (uses BEDROCK_REGION for model invocation)"""
        if "bedrock" not in cls._clients:
            config = BotoConfig(
                region_name=Config.BEDROCK_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
                connect_timeout=Config.BEDROCK_TIMEOUT_SECONDS,
                read_timeout=Config.BEDROCK_TIMEOUT_SECONDS,
            )
            cls._clients["bedrock"] = boto3.client(
                "bedrock-runtime",
                region_name=Config.BEDROCK_REGION,
                config=config,
            )
        return cls._clients["bedrock"]

    @classmethod
    def get_bedrock_admin_client(cls):
        """Get Bedrock admin client for guardrails (uses BEDROCK_REGION)"""
        if "bedrock_admin" not in cls._clients:
            config = BotoConfig(
                region_name=Config.BEDROCK_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
            )
            cls._clients["bedrock_admin"] = boto3.client(
                "bedrock",
                region_name=Config.BEDROCK_REGION,
                config=config,
            )
        return cls._clients["bedrock_admin"]

    @classmethod
    def get_rekognition_client(cls):
        """Get Rekognition client"""
        if "rekognition" not in cls._clients:
            config = BotoConfig(
                region_name=Config.AWS_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
                connect_timeout=Config.REKOGNITION_TIMEOUT_SECONDS,
                read_timeout=Config.REKOGNITION_TIMEOUT_SECONDS,
            )
            cls._clients["rekognition"] = boto3.client(
                "rekognition",
                region_name=Config.AWS_REGION,
                config=config,
            )
        return cls._clients["rekognition"]

    @classmethod
    def get_sagemaker_runtime_client(cls):
        """Get SageMaker Runtime client"""
        if "sagemaker_runtime" not in cls._clients:
            config = BotoConfig(
                region_name=Config.AWS_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
                connect_timeout=Config.SAGEMAKER_TIMEOUT_SECONDS,
                read_timeout=Config.SAGEMAKER_TIMEOUT_SECONDS,
            )
            cls._clients["sagemaker_runtime"] = boto3.client(
                "sagemaker-runtime",
                region_name=Config.AWS_REGION,
                config=config,
            )
        return cls._clients["sagemaker_runtime"]

    @classmethod
    def get_s3_client(cls):
        """Get S3 client"""
        if "s3" not in cls._clients:
            config = BotoConfig(
                region_name=Config.AWS_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
                max_pool_connections=50,
            )
            cls._clients["s3"] = boto3.client(
                "s3",
                region_name=Config.AWS_REGION,
                config=config,
            )
        return cls._clients["s3"]

    @classmethod
    def get_dynamodb_client(cls):
        """Get DynamoDB client"""
        if "dynamodb" not in cls._clients:
            config = BotoConfig(
                region_name=Config.AWS_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
                max_pool_connections=50,
            )
            cls._clients["dynamodb"] = boto3.client(
                "dynamodb",
                region_name=Config.AWS_REGION,
                config=config,
            )
        return cls._clients["dynamodb"]

    @classmethod
    def get_dynamodb_resource(cls):
        """Get DynamoDB resource"""
        if "dynamodb_resource" not in cls._clients:
            config = BotoConfig(
                region_name=Config.AWS_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
                max_pool_connections=50,
            )
            cls._clients["dynamodb_resource"] = boto3.resource(
                "dynamodb",
                region_name=Config.AWS_REGION,
                config=config,
            )
        return cls._clients["dynamodb_resource"]

    @classmethod
    def get_sns_client(cls):
        """Get SNS client"""
        if "sns" not in cls._clients:
            config = BotoConfig(
                region_name=Config.AWS_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
            )
            cls._clients["sns"] = boto3.client(
                "sns",
                region_name=Config.AWS_REGION,
                config=config,
            )
        return cls._clients["sns"]

    @classmethod
    def get_kms_client(cls):
        """Get KMS client"""
        if "kms" not in cls._clients:
            config = BotoConfig(
                region_name=Config.AWS_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
            )
            cls._clients["kms"] = boto3.client(
                "kms",
                region_name=Config.AWS_REGION,
                config=config,
            )
        return cls._clients["kms"]

    @classmethod
    def get_cloudwatch_client(cls):
        """Get CloudWatch client"""
        if "cloudwatch" not in cls._clients:
            config = BotoConfig(
                region_name=Config.AWS_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
            )
            cls._clients["cloudwatch"] = boto3.client(
                "cloudwatch",
                region_name=Config.AWS_REGION,
                config=config,
            )
        return cls._clients["cloudwatch"]

    @classmethod
    def get_secretsmanager_client(cls):
        """Get Secrets Manager client.

        Used by ``lambda_handlers.session_check_handler`` to read the
        web-UI password secret. The request hot path has a 5-second
        Lambda timeout, so connect/read timeouts are kept aggressive
        and adaptive retries are enabled.
        """
        if "secretsmanager" not in cls._clients:
            config = BotoConfig(
                region_name=Config.AWS_REGION,
                retries={"max_attempts": Config.MAX_RETRIES, "mode": "adaptive"},
                connect_timeout=2,
                read_timeout=3,
            )
            cls._clients["secretsmanager"] = boto3.client(
                "secretsmanager",
                region_name=Config.AWS_REGION,
                config=config,
            )
        return cls._clients["secretsmanager"]

    @classmethod
    def close_all(cls):
        """Close all client connections"""
        for client in cls._clients.values():
            if hasattr(client, "close"):
                client.close()
        cls._clients.clear()
        logger.info("All AWS clients closed")
