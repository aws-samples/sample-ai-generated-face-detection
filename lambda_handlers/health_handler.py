"""Lambda handler for health check endpoint"""

import json
from datetime import datetime
from typing import Dict, Any
from src.config import Config
from src.logger import get_logger
from src.aws_clients import AWSClientsFactory

logger = get_logger(__name__, Config.LOG_LEVEL)


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """Lambda handler for GET /health endpoint"""

    try:
        # Check all services
        services_status = {}

        # Check Bedrock
        try:
            bedrock_client = AWSClientsFactory.get_bedrock_client()
            services_status["bedrock"] = "healthy"
        except Exception as e:
            logger.warning(f"Bedrock health check failed: {str(e)}")
            services_status["bedrock"] = "unhealthy"

        # Check Rekognition
        try:
            rekognition_client = AWSClientsFactory.get_rekognition_client()
            services_status["rekognition"] = "healthy"
        except Exception as e:
            logger.warning(f"Rekognition health check failed: {str(e)}")
            services_status["rekognition"] = "unhealthy"

        # Check SageMaker
        try:
            sagemaker_client = AWSClientsFactory.get_sagemaker_runtime_client()
            services_status["sagemaker"] = "healthy"
        except Exception as e:
            logger.warning(f"SageMaker health check failed: {str(e)}")
            services_status["sagemaker"] = "unhealthy"

        # Check S3
        try:
            s3_client = AWSClientsFactory.get_s3_client()
            services_status["s3"] = "healthy"
        except Exception as e:
            logger.warning(f"S3 health check failed: {str(e)}")
            services_status["s3"] = "unhealthy"

        # Check DynamoDB
        try:
            dynamodb_client = AWSClientsFactory.get_dynamodb_client()
            services_status["dynamodb"] = "healthy"
        except Exception as e:
            logger.warning(f"DynamoDB health check failed: {str(e)}")
            services_status["dynamodb"] = "unhealthy"

        # Check SNS
        try:
            sns_client = AWSClientsFactory.get_sns_client()
            services_status["sns"] = "healthy"
        except Exception as e:
            logger.warning(f"SNS health check failed: {str(e)}")
            services_status["sns"] = "unhealthy"

        # Determine overall status
        unhealthy_services = [s for s, status in services_status.items() if status == "unhealthy"]
        overall_status = "DEGRADED" if unhealthy_services else "HEALTHY"
        status_code = 503 if unhealthy_services else 200

        return {
            "statusCode": status_code,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(
                {
                    "status": overall_status,
                    "timestamp": datetime.utcnow().isoformat(),
                    "services": services_status,
                }
            ),
        }

    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "statusCode": 503,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(
                {
                    "status": "UNHEALTHY",
                    "error": str(e),
                }
            ),
        }
