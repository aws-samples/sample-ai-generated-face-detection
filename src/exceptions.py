"""Custom exception classes for the pipeline"""

from typing import Dict, Optional
from datetime import datetime


class PipelineException(Exception):
    """Base exception for all pipeline errors"""

    def __init__(
        self,
        error_code: str,
        message: str,
        details: Optional[Dict] = None,
        http_status: int = 500,
    ):
        self.error_code = error_code
        self.message = message
        self.details = details or {}
        self.http_status = http_status
        self.timestamp = datetime.utcnow().isoformat()
        super().__init__(self.message)

    def to_dict(self, request_id: str) -> Dict:
        """Convert exception to error response dictionary"""
        return {
            "error_code": self.error_code,
            "error_message": self.message,
            "request_id": request_id,
            "timestamp": self.timestamp,
            "details": self.details,
        }


class GuardrailViolation(PipelineException):
    """Raised when prompt violates guardrail policies"""

    def __init__(self, message: str, violation_type: str, details: Optional[Dict] = None):
        super().__init__(
            error_code="GUARDRAIL_VIOLATION",
            message=message,
            details={"violation_type": violation_type, **(details or {})},
            http_status=403,
        )


class GenerationError(PipelineException):
    """Raised when image generation fails"""

    def __init__(self, message: str, details: Optional[Dict] = None):
        super().__init__(
            error_code="GENERATION_FAILED",
            message=message,
            details=details or {},
            http_status=503,
        )


class ModerationError(PipelineException):
    """Raised when content moderation fails"""

    def __init__(self, message: str, details: Optional[Dict] = None):
        super().__init__(
            error_code="MODERATION_FAILED",
            message=message,
            details=details or {},
            http_status=503,
        )


class DetectionError(PipelineException):
    """Raised when image detection fails"""

    def __init__(self, message: str, details: Optional[Dict] = None):
        super().__init__(
            error_code="DETECTION_FAILED",
            message=message,
            details=details or {},
            http_status=503,
        )


class ProvenanceError(PipelineException):
    """Raised when C2PA provenance operations fail"""

    def __init__(self, message: str, details: Optional[Dict] = None):
        super().__init__(
            error_code="PROVENANCE_FAILED",
            message=message,
            details=details or {},
            http_status=503,
        )


class StorageError(PipelineException):
    """Raised when S3/DynamoDB operations fail"""

    def __init__(self, message: str, details: Optional[Dict] = None):
        super().__init__(
            error_code="STORAGE_FAILED",
            message=message,
            details=details or {},
            http_status=503,
        )


class ValidationError(PipelineException):
    """Raised when input validation fails"""

    def __init__(self, message: str, field: Optional[str] = None, details: Optional[Dict] = None):
        error_details = {"field": field} if field else {}
        error_details.update(details or {})
        super().__init__(
            error_code="VALIDATION_FAILED",
            message=message,
            details=error_details,
            http_status=400,
        )


class RateLimitError(PipelineException):
    """Raised when rate limit is exceeded"""

    def __init__(self, message: str, retry_after_seconds: int, details: Optional[Dict] = None):
        error_details = {"retry_after_seconds": retry_after_seconds}
        error_details.update(details or {})
        super().__init__(
            error_code="RATE_LIMIT_EXCEEDED",
            message=message,
            details=error_details,
            http_status=429,
        )


class AuthenticationError(PipelineException):
    """Raised when authentication fails"""

    def __init__(self, message: str, details: Optional[Dict] = None):
        super().__init__(
            error_code="UNAUTHORIZED",
            message=message,
            details=details or {},
            http_status=401,
        )


class AuthorizationError(PipelineException):
    """Raised when authorization fails"""

    def __init__(self, message: str, details: Optional[Dict] = None):
        super().__init__(
            error_code="FORBIDDEN",
            message=message,
            details=details or {},
            http_status=403,
        )
