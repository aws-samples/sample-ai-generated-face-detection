"""Unit tests for src.exceptions"""

import pytest

from src.exceptions import (
    AuthenticationError,
    AuthorizationError,
    DetectionError,
    GenerationError,
    GuardrailViolation,
    ModerationError,
    PipelineException,
    ProvenanceError,
    RateLimitError,
    StorageError,
    ValidationError,
)


class TestExceptionHierarchy:
    @pytest.mark.parametrize(
        "exc_cls,http_status,error_code",
        [
            (ValidationError, 400, "VALIDATION_FAILED"),
            (AuthenticationError, 401, "UNAUTHORIZED"),
            (AuthorizationError, 403, "FORBIDDEN"),
            (GuardrailViolation, 403, "GUARDRAIL_VIOLATION"),
            (RateLimitError, 429, "RATE_LIMIT_EXCEEDED"),
            (GenerationError, 503, "GENERATION_FAILED"),
            (ModerationError, 503, "MODERATION_FAILED"),
            (DetectionError, 503, "DETECTION_FAILED"),
            (ProvenanceError, 503, "PROVENANCE_FAILED"),
            (StorageError, 503, "STORAGE_FAILED"),
        ],
    )
    def test_status_and_code(self, exc_cls, http_status, error_code):
        if exc_cls is GuardrailViolation:
            exc = exc_cls("x", violation_type="CONTENT_POLICY")
        elif exc_cls is ValidationError:
            exc = exc_cls("x", field="some_field")
        elif exc_cls is RateLimitError:
            exc = exc_cls("x", retry_after_seconds=30)
        else:
            exc = exc_cls("x")
        assert exc.http_status == http_status
        assert exc.error_code == error_code
        assert isinstance(exc, PipelineException)

    def test_to_dict_contains_required_fields(self):
        exc = ValidationError("boom", field="prompt", details={"extra": 1})
        d = exc.to_dict(request_id="req-1")
        assert d["error_code"] == "VALIDATION_FAILED"
        assert d["error_message"] == "boom"
        assert d["request_id"] == "req-1"
        assert d["timestamp"]
        assert d["details"]["field"] == "prompt"
        assert d["details"]["extra"] == 1

    def test_rate_limit_includes_retry_after(self):
        exc = RateLimitError("slow down", retry_after_seconds=42)
        d = exc.to_dict("req")
        assert d["details"]["retry_after_seconds"] == 42
