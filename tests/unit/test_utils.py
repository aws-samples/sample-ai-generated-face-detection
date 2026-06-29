"""Unit tests for src.utils"""

import time
from datetime import datetime

import pytest

from src.utils import (
    CircuitBreaker,
    RateLimiter,
    RequestTracer,
    calculate_ttl,
    format_s3_key,
    hash_prompt,
    retry_with_backoff,
    validate_image_dimensions,
    validate_image_format,
    validate_image_size,
)


class TestRequestTracer:
    def test_generates_uuid_v4(self):
        rid = RequestTracer.generate_request_id()
        assert len(rid) == 36
        assert rid.count("-") == 4

    def test_extracts_from_headers(self):
        assert RequestTracer.get_request_id_from_headers({"X-Request-ID": "abc"}) == "abc"

    def test_generates_when_absent(self):
        rid = RequestTracer.get_request_id_from_headers({})
        assert len(rid) == 36


class TestHashPrompt:
    def test_deterministic(self):
        assert hash_prompt("hello") == hash_prompt("hello")

    def test_different_prompts_differ(self):
        assert hash_prompt("a") != hash_prompt("b")

    def test_truncated_to_16(self):
        assert len(hash_prompt("anything")) == 16


class TestFormatS3Key:
    def test_matches_pattern(self):
        ts = datetime(2024, 3, 9, 12, 0, 0)
        key = format_s3_key("abc-123", ts)
        assert key == "generated/2024/03/09/abc-123.png"


class TestCalculateTtl:
    def test_future(self):
        ttl = calculate_ttl(days=1)
        assert ttl > int(time.time())

    def test_reasonable_magnitude(self):
        ttl = calculate_ttl(days=90)
        expected = int(time.time()) + 90 * 86400
        assert abs(ttl - expected) < 5


class TestImageValidators:
    def test_format_ok(self):
        assert validate_image_format("PNG", ["PNG", "JPEG", "WebP"])
        assert validate_image_format("jpeg", ["PNG", "JPEG", "WebP"])

    def test_format_bad(self):
        assert not validate_image_format("BMP", ["PNG", "JPEG", "WebP"])

    def test_size_ok(self):
        assert validate_image_size(1024 * 1024, 50)

    def test_size_too_big(self):
        assert not validate_image_size(51 * 1024 * 1024, 50)

    def test_dim_ok(self):
        assert validate_image_dimensions(1024, 768, 4096)

    def test_dim_too_big(self):
        assert not validate_image_dimensions(5000, 3000, 4096)


class TestRateLimiterInProcess:
    def test_first_request_allowed(self):
        rl = RateLimiter()
        assert rl.check_rate_limit("bedrock", "t1", limit=5, window_seconds=60) is True

    def test_exceeds_after_limit(self):
        rl = RateLimiter()
        for _ in range(5):
            assert rl.check_rate_limit("bedrock", "t1", limit=5, window_seconds=60) is True
        assert rl.check_rate_limit("bedrock", "t1", limit=5, window_seconds=60) is False


class TestCircuitBreaker:
    def test_opens_after_threshold(self):
        cb = CircuitBreaker(failure_threshold=3, timeout_seconds=60)
        for _ in range(3):
            cb.record_failure("bedrock")
        assert cb.is_open("bedrock")

    def test_closes_after_success(self):
        cb = CircuitBreaker(failure_threshold=3, timeout_seconds=60)
        for _ in range(3):
            cb.record_failure("bedrock")
        cb.record_success("bedrock")
        assert not cb.is_open("bedrock")


class TestRetryWithBackoff:
    def test_succeeds_first_try(self):
        calls = []

        @retry_with_backoff(max_retries=3, base_delay=0, max_delay=0)
        def fn():
            calls.append(1)
            return "ok"

        assert fn() == "ok"
        assert len(calls) == 1

    def test_retries_then_succeeds(self):
        calls = []

        @retry_with_backoff(max_retries=3, base_delay=0, max_delay=0)
        def fn():
            calls.append(1)
            if len(calls) < 3:
                raise RuntimeError("nope")
            return "ok"

        assert fn() == "ok"
        assert len(calls) == 3

    def test_raises_after_exhaustion(self):
        @retry_with_backoff(max_retries=2, base_delay=0, max_delay=0)
        def fn():
            raise RuntimeError("always")

        with pytest.raises(RuntimeError, match="always"):
            fn()
