"""Property-based tests for retry and circuit-breaker behavior.

Feature: ai-image-generation-detection
Property 16: Exponential backoff retry logic (Req 3.3, 9.5, 28)
"""

import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.utils import CircuitBreaker, retry_with_backoff


class TestRetryProperty:
    """For any transient failure, retries should happen up to max_retries."""

    @given(max_retries=st.integers(min_value=0, max_value=5))
    @settings(max_examples=20, deadline=None)
    def test_total_attempts_is_max_plus_one(self, max_retries):
        calls = []

        @retry_with_backoff(max_retries=max_retries, base_delay=0, max_delay=0)
        def fn():
            calls.append(1)
            raise RuntimeError("fail")

        with pytest.raises(RuntimeError):
            fn()
        assert len(calls) == max_retries + 1


class TestCircuitBreakerProperty:
    @given(threshold=st.integers(min_value=1, max_value=10))
    @settings(max_examples=20, deadline=None)
    def test_opens_exactly_at_threshold(self, threshold):
        cb = CircuitBreaker(failure_threshold=threshold, timeout_seconds=60)
        for i in range(threshold - 1):
            cb.record_failure("svc")
            assert not cb.is_open("svc"), f"Opened early at {i + 1}/{threshold}"
        cb.record_failure("svc")
        assert cb.is_open("svc")

    @given(threshold=st.integers(min_value=1, max_value=5))
    @settings(max_examples=20, deadline=None)
    def test_success_resets(self, threshold):
        cb = CircuitBreaker(failure_threshold=threshold, timeout_seconds=60)
        for _ in range(threshold):
            cb.record_failure("svc")
        assert cb.is_open("svc")
        cb.record_success("svc")
        assert not cb.is_open("svc")
