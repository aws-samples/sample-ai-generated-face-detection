"""Integration tests for IdempotencyManager (Property 18, Req 30)."""

import pytest

from src.exceptions import RateLimitError
from src.idempotency import IdempotencyManager


@pytest.mark.integration
class TestIdempotency:
    def test_first_claim_returns_none(self, aws_setup):
        mgr = IdempotencyManager()
        assert mgr.get_or_start("key-1", "tenant-1", "req-1") is None

    def test_completed_returns_cached(self, aws_setup):
        mgr = IdempotencyManager()
        mgr.get_or_start("key-2", "tenant-1", "req-1")
        mgr.complete("key-2", "tenant-1", {"image_id": "img-1"}, "req-1")

        cached = mgr.get_or_start("key-2", "tenant-1", "req-2")
        assert cached is not None
        assert cached["image_id"] == "img-1"

    def test_in_flight_duplicate_raises(self, aws_setup):
        mgr = IdempotencyManager()
        mgr.get_or_start("key-3", "tenant-1", "req-1")  # in_progress
        with pytest.raises(RateLimitError):
            mgr.get_or_start("key-3", "tenant-1", "req-2")

    def test_tenants_are_isolated(self, aws_setup):
        mgr = IdempotencyManager()
        mgr.get_or_start("same-key", "tenant-A", "r1")
        mgr.complete("same-key", "tenant-A", {"image_id": "A"}, "r1")

        # tenant B using the same key starts fresh
        result = mgr.get_or_start("same-key", "tenant-B", "r2")
        assert result is None
