"""Integration tests for the DynamoDB-backed RateLimiter (Property 17, Req 29)."""

import pytest

from src.config import Config
from src.exceptions import RateLimitError
from src.rate_limit import RateLimiter


@pytest.mark.integration
class TestRateLimiter:
    def test_within_limit_allowed(self, aws_setup, monkeypatch):
        # Keep the test quick by using a small limit
        monkeypatch.setattr(Config, "BEDROCK_RATE_LIMIT", 3)
        rl = RateLimiter()
        for i in range(3):
            rl.check("bedrock", "tenant-1", f"r{i}")

    def test_over_limit_raises(self, aws_setup, monkeypatch):
        monkeypatch.setattr(Config, "BEDROCK_RATE_LIMIT", 2)
        rl = RateLimiter()
        rl.check("bedrock", "tenant-1", "r1")
        rl.check("bedrock", "tenant-1", "r2")
        with pytest.raises(RateLimitError) as exc:
            rl.check("bedrock", "tenant-1", "r3")
        assert exc.value.details["service"] == "bedrock"
        assert exc.value.details["retry_after_seconds"] >= 1

    def test_tenants_isolated(self, aws_setup, monkeypatch):
        monkeypatch.setattr(Config, "BEDROCK_RATE_LIMIT", 1)
        rl = RateLimiter()
        rl.check("bedrock", "tenant-A", "r1")
        # Tenant B still has full budget
        rl.check("bedrock", "tenant-B", "r2")
