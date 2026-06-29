"""Unit tests for agentic detection settings on src.config.Config."""

from __future__ import annotations

import importlib

import pytest

import src.config as config_module


def _reload_config(monkeypatch: pytest.MonkeyPatch):
    """Reload src.config so module-level os.getenv() calls pick up the new env."""
    importlib.reload(config_module)
    return config_module.Config


class TestUseAgentFlag:
    def test_use_agent_defaults_to_false_when_unset(self, monkeypatch):
        monkeypatch.delenv("USE_AGENT", raising=False)
        Config = _reload_config(monkeypatch)
        assert Config.USE_AGENT is False

    def test_use_agent_true_lowercase(self, monkeypatch):
        monkeypatch.setenv("USE_AGENT", "true")
        Config = _reload_config(monkeypatch)
        assert Config.USE_AGENT is True

    def test_use_agent_true_uppercase(self, monkeypatch):
        monkeypatch.setenv("USE_AGENT", "TRUE")
        Config = _reload_config(monkeypatch)
        assert Config.USE_AGENT is True

    def test_use_agent_true_mixedcase(self, monkeypatch):
        monkeypatch.setenv("USE_AGENT", "True")
        Config = _reload_config(monkeypatch)
        assert Config.USE_AGENT is True

    def test_use_agent_arbitrary_value_is_false(self, monkeypatch):
        monkeypatch.setenv("USE_AGENT", "anything-else")
        Config = _reload_config(monkeypatch)
        assert Config.USE_AGENT is False


class TestAgentcoreRegion:
    def test_default_region_is_us_east_1(self, monkeypatch):
        monkeypatch.delenv("AGENTCORE_REGION", raising=False)
        Config = _reload_config(monkeypatch)
        assert Config.AGENTCORE_REGION == "us-east-1"


class TestToDictAgentFields:
    def test_to_dict_redacts_runtime_arn_when_set(self, monkeypatch):
        monkeypatch.setenv(
            "AGENTCORE_RUNTIME_ARN",
            "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/ai-detection-agent",
        )
        Config = _reload_config(monkeypatch)
        d = Config.to_dict()
        assert d["AGENTCORE_RUNTIME_ARN"] == "***"

    def test_to_dict_returns_empty_runtime_arn_when_unset(self, monkeypatch):
        monkeypatch.delenv("AGENTCORE_RUNTIME_ARN", raising=False)
        Config = _reload_config(monkeypatch)
        d = Config.to_dict()
        assert d["AGENTCORE_RUNTIME_ARN"] == ""

    def test_to_dict_includes_all_three_agent_keys(self, monkeypatch):
        monkeypatch.delenv("USE_AGENT", raising=False)
        monkeypatch.delenv("AGENTCORE_RUNTIME_ARN", raising=False)
        monkeypatch.delenv("AGENTCORE_REGION", raising=False)
        Config = _reload_config(monkeypatch)
        d = Config.to_dict()
        assert "USE_AGENT" in d
        assert "AGENTCORE_RUNTIME_ARN" in d
        assert "AGENTCORE_REGION" in d
        # Pass-through values
        assert d["USE_AGENT"] is False
        assert d["AGENTCORE_REGION"] == "us-east-1"
