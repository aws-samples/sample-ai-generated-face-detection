"""Unit tests for src.config"""

import os
import pytest

from src.config import Config


class TestConfig:
    def test_default_region_is_us_east_1(self):
        assert Config.AWS_REGION == "us-east-1"

    def test_thresholds_are_sane(self):
        assert 0 < Config.UNCERTAIN_THRESHOLD_LOW < Config.UNCERTAIN_THRESHOLD_HIGH <= 1
        assert 0 < Config.AI_GENERATED_THRESHOLD <= 1
        assert 0 < Config.ALERT_THRESHOLD <= 1

    def test_to_dict_masks_secrets(self):
        d = Config.to_dict()
        assert d["BEDROCK_GUARDRAIL_ID"] in ("", "***")
        assert d["SNS_TOPIC_ARN"] in ("", "***")
        assert d["AWS_REGION"] == "us-east-1"

    def test_validate_raises_on_missing(self, monkeypatch):
        monkeypatch.setattr(Config, "BEDROCK_GUARDRAIL_ID", "")
        monkeypatch.setattr(Config, "SNS_TOPIC_ARN", "")
        with pytest.raises(ValueError) as exc:
            Config.validate()
        assert "BEDROCK_GUARDRAIL_ID" in str(exc.value)
        assert "SNS_TOPIC_ARN" in str(exc.value)
