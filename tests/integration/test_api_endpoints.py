"""Integration tests for Lambda handlers (task 4.6).

Generation-handler tests were removed in the Req 22 teardown. Only
detection and health handlers remain.
"""

import json

import pytest


def _apigw_event(
    body: dict, headers: dict | None = None, path: str = "/api/detect"
) -> dict:
    return {
        "body": json.dumps(body),
        "headers": headers or {},
        "rawPath": path,
    }


@pytest.mark.integration
class TestDetectionHandler:
    def test_missing_keys_returns_400(self, aws_setup):
        from lambda_handlers.detection_handler import lambda_handler

        resp = lambda_handler(_apigw_event({}, path="/api/detect"), None)
        assert resp["statusCode"] == 400
        body = json.loads(resp["body"])
        assert body["error_code"] == "VALIDATION_FAILED"

    def test_batch_without_list_returns_400(self, aws_setup):
        from lambda_handlers.detection_handler import lambda_handler

        event = _apigw_event({"images": "not a list"}, path="/api/detect/batch")
        resp = lambda_handler(event, None)
        assert resp["statusCode"] == 400


@pytest.mark.integration
class TestHealthHandler:
    def test_returns_json(self, aws_setup):
        from lambda_handlers.health_handler import lambda_handler

        resp = lambda_handler({}, None)
        body = json.loads(resp["body"])
        assert "status" in body
        assert "services" in body
        assert resp["statusCode"] in (200, 503)
