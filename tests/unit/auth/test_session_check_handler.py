"""Unit tests for ``lambda_handlers.session_check_handler``.

Each branch of the handler's decision tree gets one explicit example.
Property-based coverage lives in ``tests/property/`` (Tasks 13-23).

Per-user passwords (May 2026): the secret carries a ``users`` map.
``ravi`` and ``admin`` (or whatever the operator set) get distinct
passwords. The handler validates ``submitted password`` against
``secret.password_for(submitted_username)`` — cross-user combinations
fail.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

import lambda_handlers.session_check_handler as handler
from src.auth.secret_value import SecretValue


VALID_SECRET = SecretValue(users={"ravi": "fixture-pw-ravi", "admin": "fixture-pw-admin"})


@pytest.fixture(autouse=True)
def _reset_module_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure no state leaks between tests."""
    handler._PASSWORD_CACHE.clear()
    # Build a fresh Throttle for each test so failure counts don't leak.
    from src.auth.throttle import Throttle

    monkeypatch.setattr(handler, "_THROTTLE", Throttle(window_seconds=60, threshold=10))

    monkeypatch.setenv(
        "WEB_UI_PASSWORD_SECRET_ARN",
        "arn:aws:secretsmanager:us-east-1:000:secret:test",
    )
    monkeypatch.setenv("WEB_UI_ALLOWED_ORIGIN", "https://example.cloudfront.net")

    yield


@pytest.fixture
def mock_secrets_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Patch the Secrets Manager client to return a known good secret by default."""
    client = MagicMock()
    client.get_secret_value.return_value = {
        "SecretString": json.dumps({"users": dict(VALID_SECRET.users)})
    }
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_secretsmanager_client",
        lambda: client,
    )
    return client


@pytest.fixture(autouse=True)
def _silent_cloudwatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub CloudWatch put_metric_data so unit tests don't try real calls."""
    cw = MagicMock()
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_cloudwatch_client",
        lambda: cw,
    )


def _event(*, method: str = "POST", body: Any = None, source_ip: str = "1.2.3.4") -> Dict[str, Any]:
    if isinstance(body, (dict, list)):
        body = json.dumps(body)
    return {
        "httpMethod": method,
        "body": body,
        "requestContext": {
            "requestId": "req-1",
            "identity": {"sourceIp": source_ip},
            "httpMethod": method,
        },
    }


def _has_cors(resp: Dict[str, Any]) -> bool:
    h = {k.lower() for k in resp["headers"]}
    return (
        "access-control-allow-origin" in h
        and "access-control-allow-credentials" in h
        and "access-control-allow-methods" in h
    )


# ---------------------------------------------------------------------------
# Branch coverage
# ---------------------------------------------------------------------------


def test_options_returns_204_with_cors() -> None:
    resp = handler.lambda_handler(_event(method="OPTIONS"), None)
    assert resp["statusCode"] == 204
    assert _has_cors(resp)


def test_missing_body_returns_400(mock_secrets_client: MagicMock) -> None:
    resp = handler.lambda_handler(_event(body=None), None)
    assert resp["statusCode"] == 400
    assert json.loads(resp["body"]) == {"error_code": "MALFORMED_REQUEST"}
    assert "Set-Cookie" not in resp["headers"]
    assert _has_cors(resp)


def test_non_json_body_returns_400(mock_secrets_client: MagicMock) -> None:
    resp = handler.lambda_handler(_event(body="not json"), None)
    assert resp["statusCode"] == 400
    assert _has_cors(resp)


def test_missing_username_field_returns_400(mock_secrets_client: MagicMock) -> None:
    resp = handler.lambda_handler(_event(body={"password": "p"}), None)
    assert resp["statusCode"] == 400
    assert _has_cors(resp)


def test_non_string_password_returns_400(mock_secrets_client: MagicMock) -> None:
    resp = handler.lambda_handler(_event(body={"username": "ravi", "password": 42}), None)
    assert resp["statusCode"] == 400
    assert _has_cors(resp)


def test_ravi_with_correct_password_returns_200(mock_secrets_client: MagicMock) -> None:
    resp = handler.lambda_handler(
        _event(body={"username": "ravi", "password": "fixture-pw-ravi"}), None
    )
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"]) == {"ok": True}
    cookie = resp["headers"]["Set-Cookie"]
    assert cookie.startswith("session=ravi.")
    for required in ("Path=/", "Secure", "HttpOnly", "SameSite=Lax", "Max-Age=43200"):
        assert required in cookie
    assert _has_cors(resp)


def test_admin_with_correct_password_returns_200(mock_secrets_client: MagicMock) -> None:
    resp = handler.lambda_handler(
        _event(body={"username": "admin", "password": "fixture-pw-admin"}), None
    )
    assert resp["statusCode"] == 200
    cookie = resp["headers"]["Set-Cookie"]
    assert cookie.startswith("session=admin.")


def test_ravi_with_admin_password_returns_401(mock_secrets_client: MagicMock) -> None:
    """Cross-user passwords MUST NOT be accepted (per-user passwords core property)."""
    resp = handler.lambda_handler(
        _event(body={"username": "ravi", "password": "fixture-pw-admin"}), None
    )
    assert resp["statusCode"] == 401
    assert "Set-Cookie" not in resp["headers"]


def test_admin_with_ravi_password_returns_401(mock_secrets_client: MagicMock) -> None:
    """Cross-user passwords MUST NOT be accepted (per-user passwords core property)."""
    resp = handler.lambda_handler(
        _event(body={"username": "admin", "password": "fixture-pw-ravi"}), None
    )
    assert resp["statusCode"] == 401
    assert "Set-Cookie" not in resp["headers"]


def test_wrong_password_returns_401_with_no_cookie(mock_secrets_client: MagicMock) -> None:
    resp = handler.lambda_handler(
        _event(body={"username": "ravi", "password": "WRONG"}), None
    )
    assert resp["statusCode"] == 401
    assert json.loads(resp["body"]) == {"error_code": "INVALID_CREDENTIALS"}
    assert "Set-Cookie" not in resp["headers"]
    assert _has_cors(resp)


def test_unknown_username_exercises_dummy_compare_and_returns_401(
    mock_secrets_client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = MagicMock(side_effect=lambda a, b: a == b)
    monkeypatch.setattr("lambda_handlers.session_check_handler.hmac.compare_digest", spy)

    resp = handler.lambda_handler(
        _event(body={"username": "stranger", "password": "anything"}), None
    )
    assert resp["statusCode"] == 401
    # Dummy compare fired exactly once (Req 5.5).
    assert spy.call_count == 1


def test_throttled_ip_returns_429(mock_secrets_client: MagicMock) -> None:
    # 10 consecutive failures from the same IP should trip the throttle.
    bad = {"username": "ravi", "password": "WRONG"}
    for _ in range(10):
        resp = handler.lambda_handler(_event(body=bad), None)
        assert resp["statusCode"] == 401

    # 11th attempt: throttled.
    resp = handler.lambda_handler(_event(body=bad), None)
    assert resp["statusCode"] == 429
    assert json.loads(resp["body"]) == {"error_code": "RATE_LIMITED"}
    assert "Set-Cookie" not in resp["headers"]
    assert _has_cors(resp)


def test_get_secret_value_clienterror_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    client.get_secret_value.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "nope"}},
        "GetSecretValue",
    )
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_secretsmanager_client",
        lambda: client,
    )

    resp = handler.lambda_handler(
        _event(body={"username": "ravi", "password": "fixture-pw-ravi"}), None
    )
    assert resp["statusCode"] == 503
    assert json.loads(resp["body"]) == {"error_code": "SECRET_UNAVAILABLE"}
    assert "Set-Cookie" not in resp["headers"]
    assert _has_cors(resp)


def test_malformed_secret_json_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    client.get_secret_value.return_value = {"SecretString": "this is not json"}
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_secretsmanager_client",
        lambda: client,
    )

    resp = handler.lambda_handler(
        _event(body={"username": "ravi", "password": "fixture-pw-ravi"}), None
    )
    assert resp["statusCode"] == 503
    assert json.loads(resp["body"]) == {"error_code": "SECRET_UNAVAILABLE"}
    assert _has_cors(resp)


def test_successful_login_resets_throttle_counter(mock_secrets_client: MagicMock) -> None:
    bad = {"username": "ravi", "password": "WRONG"}
    good = {"username": "ravi", "password": "fixture-pw-ravi"}
    for _ in range(5):
        handler.lambda_handler(_event(body=bad), None)
    handler.lambda_handler(_event(body=good), None)
    # After reset, fresh failures should restart counting from 0 -> not blocked at 5.
    for _ in range(5):
        resp = handler.lambda_handler(_event(body=bad), None)
        assert resp["statusCode"] == 401


# ---------------------------------------------------------------------------
# SageMaker warmer (fired on successful sign-in)
# ---------------------------------------------------------------------------


def test_successful_login_fires_sagemaker_warmer(
    mock_secrets_client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful sign-in must invoke the pixel-check endpoint.

    The warmer runs in a daemon thread, so we install a synchronous
    spy and wait briefly for the thread to schedule. The exact
    payload doesn't matter — we just verify the endpoint name and
    content-type are correct so the SageMaker container won't 400 on
    the warm-up call.
    """
    sm_runtime = MagicMock()
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_sagemaker_runtime_client",
        lambda: sm_runtime,
    )

    resp = handler.lambda_handler(
        _event(body={"username": "ravi", "password": "fixture-pw-ravi"}), None
    )
    assert resp["statusCode"] == 200

    # Wait briefly for the daemon thread to run.
    deadline = __import__("time").monotonic() + 1.0
    while sm_runtime.invoke_endpoint.call_count == 0 and __import__("time").monotonic() < deadline:
        __import__("time").sleep(0.01)

    assert sm_runtime.invoke_endpoint.call_count == 1
    call = sm_runtime.invoke_endpoint.call_args
    assert call.kwargs["EndpointName"] == "ai-image-detector"
    assert call.kwargs["ContentType"] == "application/x-image"
    assert isinstance(call.kwargs["Body"], (bytes, bytearray))
    # Warmer payload should be tiny — this is the whole point.
    assert len(call.kwargs["Body"]) < 200


def test_failed_login_does_not_fire_warmer(
    mock_secrets_client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wrong password → no warm-up, so the warmer doesn't become a
    DDoS amplifier for failed credential stuffing attempts."""
    sm_runtime = MagicMock()
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_sagemaker_runtime_client",
        lambda: sm_runtime,
    )

    resp = handler.lambda_handler(
        _event(body={"username": "ravi", "password": "WRONG"}), None
    )
    assert resp["statusCode"] == 401

    # Brief wait to ensure no thread is in flight (there shouldn't be).
    __import__("time").sleep(0.05)
    assert sm_runtime.invoke_endpoint.call_count == 0


def test_warmer_failure_does_not_break_signin(
    mock_secrets_client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SageMaker errors during warm-up must NOT propagate to the user."""
    sm_runtime = MagicMock()
    sm_runtime.invoke_endpoint.side_effect = RuntimeError("sagemaker is broken")
    monkeypatch.setattr(
        "src.aws_clients.AWSClientsFactory.get_sagemaker_runtime_client",
        lambda: sm_runtime,
    )

    resp = handler.lambda_handler(
        _event(body={"username": "ravi", "password": "fixture-pw-ravi"}), None
    )
    # Sign-in must succeed even though the warmer raised.
    assert resp["statusCode"] == 200
    cookie = resp["headers"]["Set-Cookie"]
    assert cookie.startswith("session=ravi.")
