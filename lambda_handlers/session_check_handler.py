"""Lambda handler for ``POST /api/session-check``.

Verifies submitted (username, password) against the secret in
``sample-ai-generated-face-detection/web-ui-password`` and, on success, returns the same
HMAC-signed ``session`` cookie the existing Lambda@Edge already
validates. Replaces the manual ``scripts/sync_web_password.sh``
pattern.

Branch order is fixed (design.md "Handler-level error mapping"):

  OPTIONS    -> 204 + CORS
  throttled  -> 429 RATE_LIMITED  (before body parse so floods are cheap)
  bad body   -> 400 MALFORMED_REQUEST
  bad secret -> 503 SECRET_UNAVAILABLE
  valid      -> 200 + Set-Cookie  (and reset throttle counter)
  invalid    -> 401 INVALID_CREDENTIALS  (and increment throttle counter)

The handler MUST call ``hmac.compare_digest`` exactly once per request
even when the username is not recognised (Req 5.5) so response timing
does not leak credential-existence.

SageMaker warmer (May 2026)
---------------------------
On a successful sign-in we fire a tiny ``invoke_endpoint`` call to the
SageMaker pixel-check endpoint in a background thread. The user
typically takes 5-30 seconds between signing in and uploading their
first image, which is enough time for a cold container to warm up.
The warmer call itself is best-effort — failures are silent and
never block the sign-in response. See ``_warm_pixel_endpoint_async``.
"""

from __future__ import annotations

import base64
import hmac
import json
import os
import threading
import time
from typing import Any, Dict, Iterable, Optional, Tuple

from botocore.exceptions import BotoCoreError, ClientError

from src.auth.cookie import format_session_cookie
from src.auth.secret_value import SecretParseError, SecretValue, parse_secret
from src.auth.session_secret import SESSION_SECRET
from src.auth.throttle import Throttle
from src.aws_clients import AWSClientsFactory
from src.logger import ContextLogger, get_logger

# ---------------------------------------------------------------------------
# Module-level state (per Lambda execution environment)
# ---------------------------------------------------------------------------

_PASSWORD_CACHE: Dict[str, Tuple[float, SecretValue]] = {}
_PASSWORD_CACHE_TTL_SECONDS: int = 300

_THROTTLE: Throttle = Throttle(window_seconds=60, threshold=10)

# Compared against the submitted password on every "username not
# allowed" path so ``hmac.compare_digest`` runs unconditionally and
# response timing does not leak whether the username was recognised.
_DUMMY_PASSWORD: str = "x" * 64

_LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
_logger = get_logger(__name__, _LOG_LEVEL)
_context_logger = ContextLogger(_logger)

# CORS allow-list. Single configured origin (no arbitrary echo).
# The allowed origin MUST be provided at deploy time via the
# ``WEB_UI_ALLOWED_ORIGIN`` env var (set to your CloudFront
# distribution domain, e.g. ``https://dxxxxxxxxxxxxx.cloudfront.net``).
# No live domain is hard-coded here so this sample carries no
# environment-specific values. If unset, the Access-Control-Allow-Origin
# header is empty and credentialed cross-origin requests are refused by
# the browser — a safe default for a sample.
_DEFAULT_ALLOWED_ORIGIN: str = ""

# SageMaker pixel-check endpoint name. Used by the optional warmer
# fired on successful sign-in. Defaults to the live endpoint name on
# this account; settable via env var so a future endpoint rename
# doesn't require a Lambda code change.
_PIXEL_CHECK_ENDPOINT_NAME: str = os.getenv(
    "PIXEL_CHECK_ENDPOINT_NAME", "ai-image-detector"
)

# 1×1 transparent PNG, ~70 bytes. The cheapest possible payload that
# still passes the SageMaker container's content-type check and walks
# the full inference path so a cold container warms up. The exact
# bytes were generated with `Pillow.Image.new("RGBA", (1, 1)).save(...)`.
_WARMER_PAYLOAD: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _allowed_origin() -> str:
    """Return the configured CloudFront origin (no arbitrary echo).

    Sourced from the ``WEB_UI_ALLOWED_ORIGIN`` env var, which the
    operator sets to their CloudFront distribution domain after the
    first deploy (see docs/DEPLOYMENT.md). Defaults to empty so no
    environment-specific domain is baked into this sample.
    """
    return os.getenv("WEB_UI_ALLOWED_ORIGIN", _DEFAULT_ALLOWED_ORIGIN)


def _cors_headers() -> Dict[str, str]:
    """Required CORS triplet on every response (Req 2.6, 2.7)."""
    return {
        "Access-Control-Allow-Origin": _allowed_origin(),
        "Access-Control-Allow-Credentials": "true",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
        "Vary": "Origin",
    }


def _additional_usernames() -> Iterable[str]:
    """Legacy: previously read ``ADDITIONAL_USERNAMES`` env var.

    Per-user passwords (May 2026) made this redundant — usernames are
    now keys in the secret itself. Kept as a no-op shim because some
    older property tests import the symbol; the empty return value
    means it adds nothing to the Allowed_Username set.
    """
    return ()


def _allowed_usernames(secret: SecretValue) -> set[str]:
    """Build the per-request Allowed_Username set.

    Drawn entirely from the secret's ``users`` map. The optional
    legacy ``ADDITIONAL_USERNAMES`` env var is ignored.
    """
    return set(secret.usernames())


def _extract_source_ip(event: Dict[str, Any]) -> str:
    """Read API Gateway REST source IP (Req 7.5)."""
    try:
        return event["requestContext"]["identity"]["sourceIp"]
    except (KeyError, TypeError):
        return "unknown"


def _extract_method(event: Dict[str, Any]) -> str:
    method = event.get("httpMethod")
    if method:
        return method
    try:
        return event["requestContext"]["httpMethod"]
    except (KeyError, TypeError):
        return ""


def _extract_request_id(event: Dict[str, Any]) -> str:
    try:
        return event["requestContext"]["requestId"]
    except (KeyError, TypeError):
        return "unknown"


def _load_secret() -> SecretValue:
    """Read the password secret, refreshing the cache when stale.

    Raises ``SecretParseError`` on every failure path (boto exception,
    bad JSON, missing or non-string fields) so the handler can map a
    single exception type to HTTP 503.
    """
    arn = os.getenv("WEB_UI_PASSWORD_SECRET_ARN", "")
    now = time.monotonic()
    cached = _PASSWORD_CACHE.get(arn)
    if cached is not None and (now - cached[0]) < _PASSWORD_CACHE_TTL_SECONDS:
        return cached[1]

    try:
        client = AWSClientsFactory.get_secretsmanager_client()
        resp = client.get_secret_value(SecretId=arn)
    except (ClientError, BotoCoreError) as exc:
        raise SecretParseError(f"GetSecretValue failed: {exc}") from exc

    secret_string = resp.get("SecretString")
    if not isinstance(secret_string, str):
        raise SecretParseError("SecretString missing or not a string")

    parsed = parse_secret(secret_string)
    _PASSWORD_CACHE[arn] = (now, parsed)
    return parsed


def _validate(username: str, password: str, secret: SecretValue) -> bool:
    """Constant-time credential check.

    Always invokes ``hmac.compare_digest`` exactly once. When the
    submitted username is not in the secret's ``users`` map, the
    comparison runs against ``_DUMMY_PASSWORD`` so timing parity holds
    (Req 5.5).

    Per-user passwords (May 2026): the target password depends on the
    submitted username. ``ravi`` and ``admin`` (or whatever usernames
    the operator put in the secret) get different passwords from each
    other.

    The comparison runs on UTF-8-encoded bytes rather than strings
    because ``hmac.compare_digest`` raises ``TypeError`` for strings
    containing non-ASCII characters.
    """
    target = secret.password_for(username) or _DUMMY_PASSWORD
    return hmac.compare_digest(password.encode("utf-8"), target.encode("utf-8"))


def _publish_metric(outcome: str) -> None:
    """Emit one ``SessionCheckOutcome`` metric data point per request.

    Failures are swallowed: a CloudWatch outage MUST NOT break sign-in.
    The structured log line is the operator's primary signal anyway.
    """
    try:
        cw = AWSClientsFactory.get_cloudwatch_client()
        cw.put_metric_data(
            Namespace="sample-ai-generated-face-detection/Auth",
            MetricData=[
                {
                    "MetricName": "SessionCheckOutcome",
                    "Dimensions": [{"Name": "Outcome", "Value": outcome}],
                    "Value": 1,
                    "Unit": "Count",
                }
            ],
        )
    except Exception:  # pragma: no cover - defensive; alarms ride on logs
        pass


def _parse_body(raw_body: Optional[str]) -> Tuple[str, str]:
    """Return (username, password) or raise ValueError."""
    if not raw_body:
        raise ValueError("empty body")
    obj = json.loads(raw_body)
    if not isinstance(obj, dict):
        raise ValueError("body is not a JSON object")
    user = obj.get("username")
    pw = obj.get("password")
    if not isinstance(user, str) or not isinstance(pw, str):
        raise ValueError("username/password missing or non-string")
    return user, pw


def _respond(
    status_code: int,
    body: Dict[str, Any],
    *,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    headers = _cors_headers()
    headers["Content-Type"] = "application/json"
    if extra_headers:
        headers.update(extra_headers)
    return {
        "statusCode": status_code,
        "headers": headers,
        "body": json.dumps(body),
    }


def _log_outcome(
    *,
    outcome: str,
    username: str,
    started_monotonic: float,
) -> None:
    duration_ms = int((time.monotonic() - started_monotonic) * 1000)
    _context_logger.info(
        "session_check",
        extra={
            "event": "session_check",
            "outcome": outcome,
            "username": username,
            "duration_ms": duration_ms,
        },
    )


def _warm_pixel_endpoint_async() -> None:
    """Fire-and-forget warm-up of the SageMaker pixel-check endpoint.

    Spawned in a daemon thread so it never blocks the sign-in
    response. The intent is to have a warm container ready by the
    time the user uploads their first image — typically 5-30 seconds
    after sign-in. Provisioned-concurrency keeps one or two workers
    warm permanently, but a third concurrent caller still pays for a
    cold start; the warmer is the cheapest mitigation for that race.

    Failures are silent on purpose. A cold endpoint is not a sign-in
    error, and surfacing the warmer's outcome to the user would be
    confusing UX.
    """
    def _do_warm() -> None:
        try:
            client = AWSClientsFactory.get_sagemaker_runtime_client()
            client.invoke_endpoint(
                EndpointName=_PIXEL_CHECK_ENDPOINT_NAME,
                ContentType="application/x-image",
                Accept="application/json",
                Body=_WARMER_PAYLOAD,
            )
        except Exception:  # noqa: BLE001 — best-effort warmup
            pass

    # ``daemon=True`` so the Lambda runtime can shut down without
    # waiting on the warmer thread. The Lambda execution environment
    # may freeze right after the response is returned anyway, but the
    # background invocation will already be queued at SageMaker by
    # then.
    threading.Thread(target=_do_warm, daemon=True).start()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def lambda_handler(event: Dict[str, Any], _context: Any) -> Dict[str, Any]:
    """Handle one ``/api/session-check`` invocation."""
    started = time.monotonic()
    request_id = _extract_request_id(event)
    source_ip = _extract_source_ip(event)
    _context_logger.set_context(request_id=request_id, source_ip=source_ip)

    method = _extract_method(event).upper()
    if method == "OPTIONS":
        # Preflight. API Gateway also handles this via default CORS
        # preflight options but we cover it defensively in case a
        # misconfigured route forwards OPTIONS to us.
        return {"statusCode": 204, "headers": _cors_headers(), "body": ""}

    # Throttle check fires BEFORE body parse so a flooded source IP
    # cannot waste cycles on JSON parsing or secret reads.
    if _THROTTLE.is_blocked(source_ip):
        try:
            return _respond(429, {"error_code": "RATE_LIMITED"})
        finally:
            _log_outcome(outcome="rate_limited", username="", started_monotonic=started)
            _publish_metric("rate_limited")

    try:
        username, password = _parse_body(event.get("body"))
    except (json.JSONDecodeError, ValueError):
        try:
            return _respond(400, {"error_code": "MALFORMED_REQUEST"})
        finally:
            _log_outcome(outcome="malformed_request", username="", started_monotonic=started)
            _publish_metric("malformed_request")

    try:
        secret = _load_secret()
    except SecretParseError:
        try:
            return _respond(503, {"error_code": "SECRET_UNAVAILABLE"})
        finally:
            _log_outcome(outcome="secret_unavailable", username=username, started_monotonic=started)
            _publish_metric("secret_unavailable")

    if _validate(username, password, secret):
        _THROTTLE.reset(source_ip)
        # Best-effort warm of the SageMaker pixel-check endpoint so
        # the user's first upload after sign-in hits a warm container.
        # Runs in a daemon thread; failures are silent.
        _warm_pixel_endpoint_async()
        cookie = format_session_cookie(username, SESSION_SECRET)
        try:
            return _respond(200, {"ok": True}, extra_headers={"Set-Cookie": cookie})
        finally:
            _log_outcome(outcome="success", username=username, started_monotonic=started)
            _publish_metric("success")

    _THROTTLE.record_failure(source_ip)
    try:
        return _respond(401, {"error_code": "INVALID_CREDENTIALS"})
    finally:
        _log_outcome(outcome="invalid_credentials", username=username, started_monotonic=started)
        _publish_metric("invalid_credentials")
