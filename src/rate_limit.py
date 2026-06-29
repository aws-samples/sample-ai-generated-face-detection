"""DynamoDB-backed per-tenant rate limiter.

Lambda is stateless, so the in-process limiter from ``utils.py`` only protects
a single execution environment. For real enforcement across concurrent
invocations we use atomic DynamoDB counters with a per-minute bucket.

Bucket key: ``{service}#{tenant_id}#{minute_epoch}``
TTL:        minute_epoch + 120 seconds (safe cleanup)

Requirement 29 maps to this module.
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

from botocore.exceptions import ClientError

from src.aws_clients import AWSClientsFactory
from src.config import Config
from src.exceptions import RateLimitError
from src.logger import get_logger

logger = get_logger(__name__)


# Small in-process cache so a single Lambda invocation hitting the limit
# repeatedly doesn't hammer DynamoDB.
_LOCAL_DENY: Dict[str, float] = {}
_LOCAL_DENY_TTL_SECONDS = 5.0


class RateLimiter:
    def __init__(self) -> None:
        self._table = AWSClientsFactory.get_dynamodb_resource().Table(
            Config.DYNAMODB_RATE_LIMIT_TABLE
        )

    @staticmethod
    def _limit_for(service: str) -> Tuple[int, int]:
        """Return (limit, window_seconds) for a service."""
        if service == "bedrock":
            return Config.BEDROCK_RATE_LIMIT, 60
        if service == "rekognition":
            return Config.REKOGNITION_RATE_LIMIT, 1
        if service == "sagemaker":
            return Config.SAGEMAKER_RATE_LIMIT, 60
        return 1000, 60  # conservative default

    def check(self, service: str, tenant_id: str, request_id: str) -> None:
        """Raise ``RateLimitError`` if the tenant has exceeded the limit."""
        limit, window = self._limit_for(service)
        now = int(time.time())
        bucket = now - (now % window)
        pk = f"{service}#{tenant_id}#{bucket}"

        local_deny_until = _LOCAL_DENY.get(pk)
        if local_deny_until and time.time() < local_deny_until:
            raise RateLimitError(
                f"Rate limit exceeded for {service}",
                retry_after_seconds=int(local_deny_until - time.time()) + 1,
                details={"service": service, "limit": limit, "window_seconds": window},
            )

        try:
            self._table.update_item(
                Key={"rate_pk": pk},
                UpdateExpression="ADD #c :one SET #t = :ttl",
                ConditionExpression="attribute_not_exists(#c) OR #c < :limit",
                ExpressionAttributeNames={"#c": "count", "#t": "ttl"},
                ExpressionAttributeValues={
                    ":one": 1,
                    ":limit": limit,
                    ":ttl": bucket + 120,
                },
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code == "ConditionalCheckFailedException":
                retry_after = (bucket + window) - now
                _LOCAL_DENY[pk] = time.time() + min(_LOCAL_DENY_TTL_SECONDS, max(1, retry_after))
                logger.warning(
                    f"Rate limit exceeded: {service} tenant={tenant_id} limit={limit}/{window}s",
                    extra={"request_id": request_id, "tenant_id": tenant_id},
                )
                raise RateLimitError(
                    f"Rate limit exceeded for {service}",
                    retry_after_seconds=max(1, retry_after),
                    details={"service": service, "limit": limit, "window_seconds": window},
                ) from exc
            # Any other DDB error: log and fail open so we don't block traffic
            # on limiter outages.
            logger.error(
                f"Rate limiter DDB error (failing open): {exc}",
                extra={"request_id": request_id, "tenant_id": tenant_id},
            )
