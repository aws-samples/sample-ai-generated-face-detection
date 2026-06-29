"""Content-hash idempotency for detection results (Req 15).

Provides :class:`DetectionCacheLookup`, a tiny wrapper around the
``by-tenant-content-hash`` GSI on the ``ai-detection-results``
DynamoDB table. A successful lookup returns the newest
Evidence_Record written for the same tenant + same SHA-256 image
hash within the last 24 hours, so duplicate uploads short-circuit
the whole agent invocation (Req 15.2, 15.3, 15.8).

Design notes worth keeping in mind:

* ``compute_content_hash`` takes the raw bytes as fetched from S3,
  not the PIL-decoded pixels. Two uploads of the *same file* must
  hash the same, and re-encoding through Pillow would subtly change
  bytes (EXIF stripping, different deflate settings, ...).
* The GSI uses a composite partition key ``{tenant_id}#{content_hash}``
  so cross-tenant collisions are impossible by construction
  (Req 15.6). DynamoDB GSIs only take one partition-key attribute,
  and ``tenant_id`` alone would be catastrophically hot.
* The lookup is best-effort. On *any* error — network, throttling,
  missing index, malformed row — we log a WARN and return None.
  Cache failures must never break a legitimate detect call, since
  the fallback (invoke the agent) is always correct.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import boto3
from boto3.dynamodb.conditions import Key

from src.config import Config
from src.logger import get_logger

logger = get_logger(__name__)


# Req 15.2 / Detection_Idempotency_TTL glossary entry: the cache is
# valid for 24 hours. Kept as a module-level constant so tests can
# monkeypatch a shorter window if needed.
CACHE_TTL_HOURS = 24

# GSI name must match the CDK declaration in
# ``infrastructure/stacks/pipeline_stack.py``.
CACHE_GSI_NAME = "by-tenant-content-hash"


def compute_content_hash(image_bytes: bytes) -> str:
    """SHA-256 hex digest of the raw image bytes (Req 15.1).

    Stable, deterministic, and fast enough to be invisible in the
    request budget: ~2 ms for a 5 MB image on a typical Lambda
    x86_64 worker.
    """
    return hashlib.sha256(image_bytes).hexdigest()


def content_hash_pk(tenant_id: str, content_hash: str) -> str:
    """GSI partition-key builder.

    ``{tenant_id}#{content_hash}`` isolates tenants by construction
    (Req 15.6) and keeps the partition hot-spotting risk bounded to
    "one tenant keeps re-uploading the same image", which is exactly
    the workload this cache is designed to handle.
    """
    return f"{tenant_id}#{content_hash}"


def _cutoff_timestamp(now: Optional[datetime] = None) -> str:
    """ISO-8601 UTC timestamp for ``now - CACHE_TTL_HOURS``.

    The combiner writes ``detection_timestamp`` with microseconds
    stripped and a trailing ``Z``; we mirror that format here so the
    DynamoDB range-comparison on the sort key works purely on strings.
    """
    reference = now or datetime.now(timezone.utc)
    cutoff = reference - timedelta(hours=CACHE_TTL_HOURS)
    return cutoff.replace(microsecond=0).isoformat().replace("+00:00", "Z")


class DetectionCacheLookup:
    """Read-side helper for the content-hash idempotency cache.

    Instances hold a handle on the DynamoDB ``Table`` resource; they
    are cheap to construct so there's no pooling concern worth
    carrying over from :class:`~src.storage.StorageManager`.
    """

    def __init__(self) -> None:
        self._table = boto3.resource(
            "dynamodb", region_name=Config.AWS_REGION
        ).Table(Config.DYNAMODB_DETECTION_TABLE)

    def lookup(
        self,
        tenant_id: str,
        content_hash: str,
        *,
        now: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return the newest completed record for this hash, if < 24 h old.

        Args:
            tenant_id: Caller's tenant; scopes the lookup (Req 15.6).
            content_hash: SHA-256 hex digest of the image bytes.
            now: Optional clock override. Production callers don't
                set this; the unit tests do so they can pin the
                cutoff to a deterministic value.

        Returns:
            The DynamoDB Item dict (as returned by boto3) when a
            fresh hit is found, otherwise ``None``. ``None`` is also
            returned on any DynamoDB error — cache failures must
            never break a detect call (see module docstring).
        """
        pk = content_hash_pk(tenant_id, content_hash)
        cutoff = _cutoff_timestamp(now)
        try:
            resp = self._table.query(
                IndexName=CACHE_GSI_NAME,
                KeyConditionExpression=(
                    Key("content_hash_pk").eq(pk)
                    & Key("detection_timestamp").gte(cutoff)
                ),
                ScanIndexForward=False,  # newest first
                Limit=1,
            )
        except Exception as exc:  # noqa: BLE001 — see module docstring
            logger.warning(
                "detection_cache.lookup_failed",
                extra={"tenant_id": tenant_id, "error": str(exc)},
            )
            return None
        items = resp.get("Items") or []
        return items[0] if items else None


__all__ = [
    "CACHE_TTL_HOURS",
    "CACHE_GSI_NAME",
    "compute_content_hash",
    "content_hash_pk",
    "DetectionCacheLookup",
]
