"""Lambda handler for S3 ObjectCreated events on the intake bucket.

Fans out each record to the same detection pipeline the synchronous
``/api/detect`` endpoint uses, selected per-request by the
``_pick_pipeline`` helper in :mod:`lambda_handlers.detection_handler`.

This is the S3-async counterpart to the synchronous API path. Before
Phase 2a (Req 17) the two handlers used different pipelines — this
one always used the legacy SageMaker ensemble, while ``/api/detect``
switched between legacy and agent based on ``USE_AGENT``. That split
caused duplicate detections for every browser upload (the browser
hits ``/api/detect`` synchronously while S3 fires this handler
asynchronously from the same PUT) and the two results would race to
write to DynamoDB. Consolidating on ``_pick_pipeline`` eliminates
that race and means both paths obey the same feature flag.

Individual failures are logged but do not abort the batch — S3 event
sources don't retry partial successes by design.
"""

from __future__ import annotations

import asyncio
import urllib.parse
from typing import Any, Dict

# Import the shared pipeline picker so both the sync API and the S3
# event source agree on which backend (legacy SageMaker vs. inline
# agent vs. AgentCore Runtime) a given request uses.
from lambda_handlers.detection_handler import _pick_pipeline
from src.logger import ContextLogger, get_logger
from src.utils import RequestTracer

logger = get_logger(__name__)
context_logger = ContextLogger(logger)


def lambda_handler(event: Dict[str, Any], _context: Any) -> Dict[str, Any]:
    request_id = RequestTracer.generate_request_id()
    context_logger.set_context(request_id=request_id)

    records = event.get("Records", []) or []
    # Pick the pipeline once per invocation — the flag only matters for
    # routing, and a single S3 event batch will run consistently
    # against one backend. Doing this per-record would add per-record
    # env-read overhead for zero behavioural gain.
    pipeline = _pick_pipeline()

    processed = 0
    failed = 0

    for record in records:
        try:
            s3_info = record["s3"]
            bucket = s3_info["bucket"]["name"]
            key = urllib.parse.unquote_plus(s3_info["object"]["key"])
            tenant_id = _extract_tenant(key)

            asyncio.run(
                pipeline.detect_image(
                    s3_bucket=bucket,
                    s3_key=key,
                    image_id=None,
                    tenant_id=tenant_id,
                    request_id=f"{request_id}.s3",
                )
            )
            processed += 1

        except Exception as exc:  # noqa: BLE001
            failed += 1
            context_logger.error(f"S3 event record failed: {exc}")

    return {"statusCode": 200, "processed": processed, "failed": failed}


def _extract_tenant(key: str) -> str:
    """Treat the first path segment as tenant id if present, else 'default'."""
    if "/" in key:
        return key.split("/", 1)[0]
    return "default"
