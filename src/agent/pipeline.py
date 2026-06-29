"""Detection pipeline wrapper that routes through Bedrock AgentCore Runtime.

This module is the ``USE_AGENT=true`` counterpart to
:class:`src.detection.DetectionPipeline`. It exposes the same public
surface (``detect_image`` and ``detect_batch`` coroutines returning
:class:`~src.detection.DetectionResponse` objects) so the Lambda handler
can swap implementations based on the feature flag without any other
code change (Req 1.1, Req 1.2, Req 2.1, Req 2.2).

Responsibilities, in call order:

1. Fetch image bytes from the intake bucket via the existing
   :class:`~src.storage.StorageManager` — the agent container never
   touches S3 directly (Req 14.3 + design "Region strategy").
2. Validate size, format, and dimensions via ``src.utils.validate_*``
   so oversized / malformed uploads never reach the runtime
   (Req 14.3 + design "Security").
3. Base64-encode the bytes and build the agent request JSON.
4. Invoke :meth:`AgentRuntimeClient.invoke`. Any failure propagates as
   :class:`AgentInvocationError` unchanged so the handler can map the
   ``error_code`` to the right HTTP status (Req 2.5).
5. Map the agent's response to :class:`DetectionResponse`. No DynamoDB
   write here — :func:`combine_evidence` already persisted the
   Evidence_Record (Req 8.1, Req 8.2).

Notes worth calling out for future readers:

* ``layer1_result`` is populated conservatively: the agent response does
  not carry the raw C2PA manifest, so we return ``provenance_valid=False``
  / ``signature_verified=False`` / ``c2pa_claim=None`` in every case.
  The detailed provenance story lives on ``layer2_result.evidence`` and
  ``layer2_result.signals_consulted`` where the UI can render it
  (Req 10.1, Req 10.2).
* ``detect_batch`` fans out via ``asyncio.gather`` with a concurrency
  cap of 5 so the AgentCore runtime is not hammered. Per-item failures
  surface as an error-tagged :class:`DetectionResponse` exactly the way
  the legacy pipeline does.
"""

from __future__ import annotations

import asyncio
import base64
import io
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from PIL import Image

from src.agent.cache import (
    DetectionCacheLookup,
    compute_content_hash,
    content_hash_pk,
)
from src.agent.runtime_client import AgentInvocationError, AgentRuntimeClient
from src.config import Config
from src.detection import DetectionResponse, Layer1Result, Layer2Result
from src.exceptions import PipelineException, ValidationError
from src.logger import get_logger
from src.storage import StorageManager
from src.utils import (
    validate_image_dimensions,
    validate_image_format,
    validate_image_size,
)

# ``runtime_client`` here is duck-typed: anything with a matching
# ``invoke(payload, *, request_id) -> Dict[str, Any]`` method works.
# Today that is either :class:`AgentRuntimeClient` (AgentCore Runtime
# path) or :class:`~src.agent.inline_orchestrator.InlineAgentOrchestrator`
# (the inline fallback when AGENTCORE_RUNTIME_ARN is unset — Task 19a).
# We deliberately keep the annotation loose with ``Any`` rather than a
# :class:`typing.Protocol` because the invoke surface is tiny and the
# PEP 544 ceremony would add more noise than it removes.


logger = get_logger(__name__)


# Concurrency cap on batch fan-out. Five concurrent agent invocations is
# a safe default given each request may burn a Nova + Claude vision
# call; higher than this risks AgentCore throttling.
_BATCH_CONCURRENCY = 5


def humanise_duration(td: timedelta) -> str:
    """Return a short human-readable age for the cache-hit evidence bullet.

    Chosen granularity: seconds below 1 minute, minutes below 1 hour,
    hours below 1 day, otherwise days. Always integer-valued so the
    UI string stays readable ("3 minutes ago", not "3.217 minutes ago").
    """
    seconds = int(td.total_seconds())
    if seconds < 0:
        seconds = 0
    if seconds < 60:
        return f"{seconds} seconds"
    if seconds < 3600:
        return f"{seconds // 60} minutes"
    if seconds < 86400:
        return f"{seconds // 3600} hours"
    return f"{seconds // 86400} days"


def _parse_detection_timestamp(value: Any) -> Optional[datetime]:
    """Best-effort parse of a stored ``detection_timestamp`` attribute.

    The combiner writes ISO-8601 UTC strings with a trailing ``Z``;
    :meth:`datetime.fromisoformat` accepts that shape from Python 3.11
    onward. Anything else (missing, non-string, malformed) returns
    ``None`` so the cache path can still fire — we just skip the age
    bullet instead of crashing.
    """
    if not isinstance(value, str):
        return None
    try:
        # ``datetime.fromisoformat`` handles the Z suffix on 3.11+.
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _recommendation(classification: str) -> str:
    """Map the agent's three-way classification to the UI recommendation.

    Mirrors :func:`src.detection._combine` for the layer-2 branches so
    the UI renders the same semantics regardless of which pipeline
    produced the verdict.
    """
    return {
        "AI_GENERATED": "REJECT",
        "NATURAL": "ACCEPT",
        "UNCERTAIN": "REVIEW",
    }.get(classification, "REVIEW")


class AgentDetectionPipeline:
    """Agent-routed detection pipeline.

    The class is intentionally minimal — the interesting logic lives in
    the agent itself. This wrapper is just an adapter between the Lambda
    handler's synchronous-style request plumbing and the agent's
    synchronous ``invoke`` call.
    """

    def __init__(
        self,
        runtime_client: Any,
        *,
        storage: Optional[StorageManager] = None,
        cache: Optional[DetectionCacheLookup] = None,
        clock: Optional[Any] = None,
    ) -> None:
        # Accept anything that satisfies
        # ``invoke(payload, *, request_id) -> Dict[str, Any]``. In
        # production this is either AgentRuntimeClient or
        # InlineAgentOrchestrator; tests routinely pass a MagicMock.
        self._runtime = runtime_client
        self._storage = storage or StorageManager()
        # Cache is optional so tests can inject a spy/stub. The default
        # constructs a live boto3-backed handle (Req 15.2, 15.3).
        self._cache = cache if cache is not None else DetectionCacheLookup()
        # ``clock`` is a zero-arg callable returning a timezone-aware
        # ``datetime``; lets the unit tests pin "now" deterministically
        # so cache-age humanisation is stable.
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    # ------------------------------------------------------------------ #
    # Single-image entry point
    # ------------------------------------------------------------------ #

    async def detect_image(
        self,
        *,
        s3_bucket: str,
        s3_key: str,
        image_id: Optional[str],
        tenant_id: str,
        request_id: str,
        force_fresh: bool = False,
        deep_analysis: bool = False,
        fast_mode: bool = False,
    ) -> DetectionResponse:
        """Detect a single image through Agent_Runtime.

        Args:
            force_fresh: When ``True``, skip the content-hash
                idempotency cache and always run the full agent
                pipeline. Useful for "re-analyze" flows where the
                user explicitly wants a fresh verdict, or as the
                default UI behaviour so a browser click is never
                ambiguous between a cache hit and a real run.
                When ``False`` (default), a prior completed record
                less than 24 h old is returned verbatim per Req 15.3.
            deep_analysis: When ``True``, the orchestrator runs
                Nova Pro AND Claude Sonnet on every image, regardless
                of whether earlier short-circuits (EXIF / C2PA / pixel
                detector) already decided. This is the opt-in "deep
                analysis" mode exposed as a checkbox on the web UI —
                useful when users don't trust a fast-path verdict and
                want the expensive vision LLMs to cross-check. Adds
                ~15-25 seconds to the request.

        Raises:
            ValidationError: if the image fails size / format / dimension
                validation (handler maps to HTTP 400/413).
            AgentInvocationError: if the agent call fails. Propagated
                unchanged so the handler can distinguish AGENT_TIMEOUT,
                AGENT_THROTTLED, AGENT_RESPONSE_MALFORMED, and
                AGENT_INVOCATION_FAILED (Req 2.5).
        """
        detection_timestamp = datetime.now(timezone.utc)
        s3_uri = f"s3://{s3_bucket}/{s3_key}"
        effective_image_id = image_id or s3_key.rsplit("/", 1)[-1].split(".")[0]

        logger.info(
            "agent_pipeline.detect_image.start",
            extra={
                "request_id": request_id,
                "image_id": effective_image_id,
                "tenant_id": tenant_id,
                "s3_uri": s3_uri,
                "force_fresh": force_fresh,
            },
        )

        # 1. Fetch bytes from S3 via the existing storage manager. This
        # also gives us a PIL Image that we validate below; the agent
        # itself only needs the raw bytes (base64-encoded) so it can
        # hand them to its five MCP tools.
        image = await self._storage.retrieve_image(s3_uri, tenant_id, request_id)
        image_bytes, original_format = self._validate_and_serialize(image, effective_image_id)

        # 1b. Content-hash idempotency (Req 15). Compute the SHA-256
        # digest of the raw bytes, then look up a prior completed
        # Evidence_Record for this tenant that is < 24 h old. On a hit,
        # return immediately without spending an agent invocation.
        #
        # ``force_fresh`` bypasses the lookup entirely so a user hitting
        # the "Analyze" (or "Re-analyze") button always sees a freshly
        # computed verdict, not a cached one. The combiner's write path
        # still persists the new row so subsequent default-cache calls
        # continue to work normally.
        now = self._clock()
        content_hash = compute_content_hash(image_bytes)
        if not force_fresh:
            cached = self._cache.lookup(tenant_id, content_hash)
            if cached is not None:
                logger.info(
                    "agent_pipeline.cache_hit",
                    extra={
                        "request_id": request_id,
                        "image_id": effective_image_id,
                        "tenant_id": tenant_id,
                        "content_hash": content_hash[:16],
                    },
                )
                return self._build_response_from_cache(
                    cached=cached,
                    image_id=effective_image_id,
                    detection_timestamp=detection_timestamp,
                    request_id=request_id,
                    now=now,
                )
        else:
            logger.info(
                "agent_pipeline.force_fresh",
                extra={
                    "request_id": request_id,
                    "image_id": effective_image_id,
                    "tenant_id": tenant_id,
                    "content_hash": content_hash[:16],
                },
            )

        # 2. Build the agent request JSON. Mirrors the contract in the
        # design's "Agent request JSON" section verbatim. ``content_hash``
        # is threaded through so the combiner persists it as the GSI
        # partition-key attribute for future lookups (Req 15.4).
        payload: Dict[str, Any] = {
            "image_s3_uri": s3_uri,
            "image_bytes_b64": base64.b64encode(image_bytes).decode("ascii"),
            "tenant_id": tenant_id,
            "request_id": request_id,
            "image_id": effective_image_id,
            "content_hash": content_hash,
            # Propagate force_fresh so the combiner knows to skip the
            # ConditionExpression on the put_item. Without this, a
            # force-fresh call that reuses the same image_id (common
            # on "re-analyze" clicks) trips ConditionalCheckFailedException
            # and surfaces as a bogus "winner not found" error.
            "force_fresh": force_fresh,
            # Propagate deep_analysis so the inline orchestrator
            # bypasses short-circuits and runs the full vision
            # cascade. Defaults to False (the pipeline short-circuits
            # normally on fast-path signals).
            "deep_analysis": deep_analysis,
            # Original image format before any compression (e.g. "PNG").
            # Compression may convert to JPEG for API limits, so tools
            # need the original format to detect AI-generation signals.
            "original_format": original_format,
            # ``fast_mode`` keeps Phase A (Nova + Claude) but skips
            # Opus tiebreaker + Phase B/C composite cascade. Used by
            # the UI client to stay under the 29s API Gateway timeout.
            "fast_mode": fast_mode,
        }

        # 3. Invoke the runtime. ``invoke`` is synchronous boto3; run it
        # on a worker thread so we don't block the event loop.
        loop = asyncio.get_event_loop()
        agent_response = await loop.run_in_executor(
            None,
            lambda: self._runtime.invoke(payload, request_id=request_id),
        )

        # 4. Map onto DetectionResponse. Every field below is required by
        # Req 1.2.
        return self._build_response(
            agent_response=agent_response,
            image_id=effective_image_id,
            detection_timestamp=detection_timestamp,
            request_id=request_id,
        )

    # ------------------------------------------------------------------ #
    # Batch entry point
    # ------------------------------------------------------------------ #

    async def detect_batch(
        self,
        images: List[Dict[str, str]],
        tenant_id: str,
        request_id: str,
    ) -> List[DetectionResponse]:
        """Concurrent fan-out of :meth:`detect_image` with a fixed cap.

        Per-item failures are swallowed into error-tagged responses so
        partial success mirrors :class:`src.detection.DetectionPipeline`
        batch semantics and the ``/api/detect/batch`` contract.
        """
        if not images:
            raise ValidationError("images list cannot be empty", field="images")

        sem = asyncio.Semaphore(_BATCH_CONCURRENCY)

        async def _one(item: Dict[str, str], idx: int) -> DetectionResponse:
            async with sem:
                try:
                    return await self.detect_image(
                        s3_bucket=item["s3_bucket"],
                        s3_key=item["s3_key"],
                        image_id=item.get("image_id"),
                        tenant_id=tenant_id,
                        request_id=f"{request_id}.{idx}",
                    )
                except Exception as exc:  # noqa: BLE001 - partial failures allowed
                    logger.warning(
                        f"agent_pipeline.batch.item_failed: {exc}",
                        extra={"request_id": request_id, "tenant_id": tenant_id},
                    )
                    return DetectionResponse(
                        image_id=item.get("image_id", f"batch-{idx}"),
                        detection_timestamp=datetime.now(timezone.utc),
                        layer1_result=Layer1Result(False, False, None),
                        layer2_result=Layer2Result(0.0, "UNCERTAIN"),
                        overall_confidence=0.0,
                        recommendation="REVIEW",
                        request_id=f"{request_id}.{idx}",
                        error_status=str(exc),
                    )

        return await asyncio.gather(*[_one(it, i) for i, it in enumerate(images)])

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _validate_and_serialize(self, image: Image.Image, image_id: str) -> tuple[bytes, str]:
        """Validate the decoded image and return the bytes to forward.

        Runs format / dimension / size checks against ``Config.*`` so
        nothing bigger than ``Config.MAX_IMAGE_SIZE_MB`` ever hits
        Agent_Runtime. Uses the same validators as the legacy
        :class:`DetectionPipeline` so both paths reject the same set of
        inputs (Req 14.3).
        """
        fmt = (image.format or "").upper() or "PNG"
        if not validate_image_format(fmt, Config.SUPPORTED_IMAGE_FORMATS):
            raise ValidationError(
                f"Unsupported image format: {fmt}",
                field="image_format",
                details={"supported": Config.SUPPORTED_IMAGE_FORMATS},
            )
        width, height = image.size
        if not validate_image_dimensions(width, height, Config.MAX_IMAGE_DIMENSIONS):
            raise ValidationError(
                f"Image dimensions {width}x{height} exceed maximum "
                f"{Config.MAX_IMAGE_DIMENSIONS}x{Config.MAX_IMAGE_DIMENSIONS}",
                field="image_dimensions",
            )

        buf = io.BytesIO()
        save_fmt = fmt if fmt in {"PNG", "JPEG"} else "PNG"
        # Preserve EXIF metadata — stripping it breaks the EXIF tool
        # (real camera photos would appear metadata-free).
        exif_data = image.info.get("exif", b"")
        save_kwargs = {"format": save_fmt}
        if exif_data and save_fmt == "JPEG":
            save_kwargs["exif"] = exif_data
        image.save(buf, **save_kwargs)
        raw = buf.getvalue()

        # Bedrock and Rekognition reject payloads > 5 MB. Convert to
        # JPEG at high quality to fit within API limits without losing
        # meaningful visual detail for detection.
        _API_LIMIT = 5 * 1024 * 1024
        if len(raw) > _API_LIMIT:
            img = image.copy()
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            for quality in (92, 85, 75, 60):
                buf = io.BytesIO()
                save_kw = {"format": "JPEG"}
                if exif_data:
                    save_kw["exif"] = exif_data
                img.save(buf, quality=quality, **save_kw)
                raw = buf.getvalue()
                if len(raw) <= _API_LIMIT:
                    break

        if not validate_image_size(len(raw), Config.MAX_IMAGE_SIZE_MB):
            err = ValidationError(
                f"Image size {len(raw) // (1024 * 1024)}MB exceeds maximum "
                f"{Config.MAX_IMAGE_SIZE_MB}MB",
                field="image_size",
            )
            # Match the HTTP 413 mapping the legacy pipeline uses.
            err.http_status = 413
            raise err
        return raw, save_fmt

    def _build_response(
        self,
        *,
        agent_response: Dict[str, Any],
        image_id: str,
        detection_timestamp: datetime,
        request_id: str,
    ) -> DetectionResponse:
        """Translate an agent JSON response into :class:`DetectionResponse`.

        The agent response has already been strict-parsed by
        :class:`AgentRuntimeClient`, so unknown top-level keys cannot
        reach this method. We still clamp ``probability_score`` into
        ``[0, 1]`` defensively (Req 8.4 / Req 12.4) since the runtime
        validator only checks shape, not value range.
        """
        classification = str(agent_response.get("classification", "UNCERTAIN"))
        probability = float(agent_response.get("probability_score", 0.5))
        # Clamp to the unit interval. If the agent ever returns something
        # outside [0, 1] this is still the cheapest way to uphold Req 8.4
        # without raising on what is otherwise a live response.
        if probability < 0.0:
            probability = 0.0
        elif probability > 1.0:
            probability = 1.0

        evidence = list(agent_response.get("evidence", []) or [])
        signals_consulted = list(agent_response.get("signals_consulted", []) or [])
        reasoning = agent_response.get("reasoning")
        model_ids_used = list(agent_response.get("model_ids_used", []) or [])
        # Composite-cascade output (Req 17.5). Thread it through to
        # Layer2Result so the DetectionResponse carries per-region
        # findings to the web UI. Defaults to the canonical empty
        # shape so the UI always gets a predictable dict — Req 17.6.
        composite_analysis = agent_response.get("composite_analysis") or {
            "has_composite_elements": False,
            "regions": [],
            "layers_consulted": [],
        }
        # Face-swap composite signal (May 2026). Pre-computed by the
        # combiner; default to the neutral "no signal" shape if the
        # agent response predates the field.
        composite_signal = agent_response.get("composite_signal") or {
            "has_ai_face_with_real_context": False,
            "face_forensics_ai_score": 0.0,
            "face_count": 0,
            "vision_mean": 0.5,
            "pixel_score": 0.5,
        }
        # Req 20 — Rekognition celebrity matches. Defaults to an empty
        # list so the UI always gets a list (never None or absent)
        # and can render "no celebrities detected" from shape alone.
        celebrities = list(agent_response.get("celebrities") or [])

        layer2 = Layer2Result(
            probability_score=probability,
            classification=classification,
            evidence=evidence,
            signals_consulted=signals_consulted,
            reasoning=reasoning,
            model_ids_used=model_ids_used,
            composite_analysis=composite_analysis,
            composite_signal=composite_signal,
            celebrities=celebrities,
        )

        # ``layer1_result`` is conservative — see module docstring. The
        # detailed provenance narrative is in evidence/signals_consulted.
        layer1 = Layer1Result(
            provenance_valid=False,
            signature_verified=False,
            c2pa_claim=None,
        )

        return DetectionResponse(
            image_id=image_id,
            detection_timestamp=detection_timestamp,
            layer1_result=layer1,
            layer2_result=layer2,
            overall_confidence=probability,
            recommendation=_recommendation(classification),
            request_id=request_id,
        )

    def _build_response_from_cache(
        self,
        *,
        cached: Dict[str, Any],
        image_id: str,
        detection_timestamp: datetime,
        request_id: str,
        now: datetime,
    ) -> DetectionResponse:
        """Build a :class:`DetectionResponse` from a cached Evidence_Record.

        Copies classification / probability / signals / reasoning /
        model_ids verbatim so the second call returns the same verdict
        as the first (Req 15.8). Prepends a single evidence bullet
        describing the cache hit so the UI clearly shows why a verdict
        came back in sub-200 ms (Req 15.3).
        """
        classification = str(cached.get("classification", "UNCERTAIN"))
        # DynamoDB returns numbers as ``Decimal`` — coerce to ``float``
        # so the public contract's numeric type (Req 8.4 / 12.4) holds.
        raw_prob = cached.get("probability_score", 0.5)
        probability = float(raw_prob) if raw_prob is not None else 0.5
        if probability < 0.0:
            probability = 0.0
        elif probability > 1.0:
            probability = 1.0

        original_evidence = list(cached.get("evidence") or [])
        # ``signals_consulted`` entries come back with ``Decimal``
        # ``duration_ms`` values; coerce to int so downstream JSON
        # encoders don't need a custom handler.
        signals_consulted: List[Dict[str, Any]] = []
        for s in cached.get("signals_consulted") or []:
            if not isinstance(s, dict):
                continue
            entry = dict(s)
            if "duration_ms" in entry:
                try:
                    entry["duration_ms"] = int(entry["duration_ms"])
                except (TypeError, ValueError):
                    entry["duration_ms"] = 0
            signals_consulted.append(entry)

        reasoning = cached.get("reasoning")
        model_ids_used = list(cached.get("model_ids_used") or [])

        # Composite-cascade block from the cached row. DynamoDB stores
        # it with Decimals and may be missing on pre-Req-17 rows —
        # coerce to plain Python here (the combiner's
        # ``_coerce_composite_analysis`` helper would be overkill for
        # this path since we're already walking the dict).
        cached_composite = cached.get("composite_analysis")
        if isinstance(cached_composite, dict):
            composite_regions: List[Dict[str, Any]] = []
            for r in cached_composite.get("regions") or []:
                if not isinstance(r, dict):
                    continue
                region = dict(r)
                if "ai_likelihood" in region:
                    try:
                        region["ai_likelihood"] = float(region["ai_likelihood"])
                    except (TypeError, ValueError):
                        region["ai_likelihood"] = 0.0
                bbox = region.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    try:
                        region["bbox"] = [float(v) for v in bbox]
                    except (TypeError, ValueError):
                        region.pop("bbox", None)
                composite_regions.append(region)
            composite_analysis = {
                "has_composite_elements": bool(
                    cached_composite.get("has_composite_elements", False)
                ),
                "regions": composite_regions,
                "layers_consulted": [
                    str(l)
                    for l in (cached_composite.get("layers_consulted") or [])
                    if isinstance(l, str)
                ],
            }
        else:
            composite_analysis = {
                "has_composite_elements": False,
                "regions": [],
                "layers_consulted": [],
            }

        # Cache-hit composite_signal (May 2026). Older cached rows
        # predate the field; synthesize the neutral default so the
        # UI always finds the key.
        cached_signal = cached.get("composite_signal")
        if isinstance(cached_signal, dict):
            def _f(key: str, default: float) -> float:
                try:
                    return float(cached_signal.get(key, default))
                except (TypeError, ValueError):
                    return default

            composite_signal = {
                "has_ai_face_with_real_context": bool(
                    cached_signal.get("has_ai_face_with_real_context", False)
                ),
                "face_forensics_ai_score": _f("face_forensics_ai_score", 0.0),
                "face_count": int(cached_signal.get("face_count", 0) or 0),
                "vision_mean": _f("vision_mean", 0.5),
                "pixel_score": _f("pixel_score", 0.5),
            }
        else:
            composite_signal = {
                "has_ai_face_with_real_context": False,
                "face_forensics_ai_score": 0.0,
                "face_count": 0,
                "vision_mean": 0.5,
                "pixel_score": 0.5,
            }

        # Build the cache-hit bullet. If we can't parse the stored
        # timestamp (shouldn't happen — the combiner writes a fixed
        # format — but stay defensive) fall back to a timestamp-free
        # message so we still flag the cache hit to the user.
        prior_ts = _parse_detection_timestamp(cached.get("detection_timestamp"))
        if prior_ts is not None:
            age = now - prior_ts
            bullet = f"Cache hit: identical image analysed {humanise_duration(age)} ago"
        else:
            bullet = "Cache hit: identical image analysed earlier"
        evidence = [bullet, *original_evidence]

        # Req 20 — celebrities on the cached row. DynamoDB may store
        # an empty list or a list of dicts; coerce defensively so
        # the response shape is always a list of dicts.
        cached_celebs = cached.get("celebrities") or []
        celebrities: List[Dict[str, Any]] = []
        for c in cached_celebs:
            if not isinstance(c, dict):
                continue
            entry = dict(c)
            # DDB returns numbers as Decimal — cast confidence to float.
            if "confidence" in entry:
                try:
                    entry["confidence"] = float(entry["confidence"])
                except (TypeError, ValueError):
                    entry["confidence"] = 0.0
            bbox = entry.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                try:
                    entry["bbox"] = [float(v) for v in bbox]
                except (TypeError, ValueError):
                    entry.pop("bbox", None)
            celebrities.append(entry)

        layer2 = Layer2Result(
            probability_score=probability,
            classification=classification,
            evidence=evidence,
            signals_consulted=signals_consulted,
            reasoning=reasoning,
            model_ids_used=model_ids_used,
            composite_analysis=composite_analysis,
            composite_signal=composite_signal,
            celebrities=celebrities,
        )
        layer1 = Layer1Result(
            provenance_valid=False,
            signature_verified=False,
            c2pa_claim=None,
        )
        return DetectionResponse(
            image_id=image_id,
            detection_timestamp=detection_timestamp,
            layer1_result=layer1,
            layer2_result=layer2,
            overall_confidence=probability,
            recommendation=_recommendation(classification),
            request_id=request_id,
        )


__all__ = ["AgentDetectionPipeline", "_recommendation", "humanise_duration"]
