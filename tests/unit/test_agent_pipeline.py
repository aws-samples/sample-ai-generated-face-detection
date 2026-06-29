"""Unit tests for :mod:`src.agent.pipeline`.

Covers the four cases called out in the Task 10 brief:

1. Image-validation rejects oversized payloads *before* the runtime
   client is called (Req 14.3).
2. Happy path: a well-shaped agent response lands on the
   :class:`DetectionResponse` with ``layer2_result.evidence`` /
   ``signals_consulted`` populated and ``recommendation`` mapped
   (Req 1.2, Req 1.3, Req 1.4).
3. :class:`AgentInvocationError` bubbles up unchanged so the handler
   can distinguish timeout / throttled / malformed / generic
   failures (Req 2.5).
4. Recommendation mapping: parametrised over the three classifications
   so every branch of ``_recommendation`` is exercised.

Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5, 14.2, 14.3

Mocking strategy:

* ``StorageManager`` is stubbed via an ``AsyncMock`` injected through
  the ``storage=`` constructor kwarg so we never touch moto / S3.
* ``AgentRuntimeClient`` is stubbed with a ``MagicMock`` whose
  ``invoke`` either returns a valid response dict or raises. The
  pipeline runs ``invoke`` on an executor, so ``MagicMock`` (sync)
  is the correct shape.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from src.agent.pipeline import AgentDetectionPipeline, _recommendation
from src.agent.runtime_client import AgentInvocationError
from src.config import Config
from src.detection import DetectionResponse
from src.exceptions import ValidationError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _small_image() -> Image.Image:
    """Tiny deterministic PNG — fine for both happy-path and error tests."""
    img = Image.new("RGB", (32, 32), color=(200, 120, 40))
    # Pillow only sets ``.format`` after a save+load roundtrip; set it
    # explicitly so the validator accepts it without going through a
    # BytesIO trip.
    img.format = "PNG"
    return img


def _valid_agent_response(
    *,
    classification: str = "AI_GENERATED",
    probability: float = 0.91,
) -> Dict[str, Any]:
    """A well-shaped agent response matching the design's sample body."""
    return {
        "classification": classification,
        "probability_score": probability,
        "evidence": [
            "No EXIF present on the uploaded image.",
            "Nova Pro flagged characteristic SDXL stylistic signature with probability 0.91.",
        ],
        "signals_consulted": [
            {"tool": "exif_check", "duration_ms": 42, "outcome": "success"},
            {"tool": "nova_pro_vision", "duration_ms": 2834, "outcome": "success"},
        ],
        "reasoning": "EXIF absent; Nova Pro 0.91 > 0.75 so AI_GENERATED.",
        "model_ids_used": ["eu.amazon.nova-pro-v1:0"],
    }


def _make_storage(image: Image.Image) -> MagicMock:
    """Build a fake :class:`StorageManager` that yields ``image``."""
    storage = MagicMock()
    storage.retrieve_image = AsyncMock(return_value=image)
    return storage


def _make_pipeline(
    *,
    image: Image.Image,
    runtime_invoke_return: Any = None,
    runtime_invoke_side_effect: Any = None,
) -> tuple[AgentDetectionPipeline, MagicMock, MagicMock]:
    """Build the pipeline under test plus handles to the injected mocks."""
    storage = _make_storage(image)
    runtime = MagicMock()
    if runtime_invoke_side_effect is not None:
        runtime.invoke = MagicMock(side_effect=runtime_invoke_side_effect)
    else:
        runtime.invoke = MagicMock(return_value=runtime_invoke_return)
    pipeline = AgentDetectionPipeline(runtime, storage=storage)
    return pipeline, runtime, storage


# ---------------------------------------------------------------------------
# (1) Image validation rejects oversized payload before runtime is called
# ---------------------------------------------------------------------------


def test_oversized_image_raises_validation_error_before_runtime_is_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A payload larger than ``Config.MAX_IMAGE_SIZE_MB`` must be rejected
    at the validation gate, and ``runtime.invoke`` must never run."""
    # Push the ceiling down to 0 MB so any image trips the size check.
    monkeypatch.setattr(Config, "MAX_IMAGE_SIZE_MB", 0)

    pipeline, runtime, _storage = _make_pipeline(
        image=_small_image(),
        runtime_invoke_return=_valid_agent_response(),
    )

    with pytest.raises(ValidationError) as exc_info:
        asyncio.run(
            pipeline.detect_image(
                s3_bucket="intake",
                s3_key="img.png",
                image_id="img",
                tenant_id="t1",
                request_id="req-oversized",
            )
        )

    # Must be a 413-mapped validation error per the legacy contract.
    assert exc_info.value.http_status == 413
    # Agent runtime must have been untouched.
    runtime.invoke.assert_not_called()


# ---------------------------------------------------------------------------
# (2) Happy path — DetectionResponse carries evidence / signals / fields
# ---------------------------------------------------------------------------


def test_happy_path_builds_detection_response_with_agent_fields() -> None:
    pipeline, runtime, storage = _make_pipeline(
        image=_small_image(),
        runtime_invoke_return=_valid_agent_response(),
    )

    response = asyncio.run(
        pipeline.detect_image(
            s3_bucket="intake",
            s3_key="uploads/abc.png",
            image_id="abc",
            tenant_id="tenant-a",
            request_id="req-happy",
        )
    )

    # Top-level shape (Req 1.2).
    assert isinstance(response, DetectionResponse)
    assert response.image_id == "abc"
    assert response.request_id == "req-happy"
    assert isinstance(response.detection_timestamp, datetime)

    # Layer-2 carries the agent-owned fields (Req 1.3, Req 1.4, Req 10.1, 10.2).
    layer2 = response.layer2_result
    assert layer2.probability_score == pytest.approx(0.91)
    assert layer2.classification == "AI_GENERATED"
    assert layer2.evidence == [
        "No EXIF present on the uploaded image.",
        "Nova Pro flagged characteristic SDXL stylistic signature with probability 0.91.",
    ]
    assert layer2.signals_consulted == [
        {"tool": "exif_check", "duration_ms": 42, "outcome": "success"},
        {"tool": "nova_pro_vision", "duration_ms": 2834, "outcome": "success"},
    ]
    assert layer2.reasoning == "EXIF absent; Nova Pro 0.91 > 0.75 so AI_GENERATED."
    assert layer2.model_ids_used == ["eu.amazon.nova-pro-v1:0"]

    # Overall confidence + recommendation derived from the agent verdict.
    assert response.overall_confidence == pytest.approx(0.91)
    assert response.recommendation == "REJECT"

    # Runtime was called with the full agent payload. We don't care
    # about the exact base64 bytes here — only that the mandatory
    # fields made it onto the wire.
    runtime.invoke.assert_called_once()
    call_kwargs = runtime.invoke.call_args.kwargs
    assert call_kwargs.get("request_id") == "req-happy"
    payload = runtime.invoke.call_args.args[0]
    assert payload["tenant_id"] == "tenant-a"
    assert payload["image_id"] == "abc"
    assert payload["request_id"] == "req-happy"
    assert payload["image_s3_uri"] == "s3://intake/uploads/abc.png"
    assert isinstance(payload["image_bytes_b64"], str) and payload["image_bytes_b64"]

    # Storage was consulted with the right s3_uri.
    storage.retrieve_image.assert_awaited_once()
    assert storage.retrieve_image.await_args.args[0] == "s3://intake/uploads/abc.png"


# ---------------------------------------------------------------------------
# (3) AgentInvocationError propagates unchanged
# ---------------------------------------------------------------------------


def test_agent_invocation_error_propagates_unchanged() -> None:
    timeout_err = AgentInvocationError("AGENT_TIMEOUT", "runtime took too long")
    pipeline, _runtime, _storage = _make_pipeline(
        image=_small_image(),
        runtime_invoke_side_effect=timeout_err,
    )

    with pytest.raises(AgentInvocationError) as exc_info:
        asyncio.run(
            pipeline.detect_image(
                s3_bucket="intake",
                s3_key="img.png",
                image_id="img",
                tenant_id="t1",
                request_id="req-timeout",
            )
        )

    # Exact same error surfaces — no wrapping, no translation.
    assert exc_info.value is timeout_err
    assert exc_info.value.error_code == "AGENT_TIMEOUT"


# ---------------------------------------------------------------------------
# (4) Recommendation mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("classification", "expected"),
    [
        ("NATURAL", "ACCEPT"),
        ("AI_GENERATED", "REJECT"),
        ("UNCERTAIN", "REVIEW"),
    ],
)
def test_recommendation_mapping_direct(classification: str, expected: str) -> None:
    """The tiny helper must map every legal classification."""
    assert _recommendation(classification) == expected


@pytest.mark.parametrize(
    ("classification", "expected"),
    [
        ("NATURAL", "ACCEPT"),
        ("AI_GENERATED", "REJECT"),
        ("UNCERTAIN", "REVIEW"),
    ],
)
def test_recommendation_mapping_via_pipeline(
    classification: str, expected: str
) -> None:
    """End-to-end: the verdict's ``recommendation`` follows the agent's
    ``classification`` through the pipeline builder."""
    pipeline, _runtime, _storage = _make_pipeline(
        image=_small_image(),
        runtime_invoke_return=_valid_agent_response(
            classification=classification, probability=0.5
        ),
    )

    response = asyncio.run(
        pipeline.detect_image(
            s3_bucket="intake",
            s3_key="img.png",
            image_id="img",
            tenant_id="t1",
            request_id=f"req-{classification.lower()}",
        )
    )

    assert response.layer2_result.classification == classification
    assert response.recommendation == expected


# ---------------------------------------------------------------------------
# Content-hash idempotency (Req 15) — Task 10b tests (f/g/h)
# ---------------------------------------------------------------------------


from datetime import datetime, timedelta, timezone

from src.agent.cache import DetectionCacheLookup
from src.agent.pipeline import humanise_duration


def _cache_spy(hit: Dict[str, Any] | None) -> MagicMock:
    """Build a fake :class:`DetectionCacheLookup` that returns ``hit``."""
    spy = MagicMock(spec=DetectionCacheLookup)
    spy.lookup = MagicMock(return_value=hit)
    return spy


def _sample_cache_row(
    *,
    classification: str = "NATURAL",
    probability: float = 0.05,
    detection_timestamp: str = "2025-11-20T12:00:00Z",
) -> Dict[str, Any]:
    return {
        "image_id": "prior-img",
        "tenant_id": "tenant-a",
        "detection_timestamp": detection_timestamp,
        "classification": classification,
        "probability_score": probability,
        "evidence": ["Previous EXIF bullet"],
        "signals_consulted": [
            {"tool": "exif_check", "duration_ms": 42, "outcome": "success"}
        ],
        "reasoning": "EXIF recent.",
        "model_ids_used": [],
    }


# --------------------- (f) Cache hit short-circuits the agent ---------------


def test_cache_hit_short_circuits_agent_invocation() -> None:
    """Req 15.3 — on a hit, the pipeline returns without calling AgentRuntime."""
    storage = _make_storage(_small_image())
    runtime = MagicMock()
    runtime.invoke = MagicMock(return_value=_valid_agent_response())

    # Fix "now" so the age bullet is deterministic ("30 minutes").
    now = datetime(2025, 11, 20, 12, 30, 0, tzinfo=timezone.utc)
    cache = _cache_spy(_sample_cache_row(detection_timestamp="2025-11-20T12:00:00Z"))
    pipeline = AgentDetectionPipeline(
        runtime, storage=storage, cache=cache, clock=lambda: now
    )

    response = asyncio.run(
        pipeline.detect_image(
            s3_bucket="intake",
            s3_key="uploads/dup.png",
            image_id="dup",
            tenant_id="tenant-a",
            request_id="req-hit",
        )
    )

    # Runtime was not invoked at all (Req 15.3).
    runtime.invoke.assert_not_called()
    # Cache was queried exactly once with the tenant and a 64-char hash.
    cache.lookup.assert_called_once()
    call_args = cache.lookup.call_args
    assert call_args.args[0] == "tenant-a"
    assert len(call_args.args[1]) == 64

    # Verdict echoes the cached row.
    assert response.layer2_result.classification == "NATURAL"
    assert response.layer2_result.probability_score == pytest.approx(0.05)
    # A cache-hit bullet was prepended to the evidence list.
    assert response.layer2_result.evidence[0].startswith("Cache hit:")
    assert "30 minutes" in response.layer2_result.evidence[0]
    # And the original evidence bullet is preserved.
    assert "Previous EXIF bullet" in response.layer2_result.evidence


# --------------------- (g) Cache miss invokes agent + forwards hash ---------


def test_cache_miss_invokes_agent_and_forwards_content_hash() -> None:
    """Req 15.4 — on a miss, the agent is invoked and the payload carries
    the content_hash so the combiner persists the GSI key."""
    pipeline_storage = _make_storage(_small_image())
    runtime = MagicMock()
    runtime.invoke = MagicMock(return_value=_valid_agent_response())

    cache = _cache_spy(None)
    pipeline = AgentDetectionPipeline(
        runtime, storage=pipeline_storage, cache=cache
    )

    response = asyncio.run(
        pipeline.detect_image(
            s3_bucket="intake",
            s3_key="uploads/new.png",
            image_id="new",
            tenant_id="tenant-a",
            request_id="req-miss",
        )
    )

    # Cache was consulted, then Runtime was invoked.
    cache.lookup.assert_called_once()
    runtime.invoke.assert_called_once()
    # The payload carries the content_hash (Req 15.4). We don't try to
    # recompute the exact SHA here — just assert the field is a 64-char
    # hex string matching what cache.lookup was given.
    payload = runtime.invoke.call_args.args[0]
    assert "content_hash" in payload
    assert len(payload["content_hash"]) == 64
    assert payload["content_hash"] == cache.lookup.call_args.args[1]

    # Normal miss-path response — classification comes from the agent.
    assert response.layer2_result.classification == "AI_GENERATED"
    # And no cache-hit bullet was prepended on the miss path.
    assert not any(
        e.startswith("Cache hit:") for e in response.layer2_result.evidence
    )


# --------------------- (h) Hit-path latency observably lower ----------------


def test_cache_hit_path_is_observably_faster_than_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req 15.3 — cache hit returns without the agent call, which is the
    only work that reliably dominates pipeline latency. We verify this
    with a mock clock rather than wall time."""
    # Use a monotonic counter that only ticks when ``runtime.invoke`` is
    # called. The hit path doesn't call runtime, so its "time" stays 0.
    ticks = {"n": 0}

    def _slow_invoke(*_a: Any, **_kw: Any) -> Dict[str, Any]:
        # Simulate an expensive agent call by bumping the counter a lot.
        ticks["n"] += 1_000_000
        return _valid_agent_response()

    storage = _make_storage(_small_image())
    runtime = MagicMock()
    runtime.invoke = MagicMock(side_effect=_slow_invoke)

    # Miss path — runtime is called.
    miss_cache = _cache_spy(None)
    miss_pipeline = AgentDetectionPipeline(
        runtime, storage=storage, cache=miss_cache
    )
    start_miss = ticks["n"]
    asyncio.run(
        miss_pipeline.detect_image(
            s3_bucket="intake",
            s3_key="x.png",
            image_id="x",
            tenant_id="tenant-a",
            request_id="r-m",
        )
    )
    miss_ticks = ticks["n"] - start_miss

    # Hit path — runtime is NOT called.
    hit_cache = _cache_spy(_sample_cache_row())
    hit_pipeline = AgentDetectionPipeline(
        runtime, storage=_make_storage(_small_image()), cache=hit_cache
    )
    start_hit = ticks["n"]
    asyncio.run(
        hit_pipeline.detect_image(
            s3_bucket="intake",
            s3_key="x.png",
            image_id="x",
            tenant_id="tenant-a",
            request_id="r-h",
        )
    )
    hit_ticks = ticks["n"] - start_hit

    assert hit_ticks == 0
    assert miss_ticks > 0
    assert hit_ticks < miss_ticks


# --------------------- humanise_duration helper coverage --------------------


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        (timedelta(seconds=5), "5 seconds"),
        (timedelta(seconds=59), "59 seconds"),
        (timedelta(minutes=3), "3 minutes"),
        (timedelta(hours=2, minutes=5), "2 hours"),
        (timedelta(days=3, hours=1), "3 days"),
        (timedelta(seconds=-5), "0 seconds"),  # defensive clamp
    ],
)
def test_humanise_duration(delta: timedelta, expected: str) -> None:
    assert humanise_duration(delta) == expected
