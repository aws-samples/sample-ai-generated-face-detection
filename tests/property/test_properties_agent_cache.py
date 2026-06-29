"""Property-based test for content-hash idempotency (Req 15).

Feature: agentic-image-detection
Property 6: content-hash idempotency round-trip (Req 15.8)

For any image bytes ``b`` and tenant ``t``, two successive calls to
:meth:`AgentDetectionPipeline.detect_image` must return the same
``classification``, ``probability_score``, and ``model_ids_used``.
The second call's ``evidence`` array must contain the ``"Cache hit:"``
bullet; the first must not.

Mocking strategy — why the pipeline is wired up with fakes:

* ``StorageManager.retrieve_image`` is stubbed via an ``AsyncMock`` so
  the pipeline consumes the exact PIL image the test hands in. No S3,
  no moto.
* ``AgentRuntimeClient.invoke`` is a ``MagicMock`` that returns a
  canned response dict shaped like a real agent reply. The mock
  enforces the rule the requirement cares about: **a given image
  always produces the same verdict from the agent**. In real life
  model nondeterminism can violate this; the whole point of the cache
  is to make it true anyway.
* ``DetectionCacheLookup`` is a tiny in-memory spy: it records rows on
  first call (via a patched ``_persist_side`` hook on the runtime
  mock's return value) and returns them on the second call. This
  simulates the combiner's write + the follow-up GSI query without
  pulling in DynamoDB.
"""

from __future__ import annotations

import asyncio
import io
from datetime import datetime, timezone
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from src.agent.pipeline import AgentDetectionPipeline


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


def _image_from_bytes(raw: bytes) -> Image.Image:
    """Paint an image whose pixels depend deterministically on ``raw``.

    We need two properties:

    1. Equal ``raw`` → equal image bytes → equal SHA-256 → cache hit.
    2. Bounded size so the validator accepts it.

    Pillow-level ``bytes → image`` is easier said than done because
    PIL won't just slurp any random byte sequence. Instead, we derive
    a handful of integer knobs from the hash of ``raw`` and paint a
    small PNG whose visual content encodes them. What matters for the
    property is that the same ``raw`` produces the same final bytes
    out of ``image.save(..., PNG)`` — any deterministic derivation
    satisfies that.
    """
    seed = int.from_bytes(raw[:8].ljust(8, b"\x00"), "big") % (1 << 24)
    colour = (seed & 0xFF, (seed >> 8) & 0xFF, (seed >> 16) & 0xFF)
    img = Image.new("RGB", (8, 8), color=colour)
    img.format = "PNG"
    return img


# Bound the input size so Hypothesis doesn't generate massive bytes
# values; 1–64 bytes is plenty to exercise the hash + cache round trip.
_image_bytes_strategy = st.binary(min_size=1, max_size=64)
_tenant_strategy = st.sampled_from(["tenant-a", "tenant-b", "web-demo"])


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


def _fresh_pipeline_factory(
    image: Image.Image, agent_response: Dict[str, Any]
) -> AgentDetectionPipeline:
    """Build one pipeline + stub storage + in-memory cache spy."""
    storage = MagicMock()
    storage.retrieve_image = AsyncMock(return_value=image)

    runtime = MagicMock()
    runtime.invoke = MagicMock(return_value=agent_response)

    # Tiny in-memory cache: the first call returns None (miss); after the
    # agent writes the row we'd expect the combiner to have persisted,
    # we seed the cache with the "cached" row so the second call on the
    # same hash hits.
    class _InMemoryCache:
        def __init__(self) -> None:
            self.rows: List[Dict[str, Any]] = []
            self.lookup_calls: int = 0

        def lookup(
            self, tenant_id: str, content_hash: str, **_kw: Any
        ) -> Dict[str, Any] | None:
            self.lookup_calls += 1
            for r in self.rows:
                if r["tenant_id"] == tenant_id and r["content_hash"] == content_hash:
                    return r
            return None

    cache = _InMemoryCache()

    pipeline = AgentDetectionPipeline(
        runtime,
        storage=storage,
        cache=cache,  # type: ignore[arg-type]
        clock=lambda: datetime(2025, 11, 20, 12, 30, 0, tzinfo=timezone.utc),
    )
    # Stash the cache / runtime on the pipeline so the test body can
    # seed the cache row after the first call.
    pipeline._test_cache = cache  # type: ignore[attr-defined]
    pipeline._test_runtime = runtime  # type: ignore[attr-defined]
    return pipeline


# ---------------------------------------------------------------------------
# Property 6
# ---------------------------------------------------------------------------


class TestProperty6_ContentHashIdempotencyRoundTrip:
    """Two successive detections of the same bytes in the same tenant
    return the same verdict, and only the second call's evidence
    carries the cache-hit bullet.

    Validates: Requirements 15.8
    """

    # Feature: agentic-image-detection, Property 6: content-hash idempotency round-trip
    @given(raw=_image_bytes_strategy, tenant=_tenant_strategy)
    @settings(
        max_examples=15,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_duplicate_uploads_return_same_verdict(
        self, raw: bytes, tenant: str
    ) -> None:
        image = _image_from_bytes(raw)

        agent_response: Dict[str, Any] = {
            "classification": "AI_GENERATED",
            "probability_score": 0.88,
            "evidence": ["Nova flagged the image."],
            "signals_consulted": [
                {"tool": "nova_pro_vision", "duration_ms": 3000, "outcome": "success"}
            ],
            "reasoning": "Nova > 0.75.",
            "model_ids_used": ["eu.amazon.nova-pro-v1:0"],
        }

        pipeline = _fresh_pipeline_factory(image, agent_response)

        # Call 1 — cache miss → agent is invoked → no cache-hit bullet.
        r1 = asyncio.run(
            pipeline.detect_image(
                s3_bucket="intake",
                s3_key="x.png",
                image_id="x",
                tenant_id=tenant,
                request_id="r1",
            )
        )
        # The first call must not carry a cache-hit bullet.
        assert not any(
            e.startswith("Cache hit:") for e in r1.layer2_result.evidence
        )
        # Runtime was called exactly once.
        assert pipeline._test_runtime.invoke.call_count == 1  # type: ignore[attr-defined]

        # Simulate the combiner's persistence: grab the content_hash the
        # pipeline computed (from the payload it sent to the runtime)
        # and seed the cache with the row the combiner would have
        # written. This mirrors the production flow where the combiner
        # inside the agent writes the Evidence_Record before the agent
        # returns.
        sent_payload = pipeline._test_runtime.invoke.call_args.args[0]  # type: ignore[attr-defined]
        seed_row: Dict[str, Any] = {
            "tenant_id": tenant,
            "content_hash": sent_payload["content_hash"],
            "content_hash_pk": f"{tenant}#{sent_payload['content_hash']}",
            "detection_timestamp": "2025-11-20T12:00:00Z",
            "classification": agent_response["classification"],
            "probability_score": agent_response["probability_score"],
            "evidence": list(agent_response["evidence"]),
            "signals_consulted": [dict(s) for s in agent_response["signals_consulted"]],
            "reasoning": agent_response["reasoning"],
            "model_ids_used": list(agent_response["model_ids_used"]),
        }
        pipeline._test_cache.rows.append(seed_row)  # type: ignore[attr-defined]

        # Call 2 — cache hit → runtime is NOT called a second time.
        r2 = asyncio.run(
            pipeline.detect_image(
                s3_bucket="intake",
                s3_key="x.png",
                image_id="x",
                tenant_id=tenant,
                request_id="r2",
            )
        )
        assert pipeline._test_runtime.invoke.call_count == 1  # type: ignore[attr-defined]

        # Second call's evidence carries the cache-hit bullet, first
        # call's does not (Req 15.8).
        assert any(
            e.startswith("Cache hit:") for e in r2.layer2_result.evidence
        )

        # Classification, probability_score, and model_ids_used match.
        assert r1.layer2_result.classification == r2.layer2_result.classification
        assert r1.layer2_result.probability_score == pytest.approx(
            r2.layer2_result.probability_score
        )
        assert r1.layer2_result.model_ids_used == r2.layer2_result.model_ids_used
