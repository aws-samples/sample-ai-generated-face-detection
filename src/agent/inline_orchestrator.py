"""Inline agent orchestrator: runs the MCP tools directly without AgentCore Runtime.

Deployed as the default when ``AGENTCORE_RUNTIME_ARN`` is unset. Exposes
the same ``invoke(payload, *, request_id) -> dict`` contract as
:class:`~src.agent.runtime_client.AgentRuntimeClient` so
:class:`~src.agent.pipeline.AgentDetectionPipeline` is decoupled from
which transport actually runs the tools.

The decision tree is encoded in Python control flow here instead of a
Strands system prompt. This is deliberate — it's deterministic anyway,
and inlining means no container build, no ECR, no AgentCore. The rules
mirror the ``SYSTEM_PROMPT`` in :mod:`src.agent.detection_agent` and
the band constants in :mod:`src.agent.tools.combine_evidence`:

1. ``exif_check`` always runs first. A recent EXIF → ``NATURAL``, go
   straight to ``combine_evidence``.
2. ``claude_haiku_vision`` runs second (whole-image first vision pass).
   A probability outside the ``[0.40, 0.65]`` uncertain band is
   decisive on its own — but we still run the composite cascade
   below when it flagged regions.
3. ``claude_vision`` only runs when Nova landed in the uncertain band
   *or* Nova failed (error dict). The combiner then takes the mean of
   whatever vision scores are present.
4. COMPOSITE CASCADE (Req 17): if Phase A regions show any
   ``ai_likelihood > 0.60`` AND the overall probability is below 0.75,
   trigger Phase B — Rekognition enumerates the top-3 bounding boxes
   and we re-invoke Nova on each cropped region. If any per-crop
   probability exceeds 0.85, Phase C runs the SageMaker specialist
   model on the highest-risk crops.
5. ``combine_evidence`` always runs last. It receives the original
   tool outputs plus ``extra_regions`` collected from Phases B/C so
   every region — from every layer — lands in the final
   ``composite_analysis`` payload.

C2PA removed (May 2026)
-----------------------
The ``c2pa_check`` tool was removed from the live cascade. The
c2pa-python library wasn't bundled into the Lambda zip (it pushes the
asset over the 250 MB ceiling) so the check returned "library
unavailable" on every request. WhatsApp, the major consumer image
platforms, and most editing tools strip C2PA manifests anyway, so the
real-world hit rate was effectively zero. The ``Layer1Result`` schema
still has ``provenance_valid``/``c2pa_claim`` fields filled in as
``False``/``None`` for wire compatibility, but no actual provenance
check runs.

On any tool returning an error dict we record it and continue down the
tree as if the tool was inconclusive; we never propagate tool
exceptions to the caller (``@timed`` already guarantees the dict shape).
"""

from __future__ import annotations

import base64
import binascii
import io
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from src.agent.tools import (
    claude_opus_tiebreaker,
    claude_vision,
    combine_evidence,
    exif_check,
    face_forensics_check,
    rekognition_celebrities,
)
from src.agent.tools.claude_haiku_vision import claude_haiku_vision, HAIKU_MODEL_ID
from src.agent.tools.rekognition_regions import rekognition_regions
from src.agent.tools.sagemaker_pixel_check import (
    PIXEL_AI_THRESHOLD,
    PIXEL_NATURAL_THRESHOLD,
    sagemaker_pixel_check,
)
from src.agent.tools.specialist_composite_check import specialist_composite_check
from src.logger import get_logger

logger = get_logger(__name__)


# Band boundaries for the Nova → Claude escalation. Tightened from
# the original [0.35, 0.75] to [0.40, 0.65] in May 2026 to cut the
# UNCERTAIN-verdict frequency. Mirrored in
# :mod:`src.agent.tools.combine_evidence._NATURAL_THRESHOLD` /
# ``_AI_THRESHOLD``; both files must move together so the orchestrator's
# escalation gate matches the combiner's classification gate.
_NATURAL_THRESHOLD = 0.40
_AI_THRESHOLD = 0.65

# Composite cascade thresholds (Req 17.2, 17.3). Duplicated here because
# the combiner owns the *final* classification threshold (0.60), but the
# orchestrator uses slightly different gates to control *how much work*
# runs — Phase B is more expensive than Phase A, Phase C is more
# expensive than Phase B, and each should only run when the previous
# layer's signal justifies it.
_PHASE_B_REGION_TRIGGER = 0.60
_PHASE_C_CROP_TRIGGER = 0.85

# Cap the number of crops per phase. Rekognition itself limits to 3
# (Req 17.7); Phase C further limits to the top-3 by ai_likelihood from
# Phase B's output so the specialist doesn't fan out on false positives.
_MAX_CROPS = 3

# Noise floor for cropping. A crop smaller than this in either dimension
# is too small for a vision model to work with — skip it rather than
# waste a Nova invocation.
_MIN_CROP_PIXELS = 64


def _is_error(tool_result: Optional[Dict[str, Any]]) -> bool:
    """True when a tool returned the canonical error dict shape.

    ``@timed`` guarantees that on any exception / timeout the return
    value is ``{tool_name, duration_ms, error_code, error_message}`` —
    the ``error_code`` key is the unambiguous sentinel we check here.
    ``None`` is accepted so callers can pass "tool was skipped" through
    without an extra guard.
    """
    return isinstance(tool_result, dict) and "error_code" in tool_result


def _celebrities_from(result: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract the ``celebrities`` list from a ``rekognition_celebrities`` result.

    Returns an empty list when the tool errored, returned no matches,
    or wasn't invoked — the UI contract (Req 20) is that the key is
    always present on the agent response with a list value, never
    absent and never None. Centralising the unpack keeps every
    caller honest to that contract.
    """
    if not isinstance(result, dict):
        return []
    if "error_code" in result:
        return []
    matches = result.get("celebrities") or []
    if not isinstance(matches, list):
        return []
    # Defensive copy so downstream consumers mutating the list don't
    # leak back into the tool's return dict (shouldn't happen, but
    # cheap to defend).
    return [dict(m) for m in matches if isinstance(m, dict)]


def _is_success(tool_result: Optional[Dict[str, Any]]) -> bool:
    """True when a tool returned a populated success dict.

    Inverse of :func:`_is_error` but also filters out ``None``. Used
    by the Opus tiebreaker trigger check — we only want to compute a
    mean when both Nova and Claude actually produced scores.
    """
    return isinstance(tool_result, dict) and "error_code" not in tool_result


def _uncertain_band(score: float) -> bool:
    """Probability sits in the Nova-uncertain band, triggering Claude.

    The bounds are inclusive on purpose: Req 6.4 / 6.5 define NATURAL as
    strictly below 0.35 and AI_GENERATED as strictly above 0.75, so the
    closed interval ``[0.35, 0.75]`` is the uncertain region where a
    second opinion is worth its cost.
    """
    return _NATURAL_THRESHOLD <= score <= _AI_THRESHOLD


def _max_region_likelihood(tool_result: Optional[Dict[str, Any]]) -> float:
    """Largest ``ai_likelihood`` across a vision tool's ``regions`` array.

    Defensive against missing keys / malformed types — the ``_regions``
    parser already filters garbage, but belt-and-braces. Returns 0.0
    when no regions are present so the caller can use this as a simple
    gate value.
    """
    if not isinstance(tool_result, dict):
        return 0.0
    regions = tool_result.get("regions") or []
    if not isinstance(regions, list):
        return 0.0
    best = 0.0
    for r in regions:
        if not isinstance(r, dict):
            continue
        try:
            val = float(r.get("ai_likelihood", 0.0))
        except (TypeError, ValueError):
            continue
        if val > best:
            best = val
    return best


def _crop_region(image_bytes: bytes, bbox: List[float]) -> Optional[bytes]:
    """Crop a region from raw image bytes and return new JPEG bytes.

    Args:
        image_bytes: Original image (any format Pillow can open).
        bbox: Normalised ``[x, y, w, h]`` in ``[0, 1]``.

    Returns:
        JPEG bytes of the cropped region, or ``None`` when the crop
        is too small or cannot be rendered. Always re-encodes to JPEG
        at quality 90 so the crop is compact; preserving the original
        format would bloat the Bedrock payload for PNG/WebP uploads.
    """
    # Deferred Pillow import so the Lambda cold-start doesn't pay for
    # Pillow when no composite cascade ran (it's already imported by
    # the EXIF / C2PA path in the vast majority of requests; this
    # import is free after that).
    from PIL import Image

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception as exc:  # noqa: BLE001 — any Pillow decode failure
        logger.warning(
            "inline_orchestrator.crop_decode_failed",
            extra={"error": str(exc)},
        )
        return None

    w_px, h_px = img.size
    x, y, w, h = bbox
    left = max(0, int(x * w_px))
    upper = max(0, int(y * h_px))
    right = min(w_px, int((x + w) * w_px))
    lower = min(h_px, int((y + h) * h_px))
    crop_w = right - left
    crop_h = lower - upper

    if crop_w < _MIN_CROP_PIXELS or crop_h < _MIN_CROP_PIXELS:
        return None

    cropped = img.crop((left, upper, right, lower))
    # Some uploads are PNG with alpha — JPEG encode requires RGB.
    if cropped.mode != "RGB":
        cropped = cropped.convert("RGB")
    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class InlineAgentOrchestrator:
    """Runs the MCP tools in the fixed decision tree inside this process.

    Constructor takes no arguments — tools manage their own AWS clients
    via their own module-scoped ``boto3.client(...)`` calls. Exposes
    :meth:`invoke` for parity with
    :class:`~src.agent.runtime_client.AgentRuntimeClient`.
    """

    @classmethod
    def from_env(cls) -> "InlineAgentOrchestrator":
        """Parity factory so the Lambda handler can construct either client uniformly.

        No env vars are read here; the factory exists purely so
        ``_pick_pipeline()`` in ``detection_handler`` can call
        ``InlineAgentOrchestrator.from_env()`` symmetrically with
        ``AgentRuntimeClient.from_env()``.
        """
        return cls()

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #

    def invoke(self, payload: Dict[str, Any], *, request_id: str) -> Dict[str, Any]:
        """Execute the decision tree; return the 7-key agent contract.

        Expected payload keys: ``image_bytes_b64``, ``tenant_id``,
        ``request_id``, ``image_id`` (same contract as the AgentCore
        Runtime path). ``content_hash`` is optional and forwarded to
        ``combine_evidence`` when present so the idempotency GSI lookup
        in :class:`~src.agent.cache.DetectionCacheLookup` can find the
        persisted row on a duplicate upload.

        Returns the same 7-key dict shape that
        :class:`AgentRuntimeClient` strict-parses on the wire
        (``classification``, ``probability_score``, ``evidence``,
        ``signals_consulted``, ``reasoning``, ``model_ids_used``,
        ``composite_analysis``) so the pipeline layer treats both
        transports identically.
        """
        image_bytes_b64 = payload["image_bytes_b64"]
        tenant_id = payload["tenant_id"]
        image_id = payload["image_id"]
        content_hash = payload.get("content_hash")
        # Propagated by the pipeline so the combiner knows to skip
        # the ConditionExpression on the put_item — see the
        # force_fresh section in ``combine_evidence`` docstring.
        force_fresh = bool(payload.get("force_fresh", False))
        # Opt-in "deep analysis" mode — when True, every short-circuit
        # is disabled and the expensive vision cascade runs regardless
        # of fast-path signals. Cheaper signals (EXIF / C2PA / pixel)
        # still run so their evidence is included in the final record;
        # they just don't SKIP the vision layer anymore.
        deep_analysis = bool(payload.get("deep_analysis", False))
        # Opt-in "fast mode" — Phase A (Nova + Claude Sonnet) still runs
        # under deep_analysis but the Opus tiebreaker, the Opus
        # composite-zoom mode, and the Phase B / C composite cascade
        # are all skipped. Used by the UI client where the API Gateway
        # 29s integration timeout is a hard ceiling and the worst-case
        # cascade can exceed 30s. Async paths (S3-event-driven) leave
        # this False so the full cascade runs without a client deadline.
        fast_mode = bool(payload.get("fast_mode", False))

        # Celebrity recognition runs on every agent-path request
        # (Req 20) so the UI can show "X is in this image" whenever
        # a public figure is detected. Placed BEFORE the EXIF
        # short-circuit so it flows through all cascade branches —
        # including the fast phone-photo path where we want "this
        # looks like a real photo with X in it" to be possible.
        # Latency cost is ~500-1500 ms warm, single Rekognition call.
        celebrities_result = rekognition_celebrities(
            image_bytes_b64, request_id=request_id
        )

        # Step 1: EXIF (cheapest tool, ~50 ms typical).
        exif_result = exif_check(image_bytes_b64, request_id=request_id)
        # Inject the original image format (before any compression) so
        # combine_evidence can use PNG/WEBP-no-EXIF as a stronger signal.
        if isinstance(exif_result, dict) and "error_code" not in exif_result:
            exif_result["image_format"] = payload.get("original_format", "UNKNOWN")

        # EXIF fast-path: recent phone-photo metadata → NATURAL, no
        # further tools. Matches step 1 of the SYSTEM_PROMPT.
        # Skipped under ``deep_analysis`` — the user explicitly
        # wants Nova + Claude to weigh in, even on clear phone
        # photos.
        if (
            not deep_analysis
            and not _is_error(exif_result)
            and exif_result.get("is_recent_exif", False)
        ):
            logger.info(
                "inline_orchestrator.exif_short_circuit",
                extra={"request_id": request_id, "image_id": image_id},
            )
            return self._call_combine(
                image_id=image_id,
                tenant_id=tenant_id,
                request_id=request_id,
                content_hash=content_hash,
                exif=exif_result,
                pixel=None,
                nova=None,
                claude=None,
                force_fresh=force_fresh,
                deep_analysis=deep_analysis,
                celebrities=celebrities_result,
                extra_regions=None,
            )

        # Step 2: SageMaker pixel-level AI detector (~300-500 ms).
        # This is a cheap first-pass pixel check that runs BEFORE the
        # expensive Bedrock vision models (Req: "put Nova and Claude
        # at the last, check for the image pixel before these
        # steps"). Confident verdicts short-circuit the cascade and
        # save us a Nova / Claude invocation; uncertain verdicts fall
        # through so the vision LLMs get the final say.
        pixel_result = sagemaker_pixel_check(image_bytes_b64, request_id=request_id)

        # Short-circuit on a strong pixel-level verdict. If the
        # endpoint errored, skip the gate and fall through to Nova —
        # missing a cheap signal is fine, but missing Nova would
        # degrade the whole verdict.
        # Also skipped under ``deep_analysis`` — the user explicitly
        # wants the expensive vision LLMs to weigh in.
        if not deep_analysis and not _is_error(pixel_result):
            pixel_score = float(pixel_result.get("probability_score", 0.5))
            if pixel_score < PIXEL_NATURAL_THRESHOLD or pixel_score > PIXEL_AI_THRESHOLD:
                logger.info(
                    "inline_orchestrator.pixel_short_circuit",
                    extra={
                        "request_id": request_id,
                        "image_id": image_id,
                        "score": pixel_score,
                    },
                )
                return self._call_combine(
                    image_id=image_id,
                    tenant_id=tenant_id,
                    request_id=request_id,
                    content_hash=content_hash,
                    exif=exif_result,
                    c2pa=None,
                    pixel=pixel_result,
                    nova=None,
                    claude=None,
                    force_fresh=force_fresh,
                    deep_analysis=deep_analysis,
                    celebrities=celebrities_result,
                    extra_regions=None,
                )

        # Step 4: Vision LLMs.
        #
        # Two dispatch shapes. Async / non-deep paths use the original
        # sequential gate — Haiku first, Sonnet only when Haiku was
        # uncertain or errored — so we don't pay for Sonnet when
        # Haiku already settled it.
        #
        # Deep-analysis (UI) paths run vision LLMs AND face-forensics
        # concurrently via a ``ThreadPoolExecutor``. This is the
        # difference between ~25 s and ~17 s on the UI's wall clock
        # (Bedrock vision in eu-west-1 is mostly network-bound so a
        # 3-worker pool is fine — no GIL contention on the hot path).
        # Face-forensics is the May 2026 addition that catches
        # face-swap composites whole-image vision LLMs miss; it
        # rides along in parallel because the bottleneck is always
        # Sonnet (~7-15s) and the face-forensics path is ~1.5-2s.
        # The combine step expects all results regardless of order.
        nova_result: Dict[str, Any]
        claude_result: Optional[Dict[str, Any]] = None
        face_forensics_result: Optional[Dict[str, Any]] = None

        if deep_analysis:
            # Run Haiku + Sonnet + face-forensics in parallel. Total
            # wall clock = max(haiku, sonnet, face_forensics), which
            # is dominated by Sonnet. ``@timed`` already wraps each
            # call so exceptions become error dicts.
            with ThreadPoolExecutor(max_workers=3) as pool:
                haiku_future = pool.submit(
                    claude_haiku_vision, image_bytes_b64, request_id=request_id
                )
                sonnet_future = pool.submit(
                    claude_vision, image_bytes_b64, request_id=request_id
                )
                face_forensics_future = pool.submit(
                    face_forensics_check,
                    image_bytes_b64,
                    request_id=request_id,
                )
                nova_result = haiku_future.result()
                claude_result = sonnet_future.result()
                face_forensics_result = face_forensics_future.result()
            logger.info(
                "inline_orchestrator.vision_parallel_dispatch",
                extra={
                    "request_id": request_id,
                    "image_id": image_id,
                    "deep_analysis": True,
                    "max_face_probability": (
                        face_forensics_result.get("max_face_probability", 0.0)
                        if not _is_error(face_forensics_result)
                        else None
                    ),
                },
            )

            nova_score = (
                float(nova_result.get("probability_score", 0.5))
                if not _is_error(nova_result)
                else 0.5
            )
            nova_decisive = (
                not _is_error(nova_result) and not _uncertain_band(nova_score)
            )
        else:
            # Non-deep path: Claude Haiku 4.5 first (post May 2026 full
            # migration off Nova Pro). Haiku is ~half the latency and
            # ~25% the cost of Nova Pro. The trade-off accepted here:
            # vendor diversity is reduced — Haiku, Sonnet, and Opus
            # are all Anthropic-family models, so a systematic
            # Anthropic blind spot would propagate through all three
            # layers. Mitigations:
            #
            # * SageMaker pixel detector + composite specialist supply
            #   non-Anthropic signal earlier in the cascade.
            # * Face-forensics check (added May 2026) supplies a
            #   non-Anthropic signal on every face region — the
            #   primary defence against face-swap composites.
            # * The shadow-comparison plumbing is gone; if a future
            #   re-evaluation is needed, run an offline batch against
            #   a labelled set rather than tax production traffic.
            nova_result = claude_haiku_vision(
                image_bytes_b64, request_id=request_id
            )

            nova_decisive = False
            nova_score = 0.5
            if not _is_error(nova_result):
                nova_score = float(nova_result.get("probability_score", 0.5))
                nova_decisive = not _uncertain_band(nova_score)

            # Claude Sonnet runs as a second opinion only when Haiku
            # landed in the uncertain band or errored — both cases
            # leave us without a decisive vision verdict.
            if not nova_decisive:
                claude_result = claude_vision(
                    image_bytes_b64, request_id=request_id
                )
                logger.info(
                    "inline_orchestrator.claude_consulted",
                    extra={
                        "request_id": request_id,
                        "image_id": image_id,
                        "deep_analysis": False,
                    },
                )

            # Face-forensics on the non-deep path too — runs serially
            # since the parallel-dispatch infrastructure is only set
            # up for the deep path. Latency hit is ~1.5-2s but this
            # path doesn't run on UI uploads (it's the async S3-event
            # path) so the wall clock is unconstrained.
            face_forensics_result = face_forensics_check(
                image_bytes_b64, request_id=request_id
            )

        # Step 5: Claude Opus 4.7 tiebreaker. Two trigger conditions
        # (either fires Opus, both never fire it twice):
        #
        # a) **Tiebreaker mode** — Nova and Claude Sonnet both
        #    produced scores and their mean is still in the uncertain
        #    band. Opus is the more capable model; we pay its cost
        #    only when the cheaper tools disagreed.
        # b) **Composite-zoom mode** — at least one region from Nova
        #    or Claude crossed the 0.60 AI-likelihood threshold AND
        #    the whole-image probability stayed below 0.75. Opus is
        #    better at structured region-by-region breakdowns, which
        #    is exactly what the composite cascade needs.
        #
        # Neither condition firing means the verdict is already
        # confident (Nova alone decisive, or an earlier short-circuit)
        # — skip Opus and save the cost.
        opus_result: Optional[Dict[str, Any]] = None
        opus_mode: Optional[str] = None
        region_trigger_hit = (
            _max_region_likelihood(nova_result) > _PHASE_B_REGION_TRIGGER
            or _max_region_likelihood(claude_result) > _PHASE_B_REGION_TRIGGER
        )
        claude_score = (
            float(claude_result.get("probability_score", 0.5))
            if _is_success(claude_result)
            else 0.5
        )
        tiebreaker_needed = (
            _is_success(nova_result)
            and _is_success(claude_result)
            and _NATURAL_THRESHOLD <= (nova_score + claude_score) / 2 <= _AI_THRESHOLD
        )

        if region_trigger_hit:
            opus_mode = "composite_zoom"
        elif tiebreaker_needed:
            opus_mode = "tiebreaker"

        # ``fast_mode`` skips Opus entirely. The UI client uses this
        # to stay under the 29s API Gateway integration timeout while
        # still getting Nova + Claude evidence in the verdict.
        if fast_mode:
            opus_mode = None

        if opus_mode is not None:
            logger.info(
                "inline_orchestrator.opus_consulted",
                extra={
                    "request_id": request_id,
                    "image_id": image_id,
                    "mode": opus_mode,
                    "nova_score": nova_score,
                    "claude_score": claude_score,
                },
            )
            opus_result = claude_opus_tiebreaker(
                image_bytes_b64,
                request_id=request_id,
                mode=opus_mode,
                nova_score=nova_score,
                claude_score=claude_score,
            )

        # --- Phase B / C composite cascade (Req 17) ----------------------
        # Decide whether to run the cascade. Triggers on any region
        # from Nova OR Claude above the threshold — we want to catch
        # composite images even when the whole-image probability is
        # decisive, because a "mostly real" photo can score low overall
        # yet contain a single AI-generated element that the user
        # explicitly wants flagged.
        extra_regions: List[Dict[str, Any]] = []

        # If Opus ran, fold its regions into extra_regions so the
        # combiner's composite-analysis view shows them alongside
        # Nova / Claude / Phase B / Phase C findings. This is the
        # cheapest place to attribute Opus as an independent "layer"
        # in the UI's "Detected by:" chain.
        if _is_success(opus_result):
            opus_regions = (opus_result or {}).get("regions") or []
            if isinstance(opus_regions, list):
                extra_regions.extend(
                    r for r in opus_regions if isinstance(r, dict)
                )
            # Re-check the region trigger after Opus has spoken. Opus
            # often flags regions the cheaper models missed, which
            # may now meet the Phase B/C trigger threshold.
            if not region_trigger_hit:
                region_trigger_hit = any(
                    isinstance(r, dict)
                    and isinstance(r.get("ai_likelihood"), (int, float))
                    and float(r["ai_likelihood"]) > _PHASE_B_REGION_TRIGGER
                    for r in extra_regions
                )

        # ``fast_mode`` skips the Phase B/C composite cascade. The
        # vision verdict from Phase A (Nova + Claude) is still in the
        # response; only the per-region zoom-in is omitted. Async
        # paths (S3-event handler) leave fast_mode False so they get
        # the full cascade without a client deadline.
        if region_trigger_hit and not fast_mode:
            phase_bc_regions = self._run_composite_cascade(
                image_bytes_b64=image_bytes_b64,
                request_id=request_id,
                image_id=image_id,
            )
            extra_regions.extend(phase_bc_regions)

        # Pick the "claude" slot that goes into the combiner. Opus
        # supersedes Sonnet when it ran — it's a more capable model
        # so its whole-image probability should drive the final score.
        # Sonnet's regions are still in extra_regions (from Phase A
        # output), so no signal is lost.
        combine_claude_result = (
            opus_result if _is_success(opus_result) else claude_result
        )

        return self._call_combine(
            image_id=image_id,
            tenant_id=tenant_id,
            request_id=request_id,
            content_hash=content_hash,
            exif=exif_result,
            c2pa=None,
            pixel=pixel_result,
            nova=nova_result,
            claude=combine_claude_result,
            face_forensics=face_forensics_result,
            force_fresh=force_fresh,
            deep_analysis=deep_analysis,
            celebrities=celebrities_result,
            extra_regions=extra_regions or None,
        )

    # ------------------------------------------------------------------ #
    # Phase B / C cascade
    # ------------------------------------------------------------------ #

    def _run_composite_cascade(
        self,
        *,
        image_bytes_b64: str,
        request_id: str,
        image_id: str,
    ) -> List[Dict[str, Any]]:
        """Run Phase B (Rekognition + per-crop Nova) and Phase C (specialist).

        Returns a flat list of region dicts suitable for passing to
        :func:`combine_evidence` via ``extra_regions``. Each region
        carries ``analyzed_by`` so the combiner can attribute the
        finding to the right layer for the UI. Phase C only runs on
        crops that Phase B flagged above :data:`_PHASE_C_CROP_TRIGGER`.

        On any orchestration error we return whatever partial list we
        have collected — composite detection is strictly additive; a
        cascade failure should never degrade the base verdict.
        """
        logger.info(
            "inline_orchestrator.composite_cascade_start",
            extra={"request_id": request_id, "image_id": image_id},
        )

        # Phase B.1: ask Rekognition for bounding boxes.
        rek = rekognition_regions(image_bytes_b64, request_id=request_id)
        if _is_error(rek) or not rek.get("regions"):
            logger.info(
                "inline_orchestrator.rekognition_no_regions",
                extra={
                    "request_id": request_id,
                    "error_code": rek.get("error_code") if _is_error(rek) else None,
                },
            )
            return []

        try:
            image_bytes = base64.b64decode(image_bytes_b64, validate=False)
        except (binascii.Error, ValueError, TypeError):
            logger.warning(
                "inline_orchestrator.b64_decode_failed",
                extra={"request_id": request_id},
            )
            return []

        phase_b_results: List[Dict[str, Any]] = []

        # Phase B.2: for each Rekognition region, crop and re-invoke
        # Claude Haiku 4.5 (post May 2026 — matches the whole-image
        # call, keeps the cascade on a single model family in Phase A
        # so the [0.35, 0.75] uncertain band thresholds and the Opus
        # tiebreaker remain calibration-coherent).
        for rek_region in rek["regions"][:_MAX_CROPS]:
            bbox = rek_region.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            crop_bytes = _crop_region(image_bytes, bbox)
            if crop_bytes is None:
                continue
            crop_b64 = base64.b64encode(crop_bytes).decode("ascii")

            crop_result = claude_haiku_vision(crop_b64, request_id=request_id)
            if _is_error(crop_result):
                # Record the failure for observability but don't abort
                # the cascade — other crops may still succeed.
                logger.info(
                    "inline_orchestrator.crop_errored",
                    extra={
                        "request_id": request_id,
                        "label": rek_region.get("label"),
                        "error_code": crop_result.get("error_code"),
                    },
                )
                continue
            prob = float(crop_result.get("probability_score", 0.5))
            phase_b_results.append(
                {
                    "label": rek_region.get("label", "region"),
                    "bbox": bbox,
                    "ai_likelihood": prob,
                    "rationale": crop_result.get("rationale", ""),
                    "analyzed_by": "claude_haiku_vision (crop)",
                }
            )

        if not phase_b_results:
            return []

        # Phase C: pick the top-3 riskiest crops and invoke the
        # specialist on each. Only crops that Phase B scored above
        # :data:`_PHASE_C_CROP_TRIGGER` qualify — the specialist is
        # expensive and the cascade's whole point is not to spend it
        # on low-confidence crops.
        phase_c_candidates = sorted(
            [r for r in phase_b_results if r["ai_likelihood"] > _PHASE_C_CROP_TRIGGER],
            key=lambda r: r["ai_likelihood"],
            reverse=True,
        )[:_MAX_CROPS]

        phase_c_results: List[Dict[str, Any]] = []
        for candidate in phase_c_candidates:
            bbox = candidate["bbox"]
            crop_bytes = _crop_region(image_bytes, bbox)
            if crop_bytes is None:
                continue
            crop_b64 = base64.b64encode(crop_bytes).decode("ascii")

            specialist = specialist_composite_check(
                crop_b64, request_id=request_id
            )
            if _is_error(specialist):
                logger.info(
                    "inline_orchestrator.specialist_errored",
                    extra={
                        "request_id": request_id,
                        "label": candidate["label"],
                        "error_code": specialist.get("error_code"),
                    },
                )
                continue
            phase_c_results.append(
                {
                    "label": candidate["label"],
                    "bbox": bbox,
                    "ai_likelihood": float(
                        specialist.get("ai_likelihood", 0.5)
                    ),
                    "rationale": specialist.get("rationale", ""),
                    "analyzed_by": "specialist_composite_check",
                }
            )

        return phase_b_results + phase_c_results

    # ------------------------------------------------------------------ #
    # Combiner call site
    # ------------------------------------------------------------------ #

    def _call_combine(
        self,
        *,
        image_id: str,
        tenant_id: str,
        request_id: str,
        content_hash: Optional[str],
        exif: Optional[Dict[str, Any]],
        c2pa: Optional[Dict[str, Any]] = None,
        pixel: Optional[Dict[str, Any]] = None,
        nova: Optional[Dict[str, Any]] = None,
        claude: Optional[Dict[str, Any]] = None,
        face_forensics: Optional[Dict[str, Any]] = None,
        extra_regions: Optional[List[Dict[str, Any]]] = None,
        force_fresh: bool = False,
        deep_analysis: bool = False,
        celebrities: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Invoke combine_evidence and filter to the 7-key agent contract.

        ``combine_evidence`` returns extra keys (``tool_name``,
        ``duration_ms``, the full :class:`CombineResult` shape);
        :class:`AgentRuntimeClient`'s strict parser only accepts the
        seven top-level keys on the wire, so we filter the same way
        here to keep both transports byte-compatible from the
        pipeline's point of view (Req 11.2).

        ``force_fresh`` is forwarded so the combiner skips the write-
        side ConditionExpression on repeated image_ids — see the
        docstring for ``_write_with_retries`` in combine_evidence.
        """
        combiner = combine_evidence(
            image_id=image_id,
            tenant_id=tenant_id,
            request_id=request_id,
            exif=exif,
            c2pa=c2pa,
            pixel=pixel,
            nova=nova,
            claude=claude,
            face_forensics=face_forensics,
            content_hash=content_hash,
            extra_regions=extra_regions,
            force_fresh=force_fresh,
            deep_analysis=deep_analysis,
            # combine_evidence takes a list here; our input is the
            # raw tool return dict (or None / error dict). Project
            # via the shared helper so we hand it a clean list.
            celebrities=_celebrities_from(celebrities),
        )

        # If combine_evidence itself errored (e.g. three DDB retries
        # exhausted and @timed converted it to TOOL_EXCEPTION), surface
        # a safe UNCERTAIN fallback rather than leaking the error dict
        # through the pipeline. The combiner should not fail in
        # practice but the Evidence_Record write is the one remote
        # call we still do synchronously, so be defensive.
        if _is_error(combiner):
            logger.warning(
                "inline_orchestrator.combine_evidence_failed",
                extra={
                    "request_id": request_id,
                    "error": combiner.get("error_message"),
                },
            )
            return {
                "classification": "UNCERTAIN",
                "probability_score": 0.5,
                "evidence": [
                    "combine_evidence failed: "
                    + str(combiner.get("error_message", "")),
                ],
                "signals_consulted": [],
                "reasoning": (
                    "Inline orchestrator fell back to UNCERTAIN because "
                    "combine_evidence errored."
                ),
                "model_ids_used": [],
                "composite_analysis": {
                    "has_composite_elements": False,
                    "regions": [],
                    "layers_consulted": [],
                },
                "composite_signal": {
                    "has_ai_face_with_real_context": False,
                    "face_forensics_ai_score": 0.0,
                    "face_count": 0,
                    "vision_mean": 0.5,
                    "pixel_score": 0.5,
                },
                # Celebrity matches survive even the combiner-failed
                # path — Rekognition was independently successful.
                "celebrities": _celebrities_from(celebrities),
            }

        return {
            "classification": combiner["classification"],
            "probability_score": combiner["probability_score"],
            "evidence": combiner["evidence"],
            "signals_consulted": combiner["signals_consulted"],
            "reasoning": combiner["reasoning"],
            "model_ids_used": combiner["model_ids_used"],
            # Phase A/B/C composite cascade output (Req 17.5). Always
            # pass through — the combiner always emits it, even when
            # no composite signals were detected (shape stays
            # predictable for the UI per Req 17.6).
            "composite_analysis": combiner.get(
                "composite_analysis",
                {
                    "has_composite_elements": False,
                    "regions": [],
                    "layers_consulted": [],
                },
            ),
            # May 2026 face-swap composite signal — pre-computed flag
            # the UI uses to render the "real photo with an AI-
            # generated face" verdict variant. Always present (the
            # combiner always emits it); cache hits backfill a neutral
            # default when the persisted row predates the field.
            "composite_signal": combiner.get(
                "composite_signal",
                {
                    "has_ai_face_with_real_context": False,
                    "face_forensics_ai_score": 0.0,
                    "face_count": 0,
                    "vision_mean": 0.5,
                    "pixel_score": 0.5,
                },
            ),
            # Req 20 — celebrity matches from Rekognition
            # RecognizeCelebrities. Always a list (possibly empty);
            # UI absence means no public figure detected.
            "celebrities": _celebrities_from(celebrities),
        }


__all__ = ["InlineAgentOrchestrator"]
