"""``combine_evidence`` MCP tool.

The combiner is the final MCP tool the agent calls on every request
(Requirement 8.1). Its job is four-fold:

1. Fold the per-tool success / error dicts produced by the four upstream
   tools into a single final classification + probability score, using
   the priority order fixed in the design:

       EXIF-positive  →  NATURAL       (anchor 0.05)
       C2PA Ai-claim  →  AI_GENERATED  (anchor 0.98)
       Nova + Claude  →  mean(probs)   (classify via band)
       Nova alone     →  nova.probability_score
       Claude alone   →  claude.probability_score
       nothing usable →  UNCERTAIN @ 0.5

2. Build the human-readable ``evidence`` bullet list and the
   chronological ``signals_consulted`` list (Req 8.3).
3. Persist one Evidence_Record to the ``detection-results`` DynamoDB
   table with up to two retries on a transient ``ClientError``
   (Req 8.5).
4. Emit canonical-JSON round-trip helpers (:func:`format_evidence_record`
   and :func:`parse_evidence_record`) so Req 11.1, 11.3, 11.4, and 11.5
   hold by construction.

Design notes worth calling out:

* The tool is decorated with ``@timed("combine_evidence")`` which
  handles ``tool_name`` + ``duration_ms`` and also converts any raised
  exception into ``{"error_code": "TOOL_EXCEPTION", ...}`` per Req 9.3.
  That means :class:`DynamoWriteError` — the failure mode Req 8.5 tells
  us to surface — naturally turns into ``TOOL_EXCEPTION`` on the agent
  side, which the agent can then propagate to the Lambda as a 5xx. We
  deliberately don't catch ``DynamoWriteError`` in the tool body.
* ``signals_consulted`` intentionally omits the ``combine_evidence``
  entry itself. The caller already gets combiner timing from the tool's
  own ``duration_ms`` on the returned dict; repeating it would be
  redundant and would force a made-up value for "duration before return"
  that we can't actually measure.
* ``format_evidence_record`` / ``parse_evidence_record`` operate on
  arbitrary ``dict`` records (not only the ``CombineResult`` TypedDict),
  so they can round-trip whatever is persisted to DynamoDB — which is a
  superset of ``CombineResult`` (it also has ``image_id``, ``tenant_id``,
  ``detection_timestamp``, ``ttl``, etc).
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional, TypedDict

import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

from src.agent.tools._timing import timed
from src.config import Config


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


class SignalRecord(TypedDict):
    """One entry in ``signals_consulted`` (Req 8.3)."""

    tool: str
    duration_ms: int
    outcome: Literal["success", "error", "timeout", "skipped"]


class CombineResult(TypedDict):
    """Return shape for :func:`combine_evidence`.

    ``tool_name`` and ``duration_ms`` are populated by ``@timed`` after
    the inner body returns, so they're in the schema but not built by
    the function body itself.
    """

    tool_name: str
    duration_ms: int
    classification: Literal["AI_GENERATED", "NATURAL", "UNCERTAIN"]
    probability_score: float
    evidence: List[str]
    signals_consulted: List[SignalRecord]
    reasoning: str
    model_ids_used: List[str]


class DynamoWriteError(Exception):
    """Raised when ``detection-results.put_item`` fails after all retries.

    Kept as a plain ``Exception`` subclass (not :class:`PipelineException`)
    because the only consumer is the ``@timed`` wrapper, which just needs
    ``str(exc)`` for the error_message field. Lives in this module so
    callers outside the tool don't need to learn a new import path.
    """


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------


# Uncertain band: tightened from the original [0.35, 0.75] to [0.40, 0.65]
# in May 2026 to reduce the volume of UNCERTAIN verdicts. Width dropped
# from 40 points to 25 — about a 38% reduction in the uncertain space —
# without changing the cascade or paying for an extra model. Mirrored
# in :mod:`src.agent.inline_orchestrator`; both files must move together.
_NATURAL_THRESHOLD = 0.40
_AI_THRESHOLD = 0.65

# Req 17.2 / 17.4: per-region AI-likelihood above this threshold flips
# the final verdict to AI_GENERATED and triggers the composite-detection
# cascade downstream. Kept module-level so tests can monkeypatch it
# if needed.
_COMPOSITE_REGION_THRESHOLD = 0.60

# Anchors for the EXIF-fast-path and C2PA-claim branches. These are
# deliberately *not* the band thresholds — the whole point of the
# fast-path branches is that we are very confident without a vision
# call, and the downstream UI renders that confidence from the
# ``probability_score``.
_EXIF_NATURAL_PROB = 0.05
_C2PA_AI_PROB = 0.98
_UNCERTAIN_DEFAULT_PROB = 0.5

# Pixel-blend weight (May 2026). When the SageMaker pixel CNN ran
# successfully AND its score sits on the same side of 0.5 as the
# vision mean, the blended probability is computed as
# ``vision * (1 - PIXEL_BLEND_WEIGHT) + pixel * PIXEL_BLEND_WEIGHT``.
# 0.20 was chosen so a confident vision verdict (e.g. 0.78 AI) barely
# moves under a confident same-direction pixel signal, but a borderline
# vision verdict (e.g. 0.62 AI with pixel 0.05 natural is NOT blended
# because they disagree; pixel 0.20 natural with vision 0.30 natural
# IS blended, pulling the final probability further from the band).
# Disagreement (pixel and vision on opposite sides of 0.5) is preserved
# as signal — we never blend in that case so the disagreement remains
# visible in the verdict.
_PIXEL_BLEND_WEIGHT = 0.20

# Face-forensics elevation thresholds (May 2026).
#
# When ``face_forensics_check`` returns a max-face-probability above
# ``_FACE_FORENSICS_AI_THRESHOLD``, the verdict is elevated to
# AI_GENERATED regardless of what the whole-image cascade decided.
# This is the primary defence against face-swap composites whose
# AI face is small enough that whole-image classifiers miss it.
#
# The 0.85 threshold is conservative — empirically the deployed
# face-forensics endpoint (ai-aigc-ensemble on face crops) returns
# ~0.99 on real face-swaps and ~0.0 on real faces. A bug or
# adversarially-tuned face-swap might land in the 0.6-0.85 band; in
# that case we elevate only to UNCERTAIN so the user knows to take
# a second look without committing to AI_GENERATED.
_FACE_FORENSICS_AI_THRESHOLD = 0.85
_FACE_FORENSICS_UNCERTAIN_THRESHOLD = 0.60

# Vision-veto threshold (June 2026). When both vision LLMs strongly
# agree the image is real (mean < this value), face-forensics elevation
# is downgraded to UNCERTAIN instead of AI_GENERATED. This prevents
# false positives on heavily-compressed images (WhatsApp, Telegram)
# where pixel-level models see compression artifacts as AI signatures
# but the vision LLMs correctly read the semantic content as natural.
_VISION_VETO_THRESHOLD = 0.20

# Retry policy for DynamoDB ``put_item``. Total of 3 attempts with
# exponential backoff after the first two failures. Kept as module-level
# constants so tests can monkeypatch them (mainly to drop sleep time to
# 0 in the happy-retry test).
_DDB_MAX_ATTEMPTS = 3
_DDB_BACKOFF_SECONDS = (0.1, 0.2)

# Retention for the Evidence_Record (Req 13 legacy; reused unchanged).
_TTL_DAYS = 180

# Content-hash idempotency GSI name. Kept in sync with
# ``src.agent.cache.CACHE_GSI_NAME`` and the CDK declaration. Duplicated
# here rather than imported to avoid a cycle (the cache module pulls
# ``Config`` which already transitively imports ``src.agent.tools``).
_CACHE_GSI_NAME = "by-tenant-content-hash"

# 24-hour idempotency window (Req 15.2).
_CACHE_TTL_HOURS = 24


def _classify(prob: float) -> str:
    """Map a final probability to the three-way classification.

    Req 6.4: ``< 0.35`` → NATURAL.
    Req 6.5: ``> 0.75`` → AI_GENERATED.
    Everything else (``[0.35, 0.75]`` inclusive) → UNCERTAIN.
    """
    if prob > _AI_THRESHOLD:
        return "AI_GENERATED"
    if prob < _NATURAL_THRESHOLD:
        return "NATURAL"
    return "UNCERTAIN"


def _blend_pixel_into_vision(
    vision_prob: float, pixel: Optional[Dict[str, Any]]
) -> tuple[float, bool]:
    """Optionally blend the pixel CNN score into a vision-mean probability.

    Returns ``(final_probability, blended)``. ``blended`` is ``True``
    iff the pixel score was actually folded in. Blending only happens
    when:

    * ``pixel`` is a successful tool dict with a numeric
      ``probability_score`` field, AND
    * The pixel score sits on the **same side of 0.5** as the vision
      mean (both leaning natural or both leaning AI).

    When the two disagree we deliberately do NOT blend — the
    disagreement is signal, and burying it under a weighted average
    would hide it from the final verdict. The user (and the operator
    reviewing logs) sees the vision verdict alone, with the pixel
    score still present in the evidence list for context.

    Same-side blending uses ``_PIXEL_BLEND_WEIGHT`` (currently 0.20):
    a confident agreement nudges the verdict outward by up to 20% of
    the gap between the vision score and the pixel score. Borderline
    vision verdicts paired with confident-same-direction pixel scores
    can fall out of the uncertain band as a result — that's the whole
    point of the blend.
    """
    if not _is_success(pixel):
        return vision_prob, False
    try:
        pixel_prob = float(pixel["probability_score"])  # type: ignore[index]
    except (KeyError, TypeError, ValueError):
        return vision_prob, False
    same_side = (vision_prob >= 0.5 and pixel_prob >= 0.5) or (
        vision_prob < 0.5 and pixel_prob < 0.5
    )
    if not same_side:
        return vision_prob, False
    blended = (
        vision_prob * (1.0 - _PIXEL_BLEND_WEIGHT)
        + pixel_prob * _PIXEL_BLEND_WEIGHT
    )
    return blended, True


# ---------------------------------------------------------------------------
# Tool-dict predicates
# ---------------------------------------------------------------------------


def _is_error(result: Optional[Dict[str, Any]]) -> bool:
    """True if the dict looks like the canonical error shape."""
    return isinstance(result, dict) and "error_code" in result


def _is_success(result: Optional[Dict[str, Any]]) -> bool:
    """True if the dict is a populated success dict."""
    return isinstance(result, dict) and "error_code" not in result


def _outcome_for(result: Dict[str, Any]) -> str:
    """Map an error_code to the ``signals_consulted.outcome`` enum."""
    code = result.get("error_code", "")
    if code == "TOOL_TIMEOUT":
        return "timeout"
    # Everything else (TOOL_EXCEPTION, IMAGE_BYTES_MISSING, BEDROCK_THROTTLED,
    # or any future code we haven't enumerated) collapses to "error".
    return "error"


# ---------------------------------------------------------------------------
# Evidence bullet builders
# ---------------------------------------------------------------------------


def _exif_bullet(result: Dict[str, Any]) -> str:
    """One-line description of the EXIF tool's verdict."""
    if _is_error(result):
        return (
            f"exif_check: {result.get('error_code', 'ERROR')} - "
            f"{result.get('error_message', '')}"
        )
    make = result.get("make") or "?"
    model = result.get("model") or "?"
    gps = "present" if result.get("gps_present") else "absent"
    age = result.get("age_days")
    age_str = f"{age}d" if isinstance(age, int) else "unknown"
    base = f"EXIF: {make}/{model}, GPS {gps}, age {age_str}"
    if result.get("is_recent_exif"):
        base += " (recent, within 730 days)"
    return base


def _c2pa_bullet(result: Dict[str, Any]) -> str:
    if _is_error(result):
        return (
            f"c2pa_check: {result.get('error_code', 'ERROR')} - "
            f"{result.get('error_message', '')}"
        )
    # Honesty check (May 2026): the c2pa-python library isn't bundled
    # into the Lambda zip (it would push the asset over the 250 MB
    # zip ceiling — see infrastructure/Dockerfile.lambda for the
    # container path that does install it). When the library is
    # missing the verifier returns the neutral "library unavailable"
    # shape and every field reads False, which previously rendered
    # as "metadata no, sig invalid, AI claim no" — indistinguishable
    # from a real "checked and clean" verdict. Fix is to surface the
    # error string explicitly so users see "C2PA: not checked
    # (library unavailable)" instead of a misleading clean-bill.
    error_msg = result.get("error")
    if isinstance(error_msg, str) and error_msg:
        return f"C2PA: not checked ({error_msg})"
    has_metadata = "yes" if result.get("has_metadata") else "no"
    sig = "valid" if result.get("signature_valid") else "invalid"
    ai_claim = "yes" if result.get("ai_generated_claim") else "no"
    return f"C2PA: metadata {has_metadata}, sig {sig}, AI claim {ai_claim}"


def _vision_bullet(label: str, result: Dict[str, Any]) -> str:
    """Shared bullet builder for Nova and Claude (same success shape)."""
    if _is_error(result):
        tool = result.get("tool_name", label.lower().replace(" ", "_"))
        return (
            f"{tool}: {result.get('error_code', 'ERROR')} - "
            f"{result.get('error_message', '')}"
        )
    prob = result.get("probability_score", 0.0)
    rationale = str(result.get("rationale", "")).strip()
    # Keep bullets compact — the full rationale is available on the
    # Evidence_Record itself if someone needs it.
    if len(rationale) > 120:
        rationale = rationale[:117] + "..."
    return f"{label}: {prob:.2f} AI ({rationale})"


def _face_forensics_bullet(result: Dict[str, Any]) -> str:
    """Bullet for face_forensics_check return.

    Tells the user how many faces were checked and what the
    AI-probability was. The check runs the AIGC-detector on the
    whole image, gated by face presence — no faces means no signal.
    """
    if _is_error(result):
        return (
            f"face_forensics_check: {result.get('error_code', 'ERROR')} - "
            f"{result.get('error_message', '')}"
        )
    if not result.get("has_faces"):
        return "Face forensics: no faces detected (skipped)"
    n = int(result.get("num_faces", 0))
    if "error_code" in result:
        return (
            f"Face forensics: {n} face(s) detected, "
            f"AIGC check failed ({result.get('error_code')})"
        )
    max_prob = float(result.get("max_face_probability", 0.0))
    return (
        f"Face forensics: {n} face(s) detected, "
        f"AIGC probability {max_prob:.2f}"
    )


# ---------------------------------------------------------------------------
# Branch selection
# ---------------------------------------------------------------------------


def _is_exif_positive(exif: Optional[Dict[str, Any]]) -> bool:
    return _is_success(exif) and bool(exif and exif.get("is_recent_exif"))


def _is_c2pa_ai_claim(c2pa: Optional[Dict[str, Any]]) -> bool:
    return (
        _is_success(c2pa)
        and bool(c2pa and c2pa.get("ai_generated_claim"))
        and bool(c2pa and c2pa.get("signature_valid"))
    )


def _decide(
    exif: Optional[Dict[str, Any]],
    c2pa: Optional[Dict[str, Any]],
    nova: Optional[Dict[str, Any]],
    claude: Optional[Dict[str, Any]],
    pixel: Optional[Dict[str, Any]] = None,
    deep_analysis: bool = False,
) -> tuple[str, float, str, str]:
    """Return (classification, probability, branch_id, summary_bullet).

    ``branch_id`` is one of:

      ``exif``               — recent-EXIF fast path → NATURAL anchor
      ``c2pa``               — valid C2PA + AI claim → AI_GENERATED anchor
      ``pixel``              — confident pixel CNN short-circuit (non-deep)
      ``nova_claude``        — both vision LLMs ran, took their mean
      ``nova_claude_pixel``  — both vision LLMs ran AND pixel agreed on direction; blended
      ``nova``               — first-pass vision alone (claude errored)
      ``nova_pixel``         — first-pass vision alone, pixel agreed; blended
      ``claude``             — Claude alone (first-pass errored)
      ``claude_pixel``       — Claude alone, pixel agreed; blended
      ``pixel_fallback``     — both vision LLMs errored, fell back to pixel
      ``none``               — no usable signals → UNCERTAIN @ 0.5

    The pixel-blend variants (``*_pixel``) only fire when the pixel
    CNN's score sits on the same side of 0.5 as the vision score.
    Disagreement is preserved as signal — we never average a
    "leaning natural" pixel with a "leaning AI" vision verdict.
    See :func:`_blend_pixel_into_vision`.

    The ``pixel`` parameter carries the optional SageMaker pixel-level
    detector verdict (the new Layer 3 in the cascade — see
    :class:`~src.agent.inline_orchestrator.InlineAgentOrchestrator`).
    When present and confident (outside the uncertain band), it gets
    decision priority right after C2PA — before Nova / Claude — so
    the cheap pixel check can resolve the common cases without a
    vision-LLM call. When uncertain, it falls through and Nova /
    Claude win normally.

    ``deep_analysis`` is the UI opt-in that forces a full vision
    cascade. When True, we skip the pixel short-circuit so the
    Nova+Claude branch can win the decision — this matters because
    the user explicitly asked for the vision LLMs, and having the
    final reasoning say "vision LLMs were not consulted" would be
    misleading UX. The cheaper signals still run (and still appear
    in the evidence and signals timeline) — they just don't get to
    claim credit for the final verdict, but pixel CAN still blend
    into the final probability via ``_blend_pixel_into_vision``.
    """
    if _is_exif_positive(exif):
        make = (exif or {}).get("make") or "?"
        model = (exif or {}).get("model") or "?"
        return (
            "NATURAL",
            _EXIF_NATURAL_PROB,
            "exif",
            f"Final: NATURAL via recent EXIF from {make}/{model}",
        )

    if _is_c2pa_ai_claim(c2pa):
        return (
            "AI_GENERATED",
            _C2PA_AI_PROB,
            "c2pa",
            "Final: AI_GENERATED via C2PA manifest (signature valid, AI claim asserted)",
        )

    # Pixel-detector short-circuit: if SageMaker produced a confident
    # verdict, trust it and skip the expensive vision LLMs. Uses the
    # same [0.35, 0.75] uncertain band as the vision tools.
    #
    # Skipped under ``deep_analysis``: the user explicitly requested
    # the full vision cascade and having the pixel verdict win the
    # final classification would render the Nova / Claude outputs
    # secondary in the reasoning text.
    if not deep_analysis and _is_success(pixel):
        pixel_prob = float(pixel["probability_score"])  # type: ignore[index]
        if pixel_prob < _NATURAL_THRESHOLD or pixel_prob > _AI_THRESHOLD:
            cls = _classify(pixel_prob)
            return (
                cls,
                pixel_prob,
                "pixel",
                f"Final: {cls} via SageMaker pixel detector ({pixel_prob:.2f})",
            )

    nova_ok = _is_success(nova)
    claude_ok = _is_success(claude)

    if nova_ok and claude_ok:
        vision_prob = (
            float(nova["probability_score"])  # type: ignore[index]
            + float(claude["probability_score"])  # type: ignore[index]
        ) / 2.0
        # Cheap-signal blend (May 2026): when the pixel detector ran
        # successfully AND its score sits on the same side of 0.5 as
        # the vision mean, blend a small weight of the pixel score
        # into the final probability. This nudges borderline vision
        # verdicts (e.g., 0.62 mean) out of the uncertain band when
        # the pixel CNN is confident on the same side. We do NOT
        # blend when pixel disagrees with vision — disagreement is
        # signal, and burying it under an average would hide it.
        prob, blended = _blend_pixel_into_vision(vision_prob, pixel)
        cls = _classify(prob)
        # Use the tool's own name in the evidence bullet so we don't
        # hard-code "Nova" when Haiku is what actually ran.
        first_pass_name = (
            nova.get("tool_name") if isinstance(nova, dict) else None
        ) or "first_pass"
        if blended:
            pixel_score_str = (
                f"{float(pixel['probability_score']):.2f}"  # type: ignore[index]
                if pixel is not None
                else "?"
            )
            return (
                cls,
                prob,
                "nova_claude_pixel",
                (
                    f"Final: {cls} via {first_pass_name}+claude_vision mean "
                    f"({first_pass_name}={float(nova['probability_score']):.2f}, "  # type: ignore[index]
                    f"claude_vision={float(claude['probability_score']):.2f}, "  # type: ignore[index]
                    f"vision_mean={vision_prob:.2f}) blended with "
                    f"pixel detector ({pixel_score_str}) → {prob:.2f}"
                ),
            )
        return (
            cls,
            prob,
            "nova_claude",
            (
                f"Final: {cls} via {first_pass_name}+claude_vision mean "
                f"({first_pass_name}={float(nova['probability_score']):.2f}, "  # type: ignore[index]
                f"claude_vision={float(claude['probability_score']):.2f}, "  # type: ignore[index]
                f"mean={prob:.2f})"
            ),
        )

    if nova_ok:
        vision_prob = float(nova["probability_score"])  # type: ignore[index]
        prob, blended = _blend_pixel_into_vision(vision_prob, pixel)
        cls = _classify(prob)
        first_pass_name = (
            nova.get("tool_name") if isinstance(nova, dict) else None
        ) or "first_pass"
        if blended:
            pixel_score_str = (
                f"{float(pixel['probability_score']):.2f}"  # type: ignore[index]
                if pixel is not None
                else "?"
            )
            return (
                cls,
                prob,
                "nova_pixel",
                (
                    f"Final: {cls} via {first_pass_name} ({vision_prob:.2f}) "
                    f"blended with pixel detector ({pixel_score_str}) → {prob:.2f}"
                ),
            )
        return (
            cls,
            prob,
            "nova",
            f"Final: {cls} via {first_pass_name} alone ({prob:.2f})",
        )

    if claude_ok:
        vision_prob = float(claude["probability_score"])  # type: ignore[index]
        prob, blended = _blend_pixel_into_vision(vision_prob, pixel)
        cls = _classify(prob)
        if blended:
            pixel_score_str = (
                f"{float(pixel['probability_score']):.2f}"  # type: ignore[index]
                if pixel is not None
                else "?"
            )
            return (
                cls,
                prob,
                "claude_pixel",
                (
                    f"Final: {cls} via Claude vision ({vision_prob:.2f}) "
                    f"blended with pixel detector ({pixel_score_str}) → {prob:.2f}"
                ),
            )
        return (
            cls,
            prob,
            "claude",
            f"Final: {cls} via Claude vision alone ({prob:.2f})",
        )

    # Pixel fallback when vision tools errored: use whatever pixel
    # score we have, even if it's in the uncertain band. Better than
    # UNCERTAIN@0.5 because at least it's a real pixel-level signal.
    if _is_success(pixel):
        prob = float(pixel["probability_score"])  # type: ignore[index]
        cls = _classify(prob)
        return (
            cls,
            prob,
            "pixel_fallback",
            f"Final: {cls} via SageMaker pixel detector alone ({prob:.2f})",
        )

    # Nothing usable. Every signal we were given was either None or an
    # error dict. Default to UNCERTAIN @ 0.5 so a human reviewer picks it
    # up downstream.
    return (
        "UNCERTAIN",
        _UNCERTAIN_DEFAULT_PROB,
        "none",
        "Final: UNCERTAIN (no usable signals)",
    )


# ---------------------------------------------------------------------------
# Reasoning paragraph
# ---------------------------------------------------------------------------


def _build_reasoning(
    branch_id: str,
    classification: str,
    probability: float,
    exif: Optional[Dict[str, Any]],
    c2pa: Optional[Dict[str, Any]],
    nova: Optional[Dict[str, Any]],
    claude: Optional[Dict[str, Any]],
    pixel: Optional[Dict[str, Any]] = None,
) -> str:
    """One-paragraph justification for the chosen branch."""
    if branch_id == "exif":
        make = (exif or {}).get("make") or "?"
        model = (exif or {}).get("model") or "?"
        age = (exif or {}).get("age_days")
        age_str = f"{age}d old" if isinstance(age, int) else "age unknown"
        return (
            f"EXIF indicates a recent phone photo ({make} {model}, {age_str}, "
            f"with GPS); this is a strong natural signal and no vision model was "
            f"consulted."
        )
    if branch_id == "c2pa":
        return (
            "The image carries a C2PA manifest whose signature verifies and "
            "whose claim asserts AI generation; no vision model was consulted."
        )
    if branch_id == "pixel":
        model_id = (pixel or {}).get("model_id", "SageMaker pixel detector")
        return (
            f"The pixel-level detector ({model_id}) returned probability "
            f"{probability:.2f} outside the uncertain band, so the expensive "
            f"vision LLMs were not consulted. Classification: {classification}."
        )
    if branch_id == "pixel_fallback":
        return (
            f"Both vision LLMs errored; falling back to the "
            f"SageMaker pixel detector's verdict of {probability:.2f}. "
            f"Classification: {classification}."
        )
    if branch_id == "nova_claude":
        nova_p = float((nova or {}).get("probability_score", 0.0))
        claude_p = float((claude or {}).get("probability_score", 0.0))
        first_pass = (
            (nova or {}).get("tool_name") if isinstance(nova, dict) else None
        ) or "first-pass vision"
        band_note = (
            "falls in the uncertain band"
            if classification == "UNCERTAIN"
            else "resolves outside the uncertain band"
        )
        return (
            f"{first_pass} and claude_vision were both consulted "
            f"({nova_p:.2f} vs {claude_p:.2f}); their mean {probability:.2f} "
            f"{band_note}, so the final classification is {classification}."
        )
    if branch_id == "nova_claude_pixel":
        nova_p = float((nova or {}).get("probability_score", 0.0))
        claude_p = float((claude or {}).get("probability_score", 0.0))
        pixel_p = float((pixel or {}).get("probability_score", 0.0))
        first_pass = (
            (nova or {}).get("tool_name") if isinstance(nova, dict) else None
        ) or "first-pass vision"
        return (
            f"{first_pass} and claude_vision were both consulted "
            f"({nova_p:.2f} vs {claude_p:.2f}); the SageMaker pixel "
            f"detector agreed on direction ({pixel_p:.2f}) so its score "
            f"was blended into the vision mean to produce the final "
            f"probability {probability:.2f}. Classification: {classification}."
        )
    if branch_id == "nova":
        first_pass = (
            (nova or {}).get("tool_name") if isinstance(nova, dict) else None
        ) or "first-pass vision"
        return (
            f"{first_pass} returned probability {probability:.2f} outside the "
            f"uncertain band, so no second opinion was consulted and the "
            f"classification is {classification}."
        )
    if branch_id == "nova_pixel":
        first_pass = (
            (nova or {}).get("tool_name") if isinstance(nova, dict) else None
        ) or "first-pass vision"
        nova_p = float((nova or {}).get("probability_score", 0.0))
        pixel_p = float((pixel or {}).get("probability_score", 0.0))
        return (
            f"{first_pass} returned {nova_p:.2f}; the SageMaker pixel "
            f"detector agreed on direction ({pixel_p:.2f}) so its score "
            f"was blended in to produce the final probability "
            f"{probability:.2f}. Classification: {classification}."
        )
    if branch_id == "claude":
        first_pass = (
            (nova or {}).get("tool_name") if isinstance(nova, dict) else None
        ) or "first-pass vision"
        return (
            f"Only Claude vision produced a usable score ({probability:.2f}); "
            f"{first_pass} was unavailable or errored. "
            f"Classification: {classification}."
        )
    if branch_id == "claude_pixel":
        claude_p = float((claude or {}).get("probability_score", 0.0))
        pixel_p = float((pixel or {}).get("probability_score", 0.0))
        return (
            f"Claude vision returned {claude_p:.2f}; the SageMaker pixel "
            f"detector agreed on direction ({pixel_p:.2f}) so its score "
            f"was blended in to produce the final probability "
            f"{probability:.2f}. Classification: {classification}."
        )
    # branch_id == "none"
    return (
        "No signal produced a usable verdict: every tool either was skipped or "
        "returned an error. Defaulted to UNCERTAIN at probability 0.5 so a human "
        "reviewer will take a look."
    )


# ---------------------------------------------------------------------------
# DynamoDB persistence
# ---------------------------------------------------------------------------


def _ttl_epoch(now: datetime) -> int:
    """Return the TTL epoch-seconds value for a record written at ``now``."""
    return int((now + timedelta(days=_TTL_DAYS)).timestamp())


def _to_ddb_safe(value: Any) -> Any:
    """Recursively convert ``float`` to :class:`~decimal.Decimal` for DynamoDB.

    The boto3 ``dynamodb`` resource rejects ``float`` on every write with
    ``TypeError: Float types are not supported. Use Decimal types instead.``
    — it's strict because IEEE-754 can't round-trip through DynamoDB's
    fixed-precision number type.

    This helper walks nested dicts and lists and returns a structure
    suitable for ``Table.put_item(Item=...)``. NaN / inf are coerced to
    0.5 (the UNCERTAIN anchor) because DynamoDB can't store them and
    they shouldn't ever appear in our data anyway — but belt-and-braces
    so a misbehaving model can't take the pipeline down.

    Non-float scalars (int, str, bool, bytes, None, Decimal) are passed
    through untouched. Unknown types (e.g. a custom dataclass) are
    returned as-is and will raise their own TypeError at write time;
    we don't try to out-smart the SDK.
    """
    if isinstance(value, bool):
        # bool is a subclass of int — keep it as-is so DDB stores BOOL.
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return Decimal(str(_UNCERTAIN_DEFAULT_PROB))
        # Stringify so Decimal stores the exact representation rather
        # than the IEEE-754 binary approximation.
        return Decimal(str(value))
    if isinstance(value, dict):
        return {k: _to_ddb_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_ddb_safe(v) for v in value]
    return value


def _cache_cutoff_iso(now: datetime) -> str:
    """ISO-8601 UTC timestamp for ``now - _CACHE_TTL_HOURS``.

    Matches the format the combiner itself writes for
    ``detection_timestamp`` so the DynamoDB string-compare works.
    """
    cutoff = now - timedelta(hours=_CACHE_TTL_HOURS)
    return cutoff.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _coerce_composite_analysis(raw: Any) -> Dict[str, Any]:
    """Normalise a ``composite_analysis`` block read back from DynamoDB.

    DynamoDB returns numbers as ``Decimal`` and tolerates missing
    attributes silently. When a cache-winner row is unpacked we need
    to:

    * Coerce ``ai_likelihood`` and ``bbox`` coords back to ``float`` so
      ``json.dumps`` doesn't choke at the Lambda response boundary.
    * Default to the canonical empty-shape
      ``{has_composite_elements: False, regions: [], layers_consulted: []}``
      when the cached row predates Req 17 and simply has no such key.

    Kept close to ``_to_ddb_safe`` (its write-side counterpart) so the
    write/read asymmetry is obvious to readers.
    """
    if not isinstance(raw, dict):
        return {
            "has_composite_elements": False,
            "regions": [],
            "layers_consulted": [],
        }

    regions_out: List[Dict[str, Any]] = []
    raw_regions = raw.get("regions") or []
    if isinstance(raw_regions, list):
        for r in raw_regions:
            if not isinstance(r, dict):
                continue
            entry: Dict[str, Any] = {}
            for key in ("label", "rationale", "analyzed_by"):
                val = r.get(key)
                if isinstance(val, str):
                    entry[key] = val
            likelihood = r.get("ai_likelihood")
            try:
                entry["ai_likelihood"] = float(likelihood) if likelihood is not None else 0.0
            except (TypeError, ValueError):
                entry["ai_likelihood"] = 0.0
            bbox = r.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                try:
                    entry["bbox"] = [float(v) for v in bbox]
                except (TypeError, ValueError):
                    pass
            regions_out.append(entry)

    layers = raw.get("layers_consulted") or []
    if not isinstance(layers, list):
        layers = []

    return {
        "has_composite_elements": bool(raw.get("has_composite_elements", False)),
        "regions": regions_out,
        "layers_consulted": [str(l) for l in layers if isinstance(l, str)],
    }


def _coerce_composite_signal(raw: Any) -> Dict[str, Any]:
    """Normalise a ``composite_signal`` block read back from DynamoDB.

    Older cached rows predate the field — synthesize the neutral
    default ``{has_ai_face_with_real_context: False, ...}`` so the
    UI's render path always finds the key.

    Numeric fields come back as ``Decimal`` from DDB; coerce to
    ``float`` so ``json.dumps`` doesn't choke at the Lambda
    response boundary.
    """
    if not isinstance(raw, dict):
        return {
            "has_ai_face_with_real_context": False,
            "face_forensics_ai_score": 0.0,
            "face_count": 0,
            "vision_mean": 0.5,
            "pixel_score": 0.5,
        }

    def _f(key: str, default: float) -> float:
        try:
            return float(raw.get(key, default))
        except (TypeError, ValueError):
            return default

    return {
        "has_ai_face_with_real_context": bool(
            raw.get("has_ai_face_with_real_context", False)
        ),
        "face_forensics_ai_score": _f("face_forensics_ai_score", 0.0),
        "face_count": int(raw.get("face_count", 0) or 0),
        "vision_mean": _f("vision_mean", 0.5),
        "pixel_score": _f("pixel_score", 0.5),
    }


def _query_cache(
    table: Any, tenant_id: str, content_hash: str, now: datetime
) -> Optional[Dict[str, Any]]:
    """Query the content-hash GSI for a fresh record (Req 15.2, 15.7).

    Used by :func:`_write_with_retries` on a
    ``ConditionalCheckFailedException`` to return the concurrent
    winner's row. Returns ``None`` on query failure — the caller
    treats that as "fall through to raise" so the failure isn't
    silently swallowed.
    """
    pk = f"{tenant_id}#{content_hash}"
    cutoff = _cache_cutoff_iso(now)
    try:
        resp = table.query(
            IndexName=_CACHE_GSI_NAME,
            KeyConditionExpression=(
                Key("content_hash_pk").eq(pk)
                & Key("detection_timestamp").gte(cutoff)
            ),
            ScanIndexForward=False,
            Limit=1,
        )
    except Exception:  # noqa: BLE001 — fall through to raise
        return None
    items = resp.get("Items") or []
    return items[0] if items else None


def _write_with_retries(
    item: Dict[str, Any],
    *,
    tenant_id: str,
    content_hash: Optional[str],
    now: datetime,
    force_fresh: bool = False,
) -> Optional[Dict[str, Any]]:
    """Persist ``item`` to the detection-results table with retries.

    Wraps ``Table.put_item`` with up to two retries on :class:`ClientError`
    (covering ``ProvisionedThroughputExceededException`` and the full
    bucket of transient Dynamo failures).

    When ``content_hash`` is supplied AND ``force_fresh`` is False, we
    add a ``ConditionExpression`` (Req 15.7) that lets this write
    succeed only if no fresh row for the same primary key exists — or
    the existing one is older than the 24 h idempotency window. On a
    :class:`ConditionalCheckFailedException` we query the GSI once for
    the winner's row and return it verbatim so the caller can unpack
    that instead of re-running the agent. On a second concurrent race
    (winner-query returns nothing) we raise, because something is
    genuinely wrong.

    When ``force_fresh`` is True, the ConditionExpression is skipped
    entirely and the write overwrites any existing row. This is the
    correct behaviour when the pipeline was invoked with an explicit
    "bypass the cache and always write fresh" flag — otherwise
    retrying the same ``image_id`` on the same ``content_hash`` trips
    the condition and surfaces as a bogus "winner not found" error.

    Returns:
        ``None`` on a successful write (normal path). The winner's
        Item dict when a concurrent race was resolved via GSI
        re-lookup — the caller uses this to unpack the cached result.

    Raises:
        DynamoWriteError: on exhausted transient-retry attempts, on a
            conditional-check failure with no winner-row to fall back
            to, or on any non-ClientError exception.
    """
    table = boto3.resource("dynamodb", region_name=Config.AWS_REGION).Table(
        Config.DYNAMODB_DETECTION_TABLE
    )

    # Build the put-item kwargs once. ``ConditionExpression`` only applies
    # when we have a content hash AND the caller hasn't opted into
    # force-fresh (which explicitly wants to overwrite).
    #
    # ``_to_ddb_safe`` recursively converts any ``float`` values in the
    # item (chiefly ``probability_score``) to ``Decimal``, which is the
    # only numeric type the boto3 DynamoDB resource accepts on writes.
    # Without this, every put_item call fails with "Float types are not
    # supported. Use Decimal types instead." — and because @timed
    # converts that exception into TOOL_EXCEPTION, every verdict
    # degrades to UNCERTAIN@0.5.
    put_kwargs: Dict[str, Any] = {"Item": _to_ddb_safe(item)}
    if content_hash is not None and not force_fresh:
        put_kwargs["ConditionExpression"] = (
            "attribute_not_exists(content_hash_pk) OR detection_timestamp < :cutoff"
        )
        put_kwargs["ExpressionAttributeValues"] = {":cutoff": _cache_cutoff_iso(now)}

    last_exc: Optional[BaseException] = None
    for attempt in range(_DDB_MAX_ATTEMPTS):
        try:
            table.put_item(**put_kwargs)
            return None
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code == "ConditionalCheckFailedException":
                # A concurrent request wrote the same content_hash_pk
                # inside the idempotency window. Don't retry — re-query
                # the GSI for the winner and return that row so the
                # caller can surface it instead of the loser's fresh
                # analysis. Bounded to a single re-lookup (Req 15.7).
                if content_hash is None:
                    # Shouldn't happen — the condition only fires when
                    # content_hash is set — but be explicit.
                    raise DynamoWriteError(
                        "ConditionalCheckFailedException without content_hash"
                    ) from exc
                winner = _query_cache(table, tenant_id, content_hash, now)
                if winner is not None:
                    return winner
                raise DynamoWriteError(
                    "conditional write failed and no winner row was found"
                ) from exc
            last_exc = exc
            if attempt < len(_DDB_BACKOFF_SECONDS):
                time.sleep(_DDB_BACKOFF_SECONDS[attempt])
            # On the last iteration we fall through and raise below.

    raise DynamoWriteError(
        f"detection-results put_item failed after {_DDB_MAX_ATTEMPTS} attempts: "
        f"{last_exc}"
    )


# ---------------------------------------------------------------------------
# Round-trip serializer / parser (Req 11.4, 11.5)
# ---------------------------------------------------------------------------


def format_evidence_record(record: Dict[str, Any]) -> str:
    """Canonical JSON: sorted keys, 2-space indent.

    Used by the web UI and by integration tests that want a
    deterministic file-on-disk representation of the record. Paired
    strictly with :func:`parse_evidence_record` so
    ``parse(format(x)) == x`` for any JSON-native dict.
    """
    return json.dumps(record, sort_keys=True, indent=2)


def parse_evidence_record(text: str) -> Dict[str, Any]:
    """Parse a formatted Evidence_Record back into a dict.

    Strict on shape — the top-level value must be a JSON object. A JSON
    array or scalar is rejected with :class:`ValueError` so callers can
    surface a clean ``AGENT_RESPONSE_MALFORMED``-style error.
    """
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("evidence record must be a JSON object")
    return obj


# ---------------------------------------------------------------------------
# The tool itself
# ---------------------------------------------------------------------------


@timed("combine_evidence")
def combine_evidence(
    *,
    image_id: str,
    tenant_id: str,
    request_id: str,
    exif: Optional[Dict[str, Any]] = None,
    c2pa: Optional[Dict[str, Any]] = None,
    pixel: Optional[Dict[str, Any]] = None,
    nova: Optional[Dict[str, Any]] = None,
    claude: Optional[Dict[str, Any]] = None,
    face_forensics: Optional[Dict[str, Any]] = None,
    content_hash: Optional[str] = None,
    extra_regions: Optional[List[Dict[str, Any]]] = None,
    force_fresh: bool = False,
    deep_analysis: bool = False,
    celebrities: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Combine the upstream tool dicts, persist, and return the final verdict.

    Every upstream argument is either ``None`` (tool was skipped), a
    success dict, or an error dict (``error_code`` key present). The
    function never raises for expected-shape inputs; unrecoverable
    failures (DynamoDB write exhaustion) propagate as
    :class:`DynamoWriteError` and are converted to ``TOOL_EXCEPTION`` by
    ``@timed``.

    ``content_hash`` is optional for backward compatibility. When
    supplied, the combiner stamps ``content_hash`` and
    ``content_hash_pk`` onto the persisted Item so the GSI lookup in
    :class:`~src.agent.cache.DetectionCacheLookup` can find this row on
    a duplicate upload (Req 15.4). It also enables the conditional
    write that defends against concurrent duplicates (Req 15.7); if a
    race is detected the combiner returns the winner's verdict
    verbatim instead of the loser's fresh analysis.

    ``extra_regions`` carries per-crop findings from Phase B
    (Rekognition-guided re-analysis) and Phase C (SageMaker specialist)
    of the composite-detection cascade (Req 17). The orchestrator
    passes them here so the combiner can merge them with the whole-image
    regions returned by Nova / Claude and decide whether any region
    crosses the 0.60 AI-likelihood threshold that flips the final
    verdict to AI_GENERATED. Defaults to ``None`` for callers that
    don't run the composite cascade (legacy behaviour preserved).

    ``face_forensics`` carries per-face AI probabilities from
    :func:`face_forensics_check` (May 2026 addition). When the
    max-face-probability exceeds ``_FACE_FORENSICS_AI_THRESHOLD``
    (0.85), the verdict is elevated to AI_GENERATED with explicit
    reasoning. Below that threshold but above
    ``_FACE_FORENSICS_UNCERTAIN_THRESHOLD`` (0.60), the verdict is
    elevated to UNCERTAIN. This is the primary defence against
    face-swap composites that whole-image vision LLMs miss.
    """
    # --- 1. Decide classification + probability + branch ------------------
    classification, probability, branch_id, summary_bullet = _decide(
        exif, c2pa, nova, claude, pixel, deep_analysis=deep_analysis,
    )

    # --- 1a. Face-forensics elevation (May 2026) -------------------------
    # The cascade's blind spot for face-swap composites: whole-image
    # classifiers see the surrounding real context and average out
    # the AI signal from the face region. ``face_forensics_check``
    # crops each detected face and runs a face-region classifier on
    # it, producing a per-face AI probability. When any face crosses
    # the elevation threshold, the final verdict is overridden —
    # UNLESS both vision LLMs strongly agree the image is real
    # (vision-veto, June 2026). The veto prevents false positives on
    # heavily-compressed images (WhatsApp, Telegram) where pixel-level
    # models mistake compression artifacts for AI signatures.
    face_forensics_elevated = False
    if _is_success(face_forensics):
        max_face_prob = float(
            (face_forensics or {}).get("max_face_probability", 0.0)
        )
        if max_face_prob >= _FACE_FORENSICS_AI_THRESHOLD:
            # Vision-veto check: compute vision LLM consensus before
            # committing to the hard override. If both vision models
            # ran and their mean is below the veto threshold, the
            # pixel-level signal is likely a compression-artifact
            # false positive — downgrade to UNCERTAIN.
            _vision_scores: List[float] = []
            if _is_success(nova):
                _vision_scores.append(float((nova or {}).get("probability_score", 0.5)))
            if _is_success(claude):
                _vision_scores.append(float((claude or {}).get("probability_score", 0.5)))
            _vision_mean = (
                sum(_vision_scores) / len(_vision_scores)
                if _vision_scores else 0.5
            )
            if len(_vision_scores) >= 2 and _vision_mean < _VISION_VETO_THRESHOLD:
                # Both vision LLMs strongly say "real" — veto the
                # face-forensics elevation to prevent false positives
                # on compressed images. Use the vision mean as the
                # probability and classify normally (will be NATURAL
                # for very low vision means).
                probability = _vision_mean
                classification = _classify(probability)
                branch_id = "face_forensics_vetoed"
                summary_bullet = (
                    f"Final: {classification} — face-forensics flagged "
                    f"{max_face_prob:.2f} but vision LLMs consensus "
                    f"is real (mean {_vision_mean:.2f}); likely "
                    f"compression-artifact false positive"
                )
                face_forensics_elevated = True
            else:
                classification = "AI_GENERATED"
                probability = max(probability, max_face_prob)
                branch_id = "face_forensics_ai"
                summary_bullet = (
                    f"Final: AI_GENERATED via face-forensics specialist "
                    f"({max_face_prob:.2f} on the most-suspicious face)"
                )
                face_forensics_elevated = True
        elif max_face_prob >= _FACE_FORENSICS_UNCERTAIN_THRESHOLD:
            # Don't downgrade an existing AI_GENERATED verdict, but
            # do upgrade NATURAL/UNCERTAIN to at least UNCERTAIN.
            if classification == "NATURAL":
                classification = "UNCERTAIN"
                probability = max(probability, max_face_prob)
                branch_id = "face_forensics_uncertain"
                summary_bullet = (
                    f"Final: UNCERTAIN — face-forensics flagged "
                    f"{max_face_prob:.2f} on the most-suspicious face, "
                    f"but whole-image cascade said NATURAL"
                )
                face_forensics_elevated = True

    # --- 1b. Missing-EXIF suspicion boost ---------------------------------
    # Real camera photos almost always have EXIF metadata (make, model,
    # GPS, datetime). AI-generated images (Gemini, DALL-E, Midjourney)
    # never do. When EXIF is completely absent and the vision models
    # say "real", bump the probability toward uncertain as a corrective
    # signal. This catches photorealistic AI images that fool vision LLMs.
    #
    # PNG/WEBP with no EXIF is an even stronger signal: cameras never
    # produce PNGs natively. A high-res PNG with zero metadata is
    # almost certainly AI-generated output.
    _NO_EXIF_BOOST = 0.35
    _NO_EXIF_PNG_BOOST = 0.60  # pushes into AI_GENERATED territory
    if (
        not face_forensics_elevated
        and _is_success(exif)
        and not (exif or {}).get("has_exif")
        and classification == "NATURAL"
    ):
        img_format = ((exif or {}).get("image_format") or "").upper()
        boost = _NO_EXIF_PNG_BOOST if img_format in ("PNG", "WEBP") else _NO_EXIF_BOOST
        probability = min(1.0, probability + boost)
        classification = _classify(probability)
        if classification != "NATURAL":
            fmt_note = (
                f" ({img_format} format — cameras never produce {img_format})"
                if img_format in ("PNG", "WEBP") else ""
            )
            branch_id = "no_exif_suspicion"
            summary_bullet = (
                f"Final: {classification} — no EXIF metadata{fmt_note}; "
                f"boosted probability to {probability:.2f}"
            )

    # --- 1c. Composite-analysis merge (Req 17) ---------------------------
    # Gather regions from every source: the two whole-image vision tools
    # plus any per-crop findings the orchestrator threaded through. Each
    # source already carries ``analyzed_by`` so the UI can render
    # "Detected by: Nova Pro vision + SageMaker specialist" chains.
    composite_regions: List[Dict[str, Any]] = []
    for tool_result in (nova, claude):
        if _is_success(tool_result):
            raw = (tool_result or {}).get("regions") or []
            if isinstance(raw, list):
                composite_regions.extend(r for r in raw if isinstance(r, dict))
    if extra_regions:
        composite_regions.extend(
            r for r in extra_regions if isinstance(r, dict)
        )

    # has_composite_elements is the Phase A / B / C trigger flag (Req
    # 17.4). Any single region above 0.60 is enough — we do NOT average.
    has_composite = any(
        isinstance(r.get("ai_likelihood"), (int, float))
        and float(r["ai_likelihood"]) > _COMPOSITE_REGION_THRESHOLD
        for r in composite_regions
    )

    # Which layers actually contributed data. Useful for the UI
    # ("analyzed by Nova + Specialist") and for cost-tracking logs.
    layers_consulted: List[str] = []
    if _is_success(nova) or _is_success(claude):
        layers_consulted.append("whole_image")
    if extra_regions:
        # Disambiguate per-crop vs. specialist by inspecting
        # analyzed_by. A single orchestrator call can supply both.
        # Tags include both legacy ``nova_pro_vision (crop)`` and the
        # post-May-2026 ``claude_haiku_vision (crop)`` since cached
        # rows from before the migration may still carry the old tag.
        per_crop_tags = {
            "nova_pro_vision (crop)",
            "claude_vision (crop)",
            "claude_haiku_vision (crop)",
        }
        specialist_tags = {"specialist_composite_check"}
        tools = {
            r.get("analyzed_by", "")
            for r in extra_regions
            if isinstance(r, dict)
        }
        if tools & per_crop_tags:
            layers_consulted.append("per_region")
        if tools & specialist_tags:
            layers_consulted.append("specialist")

    composite_analysis: Dict[str, Any] = {
        "has_composite_elements": has_composite,
        "regions": composite_regions,
        "layers_consulted": layers_consulted,
    }

    # Req 17.4, 17.9: a composite flag overrides the whole-image
    # classification to AI_GENERATED, and clamps probability to at
    # least the maximum region likelihood so the probability bar tells
    # a consistent story.
    if has_composite:
        max_region_prob = max(
            float(r["ai_likelihood"])
            for r in composite_regions
            if isinstance(r.get("ai_likelihood"), (int, float))
        )
        probability = max(probability, max_region_prob)
        classification = "AI_GENERATED"
        summary_bullet = (
            f"Final: AI_GENERATED via composite detection "
            f"(max region likelihood {max_region_prob:.2f})"
        )

    # --- 2. Build evidence bullet list ------------------------------------
    evidence: List[str] = []
    if exif is not None:
        evidence.append(_exif_bullet(exif))
    if c2pa is not None:
        evidence.append(_c2pa_bullet(c2pa))
    if pixel is not None:
        evidence.append(_vision_bullet("Pixel detector", pixel))
    if nova is not None:
        # Use the result's actual tool_name (stamped by @timed) for
        # the evidence label so we don't say "Nova Pro" when Haiku
        # is the model that ran. Falls back to "Vision (first pass)"
        # if tool_name is missing for any reason.
        first_pass_label = (
            nova.get("tool_name")
            if isinstance(nova, dict) and isinstance(nova.get("tool_name"), str)
            else "Vision (first pass)"
        )
        evidence.append(_vision_bullet(first_pass_label, nova))
    if claude is not None:
        evidence.append(_vision_bullet("Claude", claude))
    if face_forensics is not None:
        evidence.append(_face_forensics_bullet(face_forensics))
    evidence.append(summary_bullet)

    # --- 3. Build signals_consulted (chronological, tools only) -----------
    # Pixel check sits between C2PA and the vision LLMs in the
    # chronological timeline — that matches the actual execution
    # order in the orchestrator.
    #
    # The tool name comes from the result's ``tool_name`` field (set by
    # @timed) when available, falling back to the slot name. This keeps
    # the combiner agnostic to which model occupies the "first vision
    # LLM" slot — Nova, Haiku, or whatever future swap.
    signals_consulted: List[SignalRecord] = []
    for slot_default, result in (
        ("exif_check", exif),
        ("c2pa_check", c2pa),
        ("sagemaker_pixel_check", pixel),
        ("vision_first_pass", nova),
        ("vision_second_opinion", claude),
        ("face_forensics_check", face_forensics),
    ):
        if result is None:
            continue
        outcome: Literal["success", "error", "timeout", "skipped"]
        if _is_error(result):
            outcome = _outcome_for(result)  # type: ignore[assignment]
        else:
            outcome = "success"
        # Prefer the tool's own name (stamped by @timed) so we don't
        # mislabel a Haiku result as "nova_pro_vision".
        tool_name = (
            result.get("tool_name")
            if isinstance(result, dict) and isinstance(result.get("tool_name"), str)
            else slot_default
        )
        signals_consulted.append(
            {
                "tool": tool_name,
                "duration_ms": int(result.get("duration_ms", 0)),
                "outcome": outcome,
            }
        )

    # --- 4. model_ids_used (deduplicated, in Pixel-then-Nova-then-Claude order) ---
    model_ids_used: List[str] = []
    if _is_success(pixel) and isinstance((pixel or {}).get("model_id"), str):
        model_ids_used.append(pixel["model_id"])  # type: ignore[index]
    if _is_success(nova) and isinstance((nova or {}).get("model_id"), str):
        nova_model_id = nova["model_id"]  # type: ignore[index]
        if nova_model_id not in model_ids_used:
            model_ids_used.append(nova_model_id)
    if _is_success(claude) and isinstance((claude or {}).get("model_id"), str):
        claude_model_id = claude["model_id"]  # type: ignore[index]
        if claude_model_id not in model_ids_used:
            model_ids_used.append(claude_model_id)

    # --- 5. reasoning paragraph ------------------------------------------
    reasoning = _build_reasoning(
        branch_id, classification, probability, exif, c2pa, nova, claude, pixel
    )

    # --- 5a. Composite signal (May 2026) ---------------------------------
    # Precompute a single flag the UI can read to decide whether to
    # render the "real photo with an AI-generated face" verdict
    # variant. The flag fires only when face_forensics says AI but
    # the whole-image vision LLMs and the pixel CNN both say real
    # — that conjunction only happens on face-swap composites
    # (genuine AI faces in otherwise-real photos). Pre-computing
    # here keeps the UI free of cascade-internal thresholds.
    face_forensics_ai_score = 0.0
    face_forensics_face_count = 0
    if _is_success(face_forensics):
        face_forensics_ai_score = float(
            (face_forensics or {}).get("max_face_probability", 0.0)
        )
        face_forensics_face_count = int(
            (face_forensics or {}).get("num_faces", 0)
        )
    vision_scores: List[float] = []
    if _is_success(nova):
        vision_scores.append(float((nova or {}).get("probability_score", 0.5)))
    if _is_success(claude):
        vision_scores.append(float((claude or {}).get("probability_score", 0.5)))
    vision_mean = sum(vision_scores) / len(vision_scores) if vision_scores else 0.5
    pixel_score = (
        float((pixel or {}).get("probability_score", 0.5))
        if _is_success(pixel)
        else 0.5
    )
    has_ai_face_with_real_context = (
        face_forensics_ai_score >= _FACE_FORENSICS_AI_THRESHOLD
        and vision_mean < _NATURAL_THRESHOLD
        and pixel_score < _NATURAL_THRESHOLD
        and face_forensics_face_count >= 1
    )
    composite_signal: Dict[str, Any] = {
        "has_ai_face_with_real_context": has_ai_face_with_real_context,
        "face_forensics_ai_score": face_forensics_ai_score,
        "face_count": face_forensics_face_count,
        "vision_mean": vision_mean,
        "pixel_score": pixel_score,
    }

    # --- 6. Persist Evidence_Record --------------------------------------
    now = datetime.now(timezone.utc)
    ddb_item: Dict[str, Any] = {
        "image_id": image_id,
        "tenant_id": tenant_id,
        "detection_timestamp": now.replace(microsecond=0).isoformat().replace(
            "+00:00", "Z"
        ),
        "evidence": list(evidence),
        "signals_consulted": [dict(s) for s in signals_consulted],
        "reasoning": reasoning,
        "classification": classification,
        "probability_score": probability,
        "agent_model_id": "eu.anthropic.claude-sonnet-4-6",
        "composite_analysis": dict(composite_analysis),
        "composite_signal": dict(composite_signal),
        # Req 20 — Rekognition celebrity matches persisted with
        # the Evidence_Record so cache hits (Req 15) can return
        # the same list without a fresh Rekognition call.
        "celebrities": [dict(c) for c in (celebrities or []) if isinstance(c, dict)],
        "ttl": _ttl_epoch(now),
    }
    if content_hash is not None:
        # Stamp the content hash and its GSI partition key so duplicate
        # uploads hit the cache (Req 15.4, 15.6).
        ddb_item["content_hash"] = content_hash
        ddb_item["content_hash_pk"] = f"{tenant_id}#{content_hash}"

    winner = _write_with_retries(
        ddb_item,
        tenant_id=tenant_id,
        content_hash=content_hash,
        now=now,
        force_fresh=force_fresh,
    )
    if winner is not None:
        # A concurrent duplicate won the race. Surface *that* row's
        # verdict instead of our loser's fresh analysis so both callers
        # see the same answer (Req 15.7, 15.8). Coerce numeric types
        # back to plain Python (DynamoDB returns Decimals).
        winner_prob_raw = winner.get("probability_score", 0.5)
        winner_prob = (
            float(winner_prob_raw) if winner_prob_raw is not None else 0.5
        )
        winner_signals_raw = winner.get("signals_consulted") or []
        winner_signals: List[SignalRecord] = []
        for s in winner_signals_raw:
            if not isinstance(s, dict):
                continue
            entry = dict(s)
            if "duration_ms" in entry:
                try:
                    entry["duration_ms"] = int(entry["duration_ms"])
                except (TypeError, ValueError):
                    entry["duration_ms"] = 0
            winner_signals.append(entry)  # type: ignore[arg-type]

        return {
            "classification": str(winner.get("classification", "UNCERTAIN")),
            "probability_score": winner_prob,
            "evidence": list(winner.get("evidence") or []),
            "signals_consulted": winner_signals,
            "reasoning": winner.get("reasoning", ""),
            "model_ids_used": list(winner.get("model_ids_used") or []),
            "composite_analysis": _coerce_composite_analysis(
                winner.get("composite_analysis")
            ),
            # Cache-hit composite_signal (May 2026): the cached row may
            # not have it (older rows pre-date the field) — synthesize
            # a neutral default so the UI's render path always finds
            # the key.
            "composite_signal": _coerce_composite_signal(
                winner.get("composite_signal")
            ),
        }

    # --- 7. Return CombineResult -----------------------------------------
    return {
        "classification": classification,
        "probability_score": float(probability),
        "evidence": evidence,
        "signals_consulted": signals_consulted,
        "reasoning": reasoning,
        "model_ids_used": model_ids_used,
        "composite_analysis": composite_analysis,
        "composite_signal": composite_signal,
    }


__all__ = [
    "combine_evidence",
    "format_evidence_record",
    "parse_evidence_record",
    "DynamoWriteError",
    "CombineResult",
    "SignalRecord",
]
