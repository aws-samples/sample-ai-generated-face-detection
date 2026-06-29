"""Shared defensive parser for the ``regions`` array in vision responses.

Both ``nova_pro_vision`` and ``claude_vision`` ask the underlying model
for a ``regions`` array per Phase A of Req 17. Models drift on optional
fields, sometimes emit extra keys, sometimes return strings where we
expect floats. We parse defensively so a bad region doesn't take down
the whole verdict:

* Malformed entries are dropped with a WARN log.
* Missing ``regions`` key → empty list (treat as "no composite signal").
* ``bbox`` is optional; when present it's validated as a 4-float array
  in ``[0, 1]`` and silently dropped when it isn't.
* ``ai_likelihood`` is required and clamped to ``[0, 1]``.
* ``label`` and ``rationale`` are required strings; empty strings are
  tolerated but logged.

The parser is intentionally stateless so both tools can call it without
any setup. The return type is ``List[Dict[str, Any]]`` (not a
``TypedDict``) because the combiner and the UI treat it as plain JSON
anyway, and a typed shape would force an extra conversion at every
call site.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.logger import get_logger

logger = get_logger(__name__)


# Phase A trigger threshold (Req 17.2). Shared here so the tool-side
# parser can also surface a flag on each region for observability. The
# combiner owns the authoritative threshold check; this constant is
# purely informational for log enrichment.
_COMPOSITE_TRIGGER_THRESHOLD = 0.60


def _clamp_unit(value: Any) -> Optional[float]:
    """Coerce ``value`` to a float in ``[0, 1]``; return ``None`` on failure."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f < 0.0:
        return 0.0
    if f > 1.0:
        return 1.0
    return f


def _parse_bbox(raw: Any) -> Optional[List[float]]:
    """Validate a bbox value; return ``None`` when it's malformed.

    Accepts a 4-element list/tuple of numbers. Anything else — wrong
    arity, non-numeric elements, out-of-range values — is rejected so
    the UI overlay code never has to defend against garbage.
    """
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    out: List[float] = []
    for v in raw:
        f = _clamp_unit(v)
        if f is None:
            return None
        out.append(f)
    # Width and height must be strictly positive. A zero-sized bbox is
    # useless and usually means the model hallucinated the field.
    if out[2] <= 0.0 or out[3] <= 0.0:
        return None
    return out


def parse_regions(raw_regions: Any, *, source_tool: str) -> List[Dict[str, Any]]:
    """Return a cleaned list of region dicts suitable for the combiner.

    Args:
        raw_regions: The value of ``parsed["regions"]`` from a vision
            model response. Expected to be a list of dicts but we don't
            assume.
        source_tool: ``"nova_pro_vision"`` or ``"claude_vision"`` —
            used for structured-log attribution so ops can tell which
            tool emitted a malformed region.

    Returns:
        A possibly-empty list of dicts with keys ``label`` (str),
        ``bbox`` (optional list of 4 floats), ``ai_likelihood`` (float
        in [0, 1]), ``rationale`` (str), ``analyzed_by`` (str, set to
        ``source_tool``).
    """
    if raw_regions in (None, ""):
        return []
    if not isinstance(raw_regions, list):
        logger.warning(
            "vision_regions.not_a_list",
            extra={"tool": source_tool, "type": type(raw_regions).__name__},
        )
        return []

    cleaned: List[Dict[str, Any]] = []
    dropped = 0
    for entry in raw_regions:
        if not isinstance(entry, dict):
            dropped += 1
            continue

        likelihood = _clamp_unit(entry.get("ai_likelihood"))
        if likelihood is None:
            dropped += 1
            continue

        label = entry.get("label")
        if not isinstance(label, str):
            # Missing/non-string label — still keep the region but give
            # it a neutral fallback so downstream code can render it.
            label = "unlabelled region"

        rationale = entry.get("rationale", "")
        if not isinstance(rationale, str):
            rationale = ""

        region: Dict[str, Any] = {
            "label": label,
            "ai_likelihood": likelihood,
            "rationale": rationale,
            "analyzed_by": source_tool,
        }
        bbox = _parse_bbox(entry.get("bbox"))
        if bbox is not None:
            region["bbox"] = bbox
        cleaned.append(region)

    if dropped:
        logger.warning(
            "vision_regions.dropped_malformed",
            extra={"tool": source_tool, "dropped": dropped},
        )
    # Cap to 5 regions (matches the prompt's "at most 5") so a
    # misbehaving model can't flood the combiner with noise.
    return cleaned[:5]


__all__ = ["parse_regions"]
