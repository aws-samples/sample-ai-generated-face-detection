"""``claude_haiku_vision`` MCP tool — first-pass vision verdict.

The May 2026 migration completed: Claude Haiku 4.5 is now the sole
first-pass vision LLM in the live cascade. ``nova_pro_vision`` remains
in-tree as a one-line fallback if a systematic Anthropic blind spot
ever shows up, but the orchestrator no longer schedules it.

Structurally in lockstep with :mod:`src.agent.tools.claude_vision`
(same Anthropic Messages-API envelope, same response shape) — the only
meaningful differences are the model ID (Claude Haiku 4.5) and the
``tool_name`` attribution.

Why this tool exists instead of generalising ``claude_vision``:

* Keeping one tool per model ID means ``@timed("claude_haiku_vision")``
  emits correctly-attributed metrics. Folding both models into one tool
  would force orchestrator-side tool-name switching and break the
  per-tool latency histograms in CloudWatch.
* Haiku and Sonnet share the Anthropic body shape, so this is a 10-line
  reshape of the Sonnet tool. If a future model adds a third envelope
  we add a third tool; we don't parameterise to infinity.

Error handling is identical to :mod:`claude_vision`:

* ``ClientError`` with code ``ThrottlingException`` /
  ``ModelStreamErrorException`` → return an error dict with
  ``error_code="BEDROCK_THROTTLED"``.
* Everything else (JSON parse, missing keys, non-throttle
  ``ClientError``) raises and ``@timed`` converts to
  ``error_code="TOOL_EXCEPTION"`` per Req 9.3.
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any, Dict

import boto3
from botocore.exceptions import ClientError

from src.agent.tools._prompts import FORENSIC_PROMPT
from src.agent.tools._regions import parse_regions
from src.agent.tools._timing import timed


# Bedrock cross-region inference profile for Claude Haiku 4.5. Same
# eu-west-1 footprint as the Sonnet + Opus tools so the agent container
# only ever talks to one Bedrock region.
HAIKU_MODEL_ID = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"

# Region hosting the Haiku inference profile.
BEDROCK_REGION = "eu-west-1"

# Anthropic-on-Bedrock API version. Pinned by Bedrock; must be sent
# verbatim. Shared value with ``claude_vision`` so a Bedrock-side API
# version bump is a one-file change (the two tools move together).
_ANTHROPIC_VERSION = "bedrock-2023-05-31"

# Max tokens for the forensic reply. 1024 matches ``claude_vision`` —
# the prompt's strict-JSON envelope fits comfortably in that budget.
_MAX_TOKENS = 1024

# Boto error codes indicating transient back-pressure. Kept identical
# to the other Bedrock vision tools so the throttle classification stays
# consistent cascade-wide.
_THROTTLED_ERROR_CODES = frozenset(
    {"ThrottlingException", "ModelStreamErrorException"}
)


def _detect_media_type(image_bytes_b64: str) -> str:
    """Sniff the image format → RFC MIME (``image/jpeg`` etc.).

    Claude's image block requires ``media_type`` (unlike Nova's bare
    ``jpeg`` / ``png``). We sniff magic bytes and fall back to
    ``image/jpeg`` on unrecognised input — consistent with
    :mod:`claude_vision` — so the error path is single-branched.
    """
    try:
        # ``validate=False`` because the payload comes from inside our
        # own process; a malformed payload falls through to the JPEG
        # default rather than raising here.
        header = base64.b64decode(image_bytes_b64, validate=False)[:16]
    except (binascii.Error, ValueError, TypeError):
        return "image/jpeg"

    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG"):
        return "image/png"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _build_body(image_bytes_b64: str, media_type: str) -> str:
    """Build the Anthropic Messages-API body.

    One ``user`` message, image block first then text block. Mirrors
    :mod:`claude_vision` exactly — the two tools share a prompt shape
    by design so A/B comparisons compare model quality, not prompt
    drift.
    """
    body = {
        "anthropic_version": _ANTHROPIC_VERSION,
        "max_tokens": _MAX_TOKENS,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_bytes_b64,
                        },
                    },
                    {"type": "text", "text": FORENSIC_PROMPT},
                ],
            }
        ],
    }
    return json.dumps(body)


def _parse_response(raw_body: bytes) -> Dict[str, Any]:
    """Extract the model's JSON verdict from Haiku's response envelope.

    Same envelope as Sonnet: ``content[0].text`` holds the forensic
    JSON. We ``json.loads`` the inner text and let any failure
    propagate — ``@timed`` converts it to TOOL_EXCEPTION.
    """
    try:
        payload = json.loads(raw_body)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(
            f"claude-haiku response body is not valid JSON: {exc}"
        ) from exc

    try:
        text = payload["content"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            f"claude-haiku response missing content[0].text: {exc}"
        ) from exc

    if not isinstance(text, str):
        raise ValueError(
            f"claude-haiku response .text is {type(text).__name__}, expected str"
        )

    # Haiku 4.5 wraps its JSON output in markdown fences (```json ... ```)
    # by default. Strip them before json.loads so we don't trip on the
    # fence markers. Sonnet doesn't do this, so the matching parser in
    # claude_vision.py doesn't need the strip — keep them in lockstep
    # only for the JSON shape, not the markdown handling.
    cleaned = text.strip()
    if cleaned.startswith("```"):
        # Drop opening fence (which may include a language tag like ```json).
        first_newline = cleaned.find("\n")
        if first_newline != -1:
            cleaned = cleaned[first_newline + 1:]
        else:
            cleaned = cleaned.lstrip("`")
        # Drop closing fence.
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"claude-haiku inner text is not valid JSON: {exc}"
        ) from exc


def _clamp_probability(value: Any) -> float:
    """Clamp a model-provided probability into ``[0.0, 1.0]`` (Req 8.4).

    Coerces ints/floats/numeric strings; raises ``ValueError`` on
    anything else so ``@timed`` surfaces it as TOOL_EXCEPTION.
    """
    try:
        as_float = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"claude-haiku returned non-numeric ai_probability={value!r}: {exc}"
        ) from exc
    return max(0.0, min(1.0, as_float))


def _build_rationale(parsed: Dict[str, Any], probability: float) -> str:
    """Shape a short human-readable rationale from the model output.

    Prefer ``reasoning`` if the model supplied it (the prompt asks for
    it). Fall back to a terse ``"<verdict> (0.91)"`` so the agent
    always has something to surface in ``evidence``.
    """
    reasoning = parsed.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    verdict = parsed.get("verdict", "UNCERTAIN")
    return f"{verdict} ({probability:.2f})"


@timed("claude_haiku_vision")
def claude_haiku_vision(
    image_bytes_b64: str, *, request_id: str
) -> Dict[str, Any]:
    """Ask Claude Haiku 4.5 whether an image is AI-generated.

    Args:
        image_bytes_b64: Base64-encoded image bytes (JPEG, PNG, WebP).
        request_id: Propagated for structured logging via ``@timed``.
            Haiku is stateless w.r.t. this value.

    Returns:
        On success, a dict matching the ``claude_haiku_vision`` success
        schema: ``probability_score`` (clamped to ``[0, 1]``),
        ``rationale``, ``model_id``, ``regions``. ``@timed`` writes
        ``tool_name`` and ``duration_ms`` on the way out.

        On Bedrock throttling: ``error_code="BEDROCK_THROTTLED"``.

        Every other failure raises and is converted to
        ``error_code="TOOL_EXCEPTION"`` by ``@timed``.
    """
    media_type = _detect_media_type(image_bytes_b64)
    body = _build_body(image_bytes_b64, media_type)

    client = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)

    try:
        response = client.invoke_model(modelId=HAIKU_MODEL_ID, body=body)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _THROTTLED_ERROR_CODES:
            return {
                "error_code": "BEDROCK_THROTTLED",
                "error_message": str(exc),
            }
        # Non-throttle errors are genuine failures — let @timed turn
        # them into TOOL_EXCEPTION with duration_ms attached.
        raise

    raw_body = response["body"].read()
    parsed = _parse_response(raw_body)

    if "ai_probability" not in parsed:
        raise ValueError(
            "claude-haiku response missing required key 'ai_probability'"
        )

    probability = _clamp_probability(parsed["ai_probability"])
    rationale = _build_rationale(parsed, probability)

    return {
        "probability_score": probability,
        "rationale": rationale,
        "model_id": HAIKU_MODEL_ID,
        "regions": parse_regions(
            parsed.get("regions"), source_tool="claude_haiku_vision"
        ),
    }


__all__ = ["claude_haiku_vision", "HAIKU_MODEL_ID", "BEDROCK_REGION"]
