"""``claude_opus_tiebreaker`` MCP tool — narrow-use Opus 4.7 invocation.

Conditional tool that only runs in two cases (never both at once):

1. **Tiebreaker mode**: Nova + Claude Sonnet 4.6 have already produced
   vision verdicts whose mean still lands in the uncertain band
   ``[0.35, 0.75]``. Opus is asked to be the final authority — a more
   capable model making a decisive call on the specific cases where
   the cheaper models disagreed.

2. **Composite-zoom mode**: Phase A (Nova or Claude Sonnet) flagged at
   least one region with ``ai_likelihood > 0.60`` but the whole-image
   probability stayed under 0.75. Opus is asked to do a full
   region-by-region breakdown — separating real parts from AI parts
   of a composite image. Opus's structured-output reliability and
   visual localisation are materially better than Sonnet's on this
   task.

Why separate from ``claude_vision``:

* Different model id (``eu.anthropic.claude-opus-4-7``) requires its
  own IAM allow-list entry and its own per-call cost accounting.
* Different prompt. ``FORENSIC_PROMPT`` is a first-pass whole-image
  prompt; the tiebreaker needs context about the prior scores, and
  the composite zoom needs explicit instructions about region
  separation.
* Different latency budget. Opus 4.7 can hit 25-30s p95 on vision
  tasks; the orchestrator invokes it only when the cost is justified.

Returns the same ``{probability_score, rationale, model_id, regions}``
shape as the existing Claude / Nova tools so the combiner doesn't
need a special case — the tool result slots in just like any other
vision signal.

Error handling mirrors ``claude_vision.py``: ``BEDROCK_THROTTLED`` on
throttle, ``TOOL_EXCEPTION`` on anything else (via ``@timed``).
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any, Dict

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from src.agent.tools._opus_prompts import COMPOSITE_ZOOM_PROMPT, TIEBREAKER_PROMPT
from src.agent.tools._regions import parse_regions
from src.agent.tools._timing import timed


# Cross-region inference profile for Claude Opus 4.7. Pinned — the
# tool's promise is "Opus 4.7, not some cheaper variant". IAM also
# scopes ``bedrock:InvokeModel`` to this exact ARN + underlying
# foundation-model ARNs across all EU regions.
OPUS_MODEL_ID = "eu.anthropic.claude-opus-4-7"

# Same region as every other Bedrock tool on this account.
BEDROCK_REGION = "eu-west-1"

# Anthropic-on-Bedrock API version. Matches the constant in
# ``claude_vision.py`` — don't drift these.
_ANTHROPIC_VERSION = "bedrock-2023-05-31"

# Higher token budget than Sonnet. Opus's output tends to be more
# detailed on region arrays; 2048 gives headroom for a multi-region
# composite without truncation.
_MAX_TOKENS = 2048

# Client-side read timeout. Opus p95 on vision can hit ~25s; we want
# the tool to fail loudly rather than silently blow past the API
# Gateway 29s ceiling. 26s gives Bedrock a fair shot without risking
# the whole request.
_READ_TIMEOUT_SECONDS = 26

_THROTTLED_ERROR_CODES = frozenset({"ThrottlingException", "ModelStreamErrorException"})


def _detect_media_type(image_bytes_b64: str) -> str:
    """Sniff the image format and return an RFC MIME string.

    Same supported set as ``claude_vision._detect_media_type``; kept
    local rather than imported so the two tools remain independent
    (a future re-shape of Claude's tool shouldn't accidentally change
    Opus's behaviour).
    """
    try:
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


def _select_prompt(mode: str, nova_score: float, claude_score: float) -> str:
    """Pick the right prompt based on why the orchestrator called us."""
    if mode == "composite_zoom":
        return COMPOSITE_ZOOM_PROMPT
    # Tiebreaker mode: inject the prior scores into the prompt so Opus
    # knows what it's resolving. Formatted as a preamble so the strict-
    # JSON reply schema below stays unchanged.
    return (
        f"The previous two vision models returned probabilities "
        f"{nova_score:.2f} (Nova Pro) and {claude_score:.2f} (Claude Sonnet 4.6). "
        f"Their mean is {(nova_score + claude_score) / 2:.2f} — in the uncertain "
        f"band. Your call.\n\n"
    ) + TIEBREAKER_PROMPT


def _build_body(image_bytes_b64: str, media_type: str, prompt: str) -> str:
    """Build the Anthropic-on-Bedrock request body."""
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
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    return json.dumps(body)


def _parse_response(raw_body: bytes) -> Dict[str, Any]:
    """Extract the model's JSON verdict from Opus's response envelope."""
    try:
        payload = json.loads(raw_body)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"opus response body is not valid JSON: {exc}") from exc

    try:
        text = payload["content"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"opus response missing content[0].text: {exc}") from exc

    if not isinstance(text, str):
        raise ValueError(
            f"opus response .text is {type(text).__name__}, expected str"
        )

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"opus inner text is not valid JSON: {exc}") from exc


def _clamp_probability(value: Any) -> float:
    try:
        as_float = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"opus returned non-numeric ai_probability={value!r}: {exc}"
        ) from exc
    return max(0.0, min(1.0, as_float))


def _build_rationale(parsed: Dict[str, Any], probability: float) -> str:
    reasoning = parsed.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    verdict = parsed.get("verdict", "UNCERTAIN")
    return f"{verdict} ({probability:.2f})"


@timed("claude_opus_tiebreaker")
def claude_opus_tiebreaker(
    image_bytes_b64: str,
    *,
    request_id: str,
    mode: str = "tiebreaker",
    nova_score: float = 0.5,
    claude_score: float = 0.5,
) -> Dict[str, Any]:
    """Invoke Claude Opus 4.7 on an image in one of two narrow modes.

    Args:
        image_bytes_b64: Base64-encoded image bytes (JPEG / PNG / WebP).
        request_id: Propagated for structured logging via ``@timed``.
        mode: ``"tiebreaker"`` (default) or ``"composite_zoom"`` —
            selects which prompt to use. The orchestrator passes
            ``"composite_zoom"`` when Phase A flagged a suspicious
            region, ``"tiebreaker"`` when Nova + Sonnet just
            disagreed without region signals.
        nova_score, claude_score: Prior probabilities from the two
            cheaper vision tools. Only meaningful in tiebreaker mode
            (the prompt uses them to frame the disagreement Opus is
            resolving). Ignored in composite_zoom mode.

    Returns:
        On success, ``{probability_score, rationale, model_id,
        regions}`` — same shape as ``claude_vision`` so the combiner
        can merge it with other vision signals.

        On throttle, ``error_code="BEDROCK_THROTTLED"``.
        Any other failure raises and ``@timed`` converts to
        ``error_code="TOOL_EXCEPTION"``.
    """
    media_type = _detect_media_type(image_bytes_b64)
    prompt = _select_prompt(mode, nova_score, claude_score)
    body = _build_body(image_bytes_b64, media_type, prompt)

    client = boto3.client(
        "bedrock-runtime",
        region_name=BEDROCK_REGION,
        # Aggressive read timeout keeps a slow Opus call from eating
        # the whole 29s API Gateway budget. On timeout the tool
        # surfaces as TOOL_EXCEPTION (via @timed) and the combiner
        # falls back to whatever Nova / Sonnet already produced.
        config=BotoConfig(
            read_timeout=_READ_TIMEOUT_SECONDS,
            connect_timeout=5,
            retries={"max_attempts": 0},
        ),
    )

    try:
        response = client.invoke_model(modelId=OPUS_MODEL_ID, body=body)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _THROTTLED_ERROR_CODES:
            return {
                "error_code": "BEDROCK_THROTTLED",
                "error_message": str(exc),
            }
        raise

    raw_body = response["body"].read()
    parsed = _parse_response(raw_body)

    if "ai_probability" not in parsed:
        raise ValueError("opus response missing required key 'ai_probability'")

    probability = _clamp_probability(parsed["ai_probability"])
    rationale = _build_rationale(parsed, probability)
    regions = parse_regions(
        parsed.get("regions"), source_tool="claude_opus_tiebreaker"
    )

    return {
        "probability_score": probability,
        "rationale": rationale,
        "model_id": OPUS_MODEL_ID,
        "regions": regions,
    }


__all__ = ["claude_opus_tiebreaker", "OPUS_MODEL_ID", "BEDROCK_REGION"]
