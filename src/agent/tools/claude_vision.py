"""``claude_vision`` MCP tool.

Second-opinion vision verdict path (Requirement 7). Invokes Anthropic
Claude Sonnet 4.6 via ``bedrock-runtime.invoke_model`` in ``eu-west-1``
with the shared :data:`FORENSIC_PROMPT`, parses Claude's strict-JSON
reply, and returns the ``ClaudeVisionResult`` shape pinned by
:mod:`src.agent.tools._schema`.

Shape notes vs. ``nova_pro_vision`` (kept deliberately in lockstep):

* Request body follows the Anthropic-on-Bedrock envelope
  (``anthropic_version``, ``max_tokens``, ``messages[].content[]`` with
  ``type: image`` + ``type: text`` blocks). This mirrors
  ``scripts/bedrock_vision_test.py::run_claude`` verbatim so the tool
  and the smoke script stay byte-for-byte compatible.
* The image block takes an RFC MIME type (``image/jpeg`` /
  ``image/png`` / ``image/webp``) — *different* from Nova's bare
  ``jpeg`` / ``png`` / ``webp``. The MIME mapping is local to this
  module since only Claude needs it.
* Response envelope is ``content[0].text`` (not
  ``output.message.content[0].text`` like Nova). The inner ``text`` is
  the forensic JSON we parse.

Why we don't route through :class:`src.aws_clients.AWSClientsFactory`:
same reason as ``nova_pro_vision`` — the factory is a caching singleton
that makes per-test ``boto3.client`` patching awkward, and this tool's
Bedrock usage is narrow enough that local ``boto3.client`` calls keep
the test fixture a one-liner.

Error handling in-body (before ``@timed`` wraps it):

* ``ClientError`` with code ``ThrottlingException`` /
  ``ModelStreamErrorException`` → return an error dict with
  ``error_code="BEDROCK_THROTTLED"``. ``@timed`` annotates
  ``tool_name`` + ``duration_ms`` on the way out.
* Any other failure (JSON parse error, missing keys, unexpected
  ``ClientError`` codes, non-numeric ``ai_probability``) is *raised*
  and converted by ``@timed`` into ``error_code="TOOL_EXCEPTION"`` per
  Req 9.3.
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


# Bedrock cross-region inference profile for Claude Sonnet 4.6. Pinned
# per Req 7.2 and already proven by ``scripts/bedrock_vision_test.py``.
CLAUDE_MODEL_ID = "eu.anthropic.claude-sonnet-4-6"

# Region hosting the Claude inference profile. Same as Nova — the two
# tools share a region on purpose so the agent container only ever talks
# to one Bedrock endpoint.
BEDROCK_REGION = "eu-west-1"

# Anthropic-on-Bedrock API version. The value is pinned by Bedrock and
# must be sent verbatim in the request body; see AWS docs "Anthropic
# Claude Messages API".
_ANTHROPIC_VERSION = "bedrock-2023-05-31"

# Max tokens for the forensic reply. 1024 is enough for the strict-JSON
# envelope the prompt asks for (verdict + probability + short evidence
# list + one-paragraph reasoning) with headroom for verbose explanations.
_MAX_TOKENS = 1024

# Boto error codes that indicate transient Bedrock-side back-pressure.
# Kept identical to ``nova_pro_vision`` so both tools classify throttle
# signals the same way.
_THROTTLED_ERROR_CODES = frozenset({"ThrottlingException", "ModelStreamErrorException"})


def _detect_media_type(image_bytes_b64: str) -> str:
    """Sniff the image format and return an RFC MIME string.

    Claude's image block requires a ``media_type`` like ``image/jpeg``
    (unlike Nova, which takes a bare ``jpeg``). We sniff the first few
    decoded bytes — same supported set as Nova — and fall back to
    ``image/jpeg`` when the payload is unrecognisable so the error
    surface stays single-branched (Bedrock will 400 on a wrong MIME).

    Supported:

    * JPEG  — ``FF D8 FF``              → ``image/jpeg``
    * PNG   — ``89 50 4E 47``           → ``image/png``
    * WebP  — ``RIFF....WEBP``          → ``image/webp``
    """
    try:
        # ``validate=False`` because the payload comes from inside our
        # own process; if it's malformed we fall through to the JPEG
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
    """Build the Claude request body.

    Mirrors ``scripts/bedrock_vision_test.py::run_claude`` verbatim:
    one ``user`` message carrying an image block (``type: image``,
    ``source.type: base64``, ``source.media_type``, ``source.data``)
    followed by the forensic text prompt.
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
    """Extract the model's JSON verdict from Claude's response envelope.

    Claude returns ``content[0].text`` (note: no ``output.message``
    wrapper like Nova). The prompt demands strict JSON inside that
    string — we ``json.loads`` it and let any failure propagate to
    ``@timed`` as a TOOL_EXCEPTION per Req 9.3.
    """
    try:
        payload = json.loads(raw_body)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"claude response body is not valid JSON: {exc}") from exc

    try:
        text = payload["content"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            f"claude response missing content[0].text: {exc}"
        ) from exc

    if not isinstance(text, str):
        raise ValueError(
            f"claude response .text is {type(text).__name__}, expected str"
        )

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"claude inner text is not valid JSON: {exc}") from exc


def _clamp_probability(value: Any) -> float:
    """Clamp a model-provided probability into ``[0.0, 1.0]`` (Req 8.4).

    Accepts ints/floats/numeric strings; anything that can't be coerced
    raises ``ValueError`` so ``@timed`` catches it as TOOL_EXCEPTION.
    """
    try:
        as_float = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"claude returned non-numeric ai_probability={value!r}: {exc}"
        ) from exc
    return max(0.0, min(1.0, as_float))


def _build_rationale(parsed: Dict[str, Any], probability: float) -> str:
    """Shape a short human-readable rationale from the model output.

    Prefer ``reasoning`` if Claude supplied it (the prompt asks for it).
    Fall back to a terse ``"<verdict> (0.91)"`` so the agent always has
    *something* to surface in ``evidence``.
    """
    reasoning = parsed.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    verdict = parsed.get("verdict", "UNCERTAIN")
    return f"{verdict} ({probability:.2f})"


@timed("claude_vision")
def claude_vision(image_bytes_b64: str, *, request_id: str) -> Dict[str, Any]:
    """Ask Claude Sonnet 4.6 whether an image is AI-generated.

    Args:
        image_bytes_b64: Base64-encoded image bytes (JPEG, PNG, or WebP).
        request_id: Propagated for structured logging via ``@timed``.
            Claude itself is stateless w.r.t. this value.

    Returns:
        On success, a dict matching the ``claude_vision`` success
        schema: ``probability_score`` (clamped to ``[0, 1]``),
        ``rationale``, ``model_id``. ``@timed`` writes ``tool_name`` and
        ``duration_ms`` on the way out.

        On Bedrock throttling, an error dict with
        ``error_code="BEDROCK_THROTTLED"`` — the ``@timed`` decorator
        preserves that shape and adds ``tool_name``/``duration_ms``.

        Every other failure (JSON parse, missing keys, non-throttle
        ``ClientError``) raises and is converted to
        ``error_code="TOOL_EXCEPTION"`` by ``@timed``.
    """
    media_type = _detect_media_type(image_bytes_b64)
    body = _build_body(image_bytes_b64, media_type)

    client = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)

    try:
        response = client.invoke_model(modelId=CLAUDE_MODEL_ID, body=body)
    except ClientError as exc:
        # ``Error.Code`` is the canonical field. Falling back to the
        # exception's ``__str__`` keeps the error_message useful even if
        # boto hands us an oddly-shaped response.
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _THROTTLED_ERROR_CODES:
            return {
                "error_code": "BEDROCK_THROTTLED",
                "error_message": str(exc),
            }
        # Non-throttle client errors are genuine tool failures — let the
        # @timed wrapper turn them into TOOL_EXCEPTION with duration_ms
        # measured from the inner call.
        raise

    # ``response["body"]`` is a StreamingBody; ``.read()`` gives raw bytes.
    raw_body = response["body"].read()
    parsed = _parse_response(raw_body)

    # The prompt demands ``ai_probability`` as a numeric field. If it's
    # missing the reply doesn't conform to the schema we asked for —
    # fail loudly rather than silently clamping a default.
    if "ai_probability" not in parsed:
        raise ValueError("claude response missing required key 'ai_probability'")

    probability = _clamp_probability(parsed["ai_probability"])
    rationale = _build_rationale(parsed, probability)

    return {
        "probability_score": probability,
        "rationale": rationale,
        "model_id": CLAUDE_MODEL_ID,
        "regions": parse_regions(parsed.get("regions"), source_tool="claude_vision"),
    }


__all__ = ["claude_vision", "CLAUDE_MODEL_ID", "BEDROCK_REGION"]
