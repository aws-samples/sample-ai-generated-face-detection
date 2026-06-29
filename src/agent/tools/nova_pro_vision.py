"""``nova_pro_vision`` MCP tool.

Primary vision verdict path (Requirement 6). Invokes Amazon Nova Pro via
``bedrock-runtime.invoke_model`` in ``eu-west-1`` with the shared
:data:`FORENSIC_PROMPT`, parses the model's strict-JSON reply, and
returns the ``NovaVisionResult`` shape pinned by
:mod:`src.agent.tools._schema`.

Why we don't route through :class:`src.aws_clients.AWSClientsFactory`:

* The factory is a caching singleton keyed on process — great for the
  Lambda hot path, awkward for unit tests that want to patch
  ``boto3.client`` per-test without clearing a shared cache.
* This tool's Bedrock usage is narrow enough (one invoke, one region,
  fixed model id) that the factory's retry / timeout knobs add no value.
* Keeping the boto call local keeps the test fixture one-liner:
  ``with patch("src.agent.tools.nova_pro_vision.boto3.client", ...)``.

Error handling in-body (before ``@timed`` wraps it):

* ``ClientError`` with error code ``ThrottlingException`` /
  ``ModelStreamErrorException`` → return an error dict with
  ``error_code="BEDROCK_THROTTLED"`` (Task 5 brief). The ``@timed``
  decorator only annotates ``tool_name`` + ``duration_ms`` on the
  success path; it still does so for an already-shaped error dict,
  which is exactly what we need.
* Any other failure (JSON parse error, missing keys, unexpected
  ``ClientError`` codes) is *raised* and converted by ``@timed`` into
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


# Bedrock cross-region inference profile for Nova Pro. Pinned per Req 6.2.
NOVA_MODEL_ID = "eu.amazon.nova-pro-v1:0"

# Region hosting the Nova Pro inference profile. Req 6.2.
BEDROCK_REGION = "eu-west-1"

# Boto error codes that indicate transient Bedrock-side back-pressure. We
# surface these distinctly so Detection_Agent can distinguish "come back
# later" from "this tool is genuinely broken".
_THROTTLED_ERROR_CODES = frozenset({"ThrottlingException", "ModelStreamErrorException"})


def _detect_format(image_bytes_b64: str) -> str:
    """Sniff the image format from the first handful of decoded bytes.

    Nova's Converse-style body requires a ``format`` string alongside the
    base64 payload. Detecting the format from the magic header keeps the
    tool signature flat (a single base64 string in, no explicit MIME
    type) and lines up with the natural shape of what the pipeline
    already passes around.

    Supported:

    * JPEG  — ``FF D8 FF``
    * PNG   — ``89 50 4E 47``
    * WebP  — ``RIFF....WEBP``

    Anything else (or malformed base64) falls back to ``"jpeg"``. We
    could raise instead, but JPEG is the overwhelmingly common case and
    Nova silently 400s on a wrong format anyway — falling back keeps the
    error path consistent rather than splitting it across two branches.
    """
    try:
        # ``validate=False`` because the payload comes from inside our
        # own process; if it's malformed we'll fall through to the JPEG
        # default and let Nova complain if it cares.
        header = base64.b64decode(image_bytes_b64, validate=False)[:16]
    except (binascii.Error, ValueError, TypeError):
        return "jpeg"

    if header.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if header.startswith(b"\x89PNG"):
        return "png"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "webp"
    return "jpeg"


def _build_body(image_bytes_b64: str, fmt: str) -> str:
    """Build the Nova request body.

    Mirrors ``scripts/bedrock_vision_test.py::run_nova`` verbatim so the
    prompt/payload shape stays identical between the sanity script and
    the production tool. ``inferenceConfig.temperature=0.1`` keeps the
    JSON reply deterministic enough to parse reliably.
    """
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "image": {
                            "format": fmt,
                            "source": {"bytes": image_bytes_b64},
                        }
                    },
                    {"text": FORENSIC_PROMPT},
                ],
            }
        ],
        "inferenceConfig": {"max_new_tokens": 1024, "temperature": 0.1},
    }
    return json.dumps(body)


def _parse_response(raw_body: bytes) -> Dict[str, Any]:
    """Extract the model's JSON verdict from Nova's response envelope.

    Nova wraps the answer in ``output.message.content[0].text`` (matches
    the fixture in ``scripts/bedrock_vision_test.py``). The prompt
    demands strict JSON inside that string — we parse it with
    ``json.loads`` and let any failure propagate to ``@timed`` as a
    TOOL_EXCEPTION per Req 9.3.
    """
    try:
        payload = json.loads(raw_body)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"nova response body is not valid JSON: {exc}") from exc

    try:
        text = payload["output"]["message"]["content"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            f"nova response missing output.message.content[0].text: {exc}"
        ) from exc

    if not isinstance(text, str):
        raise ValueError(
            f"nova response .text is {type(text).__name__}, expected str"
        )

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"nova inner text is not valid JSON: {exc}") from exc


def _clamp_probability(value: Any) -> float:
    """Clamp a model-provided probability into ``[0.0, 1.0]`` (Req 8.4).

    Accepts ints/floats/numeric strings; anything that can't be coerced
    raises ``ValueError`` so ``@timed`` catches it as TOOL_EXCEPTION.
    """
    try:
        as_float = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"nova returned non-numeric ai_probability={value!r}: {exc}"
        ) from exc
    return max(0.0, min(1.0, as_float))


def _build_rationale(parsed: Dict[str, Any], probability: float) -> str:
    """Shape a short human-readable rationale from the model output.

    Prefer ``reasoning`` if the model supplied it (the prompt asks for
    it). Fall back to a terse ``"<verdict> (0.91)"`` so the agent always
    has *something* to surface in ``evidence``.
    """
    reasoning = parsed.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    verdict = parsed.get("verdict", "UNCERTAIN")
    return f"{verdict} ({probability:.2f})"


@timed("nova_pro_vision")
def nova_pro_vision(image_bytes_b64: str, *, request_id: str) -> Dict[str, Any]:
    """Ask Amazon Nova Pro whether an image is AI-generated.

    Args:
        image_bytes_b64: Base64-encoded image bytes (JPEG, PNG, or WebP).
        request_id: Propagated for structured logging via ``@timed``.
            Nova itself is stateless w.r.t. this value.

    Returns:
        On success, a dict matching the ``nova_pro_vision`` success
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
    fmt = _detect_format(image_bytes_b64)
    body = _build_body(image_bytes_b64, fmt)

    client = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)

    try:
        response = client.invoke_model(modelId=NOVA_MODEL_ID, body=body)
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
    # missing the reply doesn't conform to the schema we asked for — fail
    # loudly so it doesn't silently clamp a default.
    if "ai_probability" not in parsed:
        raise ValueError("nova response missing required key 'ai_probability'")

    probability = _clamp_probability(parsed["ai_probability"])
    rationale = _build_rationale(parsed, probability)

    return {
        "probability_score": probability,
        "rationale": rationale,
        "model_id": NOVA_MODEL_ID,
        "regions": parse_regions(parsed.get("regions"), source_tool="nova_pro_vision"),
    }


__all__ = ["nova_pro_vision", "NOVA_MODEL_ID", "BEDROCK_REGION"]
