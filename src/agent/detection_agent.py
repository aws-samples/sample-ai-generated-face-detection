"""Strands ``Detection_Agent`` definition.

This module wires the four MCP tools from :mod:`src.agent.tools` into a
Strands :class:`~strands.Agent` backed by Claude Sonnet 4.6 on Bedrock.
The agent's job is encoded almost entirely in :data:`SYSTEM_PROMPT` —
the decision tree (EXIF → Nova → optional Claude → combine) is
prose the model follows, not hand-rolled control flow. Keeping it in
the prompt keeps the runtime loop trivial (the Strands default event
loop handles tool-use turns for us) and keeps the rules in one place
alongside the requirements they implement.

C2PA was removed from the cascade in May 2026 (see
``src/agent/inline_orchestrator`` docstring for rationale).

Two implementation choices worth calling out:

* The real tool callables in :mod:`src.agent.tools` are wrapped with
  :func:`src.agent.tools._timing.timed`, which returns plain Python
  callables. Strands needs tools to be decorated with :func:`strands.tool`
  so it can derive a JSON schema and register them as tool-use options
  for the model. Rather than double-decorate (which would break the
  ``@timed`` error/duration contract) we expose small :func:`strands.tool`
  shims that delegate to the real callables. The shim docstrings are the
  descriptions the model sees, so they're kept short and purposeful.
* We don't expose ``max_tool_calls`` / ``max_reasoning_tokens`` knobs on
  the ``Agent`` itself — Strands 1.37 doesn't model those as first-class
  Agent kwargs. The reasoning-token budget is set on
  :class:`~strands.models.BedrockModel` via ``max_tokens``; the tool-call
  budget is enforced naturally by the decision tree in the system
  prompt (there is no branch that ever re-invokes a vision tool).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from strands import Agent, tool
from strands.models import BedrockModel

# The @timed-wrapped real implementations. We do NOT pass these directly
# to ``Agent(tools=...)`` — Strands needs @tool-decorated callables for
# schema introspection, so we wrap each in a shim below.
from src.agent.tools import (
    claude_vision as _claude_vision_impl,
    combine_evidence as _combine_evidence_impl,
    exif_check as _exif_check_impl,
    nova_pro_vision as _nova_pro_vision_impl,
)


# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

# Bedrock cross-region inference profile for Claude Sonnet 4.6, pinned
# per Req 3.2. Matches the ID used by ``scripts/bedrock_vision_test.py``
# and by :mod:`src.agent.tools.claude_vision`.
DETECTION_MODEL_ID = "eu.anthropic.claude-sonnet-4-6"

# Region hosting the reasoning model's inference profile. Same region
# the vision tools target so the agent container only ever speaks to
# one Bedrock endpoint.
BEDROCK_REGION = "eu-west-1"

# Upper bound on the model's reasoning-token output per turn. 2048 is
# enough for the decision-tree reasoning plus tool-use framing; anything
# larger would just burn cost without changing behaviour.
MAX_REASONING_TOKENS = 2048


# ---------------------------------------------------------------------------
# System prompt — verbatim from design.md, "Strands agent definition"
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the detection agent for an AI-image verification \
pipeline. For every request you receive a single image to classify as \
AI_GENERATED, NATURAL, or UNCERTAIN. You must follow this exact tool order \
and stop as early as the evidence allows:

1. Call exif_check first. If it returns is_recent_exif=true, the image is \
   NATURAL. Do not call any other signal tool. Go straight to \
   combine_evidence.
2. Otherwise call nova_pro_vision. If probability_score < 0.40 the image is \
   NATURAL; if > 0.65 the image is AI_GENERATED. In either case go straight \
   to combine_evidence. Do not call claude_vision.
3. If Nova returns a probability_score in [0.40, 0.65] inclusive, call \
   claude_vision for a second opinion. The final probability_score is the \
   arithmetic mean of the two vision scores.
4. Always finish by calling combine_evidence exactly once. Pass it every \
   signal you consulted so it can persist them and return the final JSON.

Never call a vision tool more than once per request. Never skip \
combine_evidence. Never invent evidence bullets that are not grounded in a \
tool return value. If a tool returns an error dict, record it in the \
signals_consulted list but continue down the decision tree as if that tool \
had returned an inconclusive result.

Return whatever combine_evidence returns, verbatim, as your final answer.
"""


# ---------------------------------------------------------------------------
# @tool shims — what Strands actually advertises to the model
# ---------------------------------------------------------------------------
#
# Each shim is a thin pass-through to the real @timed-wrapped callable.
# Docstrings here are the tool *descriptions* the model sees in its
# tool-use schema, so they're short, imperative, and focused on what the
# tool does (not how). The shims' parameter annotations drive the schema
# Strands generates, so they stay aligned with the real callables'
# signatures.


@tool
def exif_check_tool(image_bytes_b64: str, request_id: str) -> Dict[str, Any]:
    """Read EXIF metadata from a base64-encoded image.

    Returns ``has_exif``, ``make``, ``model``, ``gps_present``,
    ``datetime_original``, ``age_days``, and ``is_recent_exif``. A
    ``True`` ``is_recent_exif`` is a strong natural-image signal.
    """
    return _exif_check_impl(image_bytes_b64, request_id=request_id)


@tool
def nova_pro_vision_tool(image_bytes_b64: str, request_id: str) -> Dict[str, Any]:
    """Ask Amazon Nova Pro whether an image is AI-generated.

    Returns a ``probability_score`` in ``[0, 1]``, a short ``rationale``,
    and the ``model_id`` used. Call this first for vision analysis; only
    call claude_vision_tool if the score lands in the uncertain band.
    """
    return _nova_pro_vision_impl(image_bytes_b64, request_id=request_id)


@tool
def claude_vision_tool(image_bytes_b64: str, request_id: str) -> Dict[str, Any]:
    """Ask Claude Sonnet 4.6 whether an image is AI-generated.

    Returns a ``probability_score`` in ``[0, 1]``, a short ``rationale``,
    and the ``model_id`` used. Only call this as a second opinion when
    Nova's score is in the uncertain band ``[0.40, 0.65]``.
    """
    return _claude_vision_impl(image_bytes_b64, request_id=request_id)


@tool
def combine_evidence_tool(
    image_id: str,
    tenant_id: str,
    request_id: str,
    exif: Optional[Dict[str, Any]] = None,
    nova: Optional[Dict[str, Any]] = None,
    claude: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fold the consulted tool results into the final verdict and persist it.

    Pass each consulted signal dict verbatim (use ``null`` for tools you
    did not call). Returns ``classification``, ``probability_score``,
    ``evidence``, ``signals_consulted``, ``reasoning``, and
    ``model_ids_used`` — return this dict as the final answer.
    """
    return _combine_evidence_impl(
        image_id=image_id,
        tenant_id=tenant_id,
        request_id=request_id,
        exif=exif,
        c2pa=None,
        nova=nova,
        claude=claude,
    )


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------


def build_agent() -> Agent:
    """Construct the ``Detection_Agent`` Strands agent.

    The returned :class:`~strands.Agent` is fully configured but has not
    yet talked to Bedrock — boto3 lazy-inits its client on first
    ``agent(...)`` invocation. That makes this function safe to call in
    unit tests without network access.
    """
    model = BedrockModel(
        region_name=BEDROCK_REGION,
        model_id=DETECTION_MODEL_ID,
        max_tokens=MAX_REASONING_TOKENS,
        temperature=0.1,
    )
    return Agent(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        tools=[
            exif_check_tool,
            nova_pro_vision_tool,
            claude_vision_tool,
            combine_evidence_tool,
        ],
        name="DetectionAgent",
        description="Classifies images as AI_GENERATED, NATURAL, or UNCERTAIN.",
    )


__all__ = [
    "DETECTION_MODEL_ID",
    "BEDROCK_REGION",
    "MAX_REASONING_TOKENS",
    "SYSTEM_PROMPT",
    "exif_check_tool",
    "nova_pro_vision_tool",
    "claude_vision_tool",
    "combine_evidence_tool",
    "build_agent",
]
