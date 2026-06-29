"""Unit tests for ``src.agent.detection_agent``.

Covers Requirements 3.2, 3.5, 4.1, 5.1, 6.1, 7.1, 8.1 — the Strands
agent's wiring: the decision-tree system prompt, the five registered
tools, and the reasoning model id / region / temperature on the
underlying :class:`~strands.models.BedrockModel`.

These tests deliberately do NOT call ``agent(...)`` — construction of an
``Agent`` plus ``BedrockModel`` is local and synchronous, and boto3
lazy-inits its Bedrock client on first invocation. So ``build_agent()``
is safe to run offline.
"""

from __future__ import annotations

import pytest

from src.agent import detection_agent
from src.agent.detection_agent import (
    BEDROCK_REGION,
    DETECTION_MODEL_ID,
    MAX_REASONING_TOKENS,
    SYSTEM_PROMPT,
    build_agent,
)


# ---------------------------------------------------------------------------
# SYSTEM_PROMPT — decision tree + invariants
# ---------------------------------------------------------------------------


class TestSystemPrompt:
    """Assert the prompt encodes the decision tree the design mandates.

    We don't do a byte-for-byte comparison against ``design.md`` because
    (a) that would make every copy-edit to the prompt a two-file change
    and (b) the substantive contract is "the model receives these
    rules", not "the prompt is the exact string in the markdown". So we
    assert the key phrases are present. If any of these drops out, the
    agent stops behaving per design.
    """

    @pytest.mark.parametrize(
        "phrase",
        [
            # Step 1: EXIF first, and the recent-EXIF → NATURAL rule.
            "exif_check first",
            "is_recent_exif=true",
            # Step 2/3: Vision models and uncertain band.
            "nova_pro_vision",
            "claude_vision",
            # Step 4: combine_evidence is mandatory and singular.
            "combine_evidence exactly once",
            # Anti-loop / anti-hallucination rules.
            "Never call a vision tool more than once",
            "Never invent evidence",
            # Error handling contract (Req 9.3 surface for the agent).
            "error dict",
            # Classifications the agent is allowed to emit.
            "AI_GENERATED",
            "NATURAL",
            "UNCERTAIN",
        ],
    )
    def test_prompt_contains_decision_tree_phrase(self, phrase: str) -> None:
        assert phrase in SYSTEM_PROMPT, (
            f"SYSTEM_PROMPT is missing required phrase: {phrase!r}"
        )

    def test_prompt_ends_with_verbatim_return_rule(self) -> None:
        # Req 8.1: the agent returns whatever combine_evidence returns.
        # Keeping this as its own assertion makes a regression obvious.
        assert "Return whatever combine_evidence returns, verbatim" in SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# build_agent — tools, model, and config
# ---------------------------------------------------------------------------


class TestBuildAgent:
    """Assert the Strands Agent is wired with the right tools + model."""

    def test_registers_exactly_four_tools(self) -> None:
        agent = build_agent()

        # ``tool_names`` is a list[str] in strands 1.37; we freeze the
        # expected set here so accidental drops or renames fail loudly.
        # C2PA was removed in May 2026 — see src/agent/inline_orchestrator.
        expected = {
            "exif_check_tool",
            "nova_pro_vision_tool",
            "claude_vision_tool",
            "combine_evidence_tool",
        }
        assert set(agent.tool_names) == expected
        assert len(agent.tool_names) == 4

    def test_model_id_matches_detection_constant(self) -> None:
        agent = build_agent()
        assert agent.model.config["model_id"] == DETECTION_MODEL_ID
        # Sanity: the constant itself is the cross-region inference profile
        # pinned by Req 3.2.
        assert DETECTION_MODEL_ID == "eu.anthropic.claude-sonnet-4-6"

    def test_max_tokens_matches_reasoning_budget(self) -> None:
        agent = build_agent()
        assert agent.model.config["max_tokens"] == MAX_REASONING_TOKENS
        assert MAX_REASONING_TOKENS == 2048

    def test_temperature_is_low_for_deterministic_reasoning(self) -> None:
        agent = build_agent()
        # 0.1 matches the vision tools' inference config so the whole
        # pipeline is uniformly low-temperature.
        assert agent.model.config.get("temperature") == pytest.approx(0.1)

    def test_model_region_is_eu_west_1(self) -> None:
        # Region lives on the underlying boto3 client rather than on
        # ``model.config``; assert via the module-level constant and a
        # light-touch check that the constant flows into build_agent().
        assert BEDROCK_REGION == "eu-west-1"
        # Regenerating a model with the constant tightens the link.
        agent = build_agent()
        # ``agent.model`` is a BedrockModel; its boto client carries the
        # region we configured.
        client = agent.model.client  # type: ignore[attr-defined]
        assert client.meta.region_name == BEDROCK_REGION

    def test_agent_has_name_and_description(self) -> None:
        agent = build_agent()
        assert agent.name == "DetectionAgent"
        assert "AI_GENERATED" in (agent.description or "")

    def test_agent_system_prompt_is_the_module_constant(self) -> None:
        # Confirms the prompt actually reaches the Agent — otherwise the
        # phrase-coverage tests above wouldn't mean anything at runtime.
        agent = build_agent()
        assert agent.system_prompt == SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Tool shims — quick smoke that the @tool decoration succeeded
# ---------------------------------------------------------------------------


class TestToolShims:
    """Minimal assertion that the five shims are @tool-decorated.

    Strands turns ``@tool`` functions into ``DecoratedFunctionTool``
    instances exposing ``tool_name``. That's how the Agent registers
    them under the expected names.
    """

    @pytest.mark.parametrize(
        "shim, expected_name",
        [
            (detection_agent.exif_check_tool, "exif_check_tool"),
            (detection_agent.nova_pro_vision_tool, "nova_pro_vision_tool"),
            (detection_agent.claude_vision_tool, "claude_vision_tool"),
            (detection_agent.combine_evidence_tool, "combine_evidence_tool"),
        ],
    )
    def test_shim_is_decorated_with_strands_tool(self, shim, expected_name: str) -> None:
        assert hasattr(shim, "tool_name"), (
            f"{expected_name} is not @tool-decorated "
            "(missing tool_name attribute)"
        )
        assert shim.tool_name == expected_name
