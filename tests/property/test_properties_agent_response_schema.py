"""Property-based tests for the agent's response-shape invariants.

Feature: agentic-image-detection
Property 4: ``layer2_result.probability_score`` is a float in [0, 1] (Req 12.4)
Property 5: every MCP tool return value is JSON-serialisable and
            conforms to its schema                                    (Req 12.5)

Property 4 drives the combiner end-to-end and inspects its final
return value. Property 5 runs each of the five MCP tools against
generated inputs (with Bedrock / DynamoDB / the C2PA verifier stubbed
out) and verifies the output dict both survives ``json.dumps`` and
``jsonschema.validate`` against ``src.agent.tools._schema.SCHEMA_FOR``.

We split Property 5 into one test per tool so failures localise
cleanly — if Claude breaks Property 5, we want its own test class to
say so. 30 examples per tool is plenty for a schema-conformance sweep:
the shape variation is bounded (success dict OR error dict) and the
strategies intentionally push values that exercise both branches.
"""

from __future__ import annotations

import importlib
import json
from typing import Any
from unittest.mock import MagicMock

import jsonschema
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.agent.tools import (
    claude_vision,
    combine_evidence,
    exif_check,
    nova_pro_vision,
)
from src.agent.tools._schema import SCHEMA_FOR
from src.agent.tools.combine_evidence import combine_evidence as ce
from src.provenance import ProvenanceVerificationResult
from tests.property._agent_helpers import (
    MINIMAL_PNG_B64,
    any_c2pa,
    any_claude,
    any_exif,
    any_nova,
)

# Pull the live submodule so per-test monkeypatches can reach the
# module-level ``boto3`` / ``time`` attributes.
ce_module = importlib.import_module("src.agent.tools.combine_evidence")


# ---------------------------------------------------------------------------
# Property 4
# ---------------------------------------------------------------------------


class TestProperty4_ProbabilityInUnitInterval:
    """combine_evidence's final ``probability_score`` is a float in [0, 1].

    Validates: Requirements 12.4

    The combiner is the single source of truth for
    ``layer2_result.probability_score`` (the agent's pipeline wrapper
    plumbs the combiner's return straight through — see
    ``src/agent/pipeline.py``). If the invariant holds here it holds at
    the public API surface too.
    """

    # Feature: agentic-image-detection, Property 4: probability_score is a float in [0, 1]
    @given(
        exif=any_exif(),
        c2pa=any_c2pa(),
        nova=any_nova(),
        claude=any_claude(),
    )
    @settings(
        max_examples=15,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_probability_score_in_unit_interval(
        self,
        monkeypatch: pytest.MonkeyPatch,
        exif: Any,
        c2pa: Any,
        nova: Any,
        claude: Any,
    ) -> None:
        """For any mix of tool outcomes the combiner's final probability
        is a Python ``float`` in [0.0, 1.0]."""
        fake_resource = MagicMock()
        fake_resource.Table.return_value.put_item = MagicMock()
        monkeypatch.setattr(
            ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
        )
        monkeypatch.setattr(ce_module.time, "sleep", lambda _s: None)

        result = ce(
            image_id="p4",
            tenant_id="t",
            request_id="r",
            exif=exif,
            c2pa=c2pa,
            nova=nova,
            claude=claude,
        )

        # If the combiner itself errored (e.g. a DynamoDB surprise),
        # ``@timed`` converts the exception into an error-shaped dict
        # with no ``probability_score`` field — that's the error-branch
        # contract covered by Property 5 schema conformance, not the
        # probability invariant. Skip those examples here.
        if "error_code" in result:
            return

        prob = result["probability_score"]
        assert isinstance(prob, float)
        assert 0.0 <= prob <= 1.0


# ---------------------------------------------------------------------------
# Property 5
# ---------------------------------------------------------------------------


# Strategy for payloads that mix a genuinely-valid PNG with arbitrary
# text. The valid PNG exercises the tool's happy path; the random text
# exercises the "bad base64" / "unreadable image" safe-default path.
# Property 5 asserts both branches are schema-conformant.
_PAYLOAD = st.one_of(
    st.just(MINIMAL_PNG_B64),
    st.text(max_size=100),
)


class TestProperty5_ToolReturnsJsonAndSchemaConformant:
    """Every MCP tool return value is JSON-serialisable and validates
    against ``SCHEMA_FOR[tool_name]``.

    Validates: Requirements 12.5

    We run 30 examples per tool rather than 100 because there are five
    tests in this class (150 total invocations) and the shape variation
    is bounded — schema conformance is a structural property, not a
    numeric-edge-case property. More examples don't meaningfully
    increase coverage here, and would slow the suite without catching
    additional bugs.
    """

    # ------------------------------------------------------------------
    # exif_check
    # ------------------------------------------------------------------

    # Feature: agentic-image-detection, Property 5: every MCP tool return is JSON-serialisable and schema-conformant
    @given(payload=_PAYLOAD)
    @settings(
        max_examples=30,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_exif_check_schema_conformant(self, payload: str) -> None:
        result = exif_check(payload, request_id="p5-exif")
        # ``json.dumps`` with the default encoder proves Req 9.1 —
        # JSON-native types only, no custom encoder.
        json.dumps(result)
        jsonschema.validate(result, SCHEMA_FOR["exif_check"])

    # ------------------------------------------------------------------
    # c2pa_check — REMOVED in May 2026 (see src/agent/inline_orchestrator)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # nova_pro_vision
    # ------------------------------------------------------------------

    # Feature: agentic-image-detection, Property 5: every MCP tool return is JSON-serialisable and schema-conformant
    @given(
        # Deliberately include out-of-range probs so the tool's
        # _clamp_probability path is exercised.
        prob=st.floats(
            min_value=-1.0,
            max_value=2.0,
            allow_nan=False,
            allow_infinity=False,
        ),
    )
    @settings(
        max_examples=30,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_nova_pro_vision_schema_conformant(
        self,
        monkeypatch: pytest.MonkeyPatch,
        prob: float,
    ) -> None:
        # Import the submodule (not the re-exported callable from
        # ``src.agent.tools.__init__``) so monkeypatch can reach the
        # module-level ``boto3`` attribute.
        npv = importlib.import_module("src.agent.tools.nova_pro_vision")

        # Build a Nova-shaped fake response body wrapping a forensic
        # JSON payload with our generated probability.
        body_stream = MagicMock()
        body_stream.read.return_value = json.dumps(
            {
                "output": {
                    "message": {
                        "content": [
                            {
                                "text": json.dumps(
                                    {
                                        "verdict": "UNCERTAIN",
                                        "ai_probability": prob,
                                        "evidence": [],
                                        "reasoning": "test",
                                    }
                                )
                            }
                        ]
                    }
                }
            }
        ).encode()
        fake_client = MagicMock()
        fake_client.invoke_model = MagicMock(return_value={"body": body_stream})
        monkeypatch.setattr(
            npv.boto3, "client", MagicMock(return_value=fake_client)
        )

        result = nova_pro_vision(MINIMAL_PNG_B64, request_id="p5-nova")
        json.dumps(result)
        jsonschema.validate(result, SCHEMA_FOR["nova_pro_vision"])

    # ------------------------------------------------------------------
    # claude_vision
    # ------------------------------------------------------------------

    # Feature: agentic-image-detection, Property 5: every MCP tool return is JSON-serialisable and schema-conformant
    @given(
        prob=st.floats(
            min_value=-1.0,
            max_value=2.0,
            allow_nan=False,
            allow_infinity=False,
        ),
    )
    @settings(
        max_examples=30,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_claude_vision_schema_conformant(
        self,
        monkeypatch: pytest.MonkeyPatch,
        prob: float,
    ) -> None:
        # Same import trick as Nova — pull the submodule so
        # monkeypatch can reach the module-level ``boto3`` attribute.
        cv = importlib.import_module("src.agent.tools.claude_vision")

        # Claude's envelope is content[0].text (no ``output.message``
        # wrapper like Nova).
        body_stream = MagicMock()
        body_stream.read.return_value = json.dumps(
            {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "verdict": "UNCERTAIN",
                                "ai_probability": prob,
                                "evidence": [],
                                "reasoning": "test",
                            }
                        ),
                    }
                ]
            }
        ).encode()
        fake_client = MagicMock()
        fake_client.invoke_model = MagicMock(return_value={"body": body_stream})
        monkeypatch.setattr(
            cv.boto3, "client", MagicMock(return_value=fake_client)
        )

        result = claude_vision(MINIMAL_PNG_B64, request_id="p5-claude")
        json.dumps(result)
        jsonschema.validate(result, SCHEMA_FOR["claude_vision"])

    # ------------------------------------------------------------------
    # combine_evidence
    # ------------------------------------------------------------------

    # Feature: agentic-image-detection, Property 5: every MCP tool return is JSON-serialisable and schema-conformant
    @given(
        exif=any_exif(),
        c2pa=any_c2pa(),
        nova=any_nova(),
        claude=any_claude(),
    )
    @settings(
        max_examples=30,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_combine_evidence_schema_conformant(
        self,
        monkeypatch: pytest.MonkeyPatch,
        exif: Any,
        c2pa: Any,
        nova: Any,
        claude: Any,
    ) -> None:
        fake_resource = MagicMock()
        fake_resource.Table.return_value.put_item = MagicMock()
        monkeypatch.setattr(
            ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
        )
        monkeypatch.setattr(ce_module.time, "sleep", lambda _s: None)

        result = ce(
            image_id="p5",
            tenant_id="t",
            request_id="r",
            exif=exif,
            c2pa=c2pa,
            nova=nova,
            claude=claude,
        )
        json.dumps(result)
        jsonschema.validate(result, SCHEMA_FOR["combine_evidence"])
