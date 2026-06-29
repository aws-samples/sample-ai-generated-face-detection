"""Shared Hypothesis strategies for the agentic-image-detection PBT suite.

Tasks 16, 17, and 18 all need the same building blocks:

* base64-encoded bytes that Pillow will actually parse (for Property 5's
  exif / c2pa / vision schema conformance sweep),
* strategies that build well-shaped success and error dicts for every
  MCP tool so we can drive ``combine_evidence`` across its decision
  tree without constantly re-declaring the tool schemas.

The three property-test files stay thin: they import the strategies
from here and focus on asserting invariants.

Nothing in this module touches live AWS — the tool-outcome strategies
emit ordinary ``dict`` values that match the shapes pinned by
:mod:`src.agent.tools._schema`. The three property-test files are
responsible for patching ``boto3.resource`` on the ``combine_evidence``
module when they invoke the combiner.

Deliberately *not* re-exported from ``tests/property/__init__.py``:
this module is an implementation detail of the three agent property
tests, not a stable public surface.
"""

from __future__ import annotations

import base64
from typing import Any, Dict, Optional

from hypothesis import strategies as st


# ---------------------------------------------------------------------------
# Minimal valid PNG payload
# ---------------------------------------------------------------------------

# A 1×1 fully-transparent PNG — 69 bytes of correctly-structured data
# that ``PIL.Image.open`` accepts without complaint. We need a real
# image for Property 5 because ``nova_pro_vision`` / ``claude_vision``
# sniff the format header of the decoded bytes before posting to
# Bedrock; a garbage payload would fall through to the JPEG default
# and still "work", but a genuine PNG keeps the format-detection path
# exercised in tests too.
MINIMAL_PNG_B64: str = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a"                                   # PNG signature
        "0000000d49484452000000010000000108060000001f15c489"  # IHDR
        "0000000d49444154789c626000000000000500010d0a2db4"    # IDAT (minimal)
        "0000000049454e44ae426082"                            # IEND
    )
).decode()


# ---------------------------------------------------------------------------
# Tool-outcome strategies
# ---------------------------------------------------------------------------
#
# Each helper returns a Hypothesis ``SearchStrategy[dict]`` that builds a
# well-shaped tool output. The ``any_*`` variants wrap the success
# strategy with an error-dict branch and a ``None`` branch so the
# combiner sees every reachable input shape.


def exif_success(*, is_recent_exif: Optional[bool] = None) -> st.SearchStrategy:
    """Strategy for a successful ``exif_check`` return dict.

    ``is_recent_exif`` can be forced to a specific value — Property 1
    needs a guaranteed ``True`` across every example — or left as
    ``None`` for the strategy to generate freely.
    """

    def _build(
        make: Optional[str],
        model: Optional[str],
        gps: bool,
        age: int,
        is_recent_draw: bool,
    ) -> Dict[str, Any]:
        return {
            "tool_name": "exif_check",
            "duration_ms": 50,
            "has_exif": True,
            "make": make,
            "model": model,
            "gps_present": gps,
            "datetime_original": "2025-01-01T00:00:00",
            "age_days": age,
            # Caller-forced value takes precedence; otherwise use the
            # freely-drawn boolean.
            "is_recent_exif": (
                is_recent_draw if is_recent_exif is None else is_recent_exif
            ),
        }

    return st.builds(
        _build,
        make=st.sampled_from(["Google", "Apple", "Samsung", None]),
        model=st.sampled_from(["Pixel 8", "iPhone 15", "Galaxy S24", None]),
        gps=st.booleans(),
        age=st.integers(min_value=-30, max_value=3000),
        is_recent_draw=st.booleans(),
    )


def c2pa_success(
    *,
    ai_claim: Optional[bool] = None,
    sig_valid: Optional[bool] = None,
) -> st.SearchStrategy:
    """Strategy for a successful ``c2pa_check`` return dict.

    Both ``ai_claim`` and ``sig_valid`` can be forced for tests that
    need Property-2-style ``Ai_Claim`` guarantees; otherwise they're
    generated freely.
    """

    def _build(
        has_meta: bool,
        sv_draw: bool,
        aic_draw: bool,
    ) -> Dict[str, Any]:
        return {
            "tool_name": "c2pa_check",
            "duration_ms": 120,
            "has_metadata": has_meta,
            "signature_valid": sv_draw if sig_valid is None else sig_valid,
            "ai_generated_claim": aic_draw if ai_claim is None else ai_claim,
            "confidence_level": 0.9,
            "error": None,
        }

    return st.builds(
        _build,
        has_meta=st.booleans(),
        sv_draw=st.booleans(),
        aic_draw=st.booleans(),
    )


def vision_success(tool_name: str) -> st.SearchStrategy:
    """Strategy for a successful vision-tool return dict.

    Nova and Claude share the same success schema (see
    :mod:`src.agent.tools._schema`), so one helper covers both.
    """

    def _build(prob: float) -> Dict[str, Any]:
        return {
            "tool_name": tool_name,
            "duration_ms": 3000,
            "probability_score": prob,
            "rationale": "test rationale",
            "model_id": f"eu.test.{tool_name}",
        }

    return st.builds(
        _build,
        prob=st.floats(
            min_value=0.0,
            max_value=1.0,
            allow_nan=False,
            allow_infinity=False,
        ),
    )


def tool_error(tool_name: str) -> st.SearchStrategy:
    """Strategy for the canonical tool-error dict shape (Req 9.3)."""

    def _build(code: str, msg: str) -> Dict[str, Any]:
        return {
            "tool_name": tool_name,
            "duration_ms": 100,
            "error_code": code,
            "error_message": msg,
        }

    return st.builds(
        _build,
        code=st.sampled_from(
            [
                "TOOL_TIMEOUT",
                "TOOL_EXCEPTION",
                "BEDROCK_THROTTLED",
                "IMAGE_BYTES_MISSING",
            ]
        ),
        msg=st.text(min_size=1, max_size=40),
    )


# ---------------------------------------------------------------------------
# "Any outcome" compound strategies
# ---------------------------------------------------------------------------
#
# ``combine_evidence`` accepts ``None`` (tool was skipped), a success
# dict, or an error dict for each of its four signal arguments. The
# ``any_*`` strategies below cover all three branches in one shot.


def any_exif(*, is_recent_exif: Optional[bool] = None) -> st.SearchStrategy:
    return st.one_of(
        st.none(),
        tool_error("exif_check"),
        exif_success(is_recent_exif=is_recent_exif),
    )


def any_c2pa(
    *,
    ai_claim: Optional[bool] = None,
    sig_valid: Optional[bool] = None,
) -> st.SearchStrategy:
    return st.one_of(
        st.none(),
        tool_error("c2pa_check"),
        c2pa_success(ai_claim=ai_claim, sig_valid=sig_valid),
    )


def any_nova() -> st.SearchStrategy:
    return st.one_of(
        st.none(),
        tool_error("nova_pro_vision"),
        vision_success("nova_pro_vision"),
    )


def any_claude() -> st.SearchStrategy:
    return st.one_of(
        st.none(),
        tool_error("claude_vision"),
        vision_success("claude_vision"),
    )


__all__ = [
    "MINIMAL_PNG_B64",
    "exif_success",
    "c2pa_success",
    "vision_success",
    "tool_error",
    "any_exif",
    "any_c2pa",
    "any_nova",
    "any_claude",
]
