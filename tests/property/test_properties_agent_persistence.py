"""Property-based test for the Combiner_Tool's DynamoDB persistence.

Feature: agentic-image-detection
Property 3: combine_evidence writes exactly one Evidence_Record with a
non-null ``evidence`` array (Req 12.3).

We don't run moto here — ``combine_evidence`` uses a local
``boto3.resource("dynamodb")`` call rather than routing through
``AWSClientsFactory``, so the simplest hermetic check is a MagicMock
spy on ``put_item``. That lets us assert the exact call count (Req 8.1
+ 12.3 both pin "exactly one row per request") across arbitrary tool
outcomes without fighting table fixtures.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest
from hypothesis import HealthCheck, given, settings

from src.agent.tools.combine_evidence import combine_evidence
from tests.property._agent_helpers import (
    any_c2pa,
    any_claude,
    any_exif,
    any_nova,
)

ce_module = importlib.import_module("src.agent.tools.combine_evidence")


class TestProperty3_ExactlyOneEvidenceRecord:
    """Exactly one Evidence_Record written per request, with a list
    ``evidence`` payload.

    Validates: Requirements 12.3
    """

    # Feature: agentic-image-detection, Property 3: combine_evidence writes exactly one Evidence_Record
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
    def test_exactly_one_put_item_with_evidence_list(
        self,
        monkeypatch: pytest.MonkeyPatch,
        exif: Any,
        c2pa: Any,
        nova: Any,
        claude: Any,
    ) -> None:
        """For any combination of tool outcomes ``combine_evidence``
        writes exactly one row whose ``evidence`` attribute is a
        non-null list.
        """
        # Per-example spy; a shared fixture would let counts leak
        # between Hypothesis iterations.
        spy_items: List[Dict[str, Any]] = []
        fake_table = MagicMock()
        fake_table.put_item = MagicMock(
            side_effect=lambda *, Item: spy_items.append(Item)
        )
        fake_resource = MagicMock()
        fake_resource.Table.return_value = fake_table
        monkeypatch.setattr(
            ce_module.boto3, "resource", MagicMock(return_value=fake_resource)
        )
        monkeypatch.setattr(ce_module.time, "sleep", lambda _s: None)

        combine_evidence(
            image_id="p3",
            tenant_id="t",
            request_id="r",
            exif=exif,
            c2pa=c2pa,
            nova=nova,
            claude=claude,
        )

        # Exactly one row written. The "at most two retries" rule
        # (Req 8.5) is a retry budget — on the happy path there's
        # always a single successful write.
        assert len(spy_items) == 1
        item = spy_items[0]
        # The ``evidence`` attribute exists and is a list. It's
        # populated with at least the summary bullet from
        # ``_decide()``, so it's never an empty or missing list either.
        assert "evidence" in item
        assert isinstance(item["evidence"], list)
        assert len(item["evidence"]) >= 1
