"""Unit tests for ``src.agent.cache`` (Req 15 support helpers).

Covers five cases from Task 10b's test checklist:

a. ``compute_content_hash`` is stable across calls.
b. The GSI Query returns a freshly-written row.
c. The GSI Query skips rows older than the 24 h cutoff.
d. Different tenants never see each other's rows.
e. Lookup returns ``None`` when the GSI has no matching rows.

Validates: Requirements 15.1, 15.2, 15.6, 15.8

Mocking strategy: ``DetectionCacheLookup`` constructs its Table handle
via ``boto3.resource("dynamodb").Table(...)``. We patch ``boto3.resource``
on the ``src.agent.cache`` module with a ``MagicMock`` so the helper
never touches a real (or moto-backed) table. The in-memory fake mirrors
the slice of the boto3 API the helper actually exercises: ``query(...)``
with ``IndexName``, ``KeyConditionExpression``, ``ScanIndexForward``,
and ``Limit``.
"""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest
from boto3.dynamodb.conditions import ConditionBase

from src.agent.cache import (
    CACHE_GSI_NAME,
    CACHE_TTL_HOURS,
    DetectionCacheLookup,
    compute_content_hash,
    content_hash_pk,
)

# Pull the real submodule so we can monkeypatch its ``boto3`` import.
cache_module = importlib.import_module("src.agent.cache")


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _FakeTable:
    """In-memory stand-in for a DynamoDB Table resource.

    Holds a list of rows and a list of secondary-index configs; the
    ``query`` method walks the matching secondary index and applies a
    Python-side interpretation of the boto3 KeyConditionExpression.
    """

    def __init__(self, rows: List[Dict[str, Any]]) -> None:
        self.rows = rows
        self.query_calls: List[Dict[str, Any]] = []

    def query(
        self,
        *,
        IndexName: str,  # noqa: N803 (boto3 shape)
        KeyConditionExpression: ConditionBase,  # noqa: N803
        ScanIndexForward: bool,  # noqa: N803
        Limit: int,  # noqa: N803
    ) -> Dict[str, Any]:
        # Record the call for assertions.
        self.query_calls.append(
            {
                "IndexName": IndexName,
                "KeyConditionExpression": KeyConditionExpression,
                "ScanIndexForward": ScanIndexForward,
                "Limit": Limit,
            }
        )

        # Pull the expected values out of the boto3 expression object.
        # The cache helper builds:
        #   Key("content_hash_pk").eq(pk) & Key("detection_timestamp").gte(cutoff)
        # which boto3 models as an ``And`` node with two child condition
        # nodes. We reach into the documented private attributes — the
        # alternative would be running the expression through boto3's
        # serializer, which is far more brittle.
        expression = KeyConditionExpression.get_expression()
        assert expression["operator"] == "AND"
        left, right = expression["values"]

        def _extract(cond: Any) -> tuple[str, str, str]:
            # ``cond`` is a boto3 Condition object. Its expression dict
            # has an ``operator`` and a ``values`` tuple of
            # (Key(name), comparand).
            expr = cond.get_expression()
            op = expr["operator"]
            attr_name = expr["values"][0].name
            comparand = expr["values"][1]
            return attr_name, op, comparand

        left_name, left_op, left_val = _extract(left)
        right_name, right_op, right_val = _extract(right)

        # Expect a partition-key "=" on ``content_hash_pk`` and a
        # sort-key ">=" on ``detection_timestamp``.
        conditions = {left_name: (left_op, left_val), right_name: (right_op, right_val)}
        assert "content_hash_pk" in conditions
        assert "detection_timestamp" in conditions
        pk_op, pk_val = conditions["content_hash_pk"]
        ts_op, ts_val = conditions["detection_timestamp"]
        assert pk_op == "="
        assert ts_op == ">="

        matches = [
            r
            for r in self.rows
            if r.get("content_hash_pk") == pk_val
            and r.get("detection_timestamp", "") >= ts_val
        ]
        # Sort so "newest first" behaves like DynamoDB with ScanIndexForward=False.
        matches.sort(key=lambda r: r.get("detection_timestamp", ""), reverse=not ScanIndexForward)
        return {"Items": matches[:Limit]}


@pytest.fixture
def fake_table_and_rows(monkeypatch: pytest.MonkeyPatch):
    """Factory fixture: returns (rows_list, install) where ``install``
    swaps ``boto3.resource`` for a fake that hands out a ``_FakeTable``
    backed by ``rows_list``.
    """
    rows: List[Dict[str, Any]] = []
    table = _FakeTable(rows)

    def _install() -> _FakeTable:
        fake_resource = MagicMock()
        fake_resource.Table.return_value = table
        monkeypatch.setattr(
            cache_module.boto3, "resource", MagicMock(return_value=fake_resource)
        )
        return table

    return rows, _install


def _iso(dt: datetime) -> str:
    """Match the combiner's serialisation: no microseconds, Z suffix."""
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# (a) Hash is stable across calls
# ---------------------------------------------------------------------------


def test_compute_content_hash_is_stable_and_distinct() -> None:
    """Req 15.1 — same bytes → same hash; different bytes → different hash."""
    data = b"\x89PNG\r\n\x1a\n" + b"exactly-the-same" * 50
    assert compute_content_hash(data) == compute_content_hash(data)
    assert compute_content_hash(data) != compute_content_hash(data + b"!")
    # And the result is a 64-char hex string (SHA-256 hex digest length).
    h = compute_content_hash(data)
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


# ---------------------------------------------------------------------------
# (b) GSI query returns a recent row
# ---------------------------------------------------------------------------


def test_lookup_returns_recent_row(fake_table_and_rows) -> None:
    """Req 15.2, 15.3 — a 1-hour-old row is inside the 24 h window."""
    rows, install = fake_table_and_rows
    table = install()

    now = datetime(2025, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    fresh_ts = _iso(now - timedelta(hours=1))

    hash_ = "a" * 64
    rows.append(
        {
            "content_hash_pk": content_hash_pk("tenant-a", hash_),
            "detection_timestamp": fresh_ts,
            "classification": "NATURAL",
            "probability_score": 0.05,
            "evidence": ["some bullet"],
            "signals_consulted": [],
            "reasoning": "EXIF.",
            "model_ids_used": [],
        }
    )

    got = DetectionCacheLookup().lookup("tenant-a", hash_, now=now)
    assert got is not None
    assert got["classification"] == "NATURAL"

    # And the query call was shaped correctly.
    assert len(table.query_calls) == 1
    call = table.query_calls[0]
    assert call["IndexName"] == CACHE_GSI_NAME
    assert call["ScanIndexForward"] is False
    assert call["Limit"] == 1


# ---------------------------------------------------------------------------
# (c) Expired rows are skipped
# ---------------------------------------------------------------------------


def test_lookup_skips_expired_row(fake_table_and_rows) -> None:
    """Req 15.2 — rows older than ``CACHE_TTL_HOURS`` are not returned."""
    rows, install = fake_table_and_rows
    install()

    now = datetime(2025, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    # 25 h old — juuust outside the window.
    old_ts = _iso(now - timedelta(hours=CACHE_TTL_HOURS + 1))

    hash_ = "b" * 64
    rows.append(
        {
            "content_hash_pk": content_hash_pk("tenant-a", hash_),
            "detection_timestamp": old_ts,
            "classification": "AI_GENERATED",
            "probability_score": 0.9,
            "evidence": [],
            "signals_consulted": [],
        }
    )

    got = DetectionCacheLookup().lookup("tenant-a", hash_, now=now)
    assert got is None


# ---------------------------------------------------------------------------
# (d) Tenants are isolated
# ---------------------------------------------------------------------------


def test_lookup_is_scoped_by_tenant(fake_table_and_rows) -> None:
    """Req 15.6 — one tenant's rows are invisible to another tenant."""
    rows, install = fake_table_and_rows
    install()

    now = datetime(2025, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    fresh_ts = _iso(now - timedelta(minutes=30))

    hash_ = "c" * 64
    rows.append(
        {
            "content_hash_pk": content_hash_pk("tenant-a", hash_),
            "detection_timestamp": fresh_ts,
            "classification": "NATURAL",
            "probability_score": 0.05,
        }
    )

    # Tenant A sees its own row.
    assert DetectionCacheLookup().lookup("tenant-a", hash_, now=now) is not None
    # Tenant B sees nothing for the same hash.
    assert DetectionCacheLookup().lookup("tenant-b", hash_, now=now) is None


# ---------------------------------------------------------------------------
# (e) No rows → None
# ---------------------------------------------------------------------------


def test_lookup_returns_none_on_empty_index(fake_table_and_rows) -> None:
    """Empty GSI → ``None`` (no exception)."""
    rows, install = fake_table_and_rows
    install()

    now = datetime(2025, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    assert DetectionCacheLookup().lookup("tenant-a", "d" * 64, now=now) is None
    # And rows stays untouched, for good measure.
    assert rows == []


# ---------------------------------------------------------------------------
# Defensive: any exception → None (never break the caller)
# ---------------------------------------------------------------------------


def test_lookup_swallows_ddb_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cache failures must never break a detect call — log WARN, return None."""

    class _BrokenTable:
        def query(self, **_kw: Any) -> Dict[str, Any]:
            raise RuntimeError("simulated DDB outage")

    fake_resource = MagicMock()
    fake_resource.Table.return_value = _BrokenTable()
    monkeypatch.setattr(
        cache_module.boto3, "resource", MagicMock(return_value=fake_resource)
    )

    assert DetectionCacheLookup().lookup("t", "e" * 64) is None
