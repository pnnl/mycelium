"""Test contract: structured finding search filters and orders stored records.

How: seed findings and verify substring filtering, descending recency, and
stale exclusion.
Out of scope: semantic relevance ranking, which belongs to the calling client.
"""

from __future__ import annotations

import json

import pytest

from opal.knowledge_store import KnowledgeStore
from opal.tool_executors import build_tool_executors


CANDIDATES = [
    {"label": "match1", "content": "Oscillation 48hr finding A"},
    {"label": "match2", "content": "Oscillation 48hr finding B"},
    {"label": "match3", "content": "Oscillation 48hr finding C"},
    {"label": "weaker1", "content": "Low_nitrogen 24hr proteomics differential"},
    {"label": "weaker2", "content": "PCA across all conditions, off-topic"},
]


def _seed(tmp_path):
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    label_to_id: dict[str, str] = {}
    for cand in CANDIDATES:
        eid = store.write_entry(
            entry_type="finding",
            content=cand["content"],
            source_user="jeff",
        )
        label_to_id[cand["label"]] = eid
    return store, label_to_id


def _search(store, **kwargs) -> list[dict]:
    """Call search_findings via the tool-executor closure."""
    executors = build_tool_executors(store, data_dir=None, schema_dir=None)
    raw = executors["search_findings"](**kwargs)
    return json.loads(raw)


@pytest.mark.gate
def test_substring_filter_excludes_off_topic(tmp_path):
    """`contains` filter must include only entries whose tldr+content
    contains the needle (case-insensitive)."""
    store, label_to_id = _seed(tmp_path)
    rows = _search(store, contains="Oscillation 48hr")

    returned = {r["entry_id"] for r in rows}
    expected = {label_to_id["match1"], label_to_id["match2"], label_to_id["match3"]}
    assert returned == expected


@pytest.mark.gate
def test_recency_ordering_is_descending(tmp_path):
    """Returned candidates are sorted by timestamp DESC (most recent first)."""
    store, label_to_id = _seed(tmp_path)
    rows = _search(store, contains="")  # all candidates
    timestamps = [r["timestamp"] for r in rows]
    assert timestamps == sorted(timestamps, reverse=True)


@pytest.mark.gate
def test_stale_entries_excluded(tmp_path):
    """Stale entries do not appear in results."""
    store, label_to_id = _seed(tmp_path)
    store.flag_stale(label_to_id["match1"], "data revised", label_to_id["match1"])
    rows = _search(store, contains="Oscillation 48hr")
    returned = {r["entry_id"] for r in rows}
    assert label_to_id["match1"] not in returned
