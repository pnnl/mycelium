"""Test contract: structured finding search filters and orders stored records.

How: seed findings and verify substring filtering, descending recency, and
stale exclusion.
Out of scope: semantic relevance ranking, which belongs to the calling client.
"""

from __future__ import annotations

import json

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import build_tool_executors


CANDIDATES = [
    {"label": "match1", "content": "Oscillation 48hr finding A"},
    {"label": "match2", "content": "oscillation 48HR finding B"},
    {"label": "match3", "content": "Finding C", "tldr": "OSCILLATION 48hr summary"},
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
            metadata={"tldr": cand.get("tldr", "")},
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
    """`contains` returns each entry whose content or TLDR holds the needle
    exactly once, whatever the letter case of either, and nothing else."""
    store, label_to_id = _seed(tmp_path)
    rows = _search(store, contains="Oscillation 48hr")

    returned = sorted(r["entry_id"] for r in rows)
    expected = sorted([label_to_id["match1"], label_to_id["match2"], label_to_id["match3"]])
    assert returned == expected


@pytest.mark.gate
def test_recency_ordering_is_descending(tmp_path):
    """Every candidate comes back once, sorted by timestamp DESC, so the
    entry written last is first."""
    store, label_to_id = _seed(tmp_path)
    rows = _search(store, contains="")  # all candidates
    returned = [r["entry_id"] for r in rows]
    newest_first = [label_to_id[cand["label"]] for cand in reversed(CANDIDATES)]
    timestamps = [r["timestamp"] for r in rows]
    assert returned == newest_first
    assert timestamps == sorted(timestamps, reverse=True)


@pytest.mark.gate
def test_stale_entries_excluded(tmp_path):
    """A stale match is left out and the two current matches still appear."""
    store, label_to_id = _seed(tmp_path)
    store.flag_stale(label_to_id["match1"], "data revised", label_to_id["match1"])
    rows = _search(store, contains="Oscillation 48hr")
    returned = sorted(r["entry_id"] for r in rows)
    assert returned == sorted([label_to_id["match2"], label_to_id["match3"]])
