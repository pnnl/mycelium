"""Test contract: the three primitives in opal.agentic_analysis.analysis_capture behave
correctly in isolation. is_analysis_tool answers whether a given tool name
is in the auto-capture eligibility set; build_analysis_metadata produces
the right shape per analysis tool; find_duplicate returns an existing
entry_id when the same analysis has already run with the same inputs, and
None otherwise (including when the prior entry is stale).

How: call each primitive directly with hand-built inputs and assert on the
returned value. find_duplicate is exercised against a FakeStore that mimics
the slice of KnowledgeStore the primitive reads.

Out of scope: the wrap_for_session integration that actually invokes these
primitives during a real tool call — that path is exercised by end-to-end
sprint runs, not by this file.
"""

import json

import pytest
pytestmark = pytest.mark.gate


from opal.agentic_analysis.analysis_capture import (
    build_analysis_metadata,
    build_analysis_summary,
    find_duplicate,
    is_analysis_tool,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeEntry:
    def __init__(self, entry_id, metadata=None, stale=False):
        self.entry_id = entry_id
        self.entry_type = "observation"
        self.metadata = metadata or {}
        self.stale = stale


class FakeStore:
    def __init__(self, entries=None):
        self._entries = entries or []
        self.written = []

    def read_entries(self, **kwargs):
        et = kwargs.get("entry_type")
        if et:
            return [e for e in self._entries if e.entry_type == et]
        return self._entries

    def write_entry(self, **kwargs):
        self.written.append(kwargs)
        return f"entry-{len(self.written):03d}"


# ---------------------------------------------------------------------------
# is_analysis_tool
# ---------------------------------------------------------------------------

def test_analysis_tools():
    assert is_analysis_tool("analyze_differential")
    assert is_analysis_tool("analyze_pca")
    assert not is_analysis_tool("store_write")
    assert not is_analysis_tool("ingest_file")


# ---------------------------------------------------------------------------
# build_analysis_metadata
# ---------------------------------------------------------------------------

def test_differential_metadata():
    meta = build_analysis_metadata("analyze_differential", {
        "file_path": "/data/proteomics.csv",
        "condition_a": "Oscillation",
        "condition_b": "Control",
    })
    assert meta["analysis_type"] == "differential_abundance"
    assert meta["input_params"]["condition_a"] == "Oscillation"
    assert meta["auto_captured"] is True
    assert "/data/proteomics.csv" in meta["dataset_refs"]


def test_pca_metadata():
    meta = build_analysis_metadata("analyze_pca", {
        "file_path": "/data/prot.csv",
        "n_components": 3,
    })
    assert meta["analysis_type"] == "pca"
    assert meta["input_params"]["n_components"] == 3


def test_correlation_metadata():
    meta = build_analysis_metadata("analyze_correlation", {
        "file_a": "/data/prot.csv",
        "file_b": "/data/lip.csv",
        "sample_links_file": "/data/links.csv",
    })
    assert meta["analysis_type"] == "cross_omics_correlation"
    assert sorted(meta["dataset_refs"]) == ["/data/links.csv", "/data/lip.csv", "/data/prot.csv"]


def test_unknown_tool_returns_empty():
    assert build_analysis_metadata("store_write", {"content": "x"}) == {}


def test_differential_result_becomes_contextual_text():
    """Summarize feature counts and leading effects instead of persisting raw numbers."""
    result = json.dumps([
        {"feature": "GND1", "log2_fold_change": 2.1, "significant_005": True},
        {"feature": "RPE1", "log2_fold_change": -1.2, "significant_005": False},
    ])

    summary = build_analysis_summary(
        "analyze_differential",
        {"condition_a": "zwf", "condition_b": "WT"},
        result,
    )

    assert "1 marked significant" in summary
    assert "GND1 +2.1" in summary
    assert "zwf versus WT" in summary


def test_unparseable_analysis_result_is_not_claimed_as_semantic():
    """Return no summary when a payload cannot support a scientific conclusion."""
    assert build_analysis_summary("analyze_pca", {}, "not-json") is None


# ---------------------------------------------------------------------------
# find_duplicate
# ---------------------------------------------------------------------------

def test_find_duplicate_match():
    entry = FakeEntry("entry-001", metadata={
        "analysis_type": "pca",
        "input_params": {"file_path": "/data/prot.csv", "n_components": 2},
    })
    store = FakeStore([entry])
    result = find_duplicate(store, {
        "analysis_type": "pca",
        "input_params": {"file_path": "/data/prot.csv", "n_components": 2},
    })
    assert result == "entry-001"


def test_find_duplicate_no_match():
    entry = FakeEntry("entry-001", metadata={
        "analysis_type": "pca",
        "input_params": {"file_path": "/data/prot.csv", "n_components": 2},
    })
    store = FakeStore([entry])
    result = find_duplicate(store, {
        "analysis_type": "pca",
        "input_params": {"file_path": "/data/OTHER.csv", "n_components": 2},
    })
    assert result is None


def test_find_duplicate_ignores_stale():
    entry = FakeEntry("entry-001", metadata={
        "analysis_type": "pca",
        "input_params": {"file_path": "/data/prot.csv"},
    }, stale=True)
    store = FakeStore([entry])
    result = find_duplicate(store, {
        "analysis_type": "pca",
        "input_params": {"file_path": "/data/prot.csv"},
    })
    assert result is None

