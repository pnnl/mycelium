"""
Tests for tag_entry functionality — pure logic, no LLM.

Covers:
  - KnowledgeStore.update_entry_metadata: modifying metadata on existing entries
  - Tag config: entry_type mappings for all 5 tags
  - New entry creation per tag
  - Tagging existing entries
  - Validation: invalid tag, missing content, nonexistent entry_id
"""

import json
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gate
from pathlib import Path

from opal.knowledge.knowledge_store import KnowledgeStore


def _serve_store(monkeypatch, tmp_path):
    """Return a real store that the registered tag_entry tool writes to for any workspace ID."""
    import server

    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    workspace = SimpleNamespace(
        store=store,
        project_config=None,
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
    )
    monkeypatch.setattr(server, "workspaces", SimpleNamespace(get=lambda workspace_id: workspace))
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: None)
    return store


# ---------------------------------------------------------------------------
# KnowledgeStore.update_entry_metadata
# ---------------------------------------------------------------------------

def test_update_entry_metadata(tmp_path):
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    eid = store.write_entry(
        entry_type="observation",
        content="PCA shows clear separation",
        source_user="jeff",
    )
    store.update_entry_metadata(eid, "tags", ["share"])

    entry = store.get_entry(eid)
    assert entry.metadata["tags"] == ["share"]


def test_update_metadata_preserves_existing(tmp_path):
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    eid = store.write_entry(
        entry_type="finding",
        content="Significant proteins found",
        source_user="jeff",
        metadata={"analysis_type": "differential"},
    )
    store.update_entry_metadata(eid, "tags", ["result"])

    entry = store.get_entry(eid)
    assert entry.metadata["analysis_type"] == "differential"
    assert entry.metadata["tags"] == ["result"]


def test_update_metadata_nonexistent_raises(tmp_path):
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    with pytest.raises(KeyError, match="not found"):
        store.update_entry_metadata("nonexistent-id", "tags", ["share"])


# ---------------------------------------------------------------------------
# Tag config and new entry creation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tag,expected_type", [
    ("idea", "hypothesis"),
    ("question", "open_question"),
    ("result", "finding"),
    ("note", "observation"),
    ("share", "recommendation"),
])
def test_new_tagged_entry(monkeypatch, tmp_path, tag, expected_type):
    """Each canonical hashtag sent through the registered tool creates one entry of that tag's own type,
    with the caller's text and the caller as its author."""
    import server

    store = _serve_store(monkeypatch, tmp_path)

    result = json.loads(server.tag_entry(
        workspace_id="test", user_id="jeff", tag=f"#{tag}", content=f"Test {tag} content",
    ))

    entry = store.get_entry(result["entry_id"])
    assert store.count() == 1
    assert entry.entry_type == expected_type
    assert entry.content == f"Test {tag} content"
    assert entry.metadata["tag"] == tag
    assert entry.source_user == "jeff"


def test_new_entry_with_context(monkeypatch, tmp_path):
    """Context passed to the registered tool is kept beside the tag and does not change the entry's type or text."""
    import server

    store = _serve_store(monkeypatch, tmp_path)

    result = json.loads(server.tag_entry(
        workspace_id="test", user_id="lummy", tag="result",
        content="TAG species accumulate under Oscillation",
        context="From lipidomics differential analysis",
    ))

    entry = store.get_entry(result["entry_id"])
    assert entry.entry_type == "finding"
    assert entry.content == "TAG species accumulate under Oscillation"
    assert entry.metadata["tag"] == "result"
    assert entry.metadata.get("context") == "From lipidomics differential analysis"


def test_tag_entry_tool_stamps_new_entries_as_explicit(monkeypatch, tmp_path):
    """The MCP hashtag tool is an explicit user-tag path, so new entries
    it creates must carry capture='explicit' just like session-close
    new_statements."""
    import server

    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    workspace = SimpleNamespace(
        store=store,
        project_config=None,
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
    )
    monkeypatch.setattr(
        server,
        "workspaces",
        SimpleNamespace(get=lambda workspace_id: workspace),
    )
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: None)

    result = json.loads(server.tag_entry(
        workspace_id="test",
        user_id="jeff",
        tag="#idea",
        content="DO oscillation drives oxidative stress.",
    ))

    entry = store.get_entry(result["entry_id"])
    assert entry.metadata["tag"] == "idea"
    assert entry.metadata["capture"] == "explicit"


# ---------------------------------------------------------------------------
# Tagging existing entries
# ---------------------------------------------------------------------------

def test_tag_existing_entry(monkeypatch, tmp_path):
    """The registered tool tags an untagged record, then adds a second tag without losing the first.
    The record keeps its text and author, and no other entry is created."""
    import server

    store = _serve_store(monkeypatch, tmp_path)
    eid = store.write_entry(
        entry_type="finding",
        content="3 ceramide proteins did not recover under oscillation",
        source_user="system",
    )

    server.tag_entry(workspace_id="test", user_id="jeff", tag="result", entry_id=eid)
    server.tag_entry(workspace_id="test", user_id="jeff", tag="#share", entry_id=eid)

    entry = store.get_entry(eid)
    assert store.count() == 1
    assert sorted(entry.metadata.get("tags", [])) == ["result", "share"]
    assert entry.content == "3 ceramide proteins did not recover under oscillation"
    assert entry.source_user == "system"


def test_tag_existing_no_duplicate(monkeypatch, tmp_path):
    """Repeating a tag the record already carries, in either spelling, leaves exactly one copy of it."""
    import server

    store = _serve_store(monkeypatch, tmp_path)
    eid = store.write_entry(
        entry_type="open_question",
        content="Why does citrate drop on Day 5?",
        source_user="jeff",
        metadata={"tags": ["question"]},
    )

    server.tag_entry(workspace_id="test", user_id="jeff", tag="question", entry_id=eid)
    server.tag_entry(workspace_id="test", user_id="jeff", tag="#Question", entry_id=eid)

    entry = store.get_entry(eid)
    assert entry.metadata["tags"] == ["question"]


# ---------------------------------------------------------------------------
# Query tagged entries
# ---------------------------------------------------------------------------

def test_query_by_tag(tmp_path):
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    store.write_entry(entry_type="finding", content="result 1", source_user="jeff", metadata={"tag": "result"})
    store.write_entry(entry_type="hypothesis", content="idea 1", source_user="jeff", metadata={"tag": "idea"})
    store.write_entry(entry_type="finding", content="result 2", source_user="lummy", metadata={"tag": "result"})

    results = store.read_entries_by_metadata("tag", "result")
    assert len(results) == 2
    assert all(e.metadata["tag"] == "result" for e in results)

    ideas = store.read_entries_by_metadata("tag", "idea")
    assert len(ideas) == 1


# ---------------------------------------------------------------------------
# Canonical-vocabulary guard (issue #60)
# ---------------------------------------------------------------------------

from opal.knowledge.tag_taxonomy import CANONICAL_USER_TAGS, TAG_ENTRY_TYPE


def test_canonical_user_tags_shape():
    """The canonical tag set must be exactly the five issue-#60 values
    and the entry_type map must cover all of them. Drift here = drift
    everywhere downstream."""
    assert CANONICAL_USER_TAGS == ("idea", "question", "result", "note", "share")
    assert set(TAG_ENTRY_TYPE.keys()) == set(CANONICAL_USER_TAGS)
    assert TAG_ENTRY_TYPE == {
        "idea":     "hypothesis",
        "question": "open_question",
        "result":   "finding",
        "note":     "observation",
        "share":    "recommendation",
    }


@pytest.mark.parametrize("legacy_tag", ["hypothesis", "issue", "#hypothesis", "#issue"])
def test_tag_entry_rejects_legacy_aliases(monkeypatch, tmp_path, legacy_tag):
    """Direct tag_entry calls must reject legacy aliases loudly. Aliases
    were dropped in issue #60; accepting them would defeat the cleanup."""
    import server

    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    workspace = SimpleNamespace(
        store=store,
        project_config=None,
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
    )
    monkeypatch.setattr(
        server, "workspaces",
        SimpleNamespace(get=lambda workspace_id: workspace),
    )
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="Unknown tag"):
        server.tag_entry(
            workspace_id="test", user_id="jeff",
            tag=legacy_tag,
            content="something",
        )


@pytest.mark.parametrize(
    "raw,expected_bare",
    [("idea", "idea"), ("#idea", "idea"), ("Idea", "idea"), ("#IDEA", "idea"),
     ("  #share  ", "share")],
)
def test_tag_entry_normalizes_input(monkeypatch, tmp_path, raw, expected_bare):
    """tag_entry must strip `#`, lowercase, and store the bare canonical
    value in metadata.tag. Mixed-case and pre-`#` inputs are equivalent."""
    import server

    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    workspace = SimpleNamespace(
        store=store,
        project_config=None,
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
    )
    monkeypatch.setattr(
        server, "workspaces",
        SimpleNamespace(get=lambda workspace_id: workspace),
    )
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: None)

    result = json.loads(server.tag_entry(
        workspace_id="test", user_id="jeff",
        tag=raw,
        content="some content",
    ))
    entry = store.get_entry(result["entry_id"])
    assert entry.metadata["tag"] == expected_bare
