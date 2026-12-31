"""Test contract: Project Memory projects current, visible entries into bounded routing records.

How: map typed entries and read real Knowledge Stores to inspect summary fields,
privacy exclusions, corrections, review state, staleness and requested limits.
Out of scope: authoritative store mutation and thread-frontier selection.
"""

import json
import uuid

import pytest

from opal.knowledge.knowledge_store import Entry, KnowledgeStore, VALID_ENTRY_TYPES
from opal.knowledge.project_memory import (
    build_project_memory_view,
    context_id_for_entry,
    memory_record_for_entry,
)

pytestmark = pytest.mark.gate

# Listed here rather than imported, so that a change to production eligibility has to be made on purpose.
SUBSTANTIVE_ENTRY_TYPES = {
    "hypothesis",
    "finding",
    "open_question",
    "interpretation",
    "observation",
    "recommendation",
    "experiment_proposal",
    "objective",
    "communication_strategy",
}


def _entry(
    *,
    entry_type="finding",
    content="content",
    metadata=None,
    share_scope="workspace",
    entry_id=None,
):
    return Entry(
        entry_type=entry_type,
        content=content,
        source_user="jeff",
        derived_from=[],
        entry_id=entry_id or str(uuid.uuid4()),
        timestamp="2026-08-02T18:42:00+00:00",
        metadata=metadata or {},
        share_scope=share_scope,
    )


# ── Project Memory projection ──


def test_memory_record_has_compact_current_fields_and_existing_context_id():
    """An eligible entry maps to the compact routing fields and keeps its exact ID."""
    entry = _entry(entry_id="A72910BC-1234-4ABC-8DEF-1234567890AB")

    record = memory_record_for_entry(entry)

    assert list(record) == [
        "timestamp",
        "entry_type",
        "summary",
        "context_id",
        "pending_review",
    ]
    assert record == {
        "timestamp": "2026-08-02T18:42:00+00:00",
        "entry_type": "finding",
        "summary": "content",
        "context_id": "ctx:A72910BC-1234-4ABC-8DEF-1234567890AB",
        "pending_review": False,
    }
    assert context_id_for_entry(entry.entry_id) == f"ctx:{entry.entry_id}"


@pytest.mark.parametrize(
    ("metadata", "content", "expected"),
    [
        ({"tldr": " TLDR\n wins ", "summary_text": "unused"}, "unused", "TLDR wins"),
        ({"tldr": " \n ", "summary_text": " summary\ttext "}, "unused", "summary text"),
        ({"tldr": None, "summary_text": 7}, " content\n fallback ", "content fallback"),
    ],
)
def test_memory_summary_uses_documented_precedence(metadata, content, expected):
    """TLDR, summary_text, and content win in order after blank or non-string candidates."""
    record = memory_record_for_entry(_entry(content=content, metadata=metadata))

    assert record["summary"] == expected


def test_memory_summary_normalizes_whitespace_repairs_unicode_and_caps_characters():
    """A long summary becomes valid Unicode with collapsed whitespace and at most 500 characters."""
    tldr = "  " + ("é" * 498) + "\n\ud800 tail  "

    record = memory_record_for_entry(_entry(metadata={"tldr": tldr}))
    encoded = json.dumps(record, ensure_ascii=False).encode("utf-8")

    assert len(record["summary"]) == 500
    assert record["summary"].endswith("?")
    assert b'"summary"' in encoded


@pytest.mark.parametrize("entry_type", sorted(SUBSTANTIVE_ENTRY_TYPES))
def test_every_substantive_entry_type_is_memory_eligible(entry_type):
    """Every substantive entry type listed in this file produces a routing record."""
    assert memory_record_for_entry(_entry(entry_type=entry_type)) is not None


@pytest.mark.parametrize(
    "entry",
    [
        *[
            _entry(entry_type=entry_type)
            for entry_type in sorted(VALID_ENTRY_TYPES - SUBSTANTIVE_ENTRY_TYPES)
        ],
        _entry(share_scope="private"),
        _entry(entry_type="observation", metadata={"analysis_type": ""}),
        _entry(entry_type="open_question", metadata={"origin": "pollinate"}),
    ],
)
def test_memory_excludes_bookkeeping_private_analysis_and_pollinate_entries(entry):
    """Every non-substantive type and each privacy or generated-receipt exclusion returns no record."""
    assert memory_record_for_entry(entry) is None


def test_genuine_user_observation_remains_memory_eligible():
    """A researcher-authored observation without analysis receipt metadata stays eligible."""
    record = memory_record_for_entry(
        _entry(entry_type="observation", metadata={"capture": "explicit"})
    )

    assert record["entry_type"] == "observation"


def test_pollinate_origin_exclusion_is_limited_to_generated_questions():
    """Pollinate metadata alone does not hide a substantive non-question entry."""
    record = memory_record_for_entry(
        _entry(entry_type="finding", metadata={"origin": "pollinate"})
    )

    assert record["entry_type"] == "finding"


def test_project_memory_is_current_viewer_scoped_and_bounded(tmp_path):
    """The routing view returns the newest visible entries, newest first, and reports truncation."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _, middle_id, newest_id = [
        store.write_entry("finding", f"visible {index}", "jeff")
        for index in range(3)
    ]
    store.write_entry(
        "finding",
        "peer private",
        "lummy",
        share_scope="private",
    )

    view = build_project_memory_view(store, "jeff", limit=2)

    assert view["total_records"] == 3
    assert view["returned_records"] == 2
    assert view["truncated"] is True
    assert [record["context_id"] for record in view["records"]] == [f"ctx:{newest_id}", f"ctx:{middle_id}"]
    assert "peer private" not in json.dumps(view)


def test_project_memory_view_includes_every_substantive_entry_type(tmp_path):
    """One stored entry of each substantive type listed in this file appears in the routing view with its type and ID."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    written = {
        entry_type: f"ctx:{store.write_entry(entry_type, f'{entry_type} content', 'jeff')}"
        for entry_type in sorted(SUBSTANTIVE_ENTRY_TYPES)
    }

    view = build_project_memory_view(store, "lummy")

    assert {record["entry_type"]: record["context_id"] for record in view["records"]} == written
    assert view["total_records"] == len(written)


def test_project_memory_reflects_corrections_review_state_and_staleness(tmp_path):
    """Read-time routing uses current metadata and drops entries after staleness."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    entry_id = store.write_entry("finding", "original", "jeff")
    store.update_entry_metadata_fields(
        entry_id,
        {"tldr": "corrected", "pending_review": True},
    )

    current = build_project_memory_view(store, "lummy")
    store.flag_stale(entry_id, "superseded", "replacement")
    stale = build_project_memory_view(store, "lummy")

    assert current["records"] == [{
        "timestamp": store.get_entry(entry_id).timestamp,
        "entry_type": "finding",
        "summary": "corrected",
        "context_id": f"ctx:{entry_id}",
        "pending_review": True,
    }]
    assert stale["records"] == []


def test_project_memory_limit_is_clamped_to_documented_bounds(tmp_path):
    """Non-positive and oversized limits cannot escape the one-to-500 record bounds, and an omitted or
    unreadable limit returns 200. The store holds one record more than the maximum."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    for index in range(501):
        store.write_entry("finding", f"finding {index}", "jeff")

    minimum = build_project_memory_view(store, "jeff", limit=0)
    maximum = build_project_memory_view(store, "jeff", limit=10_000)
    omitted = build_project_memory_view(store, "jeff")
    default = build_project_memory_view(store, "jeff", limit="invalid")

    assert minimum["returned_records"] == len(minimum["records"]) == 1
    assert maximum["returned_records"] == len(maximum["records"]) == 500
    assert omitted["returned_records"] == len(omitted["records"]) == 200
    assert default["returned_records"] == len(default["records"]) == 200
