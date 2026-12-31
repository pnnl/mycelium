"""Test contract: KnowledgeStore preserves typed entries and safe mutations.

How: exercise the real JSONL store through its public API, inspect persisted
records, and overlap append and rewrite threads against one store instance.
Out of scope: coordination between processes or independent store instances.
"""

import os
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import pytest

pytestmark = pytest.mark.gate

sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys_path not in __import__("sys").path:
    __import__("sys").path.insert(0, sys_path)

from opal.knowledge_store import Entry, KnowledgeStore, VALID_ENTRY_TYPES
from opal.project_memory import (
    DEFAULT_PROJECT_MEMORY_LIMIT,
    ELIGIBLE_ENTRY_TYPES,
    MAX_PROJECT_MEMORY_LIMIT,
    build_project_memory_view,
    context_id_for_entry,
    memory_record_for_entry,
)


@pytest.fixture
def store(tmp_path):
    return KnowledgeStore(str(tmp_path / "test_store.jsonl"))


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


@pytest.mark.parametrize("entry_type", sorted(ELIGIBLE_ENTRY_TYPES))
def test_every_substantive_entry_type_is_memory_eligible(entry_type):
    """Each of the seven documented substantive entry types produces a routing record."""
    assert memory_record_for_entry(_entry(entry_type=entry_type)) is not None


@pytest.mark.parametrize(
    "entry",
    [
        *[
            _entry(entry_type=entry_type)
            for entry_type in sorted(VALID_ENTRY_TYPES - ELIGIBLE_ENTRY_TYPES)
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
    """The routing view reads current visible entries and reports truncation."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    visible_ids = [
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
    assert {record["context_id"] for record in view["records"]}.issubset(
        {f"ctx:{entry_id}" for entry_id in visible_ids}
    )
    assert "peer private" not in json.dumps(view)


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
    """Non-positive and oversized limits cannot escape the one-to-500 record bounds."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    for index in range(MAX_PROJECT_MEMORY_LIMIT + 1):
        store.write_entry("finding", f"finding {index}", "jeff")

    minimum = build_project_memory_view(store, "jeff", limit=0)
    maximum = build_project_memory_view(store, "jeff", limit=10_000)
    default = build_project_memory_view(store, "jeff", limit="invalid")

    assert minimum["returned_records"] == 1
    assert maximum["returned_records"] == MAX_PROJECT_MEMORY_LIMIT
    assert default["returned_records"] == DEFAULT_PROJECT_MEMORY_LIMIT


# ── 1.1: Write dataset entry, read back, verify typed fields ──

def test_1_1_write_and_read_back(store):
    entry_id = store.write_entry(
        entry_type="dataset",
        content="418 lipid species, 54 samples, 3 conditions",
        source_user="jeff",
        metadata={"file": "Lipidomics_process_csv.csv"},
    )
    assert entry_id is not None

    entry = store.get_entry(entry_id)
    assert entry.entry_type == "dataset"
    assert entry.source_user == "jeff"
    assert entry.content == "418 lipid species, 54 samples, 3 conditions"
    assert entry.metadata["file"] == "Lipidomics_process_csv.csv"
    assert entry.timestamp  # not empty
    assert entry.derived_from == []
    assert entry.stale is False


# ── 1.2: Write 10 entries, query by user and type, verify filtering ──

def test_1_2_query_filters(store):
    for i in range(5):
        store.write_entry("observation", f"obs {i} by jeff", "jeff")
    for i in range(5):
        store.write_entry("finding", f"finding {i} by lummy", "lummy")

    jeff_entries = store.read_entries(user="jeff")
    assert len(jeff_entries) == 5
    assert all(e.source_user == "jeff" for e in jeff_entries)

    findings = store.read_entries(entry_type="finding")
    assert len(findings) == 5
    assert all(e.entry_type == "finding" for e in findings)

    jeff_findings = store.read_entries(user="jeff", entry_type="finding")
    assert len(jeff_findings) == 0

    all_entries = store.read_entries()
    assert len(all_entries) == 10


# ── 1.3: Query entries since timestamp ──

def test_1_3_query_since(store):
    id1 = store.write_entry("observation", "early observation", "jeff")
    e1 = store.get_entry(id1)

    id2 = store.write_entry("observation", "later observation", "jeff")

    # Query since the first entry's timestamp — should get both (inclusive)
    since_entries = store.read_entries(since=e1.timestamp)
    assert len(since_entries) >= 1  # at least the second one


# ── 1.4: Write finding with derived_from, verify linkage ──

def test_1_4_derived_from_linkage(store):
    dataset_id = store.write_entry("dataset", "proteomics data", "jeff")
    obs_id = store.write_entry("observation", "14 proteins drop at 48hr", "jeff")

    finding_id = store.write_entry(
        "finding",
        "Proteins are lipid transport enzymes",
        "system",
        derived_from=[dataset_id, obs_id],
    )

    finding = store.get_entry(finding_id)
    assert dataset_id in finding.derived_from
    assert obs_id in finding.derived_from

    # Query related_to
    related = store.read_entries(related_to=dataset_id)
    assert any(e.entry_id == finding_id for e in related)


# ── 1.5: derived_from references non-existent entry ──

def test_1_5_invalid_derived_from(store):
    with pytest.raises(ValueError, match="non-existent"):
        store.write_entry("finding", "bad ref", "jeff", derived_from=["nonexistent-id"])


# ── 1.6: Write entry with missing required fields ──

def test_1_6_missing_content(store):
    with pytest.raises(ValueError, match="content is required"):
        store.write_entry("observation", "", "jeff")


def test_1_6b_missing_source_user(store):
    with pytest.raises(ValueError, match="source_user is required"):
        store.write_entry("observation", "some content", "")


# ── 1.7: Invalid entry type ──

def test_1_7_invalid_entry_type(store):
    with pytest.raises(ValueError, match="Invalid entry_type"):
        store.write_entry("bogus_type", "content", "jeff")


# ── 1.8: Flag stale ──

def test_1_8_flag_stale(store):
    id1 = store.write_entry("finding", "ceramide elevation 3.2x", "lummy")
    id2 = store.write_entry("finding", "updated normalization", "lummy")

    store.flag_stale(id1, "normalization changed", id2)

    entry = store.get_entry(id1)
    assert entry.stale is True
    assert "normalization changed" in entry.stale_reason
    assert id2 in entry.stale_reason


# ── 1.9: Flag stale on non-existent entry ──

def test_1_9_flag_stale_nonexistent(store):
    with pytest.raises(KeyError, match="not found"):
        store.flag_stale("nonexistent", "reason", "trigger")


# ── update_entry_source_user (#19 attribution) ──

def test_update_entry_source_user_rewrites_field(store):
    eid = store.write_entry("finding", "first written by system", source_user="system")
    store.update_entry_source_user(eid, "jeff")
    e = store.get_entry(eid)
    assert e.source_user == "jeff"


def test_update_entry_source_user_persists_across_reload(tmp_path):
    """Round-trip — the rewrite must survive a fresh store instance."""
    from opal.knowledge_store import KnowledgeStore as _KS
    path = str(tmp_path / "rewrite.jsonl")
    s1 = _KS(path)
    eid = s1.write_entry("finding", "anything", source_user="system")
    s1.update_entry_source_user(eid, "lummy")
    s2 = _KS(path)
    assert s2.get_entry(eid).source_user == "lummy"


def test_update_entry_source_user_nonexistent(store):
    with pytest.raises(KeyError, match="not found"):
        store.update_entry_source_user("nonexistent", "jeff")


def test_update_entry_source_user_empty_rejected(store):
    eid = store.write_entry("finding", "content", source_user="system")
    with pytest.raises(ValueError, match="cannot be empty"):
        store.update_entry_source_user(eid, "")


# ── 1.10: Persistence across reloads ──

def test_1_10_persistence(tmp_path):
    path = str(tmp_path / "persist_test.jsonl")

    store1 = KnowledgeStore(path)
    entry_id = store1.write_entry("observation", "persisted content", "jeff")

    store2 = KnowledgeStore(path)
    entry = store2.get_entry(entry_id)
    assert entry.content == "persisted content"
    assert store2.count() == 1


def test_update_entry_metadata_fields_rewrites_once(tmp_path, monkeypatch):
    """Several lifecycle fields are applied through one store rewrite."""
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    entry_id = store.write_entry("finding", "result", "system")
    rewrites = []
    import opal.knowledge_store as store_module
    original_rewrite = store_module.os.replace

    def count_rewrite(source, destination):
        rewrites.append(1)
        original_rewrite(source, destination)

    monkeypatch.setattr(store_module.os, "replace", count_rewrite)

    store.update_entry_metadata_fields(entry_id, {
        "investigation_status": "completed",
        "completed_at": "2026-08-16T12:00:00+00:00",
    })

    assert len(rewrites) == 1
    entry = store.get_entry(entry_id)
    assert entry.metadata["investigation_status"] == "completed"
    assert entry.metadata["completed_at"] == "2026-08-16T12:00:00+00:00"


def test_update_entry_metadata_fields_preserves_untargeted_entries(tmp_path):
    """A batched metadata rewrite changes only its target and preserves peers byte-for-data."""
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    target_id = store.write_entry("finding", "target", "system")
    peer_id = store.write_entry(
        "hypothesis",
        "peer content",
        "jeff",
        metadata={"nested": {"value": 7}},
    )
    peer_before = store.get_entry(peer_id).to_dict()

    store.update_entry_metadata_fields(target_id, {
        "investigation_status": "completed",
        "completed_at": "2026-08-16T12:00:00+00:00",
    })

    assert store.get_entry(peer_id).to_dict() == peer_before

def test_rewrite_publishes_complete_same_directory_file_with_os_replace(
    store,
    monkeypatch,
):
    """A metadata rewrite presents os.replace with a complete valid JSONL
    temporary file in the authoritative store directory before publication."""
    first_id = store.write_entry("finding", "first", source_user="jeff")
    store.write_entry("finding", "second", source_user="lummy")
    real_replace = os.replace
    publications = []

    def inspect_then_replace(source, destination):
        source_path = __import__("pathlib").Path(source)
        destination_path = __import__("pathlib").Path(destination)
        records = [json.loads(line) for line in source_path.read_text().splitlines()]
        publications.append((source_path.parent, destination_path.parent, records))
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", inspect_then_replace)

    store.update_entry_metadata(first_id, "reviewed", True)

    assert len(publications) == 1
    source_parent, destination_parent, records = publications[0]
    assert source_parent == destination_parent == store.store_path.parent
    assert len(records) == 2
    assert store.get_entry(first_id).metadata["reviewed"] is True


def test_concurrent_appends_and_rewrites_preserve_every_valid_record(store):
    """Overlapping appenders and rewrites leave 101 unique authoritative records."""
    seed_id = store.write_entry("finding", "rewrite target", source_user="system")
    workers = 4
    writes_per_worker = 25
    start = Barrier(workers + 1)

    def append_batch(worker_number):
        start.wait()
        return [
            store.write_entry(
                "observation",
                f"worker {worker_number} record {record_number}",
                source_user=f"user-{worker_number}",
            )
            for record_number in range(writes_per_worker)
        ]

    def rewrite_seed():
        start.wait()
        for revision in range(writes_per_worker):
            store.update_entry_metadata(seed_id, "revision", revision)

    with ThreadPoolExecutor(max_workers=workers + 1) as executor:
        append_futures = [executor.submit(append_batch, number) for number in range(workers)]
        rewrite_future = executor.submit(rewrite_seed)
        appended_ids = [entry_id for future in append_futures for entry_id in future.result()]
        rewrite_future.result()

    raw_records = [json.loads(line) for line in store.store_path.read_text().splitlines()]
    persisted_ids = [record["entry_id"] for record in raw_records]
    expected_ids = {seed_id, *appended_ids}
    memory_records = build_project_memory_view(store, "user-0")["records"]
    context_ids = [record["context_id"] for record in memory_records]

    assert len(raw_records) == 1 + workers * writes_per_worker
    assert len(persisted_ids) == len(set(persisted_ids))
    assert set(persisted_ids) == expected_ids
    assert store.get_entry(seed_id).metadata["revision"] == writes_per_worker - 1
    assert len(memory_records) == 1 + workers * writes_per_worker
    assert len(context_ids) == len(set(context_ids))
    assert set(context_ids) == {f"ctx:{entry_id}" for entry_id in expected_ids}
