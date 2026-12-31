"""Test contract: Project Memory exposes a bounded latest Pollinate thread frontier.

How: persist real versioned thread entries, read the authoritative viewer-scoped
projection, and resolve selected routes through context retrieval. Out of scope:
Pollinate synthesis, recipient routing, and any LLM behavior.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from opal.knowledge import knowledge_store as knowledge_store_module
from opal.knowledge.context_retrieval import get_context
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.project_memory import build_project_memory_view


pytestmark = pytest.mark.gate

_EXISTING_VIEW_KEYS = (
    "records",
    "total_records",
    "returned_records",
    "truncated",
)


def _store(tmp_path: Path) -> KnowledgeStore:
    return KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))


def _write_thread(
    store: KnowledgeStore,
    *,
    thread_id: str,
    version: str,
    summary: str,
    title: str = "Redox control",
    derived_from: list[str] | None = None,
    share_scope: str = "workspace",
    source_user: str = "system",
    metadata_updates: dict | None = None,
) -> str:
    metadata = {
        "origin": "pollinate_batch",
        "thread_id": thread_id,
        "material_version": version,
        "title": title,
        "synthesis": f"Full synthesis for {version}.",
        "objective_ids": ["rank-redox"],
        "open_question": "Which perturbation separates the mechanisms?",
        "remaining_gap": "Measure compartment-specific NADPH flux.",
    }
    metadata.update(metadata_updates or {})
    return store.write_entry(
        "thread",
        summary,
        source_user,
        derived_from=derived_from,
        metadata=metadata,
        share_scope=share_scope,
    )


def _existing_view(view: dict) -> dict:
    return {key: view[key] for key in _EXISTING_VIEW_KEYS}


def _workspace_files(root: Path) -> dict[str, tuple[int, int, bytes]]:
    """Map each path to its file identity, modification time and bytes.

    Directories are included with no bytes, because creating and then removing a
    file changes only the modification time of the directory that held it.
    """
    snapshot = {}
    for path in [root, *sorted(root.rglob("*"))]:
        status = path.stat()
        content = path.read_bytes() if path.is_file() else b""
        snapshot[str(path.relative_to(root))] = (status.st_ino, status.st_mtime_ns, content)
    return snapshot


def test_latest_thread_versions_are_additive_to_existing_records(tmp_path: Path) -> None:
    """Return one newest version per thread without changing existing record output.

    Two threads are each revised once, and the redox revision is written after
    both versions of the oxygen thread, so each newest version must be found
    within its own thread rather than among its neighbors in the store.
    """
    store = _store(tmp_path)
    finding_id = store.write_entry("finding", "A current finding.", "erin")
    baseline = build_project_memory_view(store, "niaz", limit=5)
    _write_thread(
        store,
        thread_id="thread-redox",
        version="v1",
        summary="Earlier redox synthesis.",
    )
    _write_thread(
        store,
        thread_id="thread-oxygen",
        version="v1",
        summary="Earlier oxygen synthesis.",
    )
    latest_oxygen_id = _write_thread(
        store,
        thread_id="thread-oxygen",
        version="v2",
        summary="Oxygen transfer now limits growth.",
    )
    latest_id = _write_thread(
        store,
        thread_id="thread-redox",
        version="v2",
        summary="NADPH compartmentation is now the leading explanation.",
    )

    view = build_project_memory_view(store, "niaz", limit=5)
    frontier = view["thread_frontier"]

    assert _existing_view(view) == _existing_view(baseline)
    assert view["records"][0]["context_id"] == f"ctx:{finding_id}"
    assert frontier["total_threads"] == frontier["returned_threads"] == 2
    assert frontier["truncated"] is False
    assert [item["context_id"] for item in frontier["threads"]] == [
        f"ctx:{latest_id}",
        f"ctx:{latest_oxygen_id}",
    ]
    assert frontier["threads"][0] == {
        "timestamp": store.get_entry(latest_id).timestamp,
        "thread_id": "thread-redox",
        "title": "Redox control",
        "summary": "NADPH compartmentation is now the leading explanation.",
        "objective_ids": ["rank-redox"],
        "open_question": "Which perturbation separates the mechanisms?",
        "remaining_gap": "Measure compartment-specific NADPH flux.",
        "material_version": "v2",
        "context_id": f"ctx:{latest_id}",
    }


def test_frontier_excludes_retracted_private_and_malformed_threads(tmp_path: Path) -> None:
    """Exclude unsafe records without reviving an older version of a retracted thread.

    The author of a private latest version loses that thread, because its newest
    version is not shared. A peer, who may not learn that the private version
    exists, keeps the newest version that is shared with them.
    """
    store = _store(tmp_path)
    _write_thread(
        store,
        thread_id="thread-retracted",
        version="v1",
        summary="An older synthesis.",
    )
    retracted_id = _write_thread(
        store,
        thread_id="thread-retracted",
        version="v2",
        summary="A retracted latest synthesis.",
    )
    store.flag_stale(retracted_id, "withdrawn", retracted_id)
    shared_id = _write_thread(
        store,
        thread_id="thread-private",
        version="v1",
        summary="An older public synthesis.",
    )
    _write_thread(
        store,
        thread_id="thread-private",
        version="v2",
        summary="A private latest synthesis.",
        share_scope="private",
        source_user="system",
    )
    _write_thread(
        store,
        thread_id="thread-malformed",
        version="v1",
        summary="An older valid synthesis.",
    )
    _write_thread(
        store,
        thread_id="thread-malformed",
        version="v2",
        summary="A malformed latest synthesis.",
        metadata_updates={"material_version": ""},
    )
    store.write_entry(
        "thread",
        "A non-Pollinate thread.",
        "system",
        metadata={"origin": "another-producer", "thread_id": "thread-other"},
    )
    current_id = _write_thread(
        store,
        thread_id="thread-current",
        version="v3",
        summary="The one current public synthesis.",
    )

    frontier = build_project_memory_view(store, "system")["thread_frontier"]
    peer_frontier = build_project_memory_view(store, "niaz")["thread_frontier"]

    assert frontier["total_threads"] == 1
    assert [item["context_id"] for item in frontier["threads"]] == [
        f"ctx:{current_id}"
    ]
    assert peer_frontier["total_threads"] == 2
    assert [item["context_id"] for item in peer_frontier["threads"]] == [
        f"ctx:{current_id}",
        f"ctx:{shared_id}",
    ]


def test_frontier_has_an_independent_deterministic_twenty_thread_bound(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Return 20 of 22 threads under a record limit of one, breaking equal timestamps by entry ID."""
    store = _store(tmp_path)
    fixed_time = SimpleNamespace(isoformat=lambda: "2026-08-27T12:00:00+00:00")
    fixed_datetime = SimpleNamespace(now=lambda _timezone: fixed_time)
    monkeypatch.setattr(knowledge_store_module, "datetime", fixed_datetime)
    entry_ids = [
        _write_thread(
            store,
            thread_id=f"thread-{index:02d}",
            version="v1",
            summary=f"Thread synthesis {index}.",
        )
        for index in range(22)
    ]

    view = build_project_memory_view(store, "niaz", limit=1)
    frontier = view["thread_frontier"]

    assert view["returned_records"] == 0
    assert frontier["total_threads"] == 22
    assert frontier["returned_threads"] == 20
    assert frontier["truncated"] is True
    assert [item["context_id"] for item in frontier["threads"]] == [
        f"ctx:{entry_id}"
        for entry_id in sorted(entry_ids, reverse=True)[:20]
    ]


def test_frontier_bounds_identifiers_and_normalizes_objective_ids(tmp_path: Path) -> None:
    """Suppress identities over 200 characters and cut objective identifiers to 200.

    A thread whose identity and version are exactly 200 characters is returned
    with both intact. An objective identifier has its whitespace collapsed first
    and then keeps its leading 200 characters.
    """
    store = _store(tmp_path)
    oversized = "x" * 201
    _write_thread(
        store,
        thread_id=oversized,
        version="v1",
        summary="An oversized thread identity.",
    )
    _write_thread(
        store,
        thread_id="thread-long-version",
        version=oversized,
        summary="An oversized material version.",
    )
    safe_id = _write_thread(
        store,
        thread_id="t" * 200,
        version="v" * 200,
        summary="A bounded thread.",
        metadata_updates={"objective_ids": [f" objective\n{'y' * 300} "]},
    )

    frontier = build_project_memory_view(store, "niaz")["thread_frontier"]

    assert [item["context_id"] for item in frontier["threads"]] == [f"ctx:{safe_id}"]
    thread = frontier["threads"][0]
    assert (thread["thread_id"], thread["material_version"]) == ("t" * 200, "v" * 200)
    assert thread["objective_ids"] == ["objective " + "y" * 190]


def test_frontier_ignores_non_mapping_metadata_and_objective_ids(tmp_path: Path) -> None:
    """Treat malformed metadata containers and objective fields as bounded omissions.

    An objective field that is not a list yields no identifiers. Unusable values
    inside a list are left out while the valid identifiers around them are kept.
    """
    store = _store(tmp_path)
    store.write_entry(
        "thread",
        "A malformed metadata container.",
        "system",
        metadata=["not", "a", "mapping"],
    )
    valid_id = _write_thread(
        store,
        thread_id="thread-valid",
        version="v1",
        summary="A valid thread with malformed objectives.",
        metadata_updates={"objective_ids": "not-a-list"},
    )
    mixed_id = _write_thread(
        store,
        thread_id="thread-mixed",
        version="v1",
        summary="A valid thread with some malformed objectives.",
        metadata_updates={
            "objective_ids": ["rank-redox", None, 7, "  ", {"id": "nested"}, "rank-oxygen"],
        },
    )

    frontier = build_project_memory_view(store, "niaz")["thread_frontier"]

    objectives = {item["context_id"]: item["objective_ids"] for item in frontier["threads"]}
    assert frontier["total_threads"] == 2
    assert objectives == {
        f"ctx:{valid_id}": [],
        f"ctx:{mixed_id}": ["rank-redox", "rank-oxygen"],
    }


def test_parent_lifecycle_state_does_not_gate_pull_thread_routing(tmp_path: Path) -> None:
    """Keep a thread routed when its parent is pending review and has been marked stale."""
    store = _store(tmp_path)
    parent_id = store.write_entry(
        "finding",
        "A provisional parent finding.",
        "erin",
        metadata={"pending_review": True},
    )
    thread_id = _write_thread(
        store,
        thread_id="thread-parent-lifecycle",
        version="v1",
        summary="A thread remains discoverable by its own lifecycle state.",
        derived_from=[parent_id],
    )
    store.flag_stale(parent_id, "superseded evidence", thread_id)

    frontier = build_project_memory_view(store, "niaz")["thread_frontier"]

    assert [item["context_id"] for item in frontier["threads"]] == [f"ctx:{thread_id}"]


def test_frontier_context_resolves_full_synthesis_and_evidence_provenance(
    tmp_path: Path,
) -> None:
    """Drill from a compact thread route into full metadata and its evidence parents.

    Each parent appears exactly once, summarized by its own wording.
    """
    store = _store(tmp_path)
    first_parent = store.write_entry("finding", "Proteomic support.", "erin")
    second_parent = store.write_entry("hypothesis", "A redox mechanism.", "niaz")
    thread_id = _write_thread(
        store,
        thread_id="thread-redox",
        version="v4",
        summary="A compact material update.",
        derived_from=[first_parent, second_parent],
    )
    route = build_project_memory_view(store, "lummy")["thread_frontier"]["threads"][0]

    resolved = get_context(
        store,
        "lummy",
        route["context_id"],
        include_provenance=True,
    )

    assert resolved["entry"]["entry_id"] == thread_id
    assert route["summary"] == resolved["entry"]["content"] == "A compact material update."
    assert resolved["entry"]["metadata"]["synthesis"] == "Full synthesis for v4."
    parents = [
        (parent["context_id"], parent["summary"])
        for parent in resolved["provenance"]["parents"]
    ]
    assert sorted(parents) == sorted([
        (f"ctx:{first_parent}", "Proteomic support."),
        (f"ctx:{second_parent}", "A redox mechanism."),
    ])


def test_routed_thread_cannot_be_opened_after_its_evidence_is_revoked(tmp_path: Path) -> None:
    """Answer not_found, with no part of the thread, once one of its two parents is revoked."""
    store = _store(tmp_path)
    kept_parent = store.write_entry("finding", "Proteomic support.", "erin")
    revoked_parent = store.write_entry("finding", "A withdrawn assay.", "niaz")
    _write_thread(
        store,
        thread_id="thread-redox",
        version="v1",
        summary="A synthesis of both findings.",
        derived_from=[kept_parent, revoked_parent],
    )
    route = build_project_memory_view(store, "lummy")["thread_frontier"]["threads"][0]
    store.update_entry_metadata_fields(revoked_parent, {"revoked": True})

    resolved = get_context(
        store,
        "lummy",
        route["context_id"],
        include_provenance=True,
    )

    assert set(resolved) == {"error"}
    assert resolved["error"]["code"] == "not_found"


def test_revoked_evidence_removes_its_derived_thread_from_project_memory(tmp_path: Path) -> None:
    """Drop a thread from Project Memory once one of its two parent findings is revoked.

    The dropped thread repeats the revoked finding's wording. Afterwards the view holds
    neither that wording nor the dropped thread's ID, and the frontier lists and counts
    only the thread derived solely from the parent that is still current.
    """
    store = _store(tmp_path)
    kept_parent = store.write_entry("finding", "Proteomic support.", "erin")
    revoked_parent = store.write_entry("finding", "FDH falls at high oxygen.", "niaz")
    dropped_thread = _write_thread(
        store,
        thread_id="thread-oxygen",
        version="v1",
        summary="The team now holds that FDH falls at high oxygen.",
        derived_from=[kept_parent, revoked_parent],
    )
    kept_thread = _write_thread(
        store,
        thread_id="thread-redox",
        version="v1",
        summary="Proteomic support for a redox mechanism.",
        derived_from=[kept_parent],
    )
    store.update_entry_metadata_fields(revoked_parent, {"revoked": True})

    view = build_project_memory_view(store, "lummy")

    frontier = view["thread_frontier"]
    serialized_view = json.dumps(view)
    assert [item["context_id"] for item in frontier["threads"]] == [f"ctx:{kept_thread}"]
    assert frontier["total_threads"] == 1
    assert "FDH falls at high oxygen" not in serialized_view
    assert dropped_thread not in serialized_view


def test_project_memory_frontier_read_creates_or_changes_no_workspace_files(
    tmp_path: Path,
) -> None:
    """Read the frontier without creating, replacing or rewriting any workspace file, even briefly."""
    store = _store(tmp_path)
    _write_thread(
        store,
        thread_id="thread-redox",
        version="v1",
        summary="A durable read-only synthesis.",
    )
    before = _workspace_files(tmp_path)

    view = build_project_memory_view(store, "niaz")

    assert view["thread_frontier"]["returned_threads"] == 1
    assert _workspace_files(tmp_path) == before
