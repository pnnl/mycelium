"""Test contract: Project Memory exposes a bounded latest Pollinate thread frontier.

How: persist real versioned thread entries, read the authoritative viewer-scoped
projection, and resolve selected routes through context retrieval. Out of scope:
Pollinate synthesis, recipient routing, and any LLM behavior.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from opal import knowledge_store as knowledge_store_module
from opal.context_retrieval import get_context
from opal.knowledge_store import KnowledgeStore
from opal.project_memory import (
    MAX_THREAD_FRONTIER_ITEMS,
    build_project_memory_view,
)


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


def _workspace_files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_latest_thread_versions_are_additive_to_existing_records(tmp_path: Path) -> None:
    """Return one newest version per thread without changing existing record output."""
    store = _store(tmp_path)
    finding_id = store.write_entry("finding", "A current finding.", "erin")
    baseline = build_project_memory_view(store, "niaz", limit=5)
    _write_thread(
        store,
        thread_id="thread-redox",
        version="v1",
        summary="Earlier redox synthesis.",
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
    assert frontier["total_threads"] == frontier["returned_threads"] == 1
    assert frontier["truncated"] is False
    assert frontier["threads"] == [{
        "timestamp": store.get_entry(latest_id).timestamp,
        "thread_id": "thread-redox",
        "title": "Redox control",
        "summary": "NADPH compartmentation is now the leading explanation.",
        "objective_ids": ["rank-redox"],
        "open_question": "Which perturbation separates the mechanisms?",
        "remaining_gap": "Measure compartment-specific NADPH flux.",
        "material_version": "v2",
        "context_id": f"ctx:{latest_id}",
    }]


def test_frontier_excludes_retracted_private_and_malformed_threads(tmp_path: Path) -> None:
    """Exclude unsafe records without reviving an older version of a retracted thread."""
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
    _write_thread(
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

    assert frontier["total_threads"] == 1
    assert [item["context_id"] for item in frontier["threads"]] == [
        f"ctx:{current_id}"
    ]


def test_frontier_has_an_independent_deterministic_twenty_thread_bound(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Break equal timestamps by entry ID and keep the bound independent of record limit."""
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
        for index in range(MAX_THREAD_FRONTIER_ITEMS + 2)
    ]

    view = build_project_memory_view(store, "niaz", limit=1)
    frontier = view["thread_frontier"]

    assert view["returned_records"] == 0
    assert frontier["total_threads"] == MAX_THREAD_FRONTIER_ITEMS + 2
    assert frontier["returned_threads"] == MAX_THREAD_FRONTIER_ITEMS
    assert frontier["truncated"] is True
    assert [item["context_id"] for item in frontier["threads"]] == [
        f"ctx:{entry_id}"
        for entry_id in sorted(entry_ids, reverse=True)[:MAX_THREAD_FRONTIER_ITEMS]
    ]


def test_frontier_bounds_identifiers_and_normalizes_objective_ids(tmp_path: Path) -> None:
    """Suppress oversized identities and bound normalized objective identifiers."""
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
        thread_id="thread-safe",
        version="v1",
        summary="A bounded thread.",
        metadata_updates={"objective_ids": [f" objective\n{'y' * 300} "]},
    )

    frontier = build_project_memory_view(store, "niaz")["thread_frontier"]

    assert [item["context_id"] for item in frontier["threads"]] == [f"ctx:{safe_id}"]
    objective_id = frontier["threads"][0]["objective_ids"][0]
    assert len(objective_id) == 200
    assert "\n" not in objective_id


def test_frontier_ignores_non_mapping_metadata_and_objective_ids(tmp_path: Path) -> None:
    """Treat malformed metadata containers and objective fields as bounded omissions."""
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

    frontier = build_project_memory_view(store, "niaz")["thread_frontier"]

    assert [item["context_id"] for item in frontier["threads"]] == [f"ctx:{valid_id}"]
    assert frontier["threads"][0]["objective_ids"] == []


def test_parent_lifecycle_state_does_not_gate_pull_thread_routing(tmp_path: Path) -> None:
    """Keep parent review and revocation state in provenance rather than the pull gate."""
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
    store.update_entry_metadata_fields(parent_id, {"revoked": True})
    store.flag_stale(parent_id, "withdrawn evidence", thread_id)

    frontier = build_project_memory_view(store, "niaz")["thread_frontier"]

    assert [item["context_id"] for item in frontier["threads"]] == [f"ctx:{thread_id}"]


def test_frontier_context_resolves_full_synthesis_and_evidence_provenance(
    tmp_path: Path,
) -> None:
    """Drill from a compact thread route into full metadata and its evidence parents."""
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
    assert resolved["entry"]["metadata"]["synthesis"] == "Full synthesis for v4."
    assert {parent["context_id"] for parent in resolved["provenance"]["parents"]} == {
        f"ctx:{first_parent}",
        f"ctx:{second_parent}",
    }


def test_project_memory_frontier_read_creates_or_changes_no_workspace_files(
    tmp_path: Path,
) -> None:
    """Read the frontier without writing a sidecar or changing authoritative bytes."""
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
