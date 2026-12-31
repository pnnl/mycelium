"""Test contract: Project Memory keys resolve to visible context and evidence.

How: build real workspace stores, resolve raw and prefixed keys through the
resolver and both tool surfaces, and assert exact response, privacy, bounds,
path containment, and read-only notebook retrieval.
Out of scope: Project Memory index creation and notebook execution or editing.
"""

import json
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gate

from opal.knowledge.context_retrieval import get_context
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.project_memory import build_project_memory_view
from opal.tool_executors import TOOL_DEFINITIONS, build_tool_executors


SUBSTANTIVE_ENTRY_TYPES = (
    "hypothesis",
    "finding",
    "open_question",
    "interpretation",
    "observation",
    "recommendation",
    "experiment_proposal",
)


def _store(tmp_path, name="workspace") -> KnowledgeStore:
    return KnowledgeStore(str(tmp_path / name / "knowledge_store.jsonl"))


def _write_evidence_entry(
    store: KnowledgeStore,
    *,
    source_user: str = "jeff",
    share_scope: str = "workspace",
) -> tuple[str, str, dict]:
    task_id = "task_context_evidence"
    notebook_path = f"notebooks/{task_id}.ipynb"
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "opal": {
                "task_id": task_id,
                "tool_chain": ["get_schema", "run_differential"],
            }
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {"opal": {"role": "task_scope"}},
                "source": ["## Goal\n\nCompare oxygen conditions."],
            },
            {
                "cell_type": "code",
                "metadata": {"opal": {"tool": "get_schema"}},
                "source": ["get_schema(file_path='proteomics.csv')"],
                "outputs": [{"output_type": "stream", "text": ["64 samples\n"]}],
            },
            {
                "cell_type": "code",
                "metadata": {"opal": {"tool": "run_differential"}},
                "source": ["run_differential(condition_a='low', condition_b='high')"],
                "outputs": [{"output_type": "stream", "text": ["protein P123 log2FC=2.1\n"]}],
            },
        ],
    }
    notebook_file = store.store_path.parent / notebook_path
    notebook_file.parent.mkdir(parents=True, exist_ok=True)
    notebook_file.write_text(json.dumps(notebook), encoding="utf-8")
    entry_id = store.write_entry(
        "finding",
        "Protein P123 increased under low oxygen.",
        source_user,
        metadata={
            "task_id": task_id,
            "notebook_path": notebook_path,
            "tool_chain": ["get_schema", "run_differential"],
        },
        share_scope=share_scope,
    )
    return entry_id, notebook_path, notebook


def _stored_cells(notebook: dict, *indices: int) -> list[dict]:
    """The notebook's own cells at these positions, each labelled with its position."""
    return [{**notebook["cells"][index], "cell_index": index} for index in indices]


def _set_timestamp(store: KnowledgeStore, entry_ids: list[str], timestamp: str) -> None:
    records = [json.loads(line) for line in store.store_path.read_text().splitlines()]
    for record in records:
        if record["entry_id"] in entry_ids:
            record["timestamp"] = timestamp
    serialized = "".join(json.dumps(record) + "\n" for record in records)
    store.store_path.write_text(serialized)


def _ordered_context_ids(store: KnowledgeStore, entry_ids: list[str]) -> list[str]:
    entries = [store.get_entry(entry_id) for entry_id in entry_ids]
    entries.sort(key=lambda entry: (entry.timestamp, entry.entry_id))
    return [f"ctx:{entry.entry_id}" for entry in entries]


@pytest.mark.parametrize("prefixed", [False, True])
def test_raw_and_prefixed_context_ids_resolve_the_same_entry(tmp_path, prefixed):
    """A raw UUID and its ``ctx:`` form both resolve to the canonical key."""
    store = _store(tmp_path)
    entry_id = store.write_entry("finding", "visible finding", "jeff")
    requested_id = f"ctx:{entry_id}" if prefixed else entry_id

    result = get_context(store, "lummy", requested_id)

    assert result["context_id"] == f"ctx:{entry_id}"
    assert result["entry"]["entry_id"] == entry_id
    assert "provenance" not in result


def test_project_memory_keys_round_trip_to_exact_authoritative_entries(tmp_path):
    """Every read-time routing key resolves to the record it summarizes, even when the stored UUID uses
    uppercase characters."""
    workspace_id = "round-trip"
    workspace_root = tmp_path / workspace_id
    store = KnowledgeStore(str(workspace_root / "knowledge_store.jsonl"))
    canonical_id = store.write_entry("finding", "canonical", "jeff")
    uppercase_id = "A72910BC-1234-4ABC-8DEF-1234567890AB"
    uppercase_entry = store.get_entry(canonical_id).to_dict()
    uppercase_entry["entry_id"] = uppercase_id
    uppercase_entry["content"] = "migrated uppercase"
    with store.store_path.open("a", encoding="utf-8") as store_file:
        store_file.write(json.dumps(uppercase_entry) + "\n")

    memory_records = build_project_memory_view(store, "lummy")["records"]
    resolved = {
        record["context_id"]: get_context(store, "lummy", record["context_id"])
        for record in memory_records
    }

    assert len(memory_records) == 2
    assert {record["context_id"]: record["summary"] for record in memory_records} == {
        f"ctx:{canonical_id}": "canonical",
        f"ctx:{uppercase_id}": "migrated uppercase",
    }
    assert all("error" not in result for result in resolved.values())
    assert {
        context_id: (result["entry"]["entry_id"], result["entry"]["content"])
        for context_id, result in resolved.items()
    } == {
        f"ctx:{canonical_id}": (canonical_id, "canonical"),
        f"ctx:{uppercase_id}": (uppercase_id, "migrated uppercase"),
    }


def test_valid_missing_and_private_peer_roots_are_indistinguishable(tmp_path):
    """A valid missing UUID and a peer-private UUID return the same error."""
    store = _store(tmp_path)
    private_id = store.write_entry(
        "finding",
        "private marker must not leak",
        "jeff",
        share_scope="private",
    )
    missing_id = "00000000-0000-4000-8000-000000000000"

    missing = get_context(store, "lummy", missing_id)
    hidden = get_context(store, "lummy", private_id)

    assert missing == hidden == {
        "error": {"code": "not_found", "message": "Context not found."}
    }
    assert "private marker" not in json.dumps(hidden)


@pytest.mark.parametrize(
    "malformed",
    [
        "",
        "not-a-uuid",
        "ctx:",
        "ctx:not-a-uuid",
        "ctx:ctx:00000000-0000-4000-8000-000000000000",
    ],
)
def test_malformed_context_ids_have_a_distinct_error(tmp_path, malformed):
    """Only malformed keys return ``invalid_context_id`` instead of ``not_found``."""
    result = get_context(_store(tmp_path), "jeff", malformed)

    assert result["error"]["code"] == "invalid_context_id"


def test_visible_root_uses_the_complete_authoritative_entry_shape(tmp_path):
    """The root equals ``Entry.to_dict()`` with every authoritative field."""
    store = _store(tmp_path)
    entry_id = store.write_entry(
        "finding",
        "full content",
        "jeff",
        metadata={"tldr": "short summary", "reviewed": True},
        share_scope="org",
    )

    result = get_context(store, "lummy", entry_id)

    assert result["entry"] == store.get_entry(entry_id).to_dict()
    assert set(result["entry"]) == {
        "entry_id",
        "entry_type",
        "content",
        "source_user",
        "derived_from",
        "timestamp",
        "metadata",
        "stale",
        "share_scope",
        "source_hub",
    }


def test_provenance_contains_only_direct_parent_and_child_summaries(tmp_path):
    """Direct neighbors use #94 summaries without grandparents or grandchildren."""
    store = _store(tmp_path)
    grandparent_id = store.write_entry("observation", "grandparent", "jeff")
    parent_id = store.write_entry(
        "interpretation",
        "parent body",
        "jeff",
        derived_from=[grandparent_id],
        metadata={"tldr": " parent\nTLDR ", "summary_text": "unused parent summary"},
    )
    root_id = store.write_entry(
        "hypothesis",
        "root",
        "jeff",
        derived_from=[parent_id],
    )
    child_id = store.write_entry(
        "finding",
        "unused child body",
        "lummy",
        derived_from=[root_id],
        metadata={"summary_text": " child\nsummary "},
    )
    grandchild_id = store.write_entry(
        "recommendation",
        "grandchild",
        "lummy",
        derived_from=[child_id],
    )

    provenance = get_context(store, "jeff", root_id, include_provenance=True)["provenance"]

    assert provenance["parents"] == [{
        "timestamp": store.get_entry(parent_id).timestamp,
        "entry_type": "interpretation",
        "summary": "parent TLDR",
        "context_id": f"ctx:{parent_id}",
    }]
    assert provenance["children"] == [{
        "timestamp": store.get_entry(child_id).timestamp,
        "entry_type": "finding",
        "summary": "child summary",
        "context_id": f"ctx:{child_id}",
    }]
    returned_ids = {
        neighbor["context_id"]
        for side in ("parents", "children")
        for neighbor in provenance[side]
    }
    assert f"ctx:{grandparent_id}" not in returned_ids
    assert f"ctx:{grandchild_id}" not in returned_ids


def test_neighbor_summary_falls_back_to_normalized_content_and_caps_at_500(tmp_path):
    """Blank metadata summaries fall back to normalized content capped at 500 characters."""
    store = _store(tmp_path)
    long_content = "first\nline   " + "x" * 600
    parent_id = store.write_entry(
        "observation",
        long_content,
        "jeff",
        metadata={"tldr": "  ", "summary_text": "\n"},
    )
    root_id = store.write_entry(
        "finding",
        "root",
        "jeff",
        derived_from=[parent_id],
    )

    summary = get_context(
        store, "jeff", root_id, include_provenance=True,
    )["provenance"]["parents"][0]["summary"]

    assert summary.startswith("first line x")
    assert "\n" not in summary
    assert len(summary) == 500


def test_neighbors_order_by_timestamp_then_entry_id(tmp_path):
    """Tied parent and child timestamps use entry ID as the deterministic tiebreaker."""
    store = _store(tmp_path)
    parent_ids = [
        store.write_entry("observation", f"parent {number}", "jeff")
        for number in range(3)
    ]
    root_id = store.write_entry(
        "finding",
        "root",
        "jeff",
        derived_from=list(reversed(parent_ids)),
    )
    child_ids = [
        store.write_entry(
            "recommendation",
            f"child {number}",
            "jeff",
            derived_from=[root_id],
        )
        for number in range(3)
    ]
    tied_timestamp = "2026-08-02T12:00:00+00:00"
    _set_timestamp(store, [*parent_ids, *child_ids], tied_timestamp)

    provenance = get_context(store, "jeff", root_id, include_provenance=True)["provenance"]

    assert [row["context_id"] for row in provenance["parents"]] == [
        f"ctx:{entry_id}" for entry_id in sorted(parent_ids)
    ]
    assert [row["context_id"] for row in provenance["children"]] == [
        f"ctx:{entry_id}" for entry_id in sorted(child_ids)
    ]


def test_parent_and_child_caps_use_visible_totals_independently(tmp_path):
    """Each side keeps the newest 20 visible neighbors and hides peers from totals."""
    store = _store(tmp_path)
    visible_parent_ids = [
        store.write_entry("observation", f"parent {number}", "jeff")
        for number in range(21)
    ]
    root_id = store.write_entry(
        "finding",
        "root",
        "jeff",
        derived_from=visible_parent_ids,
    )
    visible_child_ids = []
    for number in range(21):
        child_id = store.write_entry(
            "recommendation",
            f"child {number}",
            "jeff",
            derived_from=[root_id],
        )
        visible_child_ids.append(child_id)
    store.write_entry(
        "recommendation",
        "hidden child",
        "lummy",
        derived_from=[root_id],
        share_scope="private",
    )
    expected_parents = _ordered_context_ids(store, visible_parent_ids)[-20:]
    expected_children = _ordered_context_ids(store, visible_child_ids)[-20:]

    provenance = get_context(store, "jeff", root_id, include_provenance=True)["provenance"]

    assert len(provenance["parents"]) == 20
    assert len(provenance["children"]) == 20
    assert provenance["parents_total"] == 21
    assert provenance["children_total"] == 21
    assert provenance["parents_truncated"] is True
    assert provenance["children_truncated"] is True
    assert [row["context_id"] for row in provenance["parents"]] == expected_parents
    assert [row["context_id"] for row in provenance["children"]] == expected_children


@pytest.mark.parametrize("entry_type", SUBSTANTIVE_ENTRY_TYPES)
def test_every_substantive_root_type_resolves(tmp_path, entry_type):
    """Each Project Memory entry type resolves without type-specific handling."""
    store = _store(tmp_path)
    entry_id = store.write_entry(entry_type, f"{entry_type} body", "jeff")

    result = get_context(store, "jeff", entry_id)

    assert result["entry"]["entry_type"] == entry_type


@pytest.mark.parametrize(
    "metadata,expected",
    [({}, []), ({"notebook_path": "notebooks/task.ipynb"}, ["investigation_notebook"])],
)
def test_notebook_detail_is_advertised_only_from_root_metadata(tmp_path, metadata, expected):
    """Only a usable root ``notebook_path`` advertises notebook drill-down."""
    store = _store(tmp_path)
    entry_id = store.write_entry("finding", "root", "jeff", metadata=metadata)

    result = get_context(store, "jeff", entry_id)

    assert result["available_details"] == expected


def test_null_root_metadata_does_not_break_detail_advertisement(tmp_path):
    """A hand-edited null metadata field resolves with no advertised details."""
    store = _store(tmp_path)
    entry_id = store.write_entry("finding", "root", "jeff")
    records = [json.loads(line) for line in store.store_path.read_text().splitlines()]
    records[0]["metadata"] = None
    serialized = "".join(json.dumps(record) + "\n" for record in records)
    store.store_path.write_text(serialized)

    result = get_context(store, "jeff", entry_id)

    assert result["entry"]["metadata"] is None
    assert result["available_details"] == []


@pytest.mark.parametrize("prefixed", [False, True])
def test_context_evidence_accepts_raw_and_prefixed_ids(tmp_path, prefixed):
    """Raw and ``ctx:`` IDs both authorize the same canonical notebook TOC."""
    store = _store(tmp_path)
    entry_id, notebook_path, _ = _write_evidence_entry(store)
    requested_id = f"ctx:{entry_id}" if prefixed else entry_id
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context_evidence"](
        context_id=requested_id,
        user_id="lummy",
    ))

    assert result["context_id"] == f"ctx:{entry_id}"
    assert result["notebook_path"] == notebook_path
    assert result["evidence"]["n_cells"] == 3
    assert [cell["cell_index"] for cell in result["evidence"]["cells"]] == [0, 1, 2]
    assert "source" not in result["evidence"]["cells"][1]


def test_context_evidence_returns_only_selected_stored_cells(tmp_path):
    """A valid selector returns only its requested cells, exactly as the notebook stores them."""
    store = _store(tmp_path)
    entry_id, _, notebook = _write_evidence_entry(store)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
        cells="0,2",
    ))

    assert result["evidence"]["cells"] == _stored_cells(notebook, 0, 2)


def test_context_evidence_uses_authoritative_cell_index(tmp_path):
    """A stored ``cell_index`` field cannot override the selected notebook position."""
    store = _store(tmp_path)
    entry_id, notebook_path, notebook = _write_evidence_entry(store)
    notebook["cells"][2]["cell_index"] = 999
    notebook_file = store.store_path.parent / notebook_path
    notebook_file.write_text(json.dumps(notebook), encoding="utf-8")
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
        cells="2",
    ))

    assert result["evidence"]["cells"][0]["cell_index"] == 2


def test_context_evidence_returns_full_notebook_only_for_explicit_all(tmp_path):
    """The explicit ``all`` selector returns the complete stored notebook body."""
    store = _store(tmp_path)
    entry_id, _, notebook = _write_evidence_entry(store)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
        cells="all",
    ))

    assert result["evidence"] == notebook


def test_context_evidence_reports_no_advertised_notebook(tmp_path):
    """A visible entry without notebook metadata returns ``no_evidence``."""
    store = _store(tmp_path)
    entry_id = store.write_entry("finding", "No notebook finding.", "jeff")
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
    ))

    assert result == {
        "context_id": f"ctx:{entry_id}",
        "status": "no_evidence",
        "message": "Visible context entry advertises no investigation notebook.",
    }


def test_context_evidence_missing_file_uses_relative_path_without_host_leak(tmp_path):
    """Missing evidence names its context and relative path but no host directory."""
    store = _store(tmp_path)
    relative_path = "notebooks/missing.ipynb"
    entry_id = store.write_entry(
        "finding",
        "Notebook metadata outlived its file.",
        "jeff",
        metadata={"notebook_path": relative_path},
    )
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
    ))
    serialized = json.dumps(result)

    assert result["error"] == {
        "code": "missing_evidence",
        "message": "Investigation notebook is unavailable.",
        "notebook_path": relative_path,
        "context_id": f"ctx:{entry_id}",
    }
    assert str(tmp_path) not in serialized


@pytest.mark.parametrize(
    "notebook_text",
    ["not json", json.dumps({"metadata": {"opal": {}}, "not_cells": []})],
)
def test_context_evidence_rejects_corrupt_or_non_notebook_json(tmp_path, notebook_text):
    """Unreadable JSON and JSON without a notebook cell list return invalid_evidence."""
    store = _store(tmp_path)
    entry_id, notebook_path, _ = _write_evidence_entry(store)
    (store.store_path.parent / notebook_path).write_text(notebook_text)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
    ))

    assert result["error"]["code"] == "invalid_evidence"
    assert result["error"]["notebook_path"] == notebook_path
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.parametrize(
    "selector",
    ["not-a-number", "-1", "0,0", "3", "0,,1", ",0", "0,"],
)
def test_context_evidence_rejects_invalid_cell_selectors(tmp_path, selector):
    """Malformed, negative, duplicate, empty-token, and out-of-range selectors fail."""
    store = _store(tmp_path)
    entry_id, _, _ = _write_evidence_entry(store)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
        cells=selector,
    ))

    assert result["error"]["code"] == "invalid_cells"
    assert result["error"]["context_id"] == f"ctx:{entry_id}"


@pytest.mark.parametrize(
    "notebook_path",
    ["/private/tmp/evidence.ipynb", "../evidence.ipynb", r"..\evidence.ipynb"],
)
def test_context_evidence_rejects_absolute_and_parent_paths(tmp_path, notebook_path):
    """Absolute and POSIX or Windows parent paths are refused without naming their file or a host directory."""
    store = _store(tmp_path)
    entry_id = store.write_entry(
        "finding",
        "Unsafe notebook metadata.",
        "jeff",
        metadata={"notebook_path": notebook_path},
    )
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
    ))
    serialized = json.dumps(result)

    assert result["error"]["code"] == "unsafe_evidence_path"
    assert result["error"]["context_id"] == f"ctx:{entry_id}"
    assert "evidence.ipynb" not in serialized
    assert str(tmp_path) not in serialized


def test_context_evidence_rejects_symlink_workspace_escape(tmp_path):
    """A relative path whose symlink target leaves the workspace is rejected."""
    store = _store(tmp_path)
    outside = tmp_path / "outside.ipynb"
    outside.write_text("{}", encoding="utf-8")
    notebook_dir = store.store_path.parent / "notebooks"
    notebook_dir.mkdir()
    (notebook_dir / "escape.ipynb").symlink_to(outside)
    entry_id = store.write_entry(
        "finding",
        "Symlink escape metadata.",
        "jeff",
        metadata={"notebook_path": "notebooks/escape.ipynb"},
    )
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
    ))

    assert result["error"]["code"] == "unsafe_evidence_path"


def test_context_evidence_preserves_private_owner_and_peer_visibility(tmp_path):
    """A private owner reads the notebook's contents list while a peer receives indistinguishable not-found."""
    store = _store(tmp_path)
    entry_id, notebook_path, notebook = _write_evidence_entry(
        store,
        source_user="jeff",
        share_scope="private",
    )
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    owner = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
    ))
    peer = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="lummy",
    ))

    assert owner["context_id"] == f"ctx:{entry_id}"
    assert owner.get("notebook_path") == notebook_path
    assert [(cell["cell_index"], cell["cell_type"], cell["tool"]) for cell in owner["evidence"]["cells"]] == [
        (0, "markdown", None),
        (1, "code", "get_schema"),
        (2, "code", "run_differential"),
    ]
    assert owner["evidence"]["cells"][2]["summary"] == "".join(notebook["cells"][2]["source"])
    assert peer == {"error": {"code": "not_found", "message": "Context not found."}}
    assert "notebook" not in json.dumps(peer)


def test_unscoped_legacy_reader_is_internal_only_for_private_entries(tmp_path):
    """Raw internal compatibility remains, but no public definition exposes its privacy bypass."""
    store = _store(tmp_path)
    entry_id, _, _ = _write_evidence_entry(
        store,
        source_user="jeff",
        share_scope="private",
    )
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    hidden = json.loads(executors["get_context_evidence"](
        context_id=entry_id,
        user_id="lummy",
        cells="all",
    ))
    internal = json.loads(executors["get_investigation_notebook"](
        entry_id=entry_id,
        cells="all",
    ))
    public_tool_names = {tool["function"]["name"] for tool in TOOL_DEFINITIONS}

    assert hidden["error"]["code"] == "not_found"
    assert internal["nbformat"] == 4
    assert "get_investigation_notebook" not in public_tool_names


def test_context_evidence_does_not_mutate_store_or_notebook(tmp_path):
    """Evidence reads leave knowledge and notebook bytes unchanged."""
    store = _store(tmp_path)
    entry_id, notebook_path, _ = _write_evidence_entry(store, source_user="lummy")
    notebook_file = store.store_path.parent / notebook_path
    store_before = store.store_path.read_bytes()
    notebook_before = notebook_file.read_bytes()
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    executors["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
        cells="all",
    )

    assert store.store_path.read_bytes() == store_before
    assert notebook_file.read_bytes() == notebook_before


def test_stale_root_resolves_with_stale_fields_intact(tmp_path):
    """A stale root remains resolvable with its reason and trigger unchanged."""
    store = _store(tmp_path)
    root_id = store.write_entry("finding", "old result", "jeff")
    trigger_id = store.write_entry("finding", "new result", "jeff")
    store.flag_stale(root_id, "superseded", trigger_id)

    entry = get_context(store, "jeff", root_id)["entry"]

    assert entry["stale"] is True
    assert entry["stale_reason"] == f"superseded (triggered by {trigger_id})"


def test_private_roots_allow_owner_access_and_filter_neighbors_per_entry(tmp_path):
    """Owners resolve private roots while every peer-private neighbor is independently hidden."""
    store = _store(tmp_path)
    own_parent_id = store.write_entry(
        "observation", "own private parent", "lummy", share_scope="private"
    )
    root_id = store.write_entry(
        "finding",
        "own private root",
        "lummy",
        derived_from=[own_parent_id],
        share_scope="private",
    )
    own_child_id = store.write_entry(
        "recommendation",
        "own private child",
        "lummy",
        derived_from=[root_id],
        share_scope="private",
    )
    peer_child_id = store.write_entry(
        "recommendation",
        "peer private child",
        "jeff",
        derived_from=[],
        share_scope="private",
    )

    _restore_legacy_lineage(store, peer_child_id, [root_id])

    result = get_context(store, "lummy", root_id, include_provenance=True)

    assert result["entry"]["entry_id"] == root_id
    assert [row["context_id"] for row in result["provenance"]["parents"]] == [
        f"ctx:{own_parent_id}"
    ]
    assert [row["context_id"] for row in result["provenance"]["children"]] == [
        f"ctx:{own_child_id}"
    ]


def test_context_resolution_does_not_mutate_store_bytes(tmp_path):
    """Resolving peer context leaves Knowledge Store bytes unchanged."""
    store = _store(tmp_path)
    entry_id = store.write_entry("finding", "peer finding", "lummy")
    before = store.store_path.read_bytes()

    get_context(store, "jeff", entry_id)

    assert store.store_path.read_bytes() == before


def test_legacy_root_with_private_peer_ancestor_is_not_resolvable(tmp_path):
    """A historically broad summary over a private peer source answers exactly like an unknown ID."""
    store = _store(tmp_path)
    private = store.write_entry('observation', 'private source', 'jeff', share_scope='private')
    root = store.write_entry('finding', 'legacy broad summary', 'lummy')
    _restore_legacy_lineage(store, root, [private])

    result = get_context(store, 'lummy', root, include_provenance=True)
    unknown = get_context(store, 'lummy', '00000000-0000-4000-8000-000000000000', include_provenance=True)

    assert result == unknown == {'error': {'code': 'not_found', 'message': 'Context not found.'}}


def test_raw_executor_and_fastmcp_have_parity_and_workspace_isolation(monkeypatch, tmp_path):
    """FastMCP matches the raw shape, returns the stored entry, and routes IDs only through the selected workspace."""
    import server

    first_store = _store(tmp_path, "first")
    second_store = _store(tmp_path, "second")
    entry_id = first_store.write_entry("finding", "first workspace only", "jeff")
    raw_executors = build_tool_executors(
        first_store,
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
    )
    isolated_executors = build_tool_executors(
        second_store,
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
    )
    workspaces = {
        "first": SimpleNamespace(
            store=first_store,
            data_dir=tmp_path / "data",
            schema_dir=tmp_path / "schemas",
            project_config=None,
        ),
        "second": SimpleNamespace(
            store=second_store,
            data_dir=tmp_path / "data",
            schema_dir=tmp_path / "schemas",
            project_config=None,
        ),
    }
    logged_calls = []
    monkeypatch.setattr(
        server,
        "workspaces",
        SimpleNamespace(get=lambda workspace_id: workspaces[workspace_id]),
    )
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: logged_calls.append(args))

    raw = raw_executors["get_context"](context_id=entry_id, user_id="jeff")
    fastmcp = server.get_context("first", "jeff", entry_id)
    raw_isolated = isolated_executors["get_context"](
        context_id=entry_id,
        user_id="jeff",
    )
    fastmcp_isolated = server.get_context("second", "jeff", entry_id)

    assert fastmcp == raw
    assert json.loads(fastmcp).get("entry") == first_store.get_entry(entry_id).to_dict()
    assert fastmcp_isolated == raw_isolated
    assert json.loads(fastmcp_isolated) == {"error": {"code": "not_found", "message": "Context not found."}}
    assert [call[2] for call in logged_calls] == ["get_context", "get_context"]


def test_context_evidence_raw_fastmcp_parity_and_workspace_isolation(monkeypatch, tmp_path):
    """FastMCP returns the raw executor's bytes with the selected stored cells, and cannot retrieve another
    workspace's notebook."""
    import server

    first_store = _store(tmp_path, "first-evidence")
    second_store = _store(tmp_path, "second-evidence")
    entry_id, _, notebook = _write_evidence_entry(first_store)
    raw_first = build_tool_executors(first_store, data_dir="data", schema_dir="schemas")
    raw_second = build_tool_executors(second_store, data_dir="data", schema_dir="schemas")
    workspaces = {
        "first": SimpleNamespace(
            store=first_store,
            data_dir=tmp_path / "data",
            schema_dir=tmp_path / "schemas",
            project_config=None,
        ),
        "second": SimpleNamespace(
            store=second_store,
            data_dir=tmp_path / "data",
            schema_dir=tmp_path / "schemas",
            project_config=None,
        ),
    }
    logged_calls = []
    monkeypatch.setattr(
        server,
        "workspaces",
        SimpleNamespace(get=lambda workspace_id: workspaces[workspace_id]),
    )
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: logged_calls.append(args))

    raw = raw_first["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
        cells="0,2",
    )
    fastmcp = server.get_context_evidence("first", "jeff", entry_id, "0,2")
    raw_isolated = raw_second["get_context_evidence"](
        context_id=entry_id,
        user_id="jeff",
        cells="0,2",
    )
    fastmcp_isolated = server.get_context_evidence("second", "jeff", entry_id, "0,2")

    assert fastmcp == raw
    assert json.loads(fastmcp).get("context_id") == f"ctx:{entry_id}"
    assert json.loads(fastmcp)["evidence"]["cells"] == _stored_cells(notebook, 0, 2)
    assert fastmcp_isolated == raw_isolated
    assert json.loads(fastmcp_isolated) == {"error": {"code": "not_found", "message": "Context not found."}}
    assert [call[2] for call in logged_calls] == [
        "get_context_evidence",
        "get_context_evidence",
    ]


def _restore_legacy_lineage(store, entry_id, references):
    # Historical records may predate publication scope validation. Exercise the
    # reader's defense on such records without allowing new unsafe publications.
    records = [json.loads(line) for line in store.store_path.read_text().splitlines()]
    for record in records:
        if record['entry_id'] == entry_id:
            record['derived_from'] = references
    store.store_path.write_text(''.join(json.dumps(record) + '\n' for record in records))
