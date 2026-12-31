"""Test contract: a freshly prepared workspace supports the collaboration the
pilots depend on — one researcher's entry reaches their teammate with correct
attribution, and nothing reaches across a workspace boundary.

How: two workspaces are built under one temporary data root through the real
WorkspaceRegistry, entries are written and read back through KnowledgeStore,
and the peer's view is inspected directly. No LLM is involved, so this runs in
the gate and certifies the substrate rather than any model behavior.

Out of scope: greeter ranking and phrasing, pollinate, and any Project Memory
index or context-key retrieval — this file deliberately uses only the store and
registry surface, so it stays valid independent of that work.
"""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from opal.knowledge.knowledge_store import KnowledgeStore  # noqa: E402
from opal.workspace import WorkspaceRegistry  # noqa: E402

PILOT_A = "pilot-alpha"
PILOT_B = "pilot-beta"
FINDING = "zwf1 deletion oxidizes the NADP+/NADPH pool on every carbon source."


@pytest.fixture
def registry(tmp_path: Path) -> WorkspaceRegistry:
    """A registry over an empty data root, with tool wiring stubbed out.

    The tool executors are irrelevant here: this file exercises the store and
    the per-workspace routing, not the tool surface.
    """
    return WorkspaceRegistry(
        data_root=tmp_path / "store",
        build_tool_executors=lambda *args, **kwargs: {},
        tool_definitions=[],
        project_config=None,
    )


def test_teammate_reads_a_shared_entry_with_its_author_attributed(registry):
    """User A writes a workspace-scoped finding; user B reading the same
    workspace sees the content and sees user_a as its source. This is the
    minimum collaboration guarantee a pilot depends on.
    """
    workspace = registry.get(PILOT_A)
    entry_id = workspace.store.write_entry(
        entry_type="finding",
        content=FINDING,
        source_user="user_a",
        share_scope="workspace",
    )

    visible_to_b = workspace.store.read_entries(viewer="user_b")

    assert [e.entry_id for e in visible_to_b] == [entry_id]
    assert visible_to_b[0].content == FINDING
    assert visible_to_b[0].source_user == "user_a"


def test_private_entry_stays_with_its_author(registry):
    """An entry written as private is returned to its author but withheld from
    a teammate, so share_scope is a real boundary and not a label.
    """
    workspace = registry.get(PILOT_A)
    workspace.store.write_entry(
        entry_type="observation",
        content="Rough note, not ready to share.",
        source_user="user_a",
        share_scope="private",
    )

    assert len(workspace.store.read_entries(viewer="user_a")) == 1
    assert workspace.store.read_entries(viewer="user_b") == []


def test_an_entry_id_from_one_workspace_is_unreachable_from_another(registry):
    """The entry id user A created in one pilot cannot be fetched from the other
    pilot's store, even by exact id. Workspace isolation does not depend on the
    id being unguessable.
    """
    alpha = registry.get(PILOT_A)
    beta = registry.get(PILOT_B)
    entry_id = alpha.store.write_entry(
        entry_type="finding",
        content=FINDING,
        source_user="user_a",
        share_scope="workspace",
    )

    assert alpha.store.get_entry(entry_id).content == FINDING
    with pytest.raises(KeyError):
        beta.store.get_entry(entry_id)
    assert beta.store.read_entries(viewer="user_a") == []


def test_each_workspace_owns_a_separate_store_file(registry, tmp_path):
    """Two workspaces resolve to two knowledge_store.jsonl files under their own
    roots, so one pilot's writes can never append to the other's file.
    """
    alpha = registry.get(PILOT_A)
    beta = registry.get(PILOT_B)
    alpha.store.write_entry(
        entry_type="finding", content=FINDING, source_user="user_a",
    )

    alpha_file = tmp_path / "store" / PILOT_A / "knowledge_store.jsonl"
    beta_file = tmp_path / "store" / PILOT_B / "knowledge_store.jsonl"

    assert alpha.root != beta.root
    assert FINDING in alpha_file.read_text()
    assert not beta_file.exists() or FINDING not in beta_file.read_text()


def test_concurrent_first_access_builds_one_workspace_context(tmp_path):
    """Simultaneous first requests share one store, manager, and executor build."""
    builds = []

    def build_executors(*args, **kwargs):
        builds.append(1)
        time.sleep(0.02)
        return {}

    registry = WorkspaceRegistry(
        data_root=tmp_path / "store",
        build_tool_executors=build_executors,
        tool_definitions=[],
        project_config=None,
    )

    with ThreadPoolExecutor(max_workers=8) as executor:
        contexts = list(executor.map(lambda _: registry.get(PILOT_A), range(8)))

    assert len(builds) == 1
    assert all(context is contexts[0] for context in contexts)


def test_different_workspaces_construct_in_parallel(tmp_path):
    """First access is serialized per workspace without blocking a peer workspace."""
    barrier = threading.Barrier(2)

    def build_executors(*args, **kwargs):
        barrier.wait(timeout=1.0)
        return {}

    registry = WorkspaceRegistry(
        data_root=tmp_path / "store",
        build_tool_executors=build_executors,
        tool_definitions=[],
        project_config=None,
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        contexts = list(executor.map(registry.get, [PILOT_A, PILOT_B]))

    assert {context.workspace_id for context in contexts} == {PILOT_A, PILOT_B}


def test_a_workspace_store_reopened_from_disk_keeps_attribution(tmp_path, registry):
    """Attribution survives a process restart: reopening the same file with a
    fresh KnowledgeStore still reports user_a as the author, which is what makes
    the next session's greeting able to credit the right person.
    """
    workspace = registry.get(PILOT_A)
    workspace.store.write_entry(
        entry_type="finding",
        content=FINDING,
        source_user="user_a",
        share_scope="workspace",
    )

    reopened = KnowledgeStore(
        str(tmp_path / "store" / PILOT_A / "knowledge_store.jsonl")
    )
    entries = reopened.read_entries(viewer="user_b")

    assert [e.source_user for e in entries] == ["user_a"]
    assert entries[0].content == FINDING
