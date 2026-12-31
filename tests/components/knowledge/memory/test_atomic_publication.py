"""Test contract: dependent Knowledge Store publications become visible and recoverable together.

How: compare raw bytes, old and fresh readers, provenance, permissions and queue wakes across faults.
Out of scope: the worker's choice of publications, model reasoning and external delivery.
One test exits a subprocess abruptly while it owns an isolated temporary store.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from opal.distributed.federation_access import bind_route, remove_route, replace_grants
from opal.distributed.federation_readers import recheck_provider_inputs, shared_basis, shared_work
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.thread_memory import read_thread_members

pytestmark = pytest.mark.gate


def _thread(store, source, content="A qualified interpretation"):
    state = {"thread_id": "evidence", "material_evidence_ids": [source]}
    output = dict(output_id="version", entry_type="thread", content=content,
                  derived_from=[source], metadata={"thread_state": state})
    return store.publish("synthesis", [output], source_user="system")[0]


def _queue(store, thread, consumer):
    output = dict(output_id=consumer, entry_type="background_task",
                  content=json.dumps({"pending_investigation": True}), derived_from=[thread])
    return store.publish("schedule", [output], source_user="system")[0]


def _pending(store):
    return [entry.entry_id for entry in store.read_work_queue("investigation", ("pending",))]


def _members(store):
    return [entry.entry_id for entry in read_thread_members(store, "evidence", viewer="peer")["entries"]]


def _raw_ids(path):
    return [json.loads(line)["entry_id"] for line in path.read_bytes().splitlines() if line.strip()]


def _publish_group(staged, source):
    thread = _thread(staged, source)
    first = _queue(staged, thread, "planning")
    second = _queue(staged, thread, "review")
    return [thread, first, second]


def test_dependent_publications_commit_once_and_wake_after_visibility(tmp_path):
    """A thread and two jobs share one commit, preserving the amended source and each exact version pin."""
    path = tmp_path / "knowledge_store.jsonl"
    wakes = []
    reader = KnowledgeStore(str(path))
    store = KnowledgeStore(str(path), hub_id="science", on_background_task=lambda: wakes.append(_pending(reader)))
    source = store.write_entry("observation", "Original observation", "alice")
    store.update_entry_metadata(source, "pending_review", True)
    before = path.read_bytes()
    history = reader.read_changes()
    prior_files = set(tmp_path.iterdir())

    with store.atomic_publication() as staged:
        published = _publish_group(staged, source)
        thread, *jobs = published
        staged_history = staged.read_changes()
        assert _members(staged) == [source] and _pending(staged) == jobs
        assert staged.get_entry(thread).metadata["pending_review"] is True
        assert staged.get_entry(thread).source_hub == "science"
        assert staged.store_path.parent == tmp_path
        assert all(file.stat().st_mode & 0o077 == 0 for file in set(tmp_path.iterdir()) - prior_files)
        assert path.read_bytes() == before and wakes == []
        assert _members(reader) == [] and _pending(KnowledgeStore(str(path))) == []
        assert [row.entry_id for row in store._read_all()] == [source]

    committed = path.read_bytes()
    identity = path.stat().st_ino
    assert committed.startswith(before) and _raw_ids(path) == [source, *published]
    assert _members(reader) == [source] and _pending(reader) == jobs
    assert set(tmp_path.iterdir()) == prior_files
    store._index.path.unlink()
    rebuilt = KnowledgeStore(str(path))
    events = rebuilt.read_changes()
    assert events == staged_history and events[:2] == history
    assert [event["sequence"] for event in events] == [1, 2, 3, 4, 5]
    assert events[2]["cited_versions"] == [[source, history[-1]["effective_version"]]]
    assert all(event["cited_versions"] == [[thread, events[2]["effective_version"]]] for event in events[3:])
    assert _members(rebuilt) == [source] and _pending(rebuilt) == jobs

    with store.atomic_publication() as staged:
        assert _publish_group(staged, source) == published

    assert path.stat().st_ino == identity and path.read_bytes() == committed
    assert wakes == [jobs]


def test_payload_conflict_discards_staged_jobs_and_allows_exact_retry(tmp_path):
    """A changed payload for one identity aborts its dependent rows, leaving a clean retry with one wake."""
    path = tmp_path / "knowledge_store.jsonl"
    wakes = []
    store = KnowledgeStore(str(path), on_background_task=lambda: wakes.append(store.count()))
    source = store.write_entry("observation", "Signed source", "alice")
    thread = _thread(store, source)
    before = path.read_bytes()
    prior_files = set(tmp_path.iterdir())

    with pytest.raises(ValueError, match="changed payload"):
        with store.atomic_publication() as staged:
            _queue(staged, thread, "planning")
            _thread(staged, source, content="A different interpretation")

    assert path.read_bytes() == before and set(tmp_path.iterdir()) == prior_files
    assert _pending(KnowledgeStore(str(path))) == [] and wakes == []
    with store.atomic_publication() as staged:
        published = _publish_group(staged, source)
    assert _raw_ids(path) == [source, *published] and wakes == [4]


def test_hard_exit_never_exposes_unfinished_group(tmp_path):
    """Exit 73 immediately after a staged thread, then rebuild and replay twice with exactly one complete group."""
    path = tmp_path / "knowledge_store.jsonl"
    script = """
import os, sys
from opal.knowledge.knowledge_store import KnowledgeStore
from tests.components.knowledge.memory.test_atomic_publication import _thread
store = KnowledgeStore(sys.argv[1])
source = store.write_entry("observation", "Durable source", "alice")
with store.atomic_publication() as staged:
    _thread(staged, source)
    os._exit(73)
"""
    process = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parents[4], env={**os.environ, "PYTHONPATH": "src"})

    assert process.returncode == 73, process.stderr
    [source] = _raw_ids(path)
    assert all(file.stat().st_mode & 0o077 == 0 for file in tmp_path.glob(".mycelium-publication-*"))
    store = KnowledgeStore(str(path))
    store._index.path.unlink()
    assert _members(store) == [] and store.change_frontier() == 1
    with store.atomic_publication() as staged:
        published = _publish_group(staged, source)
    with store.atomic_publication() as staged:
        assert _publish_group(staged, source) == published

    assert _raw_ids(path) == [source, *published] and store.change_frontier() == 4


@pytest.mark.parametrize("change", ["replace", "append"])
def test_changed_canonical_source_aborts_older_group(tmp_path, change):
    """An identical-byte replacement or a reentrant append invalidates the earlier snapshot without lost writes."""
    path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(path))
    source = store.write_entry("observation", "Current source", "alice")

    with pytest.raises(RuntimeError, match="source changed"):
        with store.atomic_publication() as staged:
            _thread(staged, source)
            if change == "replace":
                replacement = tmp_path / "replacement"
                replacement.write_bytes(path.read_bytes())
                replacement.replace(path)
            else:
                KnowledgeStore(str(path)).write_entry("observation", "Newer source", "bob")
            current = path.stat().st_ino
            latest = path.read_bytes()

    assert path.stat().st_ino == current and path.read_bytes() == latest
    assert _members(store) == []


def test_staged_lifecycle_rewrite_cannot_change_history(tmp_path):
    """An attempted edit of prior metadata cannot be smuggled in with an otherwise valid append."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    source = store.write_entry("observation", "Original source", "alice", metadata={"pending_review": True})
    before = store.store_path.read_bytes()

    with pytest.raises(RuntimeError, match="cannot replace existing records"):
        with store.atomic_publication() as staged:
            staged.update_entry_metadata(source, "pending_review", False)
            _thread(staged, source)

    assert store.store_path.read_bytes() == before and store.change_frontier() == 1


def test_fsync_failure_does_not_replace_source_or_wake_worker(tmp_path, monkeypatch):
    """If the final staged file cannot be synced the old source and its queue remain the only visible state."""
    wakes = []
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"), on_background_task=lambda: wakes.append(True))
    source = store.write_entry("observation", "Original source", "alice")
    before = store.store_path.read_bytes()
    prior_files = set(tmp_path.iterdir())
    fsync = os.fsync

    def fail_staged_sync(fd):
        if os.fstat(fd).st_ino == staged.store_path.stat().st_ino:
            raise OSError("publication sync failed")
        fsync(fd)

    with pytest.raises(OSError, match="publication sync failed"):
        with store.atomic_publication() as staged:
            _publish_group(staged, source)
            monkeypatch.setattr(os, "fsync", fail_staged_sync)

    assert store.store_path.read_bytes() == before and wakes == []
    assert set(tmp_path.iterdir()) == prior_files and _pending(store) == []


def test_interruption_after_rename_reconciles_whole_group(tmp_path, monkeypatch):
    """An error syncing the directory after rename leaves a complete visible group that replays without duplicates."""
    path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(path))
    source = store.write_entry("observation", "Durable source", "alice")

    def interrupted(directory):
        assert directory == tmp_path
        raise OSError("directory sync failed")

    with monkeypatch.context() as fault:
        fault.setattr("opal.knowledge.knowledge_store._sync_directory", interrupted)
        with pytest.raises(OSError, match="directory sync failed"):
            with store.atomic_publication() as staged:
                published = _publish_group(staged, source)

    assert _raw_ids(path) == [source, *published]
    reopened = KnowledgeStore(str(path))
    assert _pending(reopened) == published[1:]
    with reopened.atomic_publication() as staged:
        assert _publish_group(staged, source) == published
    assert _raw_ids(path) == [source, *published] and reopened.change_frontier() == 4


def test_staged_visibility_uses_workspace_file_policy_and_federation_bootstrap(tmp_path):
    """Only a permitted dataset owner reads the measurement and no legacy mirror bypasses required federation."""
    from types import SimpleNamespace

    config = SimpleNamespace(users={"alice": {}, "bob": {}}, datasets={
        "sample": {"file": "sample.csv", "share_scope": "private", "source_user": "alice"},
    })
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"), federation_required=True,
                           browser_config=lambda: config)
    legacy = store.write_entry("finding", "Unverified edition", "remote_import")
    output = dict(output_id="measurement", entry_type="finding", content="Measured value",
                  metadata={"measurement": {"dataset": "sample", "path": "sample.csv"}})
    measurement = store.publish("federation-followup:example", [output], source_user="alice")[0]

    with store.atomic_publication() as staged:
        assert staged.get_visible_entry(legacy, "alice") is None
        assert staged.get_visible_entry(measurement, "alice").content == "Measured value"
        assert staged.get_visible_entry(measurement, "bob") is None
        config.datasets.clear()
        assert staged.get_visible_entry(measurement, "alice") is None


def test_federation_exposure_survives_temporary_reader_cleanup(tmp_path):
    """An edition read only while staging remains a shared dependency subject to later grant withdrawal."""
    edition = ["registry", "organization", "workspace", "record", "c" * 64]
    bind_route(tmp_path, edition, "shared")
    replace_grants(tmp_path, "registry", "workspace", {"shared": None}, observed_at=1)
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    origin = store.write_entry("observation", "Verified edition", "remote_import",
                               metadata={"federation_edition": edition})

    @shared_work
    def observe_then_revoke():
        with store.atomic_publication() as staged:
            assert staged.get_visible_entry(origin, "system").content == "Verified edition"
            assert shared_basis(staged)["federation_input_ids"] == [origin]
        assert shared_basis(store)["federation_input_ids"] == [origin]
        remove_route(tmp_path, edition, "shared")
        with pytest.raises(PermissionError, match="authority unavailable"):
            recheck_provider_inputs()

    observe_then_revoke()


def test_historical_germination_is_not_a_runnable_queue(tmp_path):
    """Preserve old task bytes while excluding the retired scheduler from a fresh index."""
    path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(path))
    key = store.write_entry("background_task", json.dumps({"pending_germination": True}), "system")
    before = path.read_bytes()

    reader = KnowledgeStore(str(path))
    assert json.loads(reader.get_entry(key).content)["pending_germination"] is True
    with pytest.raises(ValueError, match="Invalid queue kind"):
        reader.read_work_queue("germination", ("pending",))
    assert not reader._index.connection.execute("SELECT 1 FROM work_queue WHERE entry_id=?", (key,)).fetchone()
    assert path.read_bytes() == before
