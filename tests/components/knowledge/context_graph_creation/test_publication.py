"""Test contract: publication is attributable, replayable, and indexed.

How: publish through the real store, interrupt append sequences, replace source
files, and reject hidden derivation. No semantic model behavior is tested.
"""

import json

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore

pytestmark = pytest.mark.gate


def test_private_derivation_cannot_broaden_or_change_owner(tmp_path):
    """A private input permits only a private output by its authorized owner."""
    store = KnowledgeStore(str(tmp_path / "knowledge.jsonl"))
    source = store.write_entry("finding", "private", "alice", share_scope="private")

    with pytest.raises(ValueError, match="scope|visible"):
        store.write_entry("finding", "leak", "alice", derived_from=[source])
    with pytest.raises(ValueError, match="scope|visible"):
        store.write_entry("finding", "leak", "bob", derived_from=[source], share_scope="private")
    with pytest.raises(ValueError, match="scope|visible"):
        store.write_entry("finding", "transferred", "bob", viewer="alice",
                          derived_from=[source], share_scope="private")


def test_publication_replays_outputs_after_interruption(tmp_path, monkeypatch):
    """Retry finishes every output once after the first append survives a crash.

    A store reopened from disk replays the same IDs and holds each output's own text under its own identity.
    The output that survived the crash keeps its entry ID.
    """
    store = KnowledgeStore(str(tmp_path / "knowledge.jsonl"))
    labels = ["north", "south", "east"]
    outputs = [dict(output_id=label, entry_type="finding", content=f"{label} result") for label in labels]
    append = store._append_entry

    def interrupted(entry):
        append(entry)
        raise RuntimeError("crash")

    monkeypatch.setattr(store, "_append_entry", interrupted)
    with pytest.raises(RuntimeError, match="crash"):
        store.publish("operation", outputs, source_user="alice")
    monkeypatch.setattr(store, "_append_entry", append)
    survivor, = store.read_entries()
    ids = store.publish("operation", outputs, source_user="alice")
    reopened = KnowledgeStore(str(store.store_path))

    assert reopened.publish("operation", outputs, source_user="alice") == ids
    assert ids[0] == survivor.entry_id
    assert [KnowledgeStore.publication_entry_id("operation", label, source_user="alice") for label in labels] == ids
    assert [(entry.entry_id, entry.metadata["publication_operation"], entry.metadata["publication_output"], entry.content)
            for entry in reopened.read_entries()] == [
        (ids[0], "operation", "north", "north result"),
        (ids[1], "operation", "south", "south result"),
        (ids[2], "operation", "east", "east result"),
    ]


def test_material_thread_sources_cannot_bypass_private_derivation(tmp_path):
    """Thread material-source metadata receives the same scope validation as derived_from."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    private = store.write_entry('finding', 'private', 'alice', share_scope='private')
    metadata = dict(thread_state=dict(material_evidence_ids=[private]))

    with pytest.raises(ValueError, match='scope'):
        store.write_entry('thread', 'broad summary', 'alice', metadata=metadata)
    with pytest.raises(ValueError, match='visible'):
        store.publish('unsafe-thread', [dict(output_id='one', entry_type='thread', content='broad summary', metadata=metadata)], source_user='bob')

    assert store.count() == 1


def test_indexed_lookup_and_source_replacement(tmp_path, monkeypatch):
    """Warm ID reads bypass full scans, and replacement invalidates cached permissions.

    Neither the store's own scan nor an index rebuild may serve a warm read. The peer reads the shared
    record, then loses it once the replacement is private, while its owner reads it before and after.
    """
    store = KnowledgeStore(str(tmp_path / "knowledge.jsonl"))
    entry_id = store.write_entry("finding", "result", "alice")
    monkeypatch.setattr(store, "_read_all", lambda: pytest.fail("full scan"))
    scanned = store._index.scanned_records
    entry = store.get_entry(entry_id).to_dict()
    assert entry["content"] == "result"
    assert store.get_visible_entry(entry_id, "alice") is not None
    assert store.get_visible_entry(entry_id, "bob") is not None
    assert store._index.scanned_records == scanned
    entry["share_scope"] = "private"
    replacement = tmp_path / "replacement"
    replacement.write_text(json.dumps(entry) + "\n")
    replacement.replace(store.store_path)

    assert store.get_visible_entry(entry_id, "bob") is None
    assert store.get_visible_entry(entry_id, "alice") is not None


def test_page_frontier_does_not_skip_equal_timestamps(tmp_path):
    """Position pagination returns all entries once even when creation times tie."""
    store = KnowledgeStore(str(tmp_path / "knowledge.jsonl"))
    ids = [store.write_entry("finding", str(i), "alice") for i in range(5)]
    records = [store.get_entry(entry_id).to_dict() for entry_id in ids]
    for record in records:
        record['timestamp'] = records[0]['timestamp']
    store.store_path.write_text(''.join(json.dumps(record) + '\n' for record in records))
    first = store.read_page(viewer="alice", limit=2)
    second = store.read_page(viewer="alice", limit=3, cursor=first["next_cursor"])

    assert [e.entry_id for e in first["entries"] + second["entries"]] == ids
    assert second["next_cursor"] is None


def test_filtered_pages_advance_past_hidden_legacy_derivation(tmp_path):
    """A hidden ancestor suppresses descendant bodies without trapping the pagination cursor."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    private = store.write_entry('finding', 'hidden', 'bob', share_scope='private')
    descendant = store.write_entry('finding', 'legacy summary', 'alice')
    visible = store.write_entry('finding', 'visible result', 'alice')
    records = [store.get_entry(entry_id).to_dict() for entry_id in (private, descendant, visible)]
    records[1]['derived_from'] = [private]
    store.store_path.write_text(''.join(json.dumps(record) + '\n' for record in records))

    first = store.read_page(viewer='alice', limit=1)
    second = store.read_page(viewer='alice', limit=1, cursor=first['next_cursor'])

    assert first['entries'] == []
    assert [entry.entry_id for entry in second['entries']] == [visible]
    assert second['next_cursor'] is None


def test_source_replacement_during_rebuild_cannot_stamp_wrong_offsets(tmp_path, monkeypatch):
    """An atomic source replacement during a cold scan fails, then retries against the new file."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    entry_id = store.write_entry('finding', 'old', 'alice')
    changed = store.get_entry(entry_id).to_dict()
    changed['content'] = 'replacement has different bytes'
    replacement = tmp_path / 'replacement.jsonl'
    replacement.write_text(json.dumps(changed) + '\n')
    insert = store._index._insert

    def replace_after_insert(*args):
        insert(*args)
        replacement.replace(store.store_path)

    monkeypatch.setattr(store._index, '_insert', replace_after_insert)
    with pytest.raises(RuntimeError, match='changed during index rebuild'):
        store._index.rebuild()
    monkeypatch.setattr(store._index, '_insert', insert)

    assert store.get_entry(entry_id).content == changed['content']


def test_versioned_capture_preserves_file_changes_and_users(tmp_path):
    """Changed bytes and different users create distinct attributable observations."""
    from opal.agentic_analysis.analysis_capture import capture_analysis

    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    data = tmp_path / 'matrix.csv'
    data.write_text('a,b\n1,2\n')
    args = dict(file_path=str(data), n_components=2)
    result = json.dumps(dict(explained_variance_ratio=[0.7, 0.3]))
    first = capture_analysis(store, 'analyze_pca', args, result, user_id='alice')
    repeat = capture_analysis(store, 'analyze_pca', args, result, user_id='alice')
    peer = capture_analysis(store, 'analyze_pca', args, result, user_id='bob')
    data.write_text('a,b\n3,4\n')
    changed = capture_analysis(store, 'analyze_pca', args, result, user_id='alice')

    assert first == repeat
    assert len({first, peer, changed}) == 3
    assert store.get_entry(peer).source_user == 'bob'


def test_truncated_tail_recovery_preserves_complete_records(tmp_path):
    """Recovery moves only an unfinished final record into a file beside the store and preserves prior IDs."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    saved = store.write_entry('finding', 'complete', 'alice')
    fragment = b'{"entry_id": "torn'
    with store.store_path.open('ab') as target:
        target.write(fragment)
    with pytest.raises(ValueError, match='Corrupt'):
        store.get_entry(saved)
    recovered = store.recover_truncated_tail()
    quarantined = [path for path in tmp_path.iterdir() if path.read_bytes() == fragment]

    assert recovered == len(fragment)
    assert len(quarantined) == 1
    assert store.get_entry(saved).content == 'complete'


def test_relative_resource_bytes_distinguish_identical_analysis_results(tmp_path):
    """The real session capture wrapper hashes workspace-relative inputs even when returned statistics are unchanged."""
    from types import SimpleNamespace
    from opal.tool_executors import wrap_for_session
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    matrix = data_dir / 'matrix.csv'
    matrix.write_text('value\n1\n')
    logs = []
    result = json.dumps(dict(explained_variance_ratio=[1.0]))
    tools = wrap_for_session({'run_pca': lambda **kwargs: result}, store=store,
                            session_mgr=SimpleNamespace(log_tool_call=lambda **event: logs.append(event)),
                            user_id='alice', data_dir=data_dir)

    tools['run_pca'](file_path='matrix.csv')
    matrix.write_text('value\n2\n')
    tools['run_pca'](file_path='matrix.csv')
    observations = store.read_entries(entry_type='observation')

    assert len(observations) == 2
    assert observations[0].metadata['resource_versions'] != observations[1].metadata['resource_versions']
    assert all(entry.metadata['resource_consistency'] == {'matrix.csv': 'stable'} for entry in observations)


def test_resource_changed_during_analysis_is_qualified_and_not_pollinated(tmp_path):
    """A changed input cannot be advertised as a verified version of the completed analysis."""
    from types import SimpleNamespace
    from opal.tool_executors import wrap_for_session
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    source = tmp_path / 'matrix.csv'
    source.write_text('value\n1\n')

    def changing_analysis(**kwargs):
        source.write_text('value\n2\n')
        return json.dumps(dict(explained_variance_ratio=[1.0]))

    tools = wrap_for_session({'run_pca': changing_analysis}, store=store,
                            session_mgr=SimpleNamespace(log_tool_call=lambda **event: None), user_id='alice')
    result = json.loads(tools['run_pca'](file_path=str(source)))
    observation = store.read_entries(entry_type='observation')[0]

    assert observation.metadata['resource_consistency'][str(source)] == 'changed_during_analysis'
    assert observation.metadata['pending_review'] is True
    assert observation.metadata['pollinate_eligible'] is False
    assert 'changed during analysis' in result['error']


def test_independent_process_cannot_take_active_writer_lease(tmp_path):
    """A second process may not append while the original writer owns the workspace."""
    import subprocess
    import sys

    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    store.write_entry('finding', 'complete', 'alice')
    script = "from opal.knowledge.knowledge_store import KnowledgeStore; import sys; KnowledgeStore(sys.argv[1]).write_entry('finding', 'racing', 'bob')"
    result = subprocess.run([sys.executable, '-c', script, str(store.store_path)], capture_output=True, text=True,
                            env={**__import__('os').environ, 'PYTHONPATH': 'src'})

    assert result.returncode != 0
    assert 'owning writer process' in result.stderr
    assert store.count() == 1


def test_metadata_replacement_keeps_offsets_without_reparsing_history(tmp_path):
    """Growing and shrinking a record preserve later IDs, text, metadata, and a cache rebuild's equivalent results."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    ids = [store.write_entry('finding', f'Release record {number}', 'alice') for number in range(100)]
    baseline = store._index.scanned_records
    store.update_entry_metadata_fields(ids[0], {'summary_text': 'long ' * 500})
    store.update_entry_metadata_fields(ids[0], {'summary_text': 'short'})
    actual = [entry.to_dict() for entry in store.get_entries(ids, viewer='alice')]
    scans = store._index.scanned_records - baseline
    store._index.path.unlink()
    rebuilt = [entry.to_dict() for entry in store.get_entries(ids, viewer='alice')]

    assert scans == 0
    assert [(row['entry_id'], row['content']) for row in actual] == [
        (entry_id, f'Release record {number}') for number, entry_id in enumerate(ids)]
    assert actual == rebuilt
    assert actual[0]['metadata']['summary_text'] == 'short'


def test_publication_viewer_cannot_impersonate_a_private_source_owner(tmp_path):
    """A bound caller cannot gain access to private lineage by supplying its owner's attribution."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    secret = store.write_entry('finding', 'Private source', 'bob', share_scope='private')

    with pytest.raises(ValueError, match='non-visible'):
        store.write_entry('finding', 'Derived source', 'bob', derived_from=[secret],
                          share_scope='private', viewer='alice')


def test_corrupt_disposable_index_rebuilds_from_authoritative_records(tmp_path):
    """An unreadable SQLite cache is replaced without altering any authoritative source bytes."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    source = store.write_entry('finding', 'Release CSV import result', 'alice')
    original = store.store_path.read_bytes()
    store._index.connection.close()
    store._index.connection = None
    store._index.path.write_bytes(b'broken cache')
    restored = store.get_entry(source)

    assert restored.content == 'Release CSV import result'
    assert store.store_path.read_bytes() == original


def test_inferred_launch_limit_does_not_block_other_users_or_explicit_work(tmp_path):
    """One user's inferred hourly limit leaves other users and explicit requests eligible, then expires."""
    import json
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))

    def task(user, source):
        return store.write_entry('background_task', json.dumps(dict(pending_investigation=True,
                                 scope=dict(consumer=user, source=source))), 'system')

    first = task('alice', 'inferred')
    second = task('alice', 'inferred')
    peer = task('bob', 'inferred')
    explicit = task('alice', 'explicit')
    store.update_entry_metadata_fields(first, dict(investigation_status='completed', started_at='2026-09-10T10:00:00Z'))
    during = store.next_investigation(now='2026-09-10T10:30:00Z')
    store.update_entry_metadata_fields(peer, dict(investigation_status='completed', started_at='2026-09-10T10:30:00Z'))
    requested = store.next_investigation(now='2026-09-10T10:30:00Z')
    later = store.next_investigation(now='2026-09-10T11:01:00Z')

    assert during.entry_id == peer
    assert requested.entry_id == explicit
    assert later.entry_id == second
