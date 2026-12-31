"""Test contract: generic thread membership is durable and independent of synthesis.

How: feed deterministic organization decisions through production validation and
publication, then discard caches and read memberships. Semantic routing is out of scope.
"""

from dataclasses import replace

import pytest

from opal.knowledge_store import KnowledgeStore
from opal.pollinate_batch import BatchPollinateContext, run_batch_pollination, load_batch_state

pytestmark = pytest.mark.gate


def _new_thread(entry_id):
    return dict(entry_decisions=[dict(entry_id=entry_id, action='material_update', thread_id=None,
                                     new_thread_key='import', reason='Completed validation')],
                thread_updates=[dict(thread_id=None, new_thread_key='import', title='CSV import',
                                     synthesis='Quoted newlines survive import.', open_question='',
                                     change_type='resolution', update_summary='Import check completed.',
                                     material_evidence_ids=[entry_id], objective_ids=[], novelty=0.7,
                                     scientific_importance=0.5, actionability=0.5, remaining_gap='')],
                objective_progress=[])


def test_completed_generic_thread_needs_no_objective_or_gap(tmp_path):
    """A completed ordinary workstream persists without invented objectives or unresolved questions."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    evidence = store.write_entry('finding', 'Quoted newlines survive import.', 'alice')
    context = BatchPollinateContext('project', 'Improve imports', (), (), ())
    result = run_batch_pollination(entries=store.read_entries(), context=context,
                                   complete=lambda *_: _new_thread(evidence), store=store, workspace_root=tmp_path)

    assert len(result.material_updates) == 1
    assert result.thread_states[0].open_question == ''
    assert load_batch_state(tmp_path, store)['threads'][0].version == result.thread_states[0].version


def test_attachment_survives_deleting_sidecar(tmp_path):
    """Membership-only work survives cache deletion while the semantic thread version remains stable."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    evidence = store.write_entry('finding', 'Quoted newlines survive import.', 'alice')
    context = BatchPollinateContext('project', 'Improve imports', (), (), ())
    first = run_batch_pollination(entries=store.read_entries(), context=context,
                                  complete=lambda *_: _new_thread(evidence), store=store, workspace_root=tmp_path)
    thread = first.thread_states[0]
    extra = store.write_entry('observation', 'A second fixture confirms quoted newlines.', 'bob')
    response = dict(entry_decisions=[dict(entry_id=extra, action='attach_non_material', thread_id=thread.thread_id,
                                         new_thread_key=None, reason='Corroborating fixture')],
                    thread_updates=[], objective_progress=[])
    second = run_batch_pollination(entries=[store.get_entry(extra)], context=replace(context, existing_threads=(thread,)),
                                   complete=lambda *_: response, store=store, workspace_root=tmp_path)
    (tmp_path / 'pollinate/batch_state.json').unlink()
    rebuilt = load_batch_state(tmp_path, store)['threads'][0]

    assert second.material_updates == ()
    assert rebuilt.version == thread.version
    assert extra in rebuilt.observed_entry_ids


def test_one_entry_can_attach_to_two_threads():
    """Related dispositions for different existing threads preserve both memberships."""
    from opal.pollinate_batch import ThreadState, _validate_decisions

    first = ThreadState('first', 'One', 'One', '', (), (), 'v1', '')
    second = replace(first, thread_id='second')
    decisions = [dict(entry_id='entry', action='attach_non_material', thread_id=thread.thread_id,
                      new_thread_key=None, reason='Relevant to both workstreams') for thread in (first, second)]
    validated = _validate_decisions(decisions, {'entry'}, {'first': first, 'second': second})

    assert {item.thread_id for item in validated} == {'first', 'second'}


def test_delivery_failure_does_not_block_thread_organization(tmp_path):
    """A delivery model failure leaves the thread and membership discoverable with separate failure status."""
    from opal.inbox import InboxStore
    from opal.pollinate_batch_runtime import dispatch_batch_task

    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    evidence = store.write_entry('finding', 'Quoted newlines survive import.', 'alice')

    def complete(prompt, schema, stage):
        if stage == 'recipient_message_policy':
            raise RuntimeError('delivery unavailable')
        return _new_thread(evidence)

    result = dispatch_batch_task(store=store, workspace_root=tmp_path, workspace_id='project',
                                 project_description='Improve imports', objectives=[], candidate_ids=[evidence],
                                 scan_cursor=None, recipient_profiles={'bob': {'current_goals': ['CSV import']}},
                                 inbox_store=InboxStore(tmp_path, tmp_path / 'sessions'), complete=complete)

    assert len(store.read_entries(entry_type='thread')) == 1
    assert result['delivery_status'] == 'failed'
    assert result['processed_candidates'] == 1


def test_backlog_larger_than_batch_limit_drains_without_timestamp_loss(tmp_path):
    """Eighty-one entries drain in bounded operations, including a late entry at an existing timestamp."""
    import json
    from opal.pollinate import run_pollinate_impl
    from opal.pollinate_batch_runtime import dispatch_batch_task

    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    original = [store.write_entry('finding', f'Import test {number} passed.', 'alice') for number in range(81)]
    tied_timestamp = '2026-09-01T00:00:00+00:00'
    records = [store.get_entry(entry_id).to_dict() for entry_id in original]
    for record in records:
        record['timestamp'] = tied_timestamp
    store.store_path.write_text(''.join(json.dumps(record) + '\n' for record in records))
    processed = []
    for batch_number in range(3):
        queued = run_pollinate_impl(store, tmp_path, 'test')
        if not queued['queued']:
            break
        task = store.get_entry(queued['task_entry_id'])
        ids = json.loads(task.content)['candidate_entry_ids']
        assert len(ids) <= 80
        response = dict(entry_decisions=[dict(entry_id=eid, action='ignore_redundant', thread_id=None,
                                              new_thread_key=None, reason='Fixture repetition') for eid in ids],
                        thread_updates=[], objective_progress=[])
        dispatch_batch_task(store=store, workspace_root=tmp_path, workspace_id='project', project_description='',
                            objectives=[], candidate_ids=ids, scan_cursor=None, recipient_profiles={},
                            inbox_store=None, complete=lambda *_: response)
        store.update_entry_metadata(task.entry_id, 'pollination_status', 'completed')
        processed.extend(ids)
        if batch_number == 0:
            import uuid
            from opal.knowledge_store import Entry
            late_id = str(uuid.uuid4())
            with store.locked():
                store._append_entry(Entry('finding', 'Late-arriving import test passed.', 'alice', [],
                                          late_id, tied_timestamp, {}))
            original.append(late_id)

    assert processed == original
    assert not run_pollinate_impl(store, tmp_path, 'test')['queued']


def test_roster_larger_than_delivery_limit_does_not_block_publication(tmp_path):
    """Sixty-five recipients create three bounded delivery jobs after one thread publication."""
    from opal.inbox import InboxStore
    from opal.pollinate_batch_runtime import dispatch_batch_task

    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    evidence = store.write_entry('finding', 'Quoted newlines survive import.', 'alice')
    profiles = {f'user{number}': {} for number in range(65)}
    result = dispatch_batch_task(store=store, workspace_root=tmp_path, workspace_id='project',
                 project_description='', objectives=[], candidate_ids=[evidence], scan_cursor=None,
                 recipient_profiles=profiles, inbox_store=InboxStore(tmp_path, tmp_path / 'sessions'),
                 complete=lambda prompt, schema, stage: _new_thread(evidence))

    assert len(store.read_entries(entry_type='thread')) == 1
    assert result['delivery_chunks_pending'] == 2
    assert len([entry for entry in store.read_entries(entry_type='background_task')
                if 'pending_thread_delivery' in entry.content]) == 3
