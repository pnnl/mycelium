"""Test contract: generic thread membership is durable and independent of synthesis.

How: feed deterministic organization decisions through production validation and
publication, then discard caches and read memberships. Semantic routing is out of scope.
"""

from dataclasses import asdict, replace
import json

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_batch import BatchPollinateContext, run_batch_pollination, load_batch_state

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
    """A completed ordinary workstream persists without an invented objective, unresolved question or remaining gap,
    in the returned state, the published thread and the state rebuilt from the store."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    evidence = store.write_entry('finding', 'Quoted newlines survive import.', 'alice')
    context = BatchPollinateContext('project', 'Improve imports', (), (), ())
    result = run_batch_pollination(entries=store.read_entries(), context=context,
                                   complete=lambda *_: _new_thread(evidence), store=store, workspace_root=tmp_path)

    returned = result.thread_states[0]
    published, = store.read_entries(entry_type='thread')
    rebuilt = load_batch_state(tmp_path, store)['threads'][0]
    assert len(result.material_updates) == 1 and result.objective_progress == ()
    for thread in (asdict(returned), published.metadata, asdict(rebuilt)):
        assert thread['open_question'] == thread['remaining_gap'] == ''
        assert len(thread['objective_ids']) == 0
    assert rebuilt.version == returned.version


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
    from opal.networking.pollinate_batch import ThreadState, _validate_decisions

    first = ThreadState('first', 'One', 'One', '', (), (), 'v1', '')
    second = replace(first, thread_id='second')
    decisions = [dict(entry_id='entry', action='attach_non_material', thread_id=thread.thread_id,
                      new_thread_key=None, reason='Relevant to both workstreams') for thread in (first, second)]
    validated = _validate_decisions(decisions, {'entry'}, {'first': first, 'second': second})

    assert {item.thread_id for item in validated} == {'first', 'second'}


def test_delivery_failure_does_not_block_thread_organization(tmp_path):
    """A delivery model failure leaves the thread, its material evidence and a supporting attachment readable by a
    colleague, and the delivery drain that runs the routing, queued after the dispatch as the worker queues it,
    reports that failure on its own."""
    from opal.knowledge.thread_memory import read_thread_members
    from opal.networking.inbox import InboxStore
    from opal.networking.pollinate_batch_runtime import dispatch_batch_task
    from opal.networking.pollinate_delivery_work import drain_one_delivery, queue_deliveries

    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    evidence = store.write_entry('finding', 'Quoted newlines survive import.', 'alice')
    attached = store.write_entry('observation', 'A second fixture confirms quoted newlines.', 'alice')
    organized = _new_thread(evidence)
    organized['entry_decisions'].append(dict(entry_id=attached, action='attach_non_material', thread_id=None,
                                             new_thread_key='import', reason='Corroborating fixture'))

    def complete(prompt, schema, stage):
        if stage == 'recipient_message_policy':
            raise RuntimeError('delivery unavailable')
        return organized

    profiles = {'bob': {'current_goals': ['CSV import']}}
    inbox = InboxStore(tmp_path, tmp_path / 'sessions')
    result = dispatch_batch_task(store=store, workspace_root=tmp_path, workspace_id='project',
                                 project_description='Improve imports', objectives=[],
                                 candidate_ids=[evidence, attached], scan_cursor=None, complete=complete)
    queue_deliveries(store, result['organization_entry_id'], sorted(profiles))
    routing = drain_one_delivery(store, workspace_id='project', recipient_profiles=profiles, inbox_store=inbox,
                                 complete=complete)

    thread, = store.read_entries(entry_type='thread')
    members = read_thread_members(store, thread.metadata['thread_id'], viewer='bob')['entries']
    assert {entry.entry_id for entry in members} == {evidence, attached}
    assert result['processed_candidates'] == 2
    assert routing['delivery_status'] == 'failed' and 'delivery unavailable' in routing['delivery_error']


def test_backlog_larger_than_batch_limit_drains_without_timestamp_loss(tmp_path):
    """Eighty-one entries drain in bounded operations, including a late entry at an existing timestamp."""
    from opal.networking.pollinate import run_pollinate_impl
    from opal.networking.pollinate_batch_runtime import dispatch_batch_task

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
                            objectives=[], candidate_ids=ids, scan_cursor=None, complete=lambda *_: response)
        store.update_entry_metadata(task.entry_id, 'pollination_status', 'completed')
        processed.extend(ids)
        if batch_number == 0:
            import uuid
            from opal.knowledge.knowledge_store import Entry
            late_id = str(uuid.uuid4())
            with store.locked():
                store._append_entry(Entry('finding', 'Late-arriving import test passed.', 'alice', [],
                                          late_id, tied_timestamp, {}))
            original.append(late_id)

    assert processed == original
    assert not run_pollinate_impl(store, tmp_path, 'test')['queued']


def test_roster_larger_than_delivery_limit_does_not_block_publication(tmp_path):
    """Sixty-five recipients are each placed in exactly one of three bounded delivery jobs, queued after one thread
    publication as the worker queues them. One delivery drain completes one of them, offering the thread to that
    job's recipients, and leaves the other two pending."""
    from opal.networking.inbox import InboxStore
    from opal.networking.pollinate_batch_runtime import dispatch_batch_task
    from opal.networking.pollinate_delivery_work import drain_one_delivery, queue_deliveries

    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    evidence = store.write_entry('finding', 'Quoted newlines survive import.', 'alice')
    profiles = {f'user{number}': {} for number in range(65)}
    inbox = InboxStore(tmp_path, tmp_path / 'sessions')
    result = dispatch_batch_task(store=store, workspace_root=tmp_path, workspace_id='project',
                 project_description='', objectives=[], candidate_ids=[evidence], scan_cursor=None,
                 complete=lambda prompt, schema, stage: _new_thread(evidence))
    queue_deliveries(store, result['organization_entry_id'], sorted(profiles))
    rosters = {task.entry_id: json.loads(task.content)['recipient_ids']
               for task in store.read_work_queue('delivery', ('pending',))}

    offered = []

    def abstain(prompt, schema, stage):
        offered.extend(user for user in profiles if f'"{user}"' in prompt)
        return dict(decisions=[dict(recipient_user_id=user, action='abstain', thread_id='', utility=0.1,
                                    target_advanced='', reason='No current goal', message='', evidence_entry_ids=[],
                                    alternative_thread_ids=[], alternative_summary='') for user in offered])

    routing = drain_one_delivery(store, workspace_id='project', recipient_profiles=profiles, inbox_store=inbox,
                                 complete=abstain)
    remaining = {task.entry_id for task in store.read_work_queue('delivery', ('pending',))}
    finished, = rosters.keys() - remaining

    assert len(store.read_entries(entry_type='thread')) == 1
    assert len(rosters) == 3 and len(remaining) == 2
    assert sorted(user for roster in rosters.values() for user in roster) == sorted(profiles)
    assert routing['delivery_status'] == 'completed' and sorted(offered) == sorted(rosters[finished])
