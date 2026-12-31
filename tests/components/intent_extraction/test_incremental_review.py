"""Test contract: recorded review intervals publish independently and replay safely.

How: exercise real journals and stores with deterministic parsed reviews and
injected crashes. These tests do not establish semantic extraction quality.
"""

import json

import pytest

from opal.intent_review import apply_review_result
from opal.knowledge.knowledge_store import KnowledgeStore

pytestmark = pytest.mark.gate


def _review(description):
    return dict(new_statements=[], resolutions=[], merges=[], task_scopes=[],
                cross_user_links=[], no_new_work=False, implicit_intents=[dict(description=description, entry_type='finding')])


def _session_events(tmp_path, user_id):
    """The events of the user's session logs, each log in order."""
    events = []
    for log in sorted((tmp_path / 'sessions' / user_id).glob('*.jsonl')):
        events.extend(json.loads(line) for line in log.read_text().splitlines())
    return events


def test_two_intervals_publish_later_finding_once(tmp_path):
    """A later review in the same session retains its finding and retries do not duplicate it. Each returned ID
    must resolve to its own interval's text, author and operation, and the store must hold nothing else."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    common = dict(prior_open_statements=[], user_id='alice', session_id='session', knowledge_store=store)
    first = apply_review_result(parsed=_review('first'), operation_id='interval-1', **common)
    second = apply_review_result(parsed=_review('second'), operation_id='interval-2', **common)
    repeated = apply_review_result(parsed=_review('second'), operation_id='interval-2', **common)

    published = [store.get_entry(entry_id) for entry_id in first.implicit_intent_ids + second.implicit_intent_ids]
    assert [(entry.content, entry.source_user, entry.metadata['publication_operation']) for entry in published] == [
        ('first', 'alice', 'interval-1'), ('second', 'alice', 'interval-2')]
    assert second == repeated
    assert store.count() == 2


def test_interval_rejects_unsupplied_reference_before_any_write(tmp_path):
    """A valid-looking ID outside supplied review evidence cannot produce a derived entry."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    unrelated = store.write_entry('finding', 'not supplied', 'alice')
    parsed = _review('unsupported')
    parsed['implicit_intents'][0]['derived_from'] = [unrelated]

    with pytest.raises(ValueError, match='supplied'):
        apply_review_result(parsed, [], 'alice', 'session', store,
                            operation_id='interval', allowed_reference_ids=set())
    assert store.count() == 1


def test_journal_empty_completion_prevents_repeated_model_call(tmp_path, monkeypatch):
    """An empty real journal interval completes, and repeated idle without turns calls no model."""
    import opal.intent_review as review_module
    from opal.session_integration import SessionManager

    manager = SessionManager(KnowledgeStore(str(tmp_path / 'knowledge.jsonl')), {}, [], tmp_path / 'sessions')
    calls = []
    empty = _review('unused')
    empty['implicit_intents'] = []
    monkeypatch.setattr(review_module, 'llm_call', lambda **kw: calls.append(kw) or empty)
    manager.record_user_turn('alice', 'hello')
    manager.mark_idle('alice')
    manager.wait_for_reviews(raise_errors=True)
    manager.mark_idle('alice')
    manager.wait_for_reviews(raise_errors=True)

    assert len(calls) == 1
    assert manager._store.count() == 0


def test_journal_recovers_prepared_payload_after_partial_publication(tmp_path, monkeypatch):
    """Restart replays a saved model payload after an append crash without calling the model twice. The store
    reopened from disk must hold each finding once, both published under the interval's recorded operation."""
    import opal.intent_review as review_module
    from opal.session_integration import SessionManager

    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    manager = SessionManager(store, {}, [], tmp_path / 'sessions')
    calls = []
    parsed = _review('first')
    parsed['implicit_intents'].append(dict(description='second', entry_type='finding'))
    monkeypatch.setattr(review_module, 'llm_call', lambda **kw: calls.append(kw) or parsed)
    append = store._append_entry

    def crash(entry):
        append(entry)
        raise RuntimeError('interrupted')

    manager.record_user_turn('alice', 'two conclusions')
    session_id = manager.active_session_id('alice')
    monkeypatch.setattr(store, '_append_entry', crash)
    manager.mark_idle('alice')
    with pytest.raises(RuntimeError, match='interrupted'):
        manager.wait_for_reviews(raise_errors=True)
    monkeypatch.setattr(store, '_append_entry', append)
    reopened = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    restarted = SessionManager(reopened, {}, [], tmp_path / 'sessions')
    restarted._run_intent_review('alice', session_id, [], set())

    [request] = [event for event in _session_events(tmp_path, 'alice') if event['event'] == 'review_requested']
    published = KnowledgeStore(str(tmp_path / 'knowledge.jsonl')).read_entries()
    assert len(calls) == 1
    assert sorted((entry.content, entry.metadata['publication_operation']) for entry in published) == [
        ('first', request['operation_id']), ('second', request['operation_id'])]


def test_recovery_scheduler_reviews_silent_departure(tmp_path, monkeypatch):
    """A fresh manager finds recorded unreviewed turns after quiet time without idle or end calls."""
    from datetime import datetime, timedelta, timezone
    import opal.intent_review as review_module
    from opal.session_integration import SessionManager

    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    original = SessionManager(store, {}, [], tmp_path / 'sessions')
    original.record_user_turn('alice', 'The import preserves quoted newlines.')
    monkeypatch.setattr(review_module, 'llm_call', lambda **kw: _review('Quoted newlines are preserved.'))
    restarted = SessionManager(store, {}, [], tmp_path / 'sessions')
    restarted.schedule_recorded_reviews(now=datetime.now(timezone.utc) + timedelta(minutes=2))
    restarted.wait_for_reviews(raise_errors=True)

    assert [entry.content for entry in store.read_entries()] == ['Quoted newlines are preserved.']


def test_conversations_for_one_user_have_separate_recorded_turns(tmp_path):
    """Two client conversations retain distinct sessions and never mix their transcript text."""
    from opal.session_integration import SessionManager

    manager = SessionManager(KnowledgeStore(str(tmp_path / 'knowledge.jsonl')), {}, [], tmp_path / 'sessions')
    manager.record_user_turn('alice', 'first topic', conversation_id='one')
    manager.record_user_turn('alice', 'second topic', conversation_id='two')
    manager.record_assistant_turn('alice', 'first response', conversation_id='one')
    records = [[json.loads(line) for line in path.read_text().splitlines()]
               for path in (tmp_path / 'sessions/alice').glob('*.jsonl')]
    turns = {events[0]['conversation_id']: [e['content'] for e in events if e['event'] == 'turn']
             for events in records}

    assert turns == {'one': ['first topic', 'first response'], 'two': ['second topic']}


def test_host_event_retry_survives_restart_and_rejects_changed_payload(tmp_path):
    """The same host event is recorded once across restart; identity reuse with new text fails. The user's one
    log must hold exactly one turn, with the event's own identity, role and text."""
    from opal.session_integration import SessionManager

    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    manager = SessionManager(store, {}, [], tmp_path / 'sessions')
    kwargs = dict(user_id='alice', role='user', content='saved once', conversation_id='host-one', event_id='turn-1')
    first = manager.record_host_turn(**kwargs)
    restarted = SessionManager(store, {}, [], tmp_path / 'sessions')
    repeated = restarted.record_host_turn(**kwargs)
    with pytest.raises(ValueError, match='different content'):
        restarted.record_host_turn(**{**kwargs, 'content': 'different'})

    turns = [event for event in _session_events(tmp_path, 'alice') if event['event'] == 'turn']
    assert first['recorded'] is True
    assert repeated['duplicate'] is True
    assert len(list((tmp_path / 'sessions/alice').glob('*.jsonl'))) == 1
    assert [(turn['event_id'], turn['role'], turn['content']) for turn in turns] == [
        ('turn-1', 'user', 'saved once')]
