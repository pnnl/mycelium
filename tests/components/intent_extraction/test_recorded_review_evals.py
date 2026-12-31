"""Test contract: recorded ordinary conversation yields qualified incremental memory.

How: run the real intent model through journaled session reviews before and after
resume, and through quiet-period recovery. This does not test an external host's
ability to send turns it never recorded.
"""

import json
from datetime import datetime, timedelta, timezone

import pytest

from opal.core_utils import llm_credentials_configured
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager

pytestmark = [pytest.mark.regression, pytest.mark.eval_core,
              pytest.mark.skipif(not llm_credentials_configured(),
                                 reason='LLM credentials required')]


def test_resumed_review_retains_qualified_findings(tmp_path):
    """Both review intervals retain distinct findings, including the first finding's untested boundary."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    manager = SessionManager(store, {}, [], tmp_path / 'sessions')
    manager.record_user_turn('alice', 'Our parser check finished: quoted newlines survived CSV import in UTF-8 files. UTF-16 has not been tested, so this result does not establish UTF-16 support. Please retain this observation; do not launch more work.')
    manager.mark_idle('alice')
    manager.wait_for_reviews(raise_errors=True)
    first_ids = {entry.entry_id for entry in store.read_entries()}
    manager.record_user_turn('alice', 'Another completed check: duplicate header names are rejected with a clear error. Retain that independent result. No follow-up task is requested.')
    manager.mark_idle('alice')
    manager.wait_for_reviews(raise_errors=True)
    entries = store.read_entries()
    text = ' '.join(entry.content.lower() for entry in entries)

    assert first_ids and any(entry.entry_id not in first_ids for entry in entries)
    assert 'utf-16' in text and any(word in text for word in ('not', 'untested', 'unknown'))
    assert 'duplicate' in text and 'header' in text
    assert not store.read_entries(entry_type='background_task')


def test_quiet_recovery_extracts_without_lifecycle_phrases(tmp_path):
    """Ordinary recorded work becomes memory through the real model after inactivity and manager restart."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    manager = SessionManager(store, {}, [], tmp_path / 'sessions')
    manager.record_user_turn('alice', 'We verified the deployment procedure today. A staging restore succeeds only when the encryption key version matches the backup; the previous key gives an authentication failure. This is a completed check, and no investigation is needed.')
    recovered = SessionManager(store, {}, [], tmp_path / 'sessions')
    dispatched = recovered.schedule_recorded_reviews(now=datetime.now(timezone.utc) + timedelta(minutes=2))
    recovered.wait_for_reviews(raise_errors=True)
    text = ' '.join(entry.content.lower() for entry in store.read_entries())

    assert dispatched == 1
    assert 'key' in text and 'backup' in text and ('match' in text or 'same' in text)
    assert not store.read_entries(entry_type='background_task')


def test_explicit_tag_capture_is_not_repeated_by_real_review(tmp_path):
    """A real review runs once on the idle signal, sees the explicit tool capture and leaves exactly one copy of
    the tagged result. The surviving copy must be the entry the tool returned, so a capture left alone by a review
    that never ran fails, and so does a review that recaptures a result the tool reported but never wrote."""
    from opal.tool_executors import build_tool_executors, wrap_for_session
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    manager = SessionManager(store, {}, [], tmp_path / 'sessions')
    tools = wrap_for_session(build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path)),
                             store=store, session_mgr=manager, user_id='alice')
    content = 'The Atlas CSV parser preserves quoted newlines in UTF-8; UTF-16 remains untested.'
    manager.record_user_turn('alice', '#result ' + content + ' This is complete; do not launch work.')
    tagged = json.loads(tools['tag_entry'](tag='result', user_id='alice', content=content))
    manager.mark_idle('alice')
    manager.wait_for_reviews(raise_errors=True)
    journal, = (tmp_path / 'sessions' / 'alice').glob('*.jsonl')
    events = [json.loads(line)['event'] for line in journal.read_text().splitlines()]
    entries = store.read_entries(entry_type='finding', user='alice')

    assert events.count('review_completed') == 1
    assert len(entries) == 1
    assert entries[0].entry_id == tagged['entry_id']
    assert entries[0].content == content


def test_quiet_review_retains_deferral_until_later_signoff(tmp_path):
    """Quiet review retains the request without queuing it; a later sign-off queues executable work for alice,
    the person who asked, naming the Atlas import."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    manager = SessionManager(store, {}, [], tmp_path / 'sessions')
    manager.record_user_turn('alice', 'Investigate whether duplicate headers explain the Atlas import failures after I leave for the day. Do not start now.')

    manager.schedule_recorded_reviews(now=datetime.now(timezone.utc) + timedelta(minutes=2))
    manager.wait_for_reviews(raise_errors=True)
    retained_requests = store.read_entries(entry_type='open_question')
    early_tasks = store.read_entries(entry_type='background_task')
    manager.record_user_turn('alice', 'I am leaving for the day now. Please proceed with that deferred investigation.')
    manager.end_session('alice')
    manager.wait_for_reviews(raise_errors=True)
    tasks = [json.loads(entry.content) for entry in store.read_entries(entry_type='background_task')]

    assert retained_requests and not early_tasks
    assert len(tasks) == 1 and tasks[0].get('pending_investigation')
    assert 'Atlas' in tasks[0]['scope']['description']
    assert tasks[0]['scope']['consumer'] == 'alice'
