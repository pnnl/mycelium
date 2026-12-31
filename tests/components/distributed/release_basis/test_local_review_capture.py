"""Check the session review's local exposure ledger before any remote provider call.

The normal session logger records the opened source and the user's ruling. At the
fixed review interval, inspect the ledger for a shared and a private source.
The deterministic checks verify capture and make no claim about model behavior.
"""
from types import SimpleNamespace
import json
import pytest

from opal.knowledge.browser_basis import canonical, sha256
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.review_journal import SessionReviewJournal
from opal.session_integration import SessionManager
from opal.distributed.session_release_basis import review_capture

pytestmark = pytest.mark.gate


@pytest.mark.parametrize('scope', ['workspace', 'private'])
def test_private_read_survives_review_context_truncation(tmp_path, scope):
    """The opened record stays in the exposure basis at the version that was read, although the review prompt
    omits the read and the record is annotated afterwards."""
    config = SimpleNamespace(raw={'release_destinations':{'local':{'actors':['member']}}})
    store = KnowledgeStore(str(tmp_path/'knowledge_store.jsonl'))
    manager = SessionManager(store, {}, [], tmp_path/'sessions', config)
    manager.start_session('member')
    source = store.write_entry('observation', 'Fictional local note.', 'member', share_scope=scope)
    result = json.dumps(store.get_visible_entry(source,'member').to_dict())
    manager.log_tool_call('member','get_finding',{'entry_id':source},result,1)
    opened_version = sha256(canonical(json.loads(result)))
    store.update_entry_metadata(source, 'annotation', 'Added after the read.')
    manager.record_user_turn('member','I have decided to pause sensor B summaries.')
    path, = (tmp_path/'sessions'/'member').glob('*.jsonl')
    journal = SessionReviewJournal(path)
    journal.next_interval(user_id='member', session_id=path.stem)
    request = dict(model='fictional', system='review', messages=[dict(role='user', content='Pause summaries.')])
    review_capture(journal, config, store, 'member', [], [], None, request,
                   expected_prompt='Pause summaries.', expected_system='review')
    ledger, = (path.parent/'.review-exposure').glob('*.json')
    state = json.loads(ledger.read_bytes())
    records = [row for row in state['items'] if row[0] == 'record']
    assert state['complete'] and state['private'] == (scope == 'private') and records == [['record',source,opened_version]]
