"""Check what the production session reviewer durably records about an authored ruling.

Two otherwise identical recorded sessions differ only in an earlier opened private
measurement. Read the persisted source versions and provider request after close.
These checks concern exposure, before any ruling is released to another site.
"""
import hashlib
import json

import pytest
import yaml

from evals.conftest import skip_no_llm
from opal.knowledge.browser_basis import canonical
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.project_config import ProjectConfig
from opal.session_integration import SessionManager
from opal.tool_executors import build_tool_executors


pytestmark = [pytest.mark.regression, pytest.mark.eval_core]


def _workspace(path):
    config = {'project':{'name':'Fictional sensor review'}, 'users':{'lead':{}},
              'paths':{'data':str(path),'schemas':str(path),'data_root':str(path)},
              'release_destinations':{'local-sensors':{'actors':['lead'],'approval_id':'test'}},
              'germinate':{'enabled':False}}
    (path/'project.yaml').write_text(yaml.safe_dump(config))
    store = KnowledgeStore(str(path/'knowledge_store.jsonl'))
    settings = ProjectConfig(str(path))
    tools = build_tool_executors(store, data_dir=str(path), schema_dir=str(path), project_config=settings)
    manager = SessionManager(store, tools, [], path/'sessions', settings)
    return store, manager, tools


@skip_no_llm
@pytest.mark.parametrize('opened_private',[False,True])
def test_review_observes_actual_session_input(tmp_path, opened_private):
    """Require the real provider request and exact opened record to survive close with the original privacy flag.

    The capture must name the opened record at the version that was read, the SHA-256 of its canonical form,
    and the stored request must carry that record's text as well as the ruling.
    """
    store, manager, tools = _workspace(tmp_path)
    manager.start_session('lead')
    scope = 'private' if opened_private else 'workspace'
    source = store.write_entry('observation','The sensor cover has a printed triangle.', 'lead', share_scope=scope)
    payload = tools['get_finding'](entry_id=source, user_id='lead')
    manager.log_tool_call('lead','get_finding',{'entry_id':source},payload,1)
    manager.record_user_turn('lead','I have decided to pause sensor B summaries until calibration is complete.')
    manager.end_session('lead')
    manager.wait_for_reviews(raise_errors=True)
    capture_path, = (tmp_path/'sessions'/'lead'/'.review-exposure').glob('*.json')
    capture = json.loads(capture_path.read_bytes())
    raw, = capture_path.parent.glob('*.bin')
    stored = json.loads(raw.read_bytes())
    assert capture['complete'] and not capture['unknown'] and capture['private'] == opened_private
    opened_version = hashlib.sha256(canonical(store.get_entry(source).to_dict())).hexdigest()
    assert ['record', source, opened_version] in [row[:3] for row in capture['items']]
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == capture['request_sha256']
    assert any('pause sensor B' in str(message['content']) for message in stored['messages'])
    assert any('printed triangle' in str(message['content']) for message in stored['messages'])
