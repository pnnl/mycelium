"""Build an isolated fictional workspace for conversational decision contracts.

Record one of the two approved sensor turns through the same authenticated local
HTTP adapter used by a member. Each caller chooses when to dispatch the normal
review or to exercise an already-prepared payload locally.
"""
import json
from contextlib import contextmanager
from types import SimpleNamespace

from starlette.testclient import TestClient
import yaml

from opal.optimization.browser_http import PREFIX, create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.project_config import ProjectConfig
from opal.session_integration import SessionManager
from opal.tool_executors import build_tool_executors

MEMBER = 'lead'
WORKSPACE = 'sensors'
CHAT = 'member-conversation'
RULING = 'I have decided to pause sensor B summaries until calibration is complete.'
NOTE = 'The sensor cover has a printed triangle.'
ORIGIN = 'http://127.0.0.1:8791'


def workspace(path, *, enable=True):
    settings = dict(project={'name':'Fictional sensor review'}, users={MEMBER:{'role':'lead'}},
                    paths={'data':str(path), 'schemas':str(path), 'data_root':str(path)},
                    session_decisions={'enabled':enable,'roles':['lead']}, germinate={'enabled':False})
    (path/'project.yaml').write_text(yaml.safe_dump(settings))
    config = ProjectConfig(str(path))
    store = KnowledgeStore(str(path/'knowledge_store.jsonl'), browser_config=config.reload)
    tools = build_tool_executors(store, data_dir=str(path), schema_dir=str(path), project_config=config)
    manager = SessionManager(store, tools, [], path/'sessions', config, workspace_id=WORKSPACE)
    return SimpleNamespace(workspace_id=WORKSPACE, root=path, store=store, manager=manager,
                           session_mgr=manager, project_config=config, tools=tools)


@contextmanager
def member_client(ctx):
    db = LocalSessions(ctx.root/'browser-auth', ORIGIN)
    catalog = SimpleNamespace(member=lambda ws, actor: ws == WORKSPACE and actor == MEMBER, context=lambda _:ctx)
    with TestClient(create_browser_app(db, catalog), base_url=ORIGIN) as client:
        grant = db.issue(Principal(MEMBER, WORKSPACE))
        response = client.post(PREFIX+'/session/exchange', data={'grant':grant}, headers={'Origin':ORIGIN}, follow_redirects=False)
        assert response.status_code == 303
        yield client


def post(client, text, event_id, **extra):
    return client.post(f'{PREFIX}/workspaces/{WORKSPACE}/conversation/turns', headers={'Origin':ORIGIN},
                       json=dict(content=text,event_id=event_id, **extra))


def open_sensor_record(ctx, scope):
    key = ctx.store.write_entry('observation', NOTE, MEMBER, share_scope=scope)
    result = ctx.tools['get_finding'](entry_id=key, user_id=MEMBER)
    ctx.manager.log_tool_call(MEMBER, 'get_finding', {'entry_id':key}, result, 1, conversation_id=CHAT)
    return key
