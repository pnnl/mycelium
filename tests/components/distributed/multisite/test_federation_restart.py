"""Verify that authenticated submit and poll survive independent source process lifetimes.

The source process opens its own store, Git projection and service credential on
each invocation. Its MCP client and server communicate through the ASGI transport.
The parent receives only the sealed reply. Institutional host isolation and TLS
are exercised separately.
"""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest

from opal.distributed import federation_peer, federation_peer_authority, federation_registry_bridge
from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_access import replace_grants
from opal.distributed.federation_exchange import answer_for_review, database, principal_key
from opal.distributed.federation_peer_server import peer_app
from opal.distributed.federation_peer_wire import call_mcp
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.relay_protocol import canonical, require
from tests.components.distributed.multisite.test_federation_peer import (
    CALL, ENDPOINT, VIEWER, Sites, _approve, refresh_question,
)

pytestmark = pytest.mark.gate


async def _serve_once(settings, operation, packet):
    cfg = SimpleNamespace(**settings['project'])
    root = Path(settings['workspace'])
    store = KnowledgeStore(root / 'knowledge_store.jsonl', hub_id='a', browser_config=lambda:cfg)
    ctx = SimpleNamespace(project_config=cfg, root=root, workspace_id='ws-a', store=store, data_dir=root / 'data')
    routes = {key:Path(path) for key,path in settings['routes'].items()}
    bindings = settings['bindings']

    def dispatch(workspace, request):
        if request['purpose'].startswith('peer_'):
            result = federation_peer_authority.peer_decision(bindings,request,local_routes=routes,
                                                              key_dir=Path(settings['credential_directory']))
        else:
            result = federation_registry_bridge.verify_request(bindings,request,local_routes=routes)
        replace_grants(workspace,result['registry_id'],result['projection_id'],result['grants'],
                       observed_at=result['observed_at'])
        require(result['authorized'], 'registry_action_denied')
        return result

    federation_peer._worker_request = federation_registry_bridge._worker_request = dispatch
    app = peer_app(ctx, ENDPOINT)
    async with app.app.router.lifespan_context(app.app):
        return await call_mcp(ENDPOINT, operation, packet, transport=httpx.ASGITransport(app=app))


def test_source_restart_after_lost_ack_and_before_display(tmp_path, monkeypatch):
    """Lose the acknowledged submission, cold-start the source, and recover exactly one signed private answer. The
    requester keeps one copy of the reviewed method text and the source charges its bytes once for both polls."""
    sites = Sites(tmp_path, monkeypatch)
    keydir = tmp_path / 'source-credentials'
    keydir.mkdir(mode=0o700)
    atomic_write(keydir / 'peer-ws-a.json',canonical(sites.private['service-a']))
    settings = dict(project=vars(sites.source.ctx.project_config), workspace=str(sites.source.ctx.root),
                    credential_directory=str(keydir), routes={k:str(v) for k,v in sites.routes.items()},
                    bindings=dict(bindings=[v for v in sites.bindings['bindings'] if v['workspace_id']=='ws-a']))
    descriptor = tmp_path / 'source-process.json'
    atomic_write(descriptor,canonical(settings))
    calls = []

    async def remote(endpoint, operation, packet, *, transport):
        require(endpoint == ENDPOINT, 'wrong_endpoint')
        process = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(descriptor), operation],
            input=packet, capture_output=True, text=True, timeout=60,
            env=dict(PATH=os.defpath, HOME=str(tmp_path), PYTHONPATH='src:.'))
        assert process.returncode == 0, process.stderr
        calls.append((operation, int(process.stderr.split('source-pid=')[-1].strip())))
        if len(calls) == 1:
            raise ConnectionError('fictional response lost after source commit')
        return process.stdout.strip()

    monkeypatch.setattr(federation_peer_authority, 'call_mcp', remote)
    assert sites.begin() == dict(request_id=CALL, status='pending')
    review = answer_for_review(sites.source.ctx,principal_key(sites.principal),CALL)
    _approve(sites.source.ctx,sites.source.key,'author','answer',sites.principal,review['content'])
    first = refresh_question(sites.caller,VIEWER,CALL)
    again = refresh_question(sites.caller,VIEWER,CALL)
    assert first == again and first['status'] == 'answered' and first['edition_status'] == 'current'
    reviewed = review['content']['answer']
    assert reviewed['text'] == ' '.join(sites.page['method']['procedure'])
    held = [entry.entry_id for entry in sites.caller.store.read_entries(viewer=VIEWER) if entry.content == reviewed['text']]
    assert held == [first['answer_id']]
    assert sites.caller.store.get_visible_entry(first['answer_id'],'other-jeff') is None
    assert [name for name,_ in calls] == ['ask_about_record','get_question_status','get_question_status']
    assert len({pid for _,pid in calls}) == 3
    with database(sites.source.ctx) as db:
        row, = db.execute('SELECT status,disclosed FROM questions').fetchall()
        assert row['status'] == 'answered' and row['disclosed'] == len(canonical(reviewed))


if __name__ == '__main__':
    settings = json.loads(Path(sys.argv[1]).read_bytes())
    print(asyncio.run(_serve_once(settings,sys.argv[2],sys.stdin.read())))
    print('source-pid=' + str(os.getpid()),file=sys.stderr)
