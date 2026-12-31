"""Exercise a signed question and its recipient-bound reply over the production MCP protocol.

Each test uses independent workspace stores, reviewer keys, service keys and pinned local Git.
The SDK speaks Streamable HTTP to the dedicated ASGI application. The HTTP network and Linux
socket credentials are substituted locally; independent host enrollment is a field check.
"""
import base64
from copy import deepcopy
import json
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa
import httpx
import pytest

from opal.distributed import federation_peer as worker, federation_peer_authority as authority, federation_registry_bridge as bridge
from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_access import replace_grants
from opal.distributed.federation_exchange import answer_for_review, compute_inputs, database, principal_key
from opal.distributed.federation_exchange_policy import approval_document, install_approval
from opal.distributed.federation_peer_server import peer_app
from opal.distributed.federation_peer_wire import call_mcp, open_message, seal
from opal.distributed.federation_publication import install_decision
from opal.distributed.federation_registry_host import apply_policy
from opal.distributed.federation_requester import begin_question, question_for_review, refresh_question
from opal.distributed.federation_subscriptions import change_subscription, tick
from opal.distributed.origin_method import method_page
from opal.distributed.relay_protocol import canonical, digest, require
from opal.distributed.relay_release import publish_workspace_changes
from tests.components.distributed.multisite.test_federation_publication import _setup, _signed
from tests.components.distributed.multisite.test_federation_registry import PEER, PROJECT, config, git, policy, routes
from tests.components.distributed.multisite.test_federation_subscriptions import _workspace

pytestmark = pytest.mark.gate
QUESTION = 'How did you calculate the published feature?'
ENDPOINT = 'https://' + PEER + '/service-a'
CALL = 'request-unique'
VIEWER = 'local-jeff'


def _credentials():
    sign = ed25519.Ed25519PrivateKey.generate()
    encryption = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = dict(signing=base64.b64encode(sign.public_key().public_bytes_raw()).decode(),
                  encryption=encryption.public_key().public_bytes(serialization.Encoding.PEM,
                      serialization.PublicFormat.SubjectPublicKeyInfo).decode())
    private = dict(signing=base64.b64encode(sign.private_bytes_raw()).decode(),
                   encryption=encryption.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                       serialization.NoEncryption()).decode())
    return private, public


def _approve(ctx, key, actor, action, subject, content):
    m = approval_document(ctx, action, subject, content, actor, int(time.time()) + 900)
    envelope = dict(message=m, signature=base64.b64encode(key.sign(canonical(m))).decode())
    install_approval(ctx, envelope)
    return envelope


def _method(site):
    ctx = site.ctx
    data = b'row,before,after\na,10,13\nb,12,22\nc,4,20\n'
    ctx.data_dir = ctx.root / 'data'
    ctx.data_dir.mkdir()
    (ctx.data_dir / 'pairs.csv').write_bytes(data)
    ctx.project_config.datasets = {'pairs': {'file': 'pairs.csv'}}
    fingerprint = digest(data)
    page = method_page(2, [fingerprint])
    site.rules[PROJECT]['origin_methods'] = [dict(template='paired-median-method-v1', beneficiary='author',
        role='lead', input_id='pairs', input_sha256=fingerprint, released_file_hashes=[fingerprint], audience=PROJECT,
        network='enterprise', after_offset=2, edition_sha256=digest(canonical(page)))]
    publish_workspace_changes(ctx)
    method, = ctx.store.read_entries(entry_type='finding')
    install_decision(ctx, _signed(site, method, PROJECT))
    publish_workspace_changes(ctx)
    return method, page


class Sites:
    def __init__(self, root, monkeypatch, *, method_factory=_method, caller_viewer=VIEWER):
        self.viewer = caller_viewer
        self.root = root.resolve()
        self.source = _setup(root, monkeypatch)
        self.record, self.page = method_factory(self.source)
        self.caller = _workspace(self.root / 'caller', [PROJECT])
        self.caller_key = ed25519.Ed25519PrivateKey.generate()
        self.rules = policy()
        canonical_repo = self.source.host / 'repos/canonical.git'
        self.commit = git(canonical_repo, 'rev-parse', 'main').decode().strip()
        projection_repo = self.source.host / ('repos/projection-' + PROJECT + '.git')
        pins = {PROJECT: git(projection_repo, 'rev-parse', 'main').decode().strip()}
        self.bindings = dict(bindings=[
            dict(workspace_id='ws-a', registry_id='enterprise', projection_id=PROJECT,
                 bootstrap=str(self.root / ('trust-' + PROJECT)), state_dir=str(self.root / ('transport-' + PROJECT))),
            dict(workspace_id='lab', registry_id='enterprise', projection_id=PROJECT,
                 bootstrap=str(config(self.root, pins)), state_dir=str(self.root / 'caller-state'))])
        if caller_viewer != VIEWER:
            trust_path = self.root / ('bootstrap-' + PROJECT + '.json')
            trust = json.loads(trust_path.read_bytes())
            trust['subjects'][caller_viewer] = trust['subjects'].pop(VIEWER)
            atomic_write(trust_path, canonical(trust))
            self.caller.project_config.users[caller_viewer] = self.caller.project_config.users.pop(VIEWER)
        self.routes = {'https://registry.example/registry/research.git': projection_repo,
                       'https://registry.example/feeds/restricted.git': self.source.host / 'repos/feed-restricted.git'}
        self.private = {}
        service_keys = {}
        for service in ('service-a','service-b'):
            self.private[service], service_keys[service] = _credentials()
        for ctx, who, key, service in ((self.caller, self.viewer, self.caller_key,'service-b'),
                                       (self.source.ctx,'author',self.source.key,'service-a')):
            pub = base64.b64encode(key.public_key().public_bytes_raw()).decode()
            reviewer_keys = {purpose:{who:pub} for purpose in ('ask','compute','answer')}
            raw = ctx.project_config.raw
            raw['federation_release_keys'] = {who:pub}
            raw['enterprise_federation'] = dict(enabled=True, registry_id='enterprise', projections=[PROJECT],
                peer_exchange=dict(enabled=True, answer_author=who, reviewers={k:[who] for k in reviewer_keys}))
            self.private[service].update(registries={'enterprise':service_keys}, reviewers={'enterprise':{PROJECT:reviewer_keys}})
            atomic_write(self.root / ('peer-' + ctx.workspace_id + '.json'), canonical(self.private[service]))

        self.wire = []
        self.source_route = ENDPOINT
        self.after_call = None
        monkeypatch.setattr(bridge, '_worker_request', self.bridge)
        monkeypatch.setattr(worker, '_worker_request', self.bridge)
        monkeypatch.setattr(authority, 'call_mcp', self.exchange)
        change_subscription(self.caller, PROJECT, viewer=self.viewer)
        tick(self.caller)
        mirror, = self.caller.store.read_entries(user='remote_import', viewer=self.viewer)
        self.mirror = mirror.entry_id
        self.deadline = int(time.time()) + 600
        self.evidence = question_for_review(self.caller,self.viewer,self.mirror,self.mirror,QUESTION,CALL,self.deadline)
        self.clearance = _approve(self.caller,self.caller_key,self.viewer,'ask',self.evidence['subject'],self.evidence['content'])
        self.principal = dict(registry_id='enterprise',projection_id=PROJECT,feed_id='restricted',
            edition=self.evidence['subject']['edition'],organization_id='org-b',workspace_id='lab',
            service_identity='service-b',subject_id='jeff')
        inputs = compute_inputs(self.source.ctx,self.principal,
            dict(request_id=CALL,question=QUESTION,deadline=self.deadline),self.page)
        _approve(self.source.ctx,self.source.key,'author','compute',self.principal,inputs)

    def bridge(self, root, request):
        if request['purpose'].startswith('peer_'):
            result = authority.peer_decision(self.bindings, request, key_dir=self.root, local_routes=self.routes)
        else:
            result = bridge.verify_request(self.bindings, request, local_routes=self.routes)
        replace_grants(root,result['registry_id'],result['projection_id'],result['grants'],observed_at=result['observed_at'])
        require(result['authorized'],'registry_action_denied')
        return result

    async def exchange(self, endpoint, operation, packet, *, transport):
        self.wire.append((endpoint,operation,packet))
        app = peer_app(self.source.ctx, self.source_route)
        async with app.app.router.lifespan_context(app.app):
            reply = await call_mcp(endpoint, operation, packet, transport=httpx.ASGITransport(app=app))
        if self.after_call:
            self.after_call()
        return reply

    def begin(self):
        return begin_question(self.caller,self.viewer,self.mirror,self.mirror,QUESTION,CALL,self.deadline)

    def approve_answer(self):
        """Sign the source's retained draft so that the next poll carries the cleared answer."""
        review = answer_for_review(self.source.ctx,principal_key(self.principal),CALL)
        return _approve(self.source.ctx,self.source.key,'author','answer',self.principal,review['content'])

    def rotate(self, change):
        rules = deepcopy(self.rules)
        change(rules)
        update = apply_policy(self.source.host,rules,self.commit,approve_rotation=True,admit_history=[PROJECT])
        self.commit, self.rules, self.routes = update['commit'], rules, routes(self.source.host,update)


def test_two_scoped_mcp_calls_deliver_only_cleared_bytes_to_requester(tmp_path,monkeypatch):
    """Submit under the authenticated service and human, review the pending answer, then poll its exact method."""
    sites = Sites(tmp_path,monkeypatch)
    assert sites.begin() == dict(request_id=CALL,status='pending')
    review = answer_for_review(sites.source.ctx,principal_key(sites.principal),CALL)
    _approve(sites.source.ctx,sites.source.key,'author','answer',sites.principal,review['content'])
    answer = refresh_question(sites.caller,VIEWER,CALL)
    seen = sites.caller.store.get_visible_entry(answer['answer_id'],VIEWER)
    assert answer['status'] == 'answered' and seen.content == ' '.join(sites.page['method']['procedure'])
    assert sites.caller.store.get_visible_entry(answer['answer_id'],'other-jeff') is None
    assert [operation for _,operation,_ in sites.wire] == ['ask_about_record','get_question_status']
    for endpoint, operation, packet in sites.wire:
        assert endpoint == ENDPOINT and QUESTION not in packet and CALL not in packet
        message = open_message(sites.private['service-a'], packet)
        assert message['principal'] == sites.principal and message['audience'] == 'service-a'
        assert sites.mirror not in canonical(message).decode() and 'inputs' not in message['payload']
        with pytest.raises(Exception):
            open_message(sites.private['service-b'], packet)


def test_delegation_purpose_service_proof_and_live_source_binding(tmp_path,monkeypatch):
    """Reject a valid signer naming another service, different MCP purpose, wrong origin, or a stale endpoint."""
    sites = Sites(tmp_path,monkeypatch)
    sites.begin()
    _, operation, packet = sites.wire[0]
    request = dict(workspace_id='ws-a', purpose='peer_open', operation=operation,
                   endpoint_hash=digest(ENDPOINT.encode()), packet=packet)
    assert sites.bridge(sites.source.ctx.root,request)['principal'] == sites.principal
    with pytest.raises(ValueError):
        sites.bridge(sites.source.ctx.root,dict(request,operation='get_question_status'))
    m = open_message(sites.private['service-a'],packet)
    for claimed in (dict(service_identity='service-a'),dict(organization_id='org-a'),dict(subject_id='not-delegated'),
                    dict(projection_id='public'),dict(edition=[*sites.principal['edition'][:4],'1'*64])):
        changed = dict(m,principal=dict(m['principal'],**claimed))
        bad = seal(sites.private['service-b'],changed,'service-a')
        with pytest.raises((KeyError,ValueError)):
            sites.bridge(sites.source.ctx.root,dict(request,packet=bad))
    sites.rotate(lambda rules: rules['projects'][PROJECT][0].update(endpoint='https://' + PEER + '/rotated'))
    with pytest.raises(ValueError,match='peer_route_changed'):
        sites.bridge(sites.source.ctx.root,request)
    sites.source_route = 'https://' + PEER + '/rotated'
    assert refresh_question(sites.caller,VIEWER,CALL)['status'] == 'pending'
    assert sites.wire[-1][0] == sites.source_route


def test_revocation_during_response_discards_reply_and_next_send(tmp_path,monkeypatch):
    """Withhold a pending response, then a cleared answer, when the subject loses membership during its flight,
    and make no later transmission after either loss."""
    sites = Sites(tmp_path,monkeypatch)
    def revoke_subject():
        sites.rotate(lambda rules: rules['projects'][PROJECT][1].update(subjects=[]))
    sites.after_call = revoke_subject
    with pytest.raises(ValueError):
        sites.begin()
    count = len(sites.wire)
    with pytest.raises(ValueError):
        refresh_question(sites.caller,VIEWER,CALL)
    _, operation, packet = sites.wire[0]
    with pytest.raises(ValueError):
        sites.bridge(sites.source.ctx.root,dict(workspace_id='ws-a', purpose='peer_open',operation=operation,
                     endpoint_hash=digest(ENDPOINT.encode()),packet=packet))
    assert count == len(sites.wire) == 1

    sites.after_call = None
    sites.rotate(lambda rules: rules['projects'][PROJECT][1].update(subjects=['jeff']))
    sites.approve_answer()
    sites.after_call = revoke_subject
    for _ in range(2):
        with pytest.raises(ValueError):
            refresh_question(sites.caller,VIEWER,CALL)
        assert len(sites.wire) == 2
    with database(sites.source.ctx) as db:
        assert [row['status'] for row in db.execute('SELECT status FROM questions')] == ['answered']
    saved = (sites.caller.root / 'knowledge_store.jsonl').read_text().splitlines()
    assert VIEWER not in {json.loads(line)['source_user'] for line in saved}


def test_transport_rejects_unapproved_question_bytes_and_local_proof(tmp_path,monkeypatch):
    """Changing a cleared question or assigning an unreviewed request ID fails before contacting a peer."""
    sites = Sites(tmp_path,monkeypatch)
    subject = sites.evidence['subject']
    payload = dict(request_id=CALL,question=QUESTION,deadline=sites.deadline)
    request = dict(workspace_id='lab',purpose='peer_send',registry_id='enterprise',projection_id=PROJECT,
                   feed_id='restricted',edition=subject['edition'],target='service-a',viewer=VIEWER,
                   operation='ask_about_record',payload=payload,clearance=sites.clearance)
    for change in (dict(question='Send a private observation.'),dict(request_id='another'),dict(deadline=999)):
        with pytest.raises(ValueError):
            sites.bridge(sites.caller.root,dict(request,payload=dict(payload,**change)))
    changed = deepcopy(request)
    changed['clearance']['message']['workspace'] = 'ws-a'
    with pytest.raises(ValueError):
        sites.bridge(sites.caller.root,changed)
    assert sites.wire == []


def test_changed_reply_or_revoked_credential_cannot_authorize_delivery(tmp_path,monkeypatch):
    """An authentic source signature for another request and a retired encryption identity both withhold the reply,
    first while the question is pending and again once the reply carries the cleared answer."""
    sites = Sites(tmp_path,monkeypatch)
    original = sites.exchange

    async def wrong_request(endpoint, operation, packet, *, transport):
        sealed = await original(endpoint, operation, packet, transport=transport)
        answer = open_message(sites.private['service-b'],sealed)
        answer['request_sha256'] = '3' * 64
        return seal(sites.private['service-a'],answer,'service-b')

    def retire_source_key():
        keys = deepcopy(sites.private['service-b'])
        del keys['registries']['enterprise']['service-a']
        atomic_write(sites.root / 'peer-lab.json',canonical(keys))

    def poll():
        return refresh_question(sites.caller,VIEWER,CALL)

    def assert_reply_withheld(send):
        monkeypatch.setattr(authority,'call_mcp',wrong_request)
        with pytest.raises(ValueError,match='wrong_peer_reply'):
            send()
        monkeypatch.setattr(authority,'call_mcp',original)
        sites.after_call = retire_source_key
        with pytest.raises(KeyError):
            poll()
        sites.after_call = None
        atomic_write(sites.root / 'peer-lab.json',canonical(sites.private['service-b']))

    assert_reply_withheld(sites.begin)
    sites.approve_answer()
    assert_reply_withheld(poll)
    assert not sites.caller.store.read_entries(entry_type='finding',user=VIEWER,viewer=VIEWER)
    assert poll()['status'] == 'answered'


def test_reviewer_and_source_clearance_must_remain_current(tmp_path,monkeypatch):
    """A still-enrolled requesting scientist cannot receive an answer after source review or publication is revoked.
    The transport seals the signed answer only while its reviewer remains enrolled. With that reviewer enrolled
    again, revoking the published record alone withholds the source."""
    sites = Sites(tmp_path,monkeypatch)
    assert sites.begin()['status'] == 'pending'
    clearance = sites.approve_answer()
    _, operation, packet = sites.wire[0]
    reply = dict(request_id=CALL,status='answered',answer=clearance['message']['content']['answer'])
    release = dict(workspace_id='ws-a',purpose='peer_reply',operation=operation,endpoint_hash=digest(ENDPOINT.encode()),
                   packet=packet,reply=reply,clearance=clearance)
    assert sites.bridge(sites.source.ctx.root,release)['packet']
    sites.rotate(lambda rules: rules['projects'][PROJECT][0].update(subjects=[]))
    with pytest.raises(ValueError,match='wrong_answer_clearance'):
        sites.bridge(sites.source.ctx.root,release)
    with pytest.raises(ExceptionGroup):
        refresh_question(sites.caller,VIEWER,CALL)
    sites.rotate(lambda rules: rules['projects'][PROJECT][0].update(subjects=['jeff']))
    assert worker.revalidate_request(sites.source.ctx,sites.principal) == sites.page
    sites.source.ctx.store.update_entry_metadata(sites.record.entry_id, 'revoked', True)
    with pytest.raises(ValueError,match='source_unavailable'):
        worker.revalidate_request(sites.source.ctx,sites.principal)
    assert not sites.caller.store.read_entries(entry_type='finding',user=VIEWER,viewer=VIEWER)


@pytest.mark.asyncio
async def test_peer_session_lists_only_its_two_tools_and_does_not_follow_a_redirect():
    """The SDK discovers only the closed peer surface and a moved endpoint receives no redirected request."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    app = peer_app(None, ENDPOINT)
    async with app.app.router.lifespan_context(app.app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as client:
        async with streamable_http_client(ENDPOINT,http_client=client) as (read,write,_), ClientSession(read,write) as session:
            await session.initialize()
            result = await session.list_tools()
            assert {tool.name for tool in result.tools} == {'ask_about_record','get_question_status'}
            denied = await session.call_tool('workspace_files',{})
            assert denied.isError
    attempted = []

    def moved(request):
        attempted.append(str(request.url))
        return httpx.Response(307,headers={'Location':'https://elsewhere.invalid/mcp'},stream=httpx.ByteStream(b''))

    with pytest.raises(ExceptionGroup):
        await call_mcp(ENDPOINT,'get_question_status','opaque',transport=httpx.MockTransport(moved))
    assert attempted == [ENDPOINT]


def test_signed_request_rejects_workspace_finding_with_private_file_ancestry(tmp_path, monkeypatch):
    """An investigator's own private file cannot enter the review of a seemingly shared finding."""
    sites = Sites(tmp_path,monkeypatch)
    sites.caller.project_config.datasets = {'local':dict(file='local.csv',share_scope='private',source_user=VIEWER)}
    key, = sites.caller.store.publish('paired-trial-finding:private-check', [
        dict(output_id='finding',entry_type='finding',content='Possible source of this feature.',derived_from=[sites.mirror],
             metadata=dict(imported_execution_sha256='3'*64,trial_file_grants=[dict(id='local',path='local.csv')]))],
        source_user=VIEWER)
    assert sites.caller.store._index.lineage_access(key,VIEWER) == (True,True)
    with pytest.raises(ValueError,match='question_input_restricted'):
        question_for_review(sites.caller,VIEWER,key,sites.mirror,QUESTION,CALL,sites.deadline)
    assert not sites.wire


def test_pending_question_survives_local_registry_outage(tmp_path,monkeypatch):
    """Keep the same pending request during a registry outage and recover after reconnecting."""
    sites = Sites(tmp_path,monkeypatch)
    assert sites.begin()['status'] == 'pending'
    with monkeypatch.context() as temp:
        def unavailable(*a, **kw):
            raise ConnectionError()
        temp.setattr(bridge,'sync_workspace',unavailable)
        assert refresh_question(sites.caller,VIEWER,CALL) == dict(status='pending',request_id=CALL)
    assert len(sites.wire) == 1
    assert refresh_question(sites.caller,VIEWER,CALL)['status'] == 'pending'
    assert len(sites.wire) == 2


def test_missing_ack_before_source_admission_retries_signed_question(tmp_path,monkeypatch):
    """If the origin loses its archive before it can admit the question, recover by polling then resending the identical request."""
    from opal.distributed import federation_exchange
    sites = Sites(tmp_path,monkeypatch)
    def unavailable(*args):
        raise ConnectionError()
    with monkeypatch.context() as outage:
        outage.setattr(federation_exchange,'_published_page',unavailable)
        assert sites.begin()['status'] == 'pending'
    assert refresh_question(sites.caller,VIEWER,CALL)['status'] == 'pending'
    assert [op for _,op,_ in sites.wire] == ['ask_about_record','get_question_status','ask_about_record']
    signed = dict(request_id=CALL,question=QUESTION,deadline=sites.deadline)
    for _, _, packet in (sites.wire[0], sites.wire[2]):
        message = open_message(sites.private['service-a'],packet)
        assert message['payload'] == signed and message['principal'] == sites.principal
    with database(sites.source.ctx) as db:
        admitted = [dict(row) for row in db.execute('SELECT request_id,question,deadline FROM questions')]
    assert admitted == [signed]
