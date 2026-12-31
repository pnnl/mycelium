"""Verify local admission, private release and recovery after the peer transport authenticates a question.

Use a fictional published method and real Ed25519 decisions to exercise the
source journal. The provider interruption case measures only admission and
ambiguous-outcome recovery. It makes no inference or host authentication claim.
"""
import base64
import time
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from opal.distributed import federation_exchange as service
from opal.distributed.federation_access import bind_route, can_read, observe_reply, replace_grants
from opal.distributed.federation_exchange_policy import approval_document, install_approval
from opal.distributed.relay_protocol import canonical, digest

pytestmark = pytest.mark.gate


class Source:
    def __init__(self, folder, monkeypatch, mode='method'):
        self.key = Ed25519PrivateKey.generate()
        pub = base64.b64encode(self.key.public_key().public_bytes_raw()).decode()
        self.settings = dict(enabled=True, answer_mode=mode, answer_author='lead',
                             reviewers={'compute':['lead'],'answer':['lead']})
        config = SimpleNamespace(users={'lead':{}},raw={'enterprise_federation':dict(enabled=True,peer_exchange=self.settings),
                                                        'federation_release_keys':{'lead':pub}})
        self.ctx = SimpleNamespace(root=folder,workspace_id='source',store=SimpleNamespace(current_browser_config=lambda:config))
        self.page = dict(text='Pair the readings.',condition='Paired runs.',limitations='Single instrument.',
                         method=dict(procedure=['Take the arithmetic mean.'],limits=['Paired runs only.']))
        self.edition = ['enterprise','pnnl','source','method',digest(canonical(self.page))]
        self.principal = dict(registry_id='enterprise',projection_id='shared',feed_id='methods',edition=self.edition,
                              organization_id='utk',workspace_id='receiver',service_identity='utk-agent',subject_id='sergei')
        self.ask = dict(request_id='req-1',question='How were these features computed?',deadline=int(time.time())+3600)
        monkeypatch.setattr(service,'_published_page',lambda ctx,p: self.page)
        self.approve('compute', service.compute_inputs(self.ctx,self.principal,self.ask,self.page))

    def approve(self, purpose, content):
        message = approval_document(self.ctx,purpose,self.principal,content,'lead',int(time.time())+3600)
        signature = base64.b64encode(self.key.sign(canonical(message))).decode()
        return install_approval(self.ctx,dict(message=message,signature=signature))

    def request(self, operation, payload, principal=None):
        return service.handle_peer_request(self.ctx,principal or self.principal,operation,payload)

    def poll(self):
        return self.request('get_question_status',dict(request_id=self.ask['request_id']))

    def record_calculations(self, monkeypatch):
        """Keep the real calculation and list the request ID of each one performed."""
        generate, performed = service._generate, []
        def recorded(inputs):
            performed.append(inputs['request_id'])
            return generate(inputs)
        monkeypatch.setattr(service,'_generate',recorded)
        return performed


def test_source_review_idempotency_and_recipient_binding(tmp_path, monkeypatch):
    """A signed answer reaches the original caller only. Duplicate sends, polls and worker ticks, both before
    and after its release, do one calculation."""
    source = Source(tmp_path,monkeypatch)
    calculated = source.record_calculations(monkeypatch)
    ask = source.ask
    for _ in range(2):
        assert source.request('ask_about_record',ask)['status'] == 'pending'
        assert not service.work_next_question(source.ctx)
    assert source.request('ask_about_record',dict(ask,question='Different wording'))['status'] == 'conflict'
    proof = service.answer_for_review(source.ctx,service.principal_key(source.principal),ask['request_id'])
    source.approve('answer',proof['content'])
    reply = source.poll()
    assert reply['answer']['text'] == 'Take the arithmetic mean.' and reply['answer']['method'] == source.edition
    assert source.request('ask_about_record',ask) == reply
    assert not service.work_next_question(source.ctx)
    assert source.request('get_question_status',{'request_id':'req-1'},dict(source.principal,subject_id='other'))['status'] == 'declined'
    with service.database(source.ctx) as db:
        assert db.execute('SELECT count(*),sum(disclosed) FROM questions').fetchone()[:] == (1,len(canonical(reply['answer'])))
    source.settings['reviewers']['answer'] = []
    assert source.poll() == dict(request_id='req-1',status='declined')
    assert calculated == ['req-1']


def test_unknown_model_completion_cannot_charge_again(tmp_path, monkeypatch):
    """A provider interruption after a durable claim quarantines the request across retries and worker restart."""
    source = Source(tmp_path,monkeypatch,mode='model')
    calls = []
    def interrupted(inputs):
        calls.append(inputs['model'])
        raise TimeoutError()
    monkeypatch.setattr(service,'_generate',interrupted)
    assert source.request('ask_about_record',source.ask)['status'] == 'pending'
    assert not service.work_next_question(source.ctx)
    assert source.request('ask_about_record',source.ask)['status'] == 'outcome_unknown'
    assert not service.work_next_question(source.ctx)
    assert calls == [service.MODEL]


@pytest.mark.parametrize('resent_before_next_worker',[False,True])
def test_claim_abandoned_by_a_stopped_worker_cannot_charge_again(tmp_path, monkeypatch, resent_before_next_worker):
    """A worker that stops inside its provider call leaves only a durable claim. Repeated asks, polls and later
    background ticks make no second call. After its 300-second lease the claim becomes an unknown outcome, whether
    the next worker or a repeated ask reaches it first."""
    source = Source(tmp_path,monkeypatch,mode='model')
    calls = []
    def stopped(inputs):
        calls.append(inputs['request_id'])
        raise SystemExit()
    def later_call(inputs):
        calls.append('repeated ' + inputs['request_id'])
        raise TimeoutError()
    monkeypatch.setattr(service,'_generate',stopped)
    source.request('ask_about_record',source.ask)
    with pytest.raises(SystemExit):
        service.work_next_question(source.ctx)
    monkeypatch.setattr(service,'_generate',later_call)
    assert source.request('ask_about_record',source.ask)['status'] == 'pending'
    assert not service.drain_questions(source.ctx) and source.poll()['status'] == 'pending'
    with service.database(source.ctx) as db:
        db.execute('UPDATE questions SET claimed=claimed-301')
    source.poll()
    if resent_before_next_worker:
        assert source.request('ask_about_record',source.ask)['status'] == 'outcome_unknown'
    assert not service.drain_questions(source.ctx) and source.poll()['status'] == 'outcome_unknown'
    assert source.request('ask_about_record',source.ask)['status'] == 'outcome_unknown'
    assert not service.drain_questions(source.ctx) and calls == ['req-1']


def test_private_reply_needs_both_original_project_route_and_an_unexpired_source_check(tmp_path):
    """A public method or similarly named requester cannot open the project's private answer after revocation.
    The source check and the project grant each last 300 seconds, and renewing one does not extend the other."""
    edition = ['enterprise','pnnl','source','method','a'*64]
    delivery = 'b'*64
    now = time.time()
    for feed, users in [('methods',['sergei']),('public',None)]:
        bind_route(tmp_path,edition,feed)
        replace_grants(tmp_path,'enterprise',feed,{feed:users},observed_at=now)
    observe_reply(tmp_path,delivery,edition,'methods','sergei',checked=now)
    key = 'reply/'+delivery
    assert can_read(tmp_path,key,'sergei',now=now)
    assert not can_read(tmp_path,key,'other',now=now)
    replace_grants(tmp_path,'enterprise','methods',{'methods':['sergei']},observed_at=now+200)
    assert can_read(tmp_path,key,'sergei',now=now+299) and not can_read(tmp_path,key,'sergei',now=now+301)
    observe_reply(tmp_path,delivery,edition,'methods','sergei',checked=now+400)
    assert can_read(tmp_path,key,'sergei',now=now+401) and not can_read(tmp_path,key,'sergei',now=now+501)
    replace_grants(tmp_path,'enterprise','methods',{},observed_at=now+401)
    assert not can_read(tmp_path,key,'sergei',now=now+401)


def test_new_question_enters_review_before_source_approval(tmp_path, monkeypatch):
    """Retain newly worded requests, let a reviewer choose the second one, and expire the first without computing."""
    source = Source(tmp_path,monkeypatch)
    calculated = source.record_calculations(monkeypatch)
    caller = service.principal_key(source.principal)
    first = dict(source.ask, request_id='unapproved', question='Could you explain the first measurement?')
    second = dict(source.ask, request_id='review-this', question='What statistic summarizes the two readings?')
    for request in (first, second):
        assert source.request('ask_about_record', request)['status'] == 'pending'
    approval = service.computation_for_review(source.ctx, caller, second['request_id'])
    assert approval['subject'] == source.principal and approval['content']['inputs']['question'] == second['question']
    source.approve('compute', approval['content'])
    for _ in range(2):
        service.work_next_question(source.ctx)
    answer = service.answer_for_review(source.ctx,caller,second['request_id'])
    source.approve('answer',answer['content'])
    assert source.request('get_question_status',{'request_id':second['request_id']})['status'] == 'answered'
    with service.database(source.ctx) as db:
        db.execute("UPDATE questions SET deadline=0 WHERE request_id=?", (first['request_id'],))
    assert source.request('get_question_status',{'request_id':first['request_id']})['status'] == 'expired'
    with service.database(source.ctx) as db:
        drafted = [row['request_id'] for row in db.execute('SELECT request_id FROM questions WHERE draft IS NOT NULL')]
    assert calculated == drafted == [second['request_id']]


def test_transient_registry_outage_before_claim_retains_approved_work(tmp_path, monkeypatch):
    """Recover an authorized request after an authority check fails before any work has been claimed."""
    source = Source(tmp_path,monkeypatch,mode='model')
    source.request('ask_about_record',source.ask)
    def offline(ctx, principal):
        raise ConnectionError()
    monkeypatch.setattr(service,'_published_page',offline)
    assert not service.work_next_question(source.ctx)
    with service.database(source.ctx) as db:
        row, = db.execute('SELECT status,basis FROM questions')
        assert row['status'] == 'pending' and row['basis'] is None


def test_source_may_decline_without_disclosing_a_review_reason(tmp_path,monkeypatch):
    """A signed negative review of an admitted question persists a content-free decline on every later poll."""
    source = Source(tmp_path,monkeypatch)
    question = dict(source.ask,question='What calculation is still under review?')
    assert source.request('ask_about_record',question)['status'] == 'pending'
    proof = service.computation_for_review(source.ctx,service.principal_key(source.principal),question['request_id'],decline=True)
    source.approve('decline',proof['content'])
    assert source.poll() == source.poll() == {'request_id':question['request_id'],'status':'declined'}


def test_signed_compute_decision_does_not_fund_a_new_request(tmp_path,monkeypatch):
    """A new request ID with identical text needs separate source approval even after an uncertain provider outcome."""
    source = Source(tmp_path,monkeypatch,mode='model')
    calls = []
    def interrupted(inputs):
        calls.append(inputs['request_id'])
        raise ConnectionError()
    monkeypatch.setattr(service,'_generate',interrupted)
    source.request('ask_about_record',source.ask)
    assert not service.work_next_question(source.ctx)
    other = dict(source.ask,request_id='different')
    assert source.request('ask_about_record',other)['status'] == 'pending'
    assert not service.work_next_question(source.ctx) and calls == ['req-1']


def test_source_redelivery_deferred_while_archive_is_offline(tmp_path,monkeypatch):
    """A temporary authority outage after first delivery permits recovery of the same previously released answer."""
    source = Source(tmp_path,monkeypatch)
    source.request('ask_about_record',source.ask)
    review = service.answer_for_review(source.ctx,service.principal_key(source.principal),'req-1')
    source.approve('answer',review['content'])
    original = source.poll()
    def offline(ctx, principal):
        raise ConnectionError()
    with monkeypatch.context() as outage:
        outage.setattr(service,'_published_page',offline)
        assert source.poll() == dict(request_id='req-1',status='pending')
    assert source.poll() == original and original['status'] == 'answered'
