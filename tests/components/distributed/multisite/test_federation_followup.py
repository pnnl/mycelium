"""Verify that an authenticated member's follow-up decision tracks the released calculation and correction.

Use the signed source procedure, a released test claim, real Git, registered peer MCP and the member HTTP API.
The source returns its reviewed procedure deterministically. No model selection or field-host claim is made.
"""
from contextlib import closing
from pathlib import Path
import json
import sqlite3
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from opal.optimization.browser_http import PREFIX, create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal
from opal.distributed.federation_exchange import answer_for_review, database, principal_key
from opal.distributed.federation_followup import _local_measurement, _quantity
from opal.distributed.federation_origin import visible_origins
from opal.distributed.federation_publication import install_decision
from opal.distributed.federation_requester import question_for_review
from opal.distributed.federation_subscriptions import tick
from opal.distributed.relay_protocol import canonical, digest
from opal.distributed.relay_release import publish_workspace_changes
from opal.knowledge.scientific_premises import premise_state
from tests.components.distributed.multisite.test_federation_peer import CALL, QUESTION, Sites, _approve
from tests.components.distributed.multisite.test_federation_publication import _events, _orion_revision, _signed
from tests.components.distributed.multisite.test_federation_registry import PROJECT

pytestmark = pytest.mark.gate
INPUTS = Path(__file__).resolve().parents[4] / 'evals/multisite/federation/inputs'
VIEWER = 'sergei'
ORIGIN = 'http://127.0.0.1:8920'


def _method(site):
    binding = site.rules[PROJECT]['federation_feed']
    first = _orion_revision('M1', binding)
    first['historical_targets'] = [binding]
    doc = dict(id='orion', owner='author', current='M1', revisions=[first])
    site.ctx.project_config.raw['project']['method_documents'] = [doc]
    publish_workspace_changes(site.ctx)
    record, = site.ctx.store.read_entries(entry_type='finding')
    install_decision(site.ctx, _signed(site, record, PROJECT))
    publish_workspace_changes(site.ctx)
    return record, _events(site, 'restricted')[1][0]


def _source_claim(sites):
    source = sites.source
    f1 = json.loads((INPUTS / 'feeds/project/initial/F1.json').read_bytes())
    source.ctx.project_config.raw['project']['feature_reports'] = [
        dict(id='orion-feature', owner='author', text=f1['text'], condition='Orion paired runs only.',
             limitations=f1['limitation'], method_document_id='orion', method_revision='M1',
             targets=[source.rules[PROJECT]['federation_feed']])]
    publish_workspace_changes(source.ctx, limit=40)
    record, = [r for r in source.ctx.store.read_entries() if r.metadata.get('federation_feature_report') == 'orion-feature']
    install_decision(source.ctx, _signed(source, record, PROJECT))
    publish_workspace_changes(source.ctx, limit=40)
    tick(sites.caller)
    claim, = [r for r in sites.caller.store.read_entries(viewer=VIEWER) if r.content == f1['text']]
    return claim


def _local_inputs(ctx):
    config = ctx.project_config
    config.project_objectives = []
    folder = INPUTS / 'roles/utk'
    rule = json.loads((folder / 'follow-up.json').read_bytes())
    ctx.data_dir = ctx.root / 'local-data'
    ctx.data_dir.mkdir()
    (ctx.data_dir / 'readings.csv').write_bytes((folder / 'readings.csv').read_bytes())
    config.datasets = {'orion': dict(file='readings.csv', share_scope='private', source_user=VIEWER)}
    config.raw['enterprise_federation']['followup_rules'] = {
        'orion-rule': dict(rule, owner=VIEWER, dataset='orion', columns=dict(run='run', reading='reading', unit='unit'))}
    return ctx.store.write_entry('observation', (folder / 'independent-check.csv').read_text(), VIEWER)


def _correct(sites):
    ctx = sites.source.ctx
    document, = ctx.project_config.raw['project']['method_documents']
    previous = digest(canonical(sites.page))
    document['revisions'].append(_orion_revision('M2', sites.source.rules[PROJECT]['federation_feed'], previous))
    document['current'] = 'M2'
    publish_workspace_changes(ctx, limit=40)
    install_decision(ctx, _signed(sites.source, sites.record, PROJECT))
    publish_workspace_changes(ctx, limit=40)
    publish_workspace_changes(ctx, limit=40)
    tick(sites.caller)
    tick(sites.caller)
    return next(r for r in sites.caller.store.read_entries(viewer=VIEWER)
                if r.metadata.get('method', {}).get('parameters', {}).get('subtract_blank_units') == 2)


def test_member_decides_then_reconsiders_only_the_corrected_run(tmp_path, monkeypatch):
    """Sergei's two recorded decisions select 12 then exclude 10, preserve historical provenance and leave the lamp check current."""
    sites = Sites(tmp_path, monkeypatch, method_factory=_method, caller_viewer=VIEWER)
    ctx = sites.caller
    independent = _local_inputs(ctx)
    claim = _source_claim(sites)
    inputs = question_for_review(ctx, VIEWER, claim.entry_id, sites.mirror, QUESTION, CALL, sites.deadline)
    _approve(ctx, sites.caller_key, VIEWER, 'ask', inputs['subject'], inputs['content'])
    sessions = LocalSessions(tmp_path / 'sessions-auth', ORIGIN)
    catalog = SimpleNamespace(context=lambda _: ctx, member=lambda ws, u: ws == 'lab' and u in ctx.project_config.users)
    root = PREFIX + '/workspaces/lab/peer/'
    with TestClient(create_browser_app(sessions, catalog), base_url=ORIGIN) as client:
        client.headers['Origin'] = ORIGIN
        assert client.get(root + 'followup').status_code == 401
        client.post(PREFIX + '/session/exchange', data={'grant': sessions.issue(Principal(VIEWER, 'lab'))})
        def action(path, payload):
            response = client.post(root + path, json=payload)
            assert response.status_code == 200, response.text
            return response.json()
        assert [r['path'] for r in visible_origins(ctx, VIEWER, claim.entry_id) if r['mirror'] == sites.mirror] == [
            [claim.entry_id, sites.mirror]]
        ask = dict(trigger=claim.entry_id, mirror=sites.mirror, question=QUESTION, request_id=CALL, deadline=sites.deadline)
        assert action('questions', ask)['status'] == 'pending'
        review = answer_for_review(sites.source.ctx, principal_key(sites.principal), CALL)
        _approve(sites.source.ctx, sites.source.key, 'author', 'answer', sites.principal, review['content'])
        answer = action('questions', {'request_id': CALL})['answer_id']
        assert ctx.store.get_visible_entry(answer, VIEWER).content == sites.page['method']['procedure'][0]
        assert ctx.store.get_visible_entry(answer, 'other-jeff') is None
        records = PREFIX + '/workspaces/lab/records/'
        detail = client.get(records + answer).json()['record']
        assert (detail['claim_record_id'], detail['method_record_id']) == (claim.entry_id, sites.mirror)
        assert detail['method_edition'] == sites.principal['edition'] and detail['limitation'] == sites.page['limitations']
        assert detail['authorship']['producer'] == 'remote' and detail['edition_status'] == 'current'
        choose = dict(rule_id='orion-rule', method_id=sites.mirror, claim_id=claim.entry_id, answer_id=answer)
        decision = action('followup', choose)
        assert decision['readings'] == ['10','14'] and (decision['value'], decision['selected']) == ('12', True)
        assert action('followup', choose) == decision
        assert set(ctx.store.get_entry(decision['measurement_id']).derived_from) == {sites.mirror, claim.entry_id, answer}

        corrected = _correct(sites)
        reply = ctx.store.get_visible_entry(answer, VIEWER)
        # Simulate an old private reply lease. Revalidation polls the existing
        # request and reopens the exact historical method under its retained clearance.
        with closing(sqlite3.connect(ctx.root / 'federation/access.sqlite')) as db, db:
            db.execute('UPDATE private_replies SET checked=checked-301 WHERE delivery=?', (reply.metadata['federation_private_reply'],))
        assert ctx.store.get_visible_entry(answer, VIEWER) is None
        assert action('questions', {'request_id': CALL})['answer_id'] == reply.entry_id
        historical = {sites.mirror, claim.entry_id, answer, decision['measurement_id'], decision['decision_id']}
        assert set(premise_state(ctx.store).affected) == historical
        old = client.get(records + answer).json()['record']
        assert old['edition_status'] == 'historical' and old['basis_changed'] and old['method_edition'] == detail['method_edition']
        new = client.get(records + corrected.entry_id).json()['record']
        assert new['edition_kind'] == 'method' and new['edition'] == corrected.metadata['federation_edition']
        before = client.get(root + 'followup').json()['decisions']
        assert len(before) == 1 and before[0]['needs_decision'] and before[0]['correction_id'] == corrected.entry_id
        adjust = dict(rule_id='orion-rule', method_id=corrected.entry_id, prior_decision=decision['decision_id'])
        result = action('followup', adjust)
        assert (result['value'], result['selected']) == ('10', False) and result == action('followup', adjust)
        after = client.get(root + 'followup').json()['decisions']
        assert len(after) == 2 and not any(d['needs_decision'] for d in after)
        assert after[-1]['reconsiders'] == decision['decision_id']
        assert set(premise_state(ctx.store).affected) == historical
        assert independent not in historical and ctx.store.get_visible_entry(independent, VIEWER)
        with database(sites.source.ctx) as db:
            assert db.execute('SELECT count(*),sum(disclosed>0) FROM questions').fetchone()[:] == (1, 1)
        ctx.project_config.datasets.clear()
        assert client.get(root + 'followup').json()['decisions'] == []


@pytest.mark.parametrize('value', ['NaN', '1e9999999999', '1' * 41, None, True])
def test_nonfinite_and_oversized_readings_are_rejected(value):
    """Malformed measurements cannot enter the exact-decimal local comparison."""
    with pytest.raises(ValueError, match='invalid_local_quantity'):
        _quantity(value)


def test_threshold_equality_excludes_the_run(tmp_path):
    """A run with two readings averaging exactly eleven is excluded under a strictly-above-eleven rule."""
    config = SimpleNamespace(datasets={'paired':dict(file='inputs.csv')})
    ctx = SimpleNamespace(data_dir=tmp_path, store=SimpleNamespace(current_browser_config=lambda:config))
    (tmp_path / 'inputs.csv').write_text('run,reading,unit\nX,10,units\nX,12,units\n')
    rule = dict(dataset='paired', run='X', unit='units', columns=dict(run='run', reading='reading', unit='unit'),
                comparison='strictly_above', threshold=11)
    parameters = dict(statistic='arithmetic_mean', readings_per_run=2, subtract_blank_units=0, unit='units')
    result = _local_measurement(ctx, VIEWER, rule, parameters)
    assert result['value'] == result['threshold'] == '11' and not result['selected']
