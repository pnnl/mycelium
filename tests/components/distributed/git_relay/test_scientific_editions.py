"""Verify original method publication and exact result clearance through the local browser and Git relay.

A fixed paired dataset exercises the deterministic origin writer. Isolated post-execution
fixtures supply the result and observation for clearance tests. These tests do not certify
Linux confinement, provider reasoning, institutional authorization or a live site.
"""
from contextlib import contextmanager
import json
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest
from starlette.testclient import TestClient

from opal.agentic_analysis.background_investigator import TaskScope
from opal.knowledge.browser_basis import atomic_write
from opal.optimization.browser_http import PREFIX, create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal
from opal.distributed.imported_trial_queue import admit_imported_task
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.origin_method import method_page
from opal.distributed.relay_protocol import ADDRESS, InvalidFeed, canonical, digest
from opal.distributed.relay_receiver import receive_workspace_pages
from opal.distributed.relay_release import confirmed_local_releases, publish_workspace_changes
from opal.distributed.trial_finding import persist_completed_trial_finding
from test_relay_exchange import Network

pytestmark = pytest.mark.gate
DATA = b'row,before,after\na,10,13\nb,12,22\nc,4,20\n'


def site(root, name):
    directory = root / ('store-' + name)
    directory.mkdir()
    data = directory / 'data'
    data.mkdir()
    (data / 'readings.csv').write_bytes(DATA)
    route = dict(enabled=True, network='network', site=name, workspace='ws-' + name)
    policy = dict(approval_id='local-test', actors=['member'], inputs=[], git_feed=route)
    config = SimpleNamespace(users={'member':{'role':'scientist'}, 'reviewer':{'can_review_findings':True}},
                             project_objectives=[], datasets={'pairs':{'file':'readings.csv'}},
                             raw={'release_destinations':{'lab':policy}})
    store = KnowledgeStore(str(directory / 'store.jsonl'), hub_id=name, browser_config=lambda:config)
    return SimpleNamespace(root=directory, workspace_id='ws-' + name, store=store, data_dir=data,
                           project_config=config), policy


def spec(offset):
    hashes = [digest(DATA)]
    page = method_page(offset, hashes)
    return dict(template='paired-median-method-v1', beneficiary='member', role='scientist',
                input_id='pairs', input_sha256=digest(DATA), released_file_hashes=hashes,
                audience='lab', network='network', after_offset=offset, edition_sha256=digest(canonical(page)))


def origin_setup(root, *, replacement=False):
    network = Network(root.resolve())
    ctx, policy = site(root, 'a')
    original = spec(2)
    op = 'origin-method:' + digest(canonical([ctx.workspace_id, 'lab', original]))
    key = ctx.store.publication_entry_id(op, 'method')
    policy['origin_methods'] = [original]
    if replacement:
        previous = dict(site='a', workspace=ctx.workspace_id, page=key, version=original['edition_sha256'])
        corrected = method_page(3, [digest(DATA)], previous)
        policy['origin_methods'].append({**spec(3), 'replaces':key, 'replaces_edition':original['edition_sha256'],
                                         'edition_sha256':digest(canonical(corrected))})
    publish_workspace_changes(ctx, client=network.sender)
    return network, ctx, key


def git_events(repo):
    return [json.loads(row) for row in repo.remote('show', 'main:released.jsonl').splitlines()]


@contextmanager
def browser(ctx, viewer):
    origin = 'http://127.0.0.1:8791'
    sessions = LocalSessions(ctx.root / 'auth', origin)
    catalog = SimpleNamespace(member=lambda ws, user: ws == ctx.workspace_id and user in ctx.project_config.users,
                              context=lambda ws: ctx)
    with TestClient(create_browser_app(sessions, catalog), base_url=origin, headers={'Origin':origin}) as client:
        grant = sessions.issue(Principal(viewer, ctx.workspace_id))
        client.post(PREFIX + '/session/exchange', data={'grant':grant}, follow_redirects=False)
        yield client, PREFIX + '/workspaces/' + ctx.workspace_id


@pytest.mark.parametrize('replacement', [True, False])
def test_authenticated_owner_replaces_exact_public_method(tmp_path, replacement):
    """An authorized fresh procedure and old-version notice share a commit, while unknown wording withdraws only."""
    network, ctx, key = origin_setup(tmp_path, replacement=replacement)
    original, = git_events(network.a)
    with browser(ctx, 'member') as (client, base):
        shown = client.get(base + '/records/' + key).json()['record']
        command = dict(action='finding.replace', request_id='replace-method', confirmed=True, target_id=key,
                       record_token=shown['record_token'], target_version=shown['effective_version'],
                       text=method_page(3, [])['text'], reason='Correct the numerical offset.', evidence=[])
        response = client.post(base + '/commands', json=command)
        assert response.status_code == 200
        new = response.json()['record_id']
    publish_workspace_changes(ctx, client=network.sender, limit=100)
    publish_workspace_changes(ctx, client=network.sender, limit=100)
    rows = git_events(network.a)
    assert rows[-1]['page'] == original['page'] == key and rows[-1]['version'] == original['version']
    if replacement:
        assert [(e['kind'], e['page']) for e in rows] == [('page',key),('page',new),('superseded',key)]
        assert len(network.a.remote('show','main^:released.jsonl').splitlines()) == 1
        assert network.a.remote('show','main:pages/' + new + '@' + rows[1]['version'] + '.json') == canonical(
            method_page(3, [digest(DATA)], {k:original[k] for k in ('site','workspace','page','version')}))
    else:
        assert [(e['kind'], e['page']) for e in rows] == [('page',key),('withdrawn',key)]


def configure_trial(root, *, demo=False, reference=6, incomplete=False):
    network, origin, key = origin_setup(root)
    ctx, policy = site(root, 'b')
    ctx.project_config.raw['relay_import'] = dict(enabled=True, site='b', workspace='ws-b', network='network',
                                                   destination='lab', file_inputs=['pairs'])
    receive_workspace_pages(ctx, client=network.receiver)
    mirror, = ctx.store.read_entries(entry_type='finding')
    row_hash = digest(canonical(mirror.to_dict()))
    method = {k:mirror.metadata['remote'][k] for k in ('site','workspace','page','version')}
    data = DATA.replace(b'10,13', b'10,') if incomplete else DATA
    (ctx.data_dir / 'readings.csv').write_bytes(data)
    task = ctx.store.publication_entry_id('imported-trial:fixture','task')
    code = '# Fixed post-execution fixture. No program is launched.'
    raw = canonical(dict(quantity='signed_median_change', unit='reading units', value=reference))
    (ctx.data_dir / 'reference.json').write_bytes(raw)
    ctx.project_config.datasets['reference'] = dict(file='reference.json')
    template = dict(method=method, input_id='pairs', input_sha256=digest(data), comparison_id='reference',
                    comparison_sha256=digest(raw), network='network', audience='lab', quantity='signed_median_change',
                    unit='reading units', template='paired-median-v1', value_range=[-20,20],
                    permitted_fields=['outcome','quantity','value','unit','reference_value','reason'],
                    allowed_outcomes=['reproduced','not_reproduced','not_applicable'], allowed_reason_codes=['incomplete_pair'])
    policy.update(inputs=[['record',mirror.entry_id,row_hash],['program',task,digest(code.encode())],
                          ['file','pairs',digest(data)]], trial_editions=[template],
                  trial_reviewers=['member','reviewer'],
                  onward_grants=[dict(record=mirror.entry_id, version=row_hash, origin_network='network',
                                      destination='lab', approval_id='return-to-origin')])
    if demo:
        policy['demo_standing_approval'] = dict(mode='demo', approval_id='exact-demo',
                                                edition=template, edition_sha256=digest(canonical(template)))
    scope = TaskScope('Fixture', 'member', 'Calibration', [mirror.entry_id], 'light', 'explicit', imported_trial=True)
    actual_id = admit_imported_task(ctx, operation_id='fixture', scope=scope, mirror_id=mirror.entry_id,
                        mirror_sha256=row_hash, datasets=[dict(id='pairs', name='pairs.csv', sha256=digest(data))], code=code)
    assert actual_id == task
    isolated_post_execution_fixture(ctx, task, code, mirror.entry_id, row_hash, data, incomplete)
    finding = persist_completed_trial_finding(ctx, task)
    return network, ctx, finding, policy


def isolated_post_execution_fixture(ctx, task, code, mirror, row_hash, data, incomplete):
    """Supply only the protected storage shape expected by the post-execution reader."""
    invocation = uuid5(NAMESPACE_URL, ctx.workspace_id + '/' + task).hex
    path = ctx.root / 'confined-trials'
    path.mkdir(mode=0o700)
    folder = path / invocation
    folder.mkdir(mode=0o700)
    output = canonical(dict(quantity='signed_median_change', unit='reading units', value=None if incomplete else 8,
                            reason='incomplete_pair' if incomplete else None))
    files = dict(result=output, stdout=b'', stderr=b'')
    outputs = {}
    for name, raw in files.items():
        atomic_write(folder / name, raw)
        outputs[name] = dict(bytes=len(raw), sha256=digest(raw))
    receipt = dict(task_id=task, invocation=invocation, revision='fixture', code_sha256=digest(code.encode()),
                   capture_status='complete', exit_code=0, reason='declared_inputs_confined', observer_complete=True,
                   remote_input_unknown=False, outbound=[], opened_inputs=[mirror,'pairs'],
                   inputs=[dict(identity=mirror, name='mirror.json', sha256=row_hash),
                           dict(identity='pairs', name='pairs.csv', sha256=digest(data))], outputs=outputs)
    raw = canonical(receipt)
    atomic_write(folder / 'receipt.json', raw)
    pointer = dict(task_id=task, invocation=invocation, capture_status='complete', receipt_sha256=digest(raw), outputs=outputs)
    ctx.store.update_entry_metadata_fields(task, dict(investigation_status='completed', imported_execution=pointer))


def measured_result(outcome, *, value, reference, reason=None):
    return dict(outcome=outcome, quantity='signed_median_change', value=value, reference_value=reference,
                unit='reading units', reason=reason)


def offered_review(client, base, entry_id):
    """Return the only edition offered to this reviewer and the command that approves its exact bytes."""
    shown = client.get(base + '/records/' + entry_id).json()['record']
    edition, = shown['trial_editions']
    command = dict(action='trial.review', target_id=entry_id, record_token=shown['record_token'],
                   target_version=shown['effective_version'], destination='lab', edition_token=edition['token'],
                   request_id='approve-exactly', confirmed=True)
    return edition, command


def test_reviewed_post_execution_bytes(tmp_path):
    """Only a member with review authority whom the destination also lists can clear the full returned bytes.

    'member' is listed without review authority and 'unlisted' has review authority without a listing.
    Repeat clicks record one approval. After the offset of 2, the paired changes are 1, 8 and 14, so the
    edition reports a median of 8 against the reference of 6, cites the origin method and releases no file hash.
    """
    network, ctx, finding, policy = configure_trial(tmp_path)
    ctx.project_config.users['unlisted'] = dict(can_review_findings=True)
    method = {k:git_events(network.a)[0][k] for k in ADDRESS}
    publish_workspace_changes(ctx, client=network.receiver)
    assert git_events(network.b) == []
    with browser(ctx, 'reviewer') as (client, base):
        edition, command = offered_review(client, base, finding.entry_id)
        for viewer in ('member', 'unlisted'):
            with browser(ctx, viewer) as (other, _):
                assert other.post(base + '/commands', json=command).status_code == 403
        assert client.post(base + '/commands', json={**command, 'destination':'another'}).status_code == 403
        assert client.post(base + '/commands', json={**command, 'edition_token':'stale'}).status_code == 409
        assert client.post(base + '/commands', json=command).status_code == 200
        approved = ctx.store.change_frontier()
        assert client.post(base + '/commands', json=command).status_code == 200
        assert ctx.store.change_frontier() == approved
    publish_workspace_changes(ctx, client=network.receiver, limit=100)
    page, = git_events(network.b)
    raw = network.b.remote('show','main:pages/' + finding.entry_id + '@' + page['version'] + '.json')
    assert raw == edition['edition_utf8'].encode() and page['review'] == 'approved'
    record = json.loads(raw)
    assert record['result'] == measured_result('not_reproduced', value=8, reference=6)
    assert record['deps'] == [method] and record['file_hashes'] == []
    policy['approval_id'] = 'different-policy'
    publish_workspace_changes(ctx, client=network.receiver, limit=100)
    assert git_events(network.b)[-1]['kind'] == 'withdrawn'


@pytest.mark.parametrize(('reference','incomplete','outcome'),[(8,False,'reproduced'),(6,False,'not_reproduced'),
                                                          (6,True,'not_applicable')])
def test_exact_demo_grant_preserves_pending(tmp_path, reference, incomplete, outcome):
    """A matching fixed demonstration grant publishes the recomputed value with its original pending review.

    The complete pairs give a median of 8, compared with the supplied reference. A missing reading publishes
    neither number and names the incomplete pair as the reason.
    """
    if incomplete:
        expected = measured_result(outcome, value=None, reference=None, reason='incomplete_pair')
    else:
        expected = measured_result(outcome, value=8, reference=reference)
    network, ctx, finding, policy = configure_trial(tmp_path, demo=True, reference=reference, incomplete=incomplete)
    publish_workspace_changes(ctx, client=network.receiver, limit=100)
    page, = git_events(network.b)
    raw = network.b.remote('show', 'main:pages/' + finding.entry_id + '@' + page['version'] + '.json')
    assert json.loads(raw)['result'] == expected and page['review'] == 'pending'


def test_protected_correction_import_links_to_exact_predecessor(tmp_path):
    """A verified review and supersession bind the receiver's replacement mirror to the previous selected method.

    The link names the previous page at its published version. A supersession of any other version of that
    page leaves the replacement method unusable.
    """
    from opal.distributed.relay_import import pinned_method_edition

    network, ctx, key = origin_setup(tmp_path, replacement=True)
    original, = git_events(network.a)
    previous = {k:original[k] for k in ADDRESS}
    follower, _ = site(tmp_path, 'b')
    follower.project_config.raw['relay_import'] = dict(enabled=True, site='b', workspace='ws-b', network='network',
                                                        destination='lab', file_inputs=['pairs'])
    receive_workspace_pages(follower, client=network.receiver)
    with browser(ctx, 'member') as (client, base):
        record = client.get(base + '/records/' + key).json()['record']
        command = dict(action='finding.replace', request_id='correct-method', confirmed=True, target_id=key,
                       record_token=record['record_token'], target_version=record['effective_version'],
                       text=method_page(3, [])['text'], reason='Correct the recorded offset.', evidence=[])
        new = client.post(base + '/commands', json=command).json()['record_id']
    with browser(ctx, 'reviewer') as (client, base):
        record = client.get(base + '/records/' + new).json()['record']
        review = dict(action='finding.review', request_id='review-method', target_id=new,
                      record_token=record['record_token'], target_version=record['effective_version'])
        assert client.post(base + '/commands', json=review).status_code == 200
    publish_workspace_changes(ctx, client=network.sender, limit=100)
    receive_workspace_pages(follower, client=network.receiver)
    mirror, = [entry for entry in follower.store.read_entries(entry_type='finding') if not entry.stale]
    _, address, raw = pinned_method_edition(follower, mirror, canonical(mirror.to_dict()))
    assert address['page'] == new and previous['page'] == key
    assert json.loads(raw)['links'] == [dict(relation='refines', target=previous)]

    supersession, = (follower.root / 'relay-receiver').glob('*/*.replacement')
    supersession.write_bytes(canonical(dict(old={**previous, 'version':digest(b'another edition')}, new=address)))
    with pytest.raises(InvalidFeed):
        pinned_method_edition(follower, mirror, canonical(mirror.to_dict()))


def test_task_and_integrity_holds_survive_review(tmp_path):
    """A generic review cannot clear the exact result, and an exact review holds again without its inputs.

    Once the exact edition is approved it is eligible. A newly private dataset or a missing original import
    is then the only remaining reason to hold it.
    """
    from opal.distributed.trial_edition import eligibility_for_trial

    network, ctx, finding, policy = configure_trial(tmp_path)

    def eligible():
        return eligibility_for_trial(ctx, ctx.store.get_entry(finding.entry_id), 'lab').eligible

    with browser(ctx, 'reviewer') as (client, base):
        shown = client.get(base + '/records/' + finding.entry_id).json()['record']
        generic = dict(action='finding.review', request_id='generic', target_id=finding.entry_id,
                       record_token=shown['record_token'], target_version=shown['effective_version'])
        assert client.post(base + '/commands', json=generic).status_code == 200
        assert not eligible()
        _, exact = offered_review(client, base, finding.entry_id)
        assert client.post(base + '/commands', json=exact).status_code == 200
        assert eligible()
    ctx.project_config.datasets['pairs'].update(share_scope='private', source_user='member')
    assert ctx.store.get_visible_entry(finding.entry_id, 'reviewer') is None
    assert not eligible()
    ctx.project_config.datasets['pairs'].update(share_scope='workspace')
    assert eligible()
    original, = (ctx.root / 'relay-imports').glob('*.json')
    original.rename(original.with_suffix('.absent'))
    assert not eligible()
    publish_workspace_changes(ctx, client=network.receiver, limit=100)
    assert git_events(network.b) == []


def test_session_derivative_that_omits_its_trial_citation_stays_local(tmp_path):
    """Reading the trial during authoring holds a new session ruling even when the ruling omits that citation."""
    from opal.review_journal import SessionReviewJournal
    from opal.session_integration import SessionManager
    from opal.distributed.session_release_basis import review_capture
    from opal.distributed.statement_release import bind_review_statement, eligibility_for_statement, statement_edition

    network, ctx, finding, policy = configure_trial(tmp_path)
    text = 'Keep the comparison provisional.'
    fields = dict(effective_text=text, condition='Until verification', decision_state='active',
                  rationale='Independent measurements remain required.', audience=['lab'])
    edition = statement_edition(SimpleNamespace(metadata=fields, source_user='member'))
    version = digest(canonical(finding.to_dict()))
    policy.update(statement_roles=['scientist'], model='local-unit', statement_editions=[digest(edition)])
    policy['inputs'].append(['record',finding.entry_id,version])
    manager = SessionManager(ctx.store, {}, [], ctx.root / 'sessions', ctx.project_config)
    manager.start_session('member')
    manager.log_tool_call('member','get_finding',{'entry_id':finding.entry_id}, json.dumps(finding.to_dict()), 1)
    manager.record_user_turn('member',text)
    session, = (ctx.root / 'sessions' / 'member').glob('*.jsonl')
    journal = SessionReviewJournal(session)
    request = journal.next_interval(user_id='member', session_id=session.stem)
    provider = dict(model='local-unit', system='review', messages=[dict(role='user',content=text)])
    review_capture(journal,ctx.project_config,ctx.store,'member',[],[],None,provider,injections=[],
                   expected_prompt=text,expected_system='review')
    journal.append(dict(event='review_prepared', operation_id=request['operation_id'], parsed={}))
    metadata = dict(**fields, session_id=session.stem, session_review_operation=request['operation_id'])
    key = ctx.store.write_entry('decision',text,'member',derived_from=[],metadata=metadata)
    assert bind_review_statement(journal,ctx.store,'member',key,source_excerpt=text)
    journal.complete({})
    decision = eligibility_for_statement(ctx,'member',key,'lab')
    assert decision.reason == 'inherited_basis_unknown' and not decision.eligible
