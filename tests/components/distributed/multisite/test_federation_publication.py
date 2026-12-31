"""Verify signed, destination-specific scientific publication from the workspace writer to reachable Git bytes.

Real signing keys, private and public Git repositories and the transport's production request handler
exercise the approval and publication boundary. The worker-to-service socket is replaced locally.
A recorded provider request and fixed synthesis response test post-model release controls only.
"""

import base64
import json
from pathlib import Path
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_access import replace_grants
from opal.distributed.federation_publication import eligibility, install_decision, prepare_decision
from opal.distributed.federation_registry_bridge import verify_request
from opal.distributed.federation_registry_host import apply_policy
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.relay_protocol import InvalidFeed, canonical, digest
from opal.distributed.relay_release import publish_workspace_changes
from tests.components.distributed.multisite.test_federation_registry import BASE, HOST, PEER, PROJECT, git, policy, reachable_bytes, routes


pytestmark = pytest.mark.gate
PRIVATE = 'Private personnel preference for the next shift.'
TEXT = 'Measure paired response. Compare the second sensor in phase two.'


def _setup(tmp_path, monkeypatch, *, second_reviewer=False, upstream=False):
    root = tmp_path.resolve()
    host = root / 'authority'
    authority = policy()
    subjects = {'author': dict(organization_id='org-a', subject_id='jeff')}
    if second_reviewer:
        subjects['colleague'] = dict(organization_id='org-a', subject_id='anna')
        authority['projects'][PROJECT][0]['subjects'].append('anna')
    if upstream:
        from tests.components.distributed.multisite.test_federation_registry import descriptor
        authority['feeds']['upstream'] = dict(descriptor('upstream', 'public'), organization_id='org-b',
                                              writer_identity='service-b', site='b', workspace='legacy-b')
    active = apply_policy(host, authority, 'new', clear_public=True)
    links = routes(host, active)
    worker = root / 'workspace'
    worker.mkdir()
    key = Ed25519PrivateKey.generate()
    rules = {}
    bindings = []
    for projection, feed in ((PROJECT, 'restricted'), ('public', 'cleared')):
        bootstrap = root / ('trust-' + projection)
        trust = dict(registry_id='enterprise', projection_id=projection, organization_id='org-a', workspace_id='lab',
                     service_identity='service-a', url=f'{BASE}/registry/{projection}.git', initial_commit=active['projections'][projection],
                     allowed_hosts=[HOST, PEER], subjects=subjects)
        atomic_write(bootstrap, canonical(trust))
        bindings.append(dict(registry_id='enterprise', projection_id=projection, workspace_id='ws-a',
                             bootstrap=str(bootstrap), state_dir=str(root / ('transport-' + projection))))
        rules[projection] = dict(approval_id='named-site-review', actors=['author'], inputs=[], model='fictional-model',
                                 federation_feed=dict(registry_id='enterprise', projection_id=projection, feed_id=feed),
                                 release_reviewers=list(subjects), public_release_reviewers=['author'])
    objective = dict(id='instrument', owner='author', applicability='Paired measurements.', outcome=TEXT, limitations='One site.')
    strategy = dict(id='methods', owner='author', applicability='Paired measurements.', text='Route method questions to the methods lead.',
                    limitations='Local working hours.', action='route_method_question', recipient_role='methods-lead',
                    expires_at='2099-01-01T00:00:00Z', rationale=PRIVATE)
    raw = dict(project={'objectives': [objective]}, signal={'communication_strategies': [strategy]}, release_destinations=rules,
               federation_release_keys={'author': base64.b64encode(key.public_key().public_bytes_raw()).decode()})
    if upstream:
        raw['enterprise_federation'] = dict(enabled=True, registry_id='enterprise', projections=['public', PROJECT])
    cfg = SimpleNamespace(raw=raw, users={'author': {'role': 'lead'}}, project_description='Fictional sensor comparison.',
                          project_objectives=[dict(id='instrument', outcome=TEXT, priority='medium', success_criteria=[])])
    colleague = Ed25519PrivateKey.generate()
    if second_reviewer:
        cfg.users['colleague'] = {'role': 'lead'}
        raw['federation_release_keys']['colleague'] = base64.b64encode(colleague.public_key().public_bytes_raw()).decode()
    ctx = SimpleNamespace(workspace_id='ws-a', root=worker, project_config=cfg)
    ctx.store = KnowledgeStore(str(worker / 'knowledge_store.jsonl'), hub_id='a', browser_config=lambda: cfg)
    site = SimpleNamespace(ctx=ctx, host=host, key=key, rules=rules, after_prepare=None, authority=authority,
                           active=active, colleague=colleague, root=root, links=links)

    def request(workspace_root, req):
        result = verify_request(dict(bindings=bindings), req, local_routes=links)
        replace_grants(workspace_root, req['registry_id'], req['projection_id'], result['grants'], observed_at=result['observed_at'])
        if not result['authorized']:
            raise InvalidFeed('registry_action_denied')
        if site.after_prepare and req.get('publication', {}).get('action') == 'prepare':
            site.after_prepare()
        return result

    monkeypatch.setattr('opal.distributed.federation_registry_bridge._worker_request', request)
    publish_workspace_changes(ctx)
    return site


def _signed(site, entry, destination, *, excerpt=None, action='release'):
    message = prepare_decision(site.ctx, entry.entry_id, destination, 'author', excerpt=excerpt, action=action)
    return dict(message=message, signature=base64.b64encode(site.key.sign(canonical(message))).decode())


def _events(site, feed):
    repo = site.host / ('repos/feed-' + feed + '.git')
    events = [json.loads(line) for line in git(repo, 'show', 'main:released.jsonl').splitlines()]
    pages = [json.loads(git(repo, 'show', f"main:pages/{r['page']}@{r['version']}.json")) for r in events if r['kind'] == 'page']
    return events, pages


def _replay_frontier(site):
    """Read both Git tips and every saved publication cursor."""
    tips = [git(site.host / f'repos/feed-{feed}.git', 'rev-parse', 'main') for feed in ('restricted', 'cleared')]
    cursors = {path: path.read_bytes() for path in (site.ctx.root / 'relay-publications').glob('*/cursor.json')}
    return tips, cursors


def test_signed_direction_publication_keeps_redaction_and_rationale_out_of_public_history(tmp_path, monkeypatch):
    """Two separate signed destinations produce their approved bodies and preserve an unchanged replay frontier.
    The strategy page repeats its configured recipient guidance without the private rationale."""
    site = _setup(tmp_path, monkeypatch)
    objective, = site.ctx.store.read_entries(entry_type='objective')
    strategy, = site.ctx.store.read_entries(entry_type='communication_strategy')
    restricted = _signed(site, objective, PROJECT)
    install_decision(site.ctx, restricted)
    routing = _signed(site, strategy, PROJECT)
    install_decision(site.ctx, routing)
    with pytest.raises(ValueError, match='invalid_release_signature'):
        install_decision(site.ctx, {**restricted, 'message': dict(restricted['message'], destination='public')})
    public = _signed(site, objective, 'public', excerpt='Measure paired response.')
    install_decision(site.ctx, public)
    publish_workspace_changes(site.ctx)
    frontier = _replay_frontier(site)
    publish_workspace_changes(site.ctx)
    assert _replay_frontier(site) == frontier
    events, pages = _events(site, 'restricted')
    exposed, public_pages = _events(site, 'cleared')
    assert {e['review'] for e in events + exposed} == {'approved'}
    assert len(pages) == 2 and all(signed['message']['edition'] in pages for signed in (restricted, routing))
    configured, = site.ctx.project_config.raw['signal']['communication_strategies']
    guidance = next(page for page in pages if page['type'] == 'communication_strategy')
    assert guidance['text'] == configured['text'] and guidance['limitations'] == configured['limitations']
    assert guidance['communication_strategy'] == {key: configured[key] for key in (
        'owner', 'applicability', 'action', 'recipient_role', 'expires_at')}
    assert public_pages == [public['message']['edition']]
    assert exposed[0]['version'] != next(e for e in events if e['page'] == objective.entry_id)['version']
    public_objects = reachable_bytes(site.host / 'repos/feed-cleared.git')
    assert b'second sensor' not in public_objects and strategy.entry_id.encode() not in public_objects
    assert PRIVATE.encode() not in public_objects + reachable_bytes(site.host / 'repos/feed-restricted.git')


def test_signed_withdrawal_and_expired_source_cannot_be_replayed(tmp_path, monkeypatch):
    """A signed retirement withdraws its specific feed and replaying an earlier signature cannot undo it."""
    site = _setup(tmp_path, monkeypatch)
    strategy, = site.ctx.store.read_entries(entry_type='communication_strategy')
    approved = _signed(site, strategy, PROJECT)
    install_decision(site.ctx, approved)
    publish_workspace_changes(site.ctx)
    withdrawal = _signed(site, strategy, PROJECT, action='withdraw')
    install_decision(site.ctx, withdrawal)
    with pytest.raises(InvalidFeed, match='changed_release_decision'):
        install_decision(site.ctx, approved)
    publish_workspace_changes(site.ctx)
    assert [r['kind'] for r in _events(site, 'restricted')[0]] == ['page', 'withdrawn']
    with pytest.raises(InvalidFeed, match='edition_retired_on_feed'):
        _signed(site, strategy, PROJECT)
    site.ctx.project_config.raw['signal']['communication_strategies'][0]['expires_at'] = '2000-01-01T00:00:00Z'
    publish_workspace_changes(site.ctx)
    with pytest.raises(InvalidFeed, match='strategy_expired'):
        _signed(site, strategy, PROJECT)


def test_source_rechecked_after_transport_preparation(tmp_path, monkeypatch):
    """Revoking an approved source during Git preparation leaves neither event nor scientific blob reachable."""
    site = _setup(tmp_path, monkeypatch)
    obj, = site.ctx.store.read_entries(entry_type='objective')
    install_decision(site.ctx, _signed(site, obj, PROJECT))
    site.after_prepare = lambda: site.ctx.store.update_entry_metadata(obj.entry_id, 'revoked', True)
    publish_workspace_changes(site.ctx)
    assert not _events(site, 'restricted')[0]
    assert b'second sensor' not in reachable_bytes(site.host / 'repos/feed-restricted.git')
    assert eligibility(site.ctx, site.ctx.store.get_entry(obj.entry_id), PROJECT).reason == 'record_restricted'


def test_uncaptured_or_private_sources_never_become_releases(tmp_path, monkeypatch):
    """A source needs complete producer-owned inputs, a current local owner and a permitted reviewer for each audience."""
    site = _setup(tmp_path, monkeypatch)
    for kind, scope in [('open_question', 'workspace'), ('finding', 'private'), ('thread', 'workspace')]:
        key = site.ctx.store.write_entry(kind, 'An unpublished source.', 'author', share_scope=scope)
        with pytest.raises((KeyError, ValueError)):
            _signed(site, site.ctx.store.get_entry(key), PROJECT)
    obj, = site.ctx.store.read_entries(entry_type='objective')
    site.rules['public']['public_release_reviewers'] = []
    with pytest.raises(InvalidFeed, match='reviewer_not_authorized'):
        _signed(site, obj, 'public')
    del site.ctx.project_config.raw['project']['objectives'][:]
    with pytest.raises(InvalidFeed, match='retired_direction'):
        _signed(site, obj, PROJECT)
    assert _events(site, 'restricted') == ([], []) == _events(site, 'cleared')


def _synthesize(site, monkeypatch, *, approve_uncited, observe=True, foreign=None):
    from opal.networking.pollinate_batch_runtime import dispatch_batch_task
    from opal.distributed.release_basis import observe_provider_request

    ctx = site.ctx
    ctx.project_config.project_objectives = []
    quoted = ctx.store.write_entry('finding', 'Sensor A remained stable.', 'author')
    uncited = foreign or ctx.store.write_entry('finding', 'Sensor B drifted at noon.', 'author')
    full = (quoted, uncited) if approve_uncited else (quoted,)
    inputs = [('record', key, digest(canonical(ctx.store.get_entry(key).to_dict()))) for key in full]
    inputs.append(('configuration', 'question_context', digest(canonical([ctx.project_config.project_description, []]))))
    site.rules[PROJECT]['inputs'] = inputs
    requested = 'Does the second sensor reproduce the paired response?'

    def complete(prompt, schema, stage):
        if observe:
            observe_provider_request(dict(model='fictional-model', system='', messages=[dict(role='user', content=prompt)]))
        rows = [dict(entry_id=quoted, action='material_update', thread_id=None, new_thread_key='calibration', reason='New evidence.'),
                dict(entry_id=uncited, action='ignore_irrelevant', thread_id=None, new_thread_key=None, reason='Unrelated measurement.')]
        update = dict(thread_id=None, new_thread_key='calibration', title='Calibration', synthesis='Sensor A remained stable.',
                      open_question=requested, change_type='new_connection', update_summary='Compare measurements.',
                      material_evidence_ids=[quoted], objective_ids=[], novelty=0.7, scientific_importance=0.8,
                      actionability=0.6, remaining_gap='An independent measurement.')
        return dict(entry_decisions=rows, thread_updates=[update], objective_progress=[])

    dispatch_batch_task(store=ctx.store, workspace_root=ctx.root, workspace_id=ctx.workspace_id,
                        project_description=ctx.project_config.project_description, objectives=[], candidate_ids=[quoted, uncited],
                        scan_cursor=None, complete=complete)
    thread, = ctx.store.read_entries(entry_type='thread')
    return thread, requested


@pytest.mark.parametrize(('approve_uncited', 'observe', 'expected'),
                         [(True, True, None), (False, True, 'input_not_approved'), (True, False, 'missing_question_capture')])
def test_germinate_question_requires_complete_approval_for_uncited_synthesis_inputs(tmp_path, monkeypatch, approve_uncited,
                                                                                   observe, expected):
    """The thread's open question reaches Git only if its recorded synthesis includes every shown input and all were cleared."""
    site = _setup(tmp_path, monkeypatch)
    thread, requested = _synthesize(site, monkeypatch, approve_uncited=approve_uncited, observe=observe)
    if expected:
        with pytest.raises(InvalidFeed, match=expected):
            _signed(site, thread, PROJECT)
        assert not _events(site, 'restricted')[0]
        return
    install_decision(site.ctx, _signed(site, thread, PROJECT))
    publish_workspace_changes(site.ctx, limit=40)
    _, pages = _events(site, 'restricted')
    assert len(pages) == 1 and pages[0]['type'] == 'question' and pages[0]['text'] == requested


def test_source_endpoint_revalidates_current_and_historical_redactions(tmp_path, monkeypatch):
    """A narrow historical version stays resolvable under broader current clearance, and an immediate withdrawal suppresses both."""
    from opal.distributed.federation_publication import confirmed_source_edition

    site = _setup(tmp_path, monkeypatch)
    obj, = site.ctx.store.read_entries(entry_type='objective')
    brief = _signed(site, obj, PROJECT, excerpt='Measure paired response.')
    install_decision(site.ctx, brief)
    publish_workspace_changes(site.ctx)
    full = _signed(site, obj, PROJECT)
    install_decision(site.ctx, full)
    publish_workspace_changes(site.ctx)
    route = ('enterprise', PROJECT, 'restricted')
    root = ['enterprise', 'org-a', 'lab', obj.entry_id]
    old = [*root, digest(canonical(brief['message']['edition']))]
    new = [*root, digest(canonical(full['message']['edition']))]
    assert confirmed_source_edition(site.ctx, *route, old)['status'] == 'historical'
    assert confirmed_source_edition(site.ctx, *route, new)['status'] == 'current'
    install_decision(site.ctx, _signed(site, obj, PROJECT, excerpt='Measure paired response.'))
    with pytest.raises(InvalidFeed, match='source_unavailable'):
        confirmed_source_edition(site.ctx, *route, new)
    install_decision(site.ctx, _signed(site, obj, PROJECT, action='withdraw'))
    for edition in (old, new):
        with pytest.raises(InvalidFeed, match='source_unavailable'):
            confirmed_source_edition(site.ctx, *route, edition)


def test_existing_source_method_uses_registered_writer_and_exact_source_calculation(tmp_path, monkeypatch):
    """The same measured-file method writer can publish its exact approved bytes to a registry feed. After the offset
    of 2 the paired changes are -9, 14 and 8, so the calculation retained at the source is their signed median, 8."""
    from opal.distributed.origin_method import method_page

    site = _setup(tmp_path, monkeypatch)
    ctx = site.ctx
    data = b'row,before,after\na,10,3\nb,4,20\nc,12,22\n'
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
    assert _events(site, 'restricted')[1] == [page]
    assert page['method']['parameters'] == dict(after_offset=2) and page['file_hashes'] == [fingerprint]
    assert not _events(site, 'cleared')[1]
    vault = [json.loads(path.read_bytes()) for path in (ctx.root / 'origin-methods').iterdir()]
    assert [saved['computed'] for saved in vault if 'computed' in saved] == [8]


def test_onward_clearance_requires_origin_signature_for_exact_edition_and_target(tmp_path, monkeypatch):
    """The source must sign the exact target and edition, and its authorization expires at its declared cutoff. Another
    version of the same record and another record with the same version both need their own signature."""
    from opal.distributed.federation_publication import onward_authorized

    site = _setup(tmp_path, monkeypatch)
    issuer = Ed25519PrivateKey.generate()
    edition = ['enterprise', 'org-b', 'lab', 'measurement', '3' * 64]
    source_key = base64.b64encode(issuer.public_key().public_bytes_raw()).decode()
    site.ctx.project_config.raw['federation_origin_keys'] = {'enterprise': {'org-b': {'lab': source_key}}}
    message = dict(format=1, action='onward_release', edition=edition, target=site.rules[PROJECT]['federation_feed'],
                   expires_at='2099-01-01T00:00:00Z')

    def grant(m, key):
        return dict(origin_clearance=dict(message=m, signature=base64.b64encode(key.sign(canonical(m))).decode()))

    approved = grant(message, issuer)
    assert onward_authorized(site.ctx, edition, PROJECT, approved)
    assert not onward_authorized(site.ctx, edition, 'public', approved)
    for other in ([*edition[:4], '4' * 64], [*edition[:3], 'other-measurement', edition[4]]):
        assert not onward_authorized(site.ctx, other, PROJECT, approved)
        assert onward_authorized(site.ctx, other, PROJECT, grant(dict(message, edition=other), issuer))
    assert not onward_authorized(site.ctx, edition, PROJECT, grant(message, site.key))
    assert not onward_authorized(site.ctx, edition, PROJECT, grant(dict(message, expires_at='2000-01-01T00:00:00Z'), issuer))


def test_removed_registry_signer_withdraws_only_its_release_and_next_signer_publishes(tmp_path, monkeypatch):
    """Explicit registry removal stops source lookup and withdraws the old signer while another record advances."""
    from opal.distributed.federation_publication import confirmed_source_edition

    site = _setup(tmp_path, monkeypatch, second_reviewer=True)
    obj, = site.ctx.store.read_entries(entry_type='objective')
    strategy, = site.ctx.store.read_entries(entry_type='communication_strategy')
    first = _signed(site, obj, PROJECT)
    install_decision(site.ctx, first)
    publish_workspace_changes(site.ctx)
    later = prepare_decision(site.ctx, strategy.entry_id, PROJECT, 'colleague')
    install_decision(site.ctx, dict(message=later, signature=base64.b64encode(site.colleague.sign(canonical(later))).decode()))
    site.authority['projects'][PROJECT][0]['subjects'].remove('jeff')
    apply_policy(site.host, site.authority, site.active['commit'])

    edition = ['enterprise', 'org-a', 'lab', obj.entry_id, digest(canonical(first['message']['edition']))]
    with pytest.raises(InvalidFeed, match='source_unavailable'):
        confirmed_source_edition(site.ctx, 'enterprise', PROJECT, 'restricted', edition)
    assert eligibility(site.ctx, obj, PROJECT).reason == 'release_signer_removed'
    publish_workspace_changes(site.ctx, limit=30)
    events, _ = _events(site, 'restricted')
    assert [(e['page'], e['kind']) for e in events] == [(obj.entry_id, 'page'), (obj.entry_id, 'withdrawn'),
                                                        (strategy.entry_id, 'page')]


def test_unreachable_signer_authority_keeps_prior_git_until_reconciliation(tmp_path, monkeypatch):
    """A registry connection failure denies source service while preserving the prior Git release and retry cursor.
    A release first attempted during the outage is still next in line for a one-record pass after reconnection,
    although an unreleased record follows it."""
    from opal.distributed.federation_publication import ReleaseAuthorityUnavailable, confirmed_source_edition
    site = _setup(tmp_path, monkeypatch)
    from opal.distributed.federation_registry_bridge import _worker_request
    obj, = site.ctx.store.read_entries(entry_type='objective')
    strategy, = site.ctx.store.read_entries(entry_type='communication_strategy')
    site.ctx.store.write_entry('finding', 'An unreleased reading.', 'author')
    publish_workspace_changes(site.ctx)
    first = _signed(site, obj, PROJECT)
    install_decision(site.ctx, first)
    publish_workspace_changes(site.ctx)
    old = _events(site, 'restricted')
    edition = ['enterprise', 'org-a', 'lab', obj.entry_id, digest(canonical(first['message']['edition']))]

    def offline_at_signer(root, request):
        if request.get('viewer') == 'author':
            raise ConnectionError('unavailable')
        return _worker_request(root, request)

    def publish_while_offline():
        with monkeypatch.context() as outage:
            outage.setattr('opal.distributed.federation_registry_bridge._worker_request', offline_at_signer)
            with pytest.raises(ReleaseAuthorityUnavailable):
                confirmed_source_edition(site.ctx, 'enterprise', PROJECT, 'restricted', edition)
            publish_workspace_changes(site.ctx)
        assert _events(site, 'restricted') == old

    publish_while_offline()
    install_decision(site.ctx, _signed(site, strategy, PROJECT))
    publish_workspace_changes(site.ctx, limit=1)
    assert _events(site, 'restricted') == old
    publish_while_offline()
    publish_workspace_changes(site.ctx, limit=1)
    released = [(event['page'], event['kind']) for event in _events(site, 'restricted')[0]]
    assert released == [(obj.entry_id, 'page'), (strategy.entry_id, 'page')]


@pytest.mark.parametrize('migrated', [False, True])
def test_local_onward_grant_cannot_release_enterprise_import_to_legacy_destination(tmp_path, monkeypatch, migrated):
    """Both new and migrated mirrors require an exact enterprise onward target even with a local legacy grant."""
    from opal.distributed.federation_access import bind_aliases, bind_route
    from opal.distributed.release_basis import record_permission

    site = _setup(tmp_path, monkeypatch)
    ctx = site.ctx
    edition = ['enterprise', 'org-b', 'lab', 'remote-record', 'c' * 64]
    remote = dict(network='old-network', site='b', workspace='lab', page='remote-record', version=edition[-1], links=[], deps=[])
    metadata = {'remote': remote}
    if not migrated:
        metadata['federation_edition'] = edition
    rid = ctx.store.write_entry('finding', 'Source-owned result.', 'remote_import', metadata=metadata)
    if migrated:
        bind_aliases(ctx.root, [dict(entry_id=rid, edition=edition, route=['enterprise', 'restricted', 'a' * 40, 1, 'b' * 64])])
    else:
        bind_route(ctx.root, edition, 'restricted')
    version = digest(canonical(ctx.store.get_entry(rid).to_dict()))
    grant = dict(destination='old-public', approval_id='local-approval', record=rid, version=version, origin_network=remote['network'])
    assert record_permission(ctx, 'author', rid, version, {'onward_grants': [grant]}, 'old-public') == 'enterprise_onward_destination_required'


def test_new_thread_version_retires_earlier_question(tmp_path, monkeypatch):
    """A newer semantic thread version prevents nominating the previous captured question or leaving it current in Git."""
    site = _setup(tmp_path, monkeypatch)
    old, _ = _synthesize(site, monkeypatch, approve_uncited=True)
    install_decision(site.ctx, _signed(site, old, PROJECT))
    publish_workspace_changes(site.ctx, limit=40)
    state = dict(old.metadata['thread_state'], open_question='What should be measured next?')
    site.ctx.store.publish('thread-version:next', [dict(output_id='thread', entry_type='thread',
                           content=state['open_question'], metadata=dict(thread_state=state))], source_user='system')
    with pytest.raises(InvalidFeed, match='superseded_question'):
        _signed(site, old, PROJECT)
    publish_workspace_changes(site.ctx, limit=40)
    # A second bounded pass revisits already published records behind the newly added source.
    publish_workspace_changes(site.ctx, limit=40)
    assert [e['kind'] for e in _events(site, 'restricted')[0]] == ['page', 'withdrawn']


def _orion_revision(label, target, previous=None):
    folder = Path(__file__).resolve().parents[4] / 'evals/multisite/federation/inputs/feeds/project'
    source = json.loads((folder / ('correction' if previous else 'initial') / (label + '.json')).read_bytes())
    parameters = {key: source[key] for key in ('statistic', 'readings_per_run', 'subtract_blank_units', 'unit')}
    return dict(revision=label, text=source['text'], condition=source['applicability'], limitations='Paired Orion runs.',
                method=dict(purpose='Compute the Orion run feature.', inputs=['Two Orion readings in units.'],
                            procedure=[source['text']], limits=[source['applicability']], parameters=parameters),
                targets=[target], historical_targets=[], refines={PROJECT: previous} if previous else {})


def test_operator_method_document_correction_publishes_exact_approved_orion_versions(tmp_path, monkeypatch):
    """Real Git records both frozen methods and their exact supersession; reopening M1 requires continuing historical clearance."""
    from opal.distributed.federation_publication import confirmed_source_edition

    site = _setup(tmp_path, monkeypatch)
    ctx = site.ctx
    binding = site.rules[PROJECT]['federation_feed']
    first = _orion_revision('M1', binding)
    first['historical_targets'] = [binding]
    doc = dict(id='orion', owner='author', current='M1', revisions=[first])
    ctx.project_config.raw['project']['method_documents'] = [doc]
    publish_workspace_changes(ctx)
    record, = ctx.store.read_entries(entry_type='finding')
    with pytest.raises(InvalidFeed, match='method_source_outside_audience'):
        _signed(site, record, 'public')
    install_decision(ctx, _signed(site, record, PROJECT))
    publish_workspace_changes(ctx)
    old = _events(site, 'restricted')[0][0]
    doc['revisions'].append(_orion_revision('M2', binding, previous=old['version']))
    doc['current'] = 'M2'
    publish_workspace_changes(ctx, limit=40)
    assert _events(site, 'restricted')[0][-1]['reason'] == 'basis_changed'
    install_decision(ctx, _signed(site, record, PROJECT))
    publish_workspace_changes(ctx, limit=40)

    events, pages = _events(site, 'restricted')
    second = events[2]
    edition = ['enterprise', 'org-a', 'lab', record.entry_id]
    args = ('enterprise', PROJECT, 'restricted')
    current = confirmed_source_edition(ctx, *args, [*edition, second['version']])
    historical = [*edition, old['version']]
    first['historical_targets'] = []
    with pytest.raises(InvalidFeed, match='source_unavailable'):
        confirmed_source_edition(ctx, *args, historical)
    first['historical_targets'] = [binding]
    assert confirmed_source_edition(ctx, *args, historical)['status'] == 'historical'
    assert current['body'] == pages[1] and current['status'] == 'current'
    assert [e['kind'] for e in events] == ['page', 'qualified', 'page', 'superseded']
    assert events[3]['replacement'] == {key: second[key] for key in ('site', 'workspace', 'page', 'version')}
    assert pages[1]['links'] == [dict(relation='refines', target={key: old[key] for key in events[3]['replacement']})]
    assert [p['method']['parameters']['statistic'] for p in pages] == ['arithmetic_mean'] * 2
    assert [p['method']['parameters']['subtract_blank_units'] for p in pages] == [0, 2]
    reviewed = [_orion_revision('M1', binding), _orion_revision('M2', binding, previous=old['version'])]
    for page, source in zip(pages, reviewed, strict=True):
        assert {key: page[key] for key in ('text', 'condition', 'limitations', 'method')} == {
            key: source[key] for key in ('text', 'condition', 'limitations', 'method')}
    assert b'Orion' not in reachable_bytes(site.host / 'repos/feed-cleared.git')


def test_removed_signer_cannot_install_withdrawal_against_another_current_reviewer(tmp_path, monkeypatch):
    """A formerly enrolled signer cannot use an already signed withdrawal to retire a colleague's live edition."""
    site = _setup(tmp_path, monkeypatch, second_reviewer=True)
    obj, = site.ctx.store.read_entries(entry_type='objective')
    approved = prepare_decision(site.ctx, obj.entry_id, PROJECT, 'colleague')
    install_decision(site.ctx, dict(message=approved, signature=base64.b64encode(site.colleague.sign(canonical(approved))).decode()))
    publish_workspace_changes(site.ctx)
    held = _signed(site, obj, PROJECT, action='withdraw')
    site.authority['projects'][PROJECT][0]['subjects'].remove('jeff')
    apply_policy(site.host, site.authority, site.active['commit'])
    with pytest.raises(ValueError, match='release_signer_removed'):
        install_decision(site.ctx, held)
    publish_workspace_changes(site.ctx)
    assert eligibility(site.ctx, obj, PROJECT).eligible and [r['kind'] for r in _events(site, 'restricted')[0]] == ['page']


def test_uncited_origin_outage_defers_release_and_verified_withdrawal_removes_it(tmp_path, monkeypatch):
    """Unreachable scientific input preserves prior Git; an independently verified source withdrawal retires it."""
    from opal.distributed import federation_subscriptions as subscriptions
    from opal.distributed.federation_publication import ReleaseAuthorityUnavailable
    from tests.components.distributed.multisite.test_federation_subscriptions import Exchange, notice, question

    site = _setup(tmp_path, monkeypatch, upstream=True)
    header, original = question('input', 'Which sensor was used?')
    header.update(site='b', workspace='legacy-b')
    Exchange.push(site, 'upstream', [(header, original)])
    subscriptions.change_subscription(site.ctx, 'public', feed='upstream', viewer='author')
    subscriptions.tick(site.ctx)
    mirror, = site.ctx.store.read_entries(user='remote_import', viewer='author')
    issuer = Ed25519PrivateKey.generate()
    key = base64.b64encode(issuer.public_key().public_bytes_raw()).decode()
    site.ctx.project_config.raw['federation_origin_keys'] = {'enterprise': {'org-b': {'lab': key}}}
    permission = dict(format=1, action='onward_release', edition=mirror.metadata['federation_edition'],
                      target=site.rules[PROJECT]['federation_feed'], expires_at='2099-01-01T00:00:00Z')
    grant = dict(approval_id='owner-approved', destination=PROJECT, record=mirror.entry_id,
                 origin_network='enterprise', version=digest(canonical(mirror.to_dict())),
                 origin_clearance=dict(message=permission, signature=base64.b64encode(issuer.sign(canonical(permission))).decode()))
    site.rules[PROJECT]['onward_grants'] = [grant]
    thread, _ = _synthesize(site, monkeypatch, approve_uncited=True, foreign=mirror.entry_id)
    install_decision(site.ctx, _signed(site, thread, PROJECT))
    publish_workspace_changes(site.ctx, limit=40)
    assert [r['kind'] for r in _events(site, 'restricted')[0]] == ['page']
    url = BASE + '/feeds/upstream.git'
    route = site.links.pop(url)
    subscriptions.tick(site.ctx)
    with pytest.raises(ReleaseAuthorityUnavailable, match='origin_feed_unavailable'):
        eligibility(site.ctx, thread, PROJECT)
    later, = site.ctx.store.read_entries(entry_type='communication_strategy')
    install_decision(site.ctx, _signed(site, later, PROJECT))
    publish_workspace_changes(site.ctx, limit=40)
    during_outage = [(r['page'], r['kind']) for r in _events(site, 'restricted')[0]]
    assert during_outage == [(thread.entry_id, 'page'), (later.entry_id, 'page')]
    site.links[url] = route
    Exchange.push(site, 'upstream', [notice((header, original), 'withdrawn', reason='withdrawn')])
    subscriptions.tick(site.ctx)
    publish_workspace_changes(site.ctx, limit=40)
    assert [r['kind'] for r in _events(site, 'restricted')[0] if r['page'] == thread.entry_id] == ['page', 'withdrawn']


def test_signed_feature_report_cites_confirmed_orion_procedure_and_qualifies_only_once(tmp_path, monkeypatch):
    """The source's signed F1 cites its exact delivered M1, stays private to the project, and visibly qualifies on M2."""
    site = _setup(tmp_path, monkeypatch)
    ctx = site.ctx
    binding = site.rules[PROJECT]['federation_feed']
    first = _orion_revision('M1', binding)
    first['historical_targets'] = [binding]
    doc = dict(id='orion', owner='author', current='M1', revisions=[first])
    frozen = json.loads((Path(__file__).resolve().parents[4] / 'evals/multisite/federation/inputs/feeds/project/initial/F1.json').read_bytes())
    report = dict(id='source-feature', owner='author', text=frozen['text'], condition='Source Orion run.',
                  limitations=frozen['limitation'], method_document_id='orion', method_revision='M1', targets=[binding])
    ctx.project_config.raw['project'].update(method_documents=[doc], feature_reports=[report])
    publish_workspace_changes(ctx, limit=40)
    findings = ctx.store.read_entries(entry_type='finding')
    method, = [entry for entry in findings if 'federation_method_document' in entry.metadata]
    feature, = [entry for entry in findings if 'federation_feature_report' in entry.metadata]
    with pytest.raises(InvalidFeed, match='unconfirmed_method_predecessor'):
        _signed(site, feature, PROJECT)
    install_decision(ctx, _signed(site, method, PROJECT))
    publish_workspace_changes(ctx, limit=40)
    old = _events(site, 'restricted')[0][0]
    with pytest.raises(InvalidFeed, match='feature_source_outside_audience'):
        _signed(site, feature, 'public')
    approved = _signed(site, feature, PROJECT)
    install_decision(ctx, approved)
    publish_workspace_changes(ctx, limit=40)
    events, pages = _events(site, 'restricted')
    expected_ref = {key: old[key] for key in ('site', 'workspace', 'page', 'version')}
    assert feature.derived_from == [method.entry_id]
    assert pages[1] == approved['message']['edition'] and pages[1]['deps'] == events[1]['deps'] == [expected_ref]
    assert pages[1]['text'] == frozen['text'] and not _events(site, 'cleared')[1]

    doc['revisions'].append(_orion_revision('M2', binding, previous=old['version']))
    doc['current'] = 'M2'
    publish_workspace_changes(ctx, limit=40)
    install_decision(ctx, _signed(site, method, PROJECT))
    assert eligibility(ctx, feature, PROJECT).eligible
    for _ in range(3):
        publish_workspace_changes(ctx, limit=40)
    events, _ = _events(site, 'restricted')
    changes = [e for e in events if e['page'] == feature.entry_id]
    assert [(e['kind'], e.get('reason')) for e in changes] == [('page', None), ('qualified', 'basis_changed')]
    assert changes[0]['version'] == changes[1]['version']


def test_local_objective_adopted_from_peer_loses_original_publication_authority(tmp_path,monkeypatch):
    """An existing local objective converted into an adopted one can no longer be cleared as locally sourced."""
    site = _setup(tmp_path,monkeypatch)
    record, = site.ctx.store.read_entries(entry_type='objective')
    row, = site.ctx.project_config.raw['project']['objectives']
    row['adopted_from'] = dict(edition=['enterprise','org-b','lab','objective','4'*64], approved_by='author',scope='workspace')
    for destination in (PROJECT,'public'):
        with pytest.raises(InvalidFeed,match='retired_direction'):
            _signed(site,record,destination)
