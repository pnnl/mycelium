"""Verify durable project and public delivery and dispatch against independently provisioned Git feeds.

Exercise worker reconciliation over the registry service handler, reopen the Knowledge Store and
compare exact scientific identities, pins and audience decisions. OS socket identities and HTTPS
deployment are covered separately from the in-process transport used here.
"""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from opal.distributed import federation_registry_bridge as bridge
from opal.distributed import federation_subscriptions as subscriptions
from opal.distributed.federation_access import replace_grants
from opal.distributed.federation_dispatch import task_ready
from opal.distributed.federation_registry_host import apply_policy
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate import run_pollinate_impl
from opal.distributed.relay_git import BareFeed, GitRoute
from opal.distributed.relay_protocol import ADDRESS, InvalidFeed, MAX_FEED, canonical, digest, require
from opal.distributed.relay_receiver import receive_workspace_pages
from tests.components.distributed.multisite.test_federation_registry import BASE, PROJECT, config, descriptor, policy, routes


pytestmark = pytest.mark.gate


def _workspace(root, projections):
    project = SimpleNamespace(users={'local-jeff': {}, 'other-jeff': {}}, raw={
        'enterprise_federation': dict(enabled=True, registry_id='enterprise', projections=projections)})
    store = KnowledgeStore(root / 'knowledge_store.jsonl', hub_id='b', browser_config=lambda: project,
                           federation_required=True)
    return SimpleNamespace(store=store, root=root, workspace_id='lab', project_config=project)


class Exchange:
    def __init__(self, tmp_path, monkeypatch):
        self.root = tmp_path.resolve()
        self.host = self.root / 'host'
        self.rules = policy()
        self.active = apply_policy(self.host, self.rules, 'new', clear_public=True)
        self.ctx = _workspace(self.root / 'workspace', [PROJECT, 'public'])
        self.binding = dict(bindings=[dict(workspace_id='lab', registry_id='enterprise', projection_id=projection,
                                bootstrap=str(config(self.root, self.active['projections'], project=projection)),
                                state_dir=str(self.root / ('transport-' + projection))) for projection in (PROJECT, 'public')])
        self.offline = set()
        self.calls = []
        monkeypatch.setattr(bridge, '_worker_request', self.request)

    def request(self, workspace_root, request):
        self.calls.append(request.copy())
        links = routes(self.host, self.active)
        for feed in self.offline:
            links.pop(f'{BASE}/feeds/{feed}.git', None)
        view = bridge.verify_request(self.binding, request, local_routes=links)
        replace_grants(workspace_root, request['registry_id'], request['projection_id'], view['grants'],
                       observed_at=view['observed_at'])
        require(view['authorized'], 'registry_action_denied')
        return view

    def update(self, rules):
        self.active = apply_policy(self.host, rules, self.active['commit'], admit_history=[PROJECT], clear_public=True)
        self.rules = rules

    def push(self, feed, events):
        repo = self.host / 'repos' / ('feed-' + feed + '.git')
        git = BareFeed(self.root / ('author-' + feed), GitRoute(str(repo), local=True))
        current = git.tip()
        data = git.path(git.tree(current), 'released.jsonl', MAX_FEED)
        files = {}
        for item, raw in events:
            data += canonical(dict(item, seq=data.count(b'\n') + 1)) + b'\n'
            if raw:
                files[f"pages/{item['page']}@{item['version']}.json"] = raw
        files['released.jsonl'] = data
        pin = git.commit_files(current, files)
        git.push(current, pin)
        return pin

    def follow(self):
        subscriptions.change_subscription(self.ctx, PROJECT, viewer='local-jeff')
        subscriptions.change_subscription(self.ctx, 'public', feed='cleared', viewer='other-jeff')

    def receive(self, times=1):
        for _ in range(times):
            assert receive_workspace_pages(self.ctx) is True
        return {row['feed']: row for row in subscriptions.status(self.ctx)}


@pytest.fixture
def exchange(tmp_path, monkeypatch):
    return Exchange(tmp_path, monkeypatch)


def question(record, wording):
    raw = canonical(dict(type='question', text=wording, author='source-author', condition='observed',
                         limitations='needs checking', method=None, result=None, decision=None,
                         file_hashes=[], links=[], deps=[]))
    return (dict(protocol=1, network='enterprise', site='a', workspace='legacy-a', page=record, version=digest(raw),
                 kind='page', review='approved', file_hashes=[], links=[], deps=[]), raw)


def notice(item, kind, **change):
    event = {k: item[0][k] for k in ('network', 'protocol', *ADDRESS)}
    return dict(event, kind=kind, **change), None


def _mirrors(ctx, viewer):
    return {entry.content: entry.entry_id for entry in ctx.store.read_entries(user='remote_import', viewer=viewer)}


def _stored_ids(ctx):
    """List every entry in the authoritative store file, including copies that no viewer can read."""
    return [json.loads(line)['entry_id'] for line in ctx.store.store_path.read_text().splitlines()]


def test_overlapping_feeds_deduplicate_question_with_no_file_match_and_withdraw_one_route(exchange):
    """One exact question earns two receipts and one stored entry. A public withdrawal leaves the member's protected route current."""
    x = exchange
    q = question('claim', 'What scale was used?')
    private = question('claim', 'What scale was used on the protected instrument?')
    secret_pin = x.push('restricted', [q, private])
    public_pin = x.push('cleared', [q])
    x.follow()
    x.receive(2)
    known = _mirrors(x.ctx, 'local-jeff')
    common = known['What scale was used?']
    assert len(known) == 2 and _mirrors(x.ctx, 'other-jeff') == {'What scale was used?': common}
    assert sorted(_stored_ids(x.ctx)) == sorted(known.values())
    with subscriptions.journal(x.ctx, 'enterprise') as (_, db):
        assert {(r['feed'], r['pin'], r['seq']) for r in db.execute('SELECT * FROM receipts WHERE seq=1')} == {
            ('restricted', secret_pin, 1), ('cleared', public_pin, 1)}
    assert x.ctx.store.get_entry(common).entry_type == 'open_question'
    assert run_pollinate_impl(x.ctx.store, x.ctx.root, 'scheduler')['queued'] is False
    x.push('cleared', [notice(q, 'withdrawn', reason='withdrawn'), q])
    x.ctx = _workspace(x.ctx.root, [PROJECT, 'public'])
    x.receive(2)
    assert not _mirrors(x.ctx, 'other-jeff') and _mirrors(x.ctx, 'local-jeff') == known
    assert not x.ctx.store.get_entry(common).stale


def test_project_discovers_publishers_public_is_explicit_and_unsubscribe_keeps_entitlement(exchange):
    """New project publishers are followed, a public feed stays idle, and revocation hides old copies after stopping."""
    x = exchange
    assert subscriptions.buckets(x.ctx, viewer='other-jeff') == [dict(projection='public', feed='cleared')]
    with pytest.raises(InvalidFeed):
        subscriptions.change_subscription(x.ctx, 'public')
    with pytest.raises(InvalidFeed):
        subscriptions.change_subscription(x.ctx, PROJECT, viewer='other-jeff')
    subscriptions.change_subscription(x.ctx, PROJECT)
    rules = deepcopy(x.rules)
    rules['feeds']['new-publisher'] = descriptor('new-publisher', PROJECT)
    x.update(rules)
    x.push('new-publisher', [question('new', 'New project question')])
    x.push('cleared', [question('public', 'Public question')])
    status = x.receive(4)
    assert status['new-publisher']['seq'] == 1 and status['cleared']['seq'] == 0
    subscriptions.change_subscription(x.ctx, PROJECT, subscribe=False)
    x.push('new-publisher', [question('later', 'Question after unsubscribe')])
    assert x.receive(2)['new-publisher']['seq'] == 1
    assert set(_mirrors(x.ctx, 'local-jeff')) == {'New project question'}
    rules['projects'][PROJECT][1]['subjects'] = []
    x.update(rules)
    x.receive(2)
    assert not _mirrors(x.ctx, 'local-jeff')


def test_burst_offline_project_and_exact_dispatch_checks_are_independent(exchange):
    """A lagging public feed and an offline project hold only their consumers; shared work needs a public grant. The
    member's own protected input and its consumer are ready until their feed goes offline."""
    x = exchange
    x.follow()
    q = question('private', 'Check the protected scale')
    p = question('released', 'Check the public scale')
    x.push('restricted', [q])
    x.push('cleared', [p])
    x.receive(2)
    held = _mirrors(x.ctx, 'local-jeff')
    private = x.ctx.store.get_entry(held['Check the protected scale'])
    public = x.ctx.store.get_entry(held['Check the public scale'])
    local_id = x.ctx.store.write_entry('finding', 'Local independent observation', 'local-jeff')
    local = x.ctx.store.get_entry(local_id)
    dependent = x.ctx.store.get_entry(_queue_investigation(x.ctx, 'Check the protected input', ['ctx:' + private.entry_id]))
    for item in (private, dependent):
        assert task_ready(x.ctx, item, viewer='local-jeff') and not task_ready(x.ctx, item)
    x.offline.add('restricted')
    assert task_ready(x.ctx, public)
    for item in (private, dependent):
        assert not task_ready(x.ctx, item, viewer='local-jeff') and not task_ready(x.ctx, item)
    for reference in ['ctx:unavailable', '00000000-0000-0000-0000-000000000000']:
        key = _queue_investigation(x.ctx, 'Check the selected input', [reference])
        assert not task_ready(x.ctx, x.ctx.store.get_entry(key))
    assert task_ready(x.ctx, local)
    x.push('cleared', [question(f'burst-{i}', f'Burst {i}') for i in range(13)])
    assert not task_ready(x.ctx, public)
    status = x.receive(2)
    assert status['restricted']['fault'] and status['cleared']['lag'] > 0
    x.ctx = _workspace(x.ctx.root, [PROJECT, 'public'])
    status = x.receive(4)
    assert status['cleared']['lag'] == 0 and task_ready(x.ctx, public)
    before = len(x.calls)
    assert task_ready(x.ctx, local) and len(x.calls) == before


def test_private_review_update_preserves_the_independent_public_review(exchange):
    """A project-only pending review leaves the public edition's review and dispatch eligibility intact."""
    x = exchange
    x.follow()
    item = question('joint-edition', 'Which calculation was used?')
    for feed in ('restricted', 'cleared'):
        x.push(feed, [item])
    x.receive(2)
    mirror = _mirrors(x.ctx, 'other-jeff')['Which calculation was used?']
    x.push('restricted', [notice(item, 'qualified', reason='review_updated', review='pending')])
    x.receive(2)
    public = x.ctx.store.get_visible_entry(mirror, 'other-jeff')
    assert public.metadata['remote']['review'] == 'approved' and not public.metadata['pending_review']
    assert task_ready(x.ctx, public)
    x.push('cleared', [notice(item, 'qualified', reason='review_updated', review='pending')])
    x.push('restricted', [notice(item, 'qualified', reason='review_updated', review='approved')])
    x.receive(2)
    assert not task_ready(x.ctx, public)
    assert task_ready(x.ctx, public, viewer='local-jeff')


def test_changed_prior_blob_and_foreign_notice_cannot_advance_an_accepted_cursor(exchange):
    """A publisher changing a prior body and a publisher claiming a different origin both hold their own feed."""
    x = exchange
    x.follow()
    q = question('trial', 'Which trial?')
    x.push('restricted', [q])
    x.push('cleared', [q])
    previous = x.receive(2)
    foreign, _ = notice(q, 'withdrawn', reason='withdrawn')
    x.push('restricted', [(dict(foreign, site='other'), None)])
    feed = BareFeed(x.root / 'author-cleared', GitRoute(str(x.host / 'repos/feed-cleared.git'), local=True))
    parent = feed.tip()
    path = f"pages/trial@{q[0]['version']}.json"
    commit = feed.commit_files(parent, {path: b'changed'})
    feed.push(parent, commit)
    rejected = x.receive(2)
    assert rejected['restricted']['fault'] == 'wrong_binding'
    assert rejected['cleared']['fault'] == 'changed_prior_body'
    assert all(rejected[key]['commit_oid'] == previous[key]['commit_oid'] for key in previous)


def test_replay_after_append_without_cursor_and_origin_correction(exchange, monkeypatch):
    """A write that reached the store before its acknowledgement was lost replays as one stored entry with its original
    ID, and a later supersession holds its exact consumer."""
    from opal.distributed import federation_import

    x = exchange
    subscriptions.change_subscription(x.ctx, 'public', feed='cleared')
    old = question('feature', 'How was the original feature measured?')
    x.push('cleared', [old])
    with monkeypatch.context() as fault:
        def lose_route(*args):
            raise OSError('interrupted_after_store_append')
        fault.setattr(federation_import, 'bind_route', lose_route)
        status = x.receive()
        assert status['cleared']['seq'] == 0
        with subscriptions.journal(x.ctx, 'enterprise') as (_, db):
            expected_id = db.execute('SELECT mirror FROM editions').fetchone()[0]
        assert _stored_ids(x.ctx) == [expected_id]
    x.ctx = _workspace(x.ctx.root, [PROJECT, 'public'])
    assert x.receive()['cleared']['seq'] == 1
    assert _mirrors(x.ctx, 'other-jeff') == {'How was the original feature measured?': expected_id}
    assert _stored_ids(x.ctx) == [expected_id]
    derived = x.ctx.store.write_entry('finding', 'My feature estimate', 'local-jeff', derived_from=[expected_id])
    new = question('feature', 'What does the corrected scale imply?')
    x.push('cleared', [new, notice(old, 'superseded', replacement={k: new[0][k] for k in ADDRESS})])
    assert not task_ready(x.ctx, x.ctx.store.get_entry(derived))
    assert x.receive()['cleared']['seq'] == 3
    assert x.ctx.store.get_entry(expected_id).stale
    assert not task_ready(x.ctx, x.ctx.store.get_entry(derived))
    with subscriptions.journal(x.ctx, 'enterprise') as (_, db):
        assert db.execute('SELECT COUNT(*) FROM editions').fetchone()[0] == 2
        assert db.execute('SELECT COUNT(*) FROM receipts').fetchone()[0] == 3


def test_normal_worker_leaves_private_task_pending_and_finishes_unrelated_local_work(exchange):
    """A cold worker skips an earlier protected input and runs an independent local task on its first tick."""
    from opal.background_worker import BackgroundWorker

    x = exchange
    subscriptions.change_subscription(x.ctx, PROJECT)
    x.push('restricted', [question('restricted', 'Which private setting?')])
    x.receive()
    private, = _mirrors(x.ctx, 'local-jeff').values()
    confidential = _queue_investigation(x.ctx, 'Protected follow-up', [private])
    independent = _queue_investigation(x.ctx, 'Independent work', [])
    x.offline.add('restricted')
    x.ctx = _workspace(x.ctx.root, [PROJECT, 'public'])
    x.ctx.project_config.mycelium_model = {'enabled': False}
    registry = SimpleNamespace(iter_contexts=lambda: [('lab', x.ctx)], reload_project_config=lambda _: x.ctx.project_config)
    executed = []

    def local_operator(scope):
        executed.append(scope.description)
        return x.ctx.store.write_entry('finding', 'Completed local measurement', 'local-jeff')

    worker = BackgroundWorker(registry, lambda _: SimpleNamespace(investigate=local_operator), raise_workspace_errors=True)
    assert worker.tick() == 1 and executed == ['Independent work']
    assert x.ctx.store.get_entry(confidential).metadata['investigation_status'] == 'pending'
    assert x.ctx.store.get_entry(independent).metadata['investigation_status'] == 'completed'


def _queue_investigation(ctx, description, inputs):
    scope = dict(description=description, benefit='Compare local evidence', consumer='local-jeff', required_data=inputs,
                 source='explicit', estimated_cost='light')
    return ctx.store.write_entry('background_task', json.dumps(dict(pending_investigation=True, scope=scope)), 'local-jeff',
                                 metadata=dict(investigation_status='pending'))


def test_project_subscription_can_precede_its_first_publisher(exchange):
    """A named project member can follow an empty project and read its first publisher's release automatically, while a
    workspace user outside the project sees nothing."""
    x = exchange
    rules = deepcopy(x.rules)
    rules['feeds'].pop('restricted')
    x.update(rules)
    assert dict(projection=PROJECT, feeds=[]) in subscriptions.buckets(x.ctx, viewer='local-jeff')
    subscriptions.change_subscription(x.ctx, PROJECT, viewer='local-jeff')
    assert all(row['projection'] != PROJECT for row in subscriptions.buckets(x.ctx, viewer='other-jeff'))
    rules['feeds']['first'] = descriptor('first', PROJECT)
    x.update(rules)
    x.push('first', [question('initial', 'First release into the project')])
    assert x.receive(2)['first']['seq'] == 1
    assert list(_mirrors(x.ctx, 'local-jeff')) == ['First release into the project']
    assert not _mirrors(x.ctx, 'other-jeff')


def test_interrupted_window_rejects_conflicting_replay_before_any_withdrawal(exchange, monkeypatch):
    """A pinned but interrupted two-event window cannot be replaced by withdrawals at those positions."""
    from opal.distributed import federation_import

    x = exchange
    subscriptions.change_subscription(x.ctx, 'public', feed='cleared')
    held = question('held', 'Retain this public route')
    other = question('other', 'Retain this other public route')
    accepted = x.push('cleared', [held, other])
    x.receive()
    known = _mirrors(x.ctx, 'other-jeff')
    original = x.push('cleared', [question('first', 'First pinned arrival'), question('second', 'Second pinned arrival')])
    with monkeypatch.context() as fault:
        def crash(*args):
            raise OSError('worker_interrupted')
        fault.setattr(federation_import, '_remember_page', crash)
        assert x.receive()['cleared']['commit_oid'] == accepted
    remote_path = x.host / 'repos/feed-cleared.git'
    admin = BareFeed(remote_path, GitRoute(str(remote_path), local=True))
    admin.run('update-ref', 'refs/heads/main', accepted, original)
    x.push('cleared', [notice(held, 'withdrawn', reason='withdrawn'), notice(other, 'withdrawn', reason='withdrawn')])
    x.ctx = _workspace(x.ctx.root, [PROJECT, 'public'])
    state = x.receive()['cleared']
    assert state['commit_oid'] == accepted and state['seq'] == 2 and state['fault'] == 'changed_delivery_receipt'
    assert _mirrors(x.ctx, 'other-jeff') == known


def test_declared_remote_dependency_is_checked_at_dispatch_and_qualifies_its_local_consumers(exchange):
    """A missing or changed exact method holds its released result and the local decision derived from it. Both are ready
    for the member only while the method is available and unchanged, and unrelated work is ready throughout."""
    from opal.knowledge.scientific_premises import premise_state

    x = exchange
    x.follow()
    method = question('method', 'A source method')
    event, raw = question('result', 'Result based on that method')
    dependencies = [{k: method[0][k] for k in ADDRESS}]
    raw = canonical(dict(json.loads(raw), deps=dependencies))
    result = (dict(event, deps=dependencies, version=digest(raw)), raw)
    x.push('cleared', [result])
    x.receive(2)
    finding = x.ctx.store.get_entry(_mirrors(x.ctx, 'local-jeff')['Result based on that method'])
    derived = x.ctx.store.write_entry('finding', 'A local decision using the result', 'local-jeff', derived_from=[finding.entry_id])
    other = x.ctx.store.write_entry('finding', 'Unrelated measurement', 'local-jeff')
    decision, unrelated = x.ctx.store.get_entry(derived), x.ctx.store.get_entry(other)

    def ready():
        return [task_ready(x.ctx, entry, viewer='local-jeff') for entry in (finding, decision, unrelated)]

    assert ready() == [False, False, True]

    x.push('restricted', [method])
    x.receive(2)
    assert ready() == [True, True, True] and not task_ready(x.ctx, finding)
    x.push('restricted', [notice(method, 'qualified', reason='basis_changed', review='approved')])
    assert ready() == [False, False, True]
    x.receive(2)
    state = premise_state(x.ctx.store)
    assert state.qualification(derived, 'local-jeff') and state.qualification(finding.entry_id, 'local-jeff')
    assert not state.qualification(derived, 'other-jeff') and not state.qualification(other, 'local-jeff')
    assert ready() == [False, False, True]


def test_mixed_pollination_defers_only_peer_inputs_and_resumes_after_recovery(exchange):
    """Claiming a manual mixed batch keeps independent candidates runnable and later retries only the deferred peer ID."""
    from opal.distributed.federation_pollination import pollination_entry
    from opal.networking.pollinate import _task_payload

    x = exchange
    subscriptions.change_subscription(x.ctx, 'public', feed='cleared')
    x.push('cleared', [question('peer', 'Peer release for a manual synthesis')])
    x.receive()
    peer, = _mirrors(x.ctx, 'other-jeff').values()
    local = x.ctx.store.write_entry('finding', 'Independent local value', 'local-jeff')
    admission = run_pollinate_impl(x.ctx.store, x.ctx.root, 'local-jeff')
    pending = x.ctx.store.get_entry(admission['task_entry_id'])
    assert set(_task_payload(pending)['candidate_entry_ids']) == {local, peer}
    x.offline.add('cleared')
    ready = pollination_entry(x.ctx, pending)
    assert _task_payload(ready)['candidate_entry_ids'] == [local]
    held, = x.ctx.store.read_work_queue('pollination', ('awaiting_peer_changes',))
    assert _task_payload(held)['candidate_entry_ids'] == [peer]

    # Finish the independent claim without invoking the semantic synthesis provider.
    x.ctx.store.update_entry_metadata(ready.entry_id, 'pollination_status', 'completed')
    x.ctx.store.flag_stale(local, 'Manually completed local work', ready.entry_id)
    another = x.ctx.store.write_entry('finding', 'A second independent observation', 'local-jeff')
    ordinary = run_pollinate_impl(x.ctx.store, x.ctx.root, 'scheduler')
    assert _task_payload(x.ctx.store.get_entry(ordinary['task_entry_id']))['candidate_entry_ids'] == [another]
    x.offline.clear()
    assert _task_payload(pollination_entry(x.ctx, None))['candidate_entry_ids'] == [peer]
