"""Verify subscription catch-up from an archived relay workspace and separately reviewed Git histories.

Rehearse the operator cutover, run the new receiver against the staged repositories and inspect
old local IDs, the former file mismatch, route withdrawals and an unresolved outgoing push.
Host credential and provider behavior are outside this restored-site exercise.
"""

import json
import shutil

import pytest

from evals.multisite.upgrade import checkpoint
from opal.distributed import federation_registry_bridge as bridge
from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_access import replace_grants
from opal.distributed.federation_registry_host import apply_policy
from opal.distributed.federation_registry_migration import migrate_checkpoint
from opal.distributed.federation_subscriptions import change_subscription, journal, tick
from opal.distributed.relay_git import BareFeed, GitRoute
from opal.distributed.relay_protocol import canonical
from tests.components.distributed.multisite.test_federation_registry_migration import _policy
from tests.components.distributed.multisite.test_upgrade import _workspace, legacy_archive


pytestmark = pytest.mark.gate


def test_receiver_backfills_original_file_mismatch_and_retains_accepted_legacy_routes(tmp_path, legacy_archive, monkeypatch):
    """The old citation still resolves to its exact ID, the withdrawn route stays hidden and the unmatched page imports."""
    root = tmp_path.resolve()
    archive, project = legacy_archive, 'historical-project'
    saved = root / 'cutover'
    report = checkpoint(archive.ctx.root, archive.network.receiver.root, archive.bindings, saved)
    workspace = root / 'copy'
    shutil.copytree(saved / 'workspace', workspace)
    host = root / 'authority'
    policy = _policy(archive, host)
    active = apply_policy(host, policy, 'new')
    bootstrap = root / 'bootstrap.json'
    trust = dict(registry_id='enterprise', projection_id=project, url=f'https://relay.example/registry/{project}.git',
                 initial_commit=active['projections'][project], allowed_hosts=policy['allowed_hosts'], organization_id='org-b',
                 workspace_id='research-b', service_identity='service-b', subjects={'member': dict(organization_id='org-b',
                                                                                                 subject_id='jeff')})
    atomic_write(bootstrap, canonical(trust))
    links = {'https://relay.example' + path: host / 'repos' / row['repo'] for path, row in active['paths'].items()}
    state = root / 'projection'
    migrate_checkpoint(saved, bootstrap, state, workspace, local_routes=links)
    binding = dict(bindings=[dict(workspace_id='ws-b', registry_id='enterprise', projection_id=project,
                                  bootstrap=str(bootstrap), state_dir=str(state))])

    def local_request(workspace_root, request):
        result = bridge.verify_request(binding, request, local_routes=links)
        assert result['authorized']
        replace_grants(workspace_root, 'enterprise', request['projection_id'], result['grants'], observed_at=result['observed_at'])
        return result

    monkeypatch.setattr(bridge, '_worker_request', local_request)
    ctx = _workspace(workspace)
    ctx.project_config.raw['enterprise_federation'] = dict(enabled=True, registry_id='enterprise', projections=[project])
    change_subscription(ctx, project)
    for _ in range(4):
        result = tick(ctx)
        if result['status'] == 'current':
            break

    assert result['status'] == 'current'
    with journal(ctx, 'enterprise') as (_, db):
        mirrors = {json.loads(r['edition'])[3]: r['mirror'] for r in db.execute('SELECT * FROM editions')}
        assert db.execute('SELECT COUNT(*) FROM receipts').fetchone()[0] == 4
    assert {page: mirrors[page] for page in archive.mirrors} == archive.mirrors
    assert set(mirrors) == {'old', 'current', 'unmatched'}
    assert ctx.store.get_entry(archive.citation).derived_from == [mirrors['current']]
    assert ctx.store.get_visible_entry(mirrors['old'], 'member') is None
    assert ctx.store.get_visible_entry(mirrors['unmatched'], 'member').content == 'Released measurement unmatched'
    assert list(workspace.glob('relay-publications/*/*.pending'))
    assert json.loads((state / 'legacy-migration.json').read_bytes())['workspace'] == report['workspace']

    # The independent public history has its own aliases, but receives exactly the same approved body.
    policy['feeds']['public-a'] = dict(policy['feeds']['feed-a'], feed_id='public-a', audience='public',
                                       site='public-a', workspace='open-lab', url='https://relay.example/open/feed.git')
    updated = apply_policy(host, policy, active['commit'], clear_public=True)
    links.update({'https://relay.example' + path: host / 'repos' / row['repo'] for path, row in updated['paths'].items()})
    public_trust = dict(trust, projection_id='public', url='https://relay.example/registry/public.git',
                        initial_commit=updated['projections']['public'])
    public_bootstrap = root / 'public.json'
    atomic_write(public_bootstrap, canonical(public_trust))
    binding['bindings'].append(dict(workspace_id='ws-b', registry_id='enterprise', projection_id='public',
                                    bootstrap=str(public_bootstrap), state_dir=str(root / 'public-projection')))
    ctx.project_config.raw['enterprise_federation']['projections'].append('public')
    old = next(json.loads(p.read_bytes()) for p in (workspace / 'relay-imports').glob('*.json')
               if json.loads(p.read_bytes())['address']['page'] == 'current')
    page = old['edition']
    header = dict(old['address'], network='enterprise', protocol=1, site='public-a', workspace='open-lab',
                  seq=1, kind='page', review='unreviewed', **{k: page[k] for k in ('deps', 'links', 'file_hashes')})
    writer = BareFeed(root / 'public-author', GitRoute(str(host / 'repos/feed-public-a.git'), local=True))
    before = writer.tip()
    after = writer.commit_files(before, {'released.jsonl': canonical(header) + b'\n',
                              f"pages/current@{header['version']}.json": canonical(page)})
    writer.push(before, after)
    change_subscription(ctx, 'public', feed='public-a')
    for _ in range(2):
        tick(ctx)
    shared = ctx.store.get_visible_entry(mirrors['current'], 'outside-the-project')
    assert shared is not None and shared.entry_id == archive.mirrors['current']
    shown = shared.metadata['remote']
    assert (shown['network'], shown['site'], shown['workspace']) == ('enterprise', 'org-a', 'research-a')
    assert old['network'] == 'network' and old['address']['workspace'] == 'ws-a'
