"""Verify the site cutover from a checkpointed directory to vetted enterprise Git feeds.

The test restores the real relay fixture, stages only each reviewed main, activates the
saved aliases and reopens its original scientific records. Manual upstream history review,
independent host credentials and interrupted push reconciliation have separate evidence.
"""

import shutil

import pytest

from evals.multisite.upgrade import checkpoint, verify_checkpoint
from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_access import can_read, migrated_entry_id
from opal.distributed.federation_registry_host import apply_policy, stage_legacy_feed
from opal.distributed.federation_registry_migration import migrate_checkpoint
from opal.distributed.relay_protocol import InvalidFeed, canonical
from tests.components.distributed.multisite.test_federation_registry import git, member
from tests.components.distributed.multisite.test_upgrade import legacy_archive


pytestmark = pytest.mark.gate


def _policy(archive, host_root):
    members, feeds = [], {}
    for row in archive.bindings['feeds']:
        identity = 'service-' + row['site']
        project_member = dict(member(row['organization_id'], identity), workspace_id=row['workspace_id'])
        members.append(project_member)
        repo = archive.network.routes[row['url']]
        tip = git(repo, 'rev-parse', 'refs/heads/main').strip().decode()
        stage_legacy_feed(host_root, row['feed_id'], repo, tip)
        feeds[row['feed_id']] = dict(row, audience='historical-project', writer_identity=identity)
    return dict(registry_id=archive.bindings['registry_id'], host='relay.example', allowed_hosts=['relay.example', 'peer.example'],
                projects={'historical-project': members}, feeds=feeds, maintainers=['host-maintainer'])


def test_rehearsed_migration_preserves_aliases_routes_and_pending_pushes(tmp_path, legacy_archive):
    """Migrating twice keeps both original IDs, the four-event cursor, the unresolved push and the private checkpoint."""
    root = tmp_path.resolve()
    host = root / 'host-registry'
    archive = legacy_archive
    saved = root / 'upgrade-checkpoint'
    report = checkpoint(archive.ctx.root, archive.network.receiver.root, archive.bindings, saved)
    workspace = root / 'restored-site'
    shutil.copytree(saved / 'workspace', workspace)
    rules = _policy(archive, host)
    active = apply_policy(host, rules, 'new')
    projection_id = 'historical-project'
    bootstrap = root / 'trust.json'
    trust = dict(registry_id='enterprise', projection_id=projection_id, url=f'https://relay.example/registry/{projection_id}.git',
                 initial_commit=active['projections'][projection_id], allowed_hosts=rules['allowed_hosts'], organization_id='org-b',
                 workspace_id='research-b', service_identity='service-b', subjects={'member': dict(organization_id='org-b',
                                                                                                 subject_id='jeff')})
    atomic_write(bootstrap, canonical(trust))
    links = {'https://relay.example' + path: host / 'repos' / row['repo'] for path, row in active['paths'].items()}
    state = root / 'receiver-registry'
    result = migrate_checkpoint(saved, bootstrap, state, workspace, local_routes=links)
    assert result == migrate_checkpoint(saved, bootstrap, state, workspace, local_routes=links)
    assert result['workspace'] == report['workspace'] and result['transport'] == report['transport']
    assert result['network'] == archive.bindings['network']
    assert verify_checkpoint(saved) == report
    assert len(result['workspace']['pending_pushes']) == 1
    cursor, = result['workspace']['receiver_cursors']
    assert cursor['feed_id'] == 'feed-a' and cursor['cursor']['through'] == 4
    aliases = sorted((row['edition'][3], row['entry_id']) for row in result['workspace']['aliases'])
    assert aliases == [('current', archive.mirrors['current']), ('old', archive.mirrors['old'])]
    for row in result['workspace']['aliases']:
        assert migrated_entry_id(workspace, row['edition']) == row['entry_id']
        assert can_read(workspace, 'legacy/' + row['entry_id'], 'member')
        assert not can_read(workspace, 'legacy/' + row['entry_id'], 'outsider')
    (workspace / 'extra-local-file').touch()
    with pytest.raises(InvalidFeed, match='changed_restored_workspace'):
        migrate_checkpoint(saved, bootstrap, state, workspace, local_routes=links)
