"""Activate verified legacy receipts on a quiescent restored workspace.

A checkpoint binds the original directory, accepted feed pins and exact Knowledge Store UUIDs.
Match each legacy feed to a freshly authorized project projection and prove the original Git
positions are still reachable before installing aliases or saving receiver recovery metadata.
Use migrate_checkpoint with an isolated restore or during a paused site cutover.
"""

import hashlib
import json
from pathlib import Path
import stat

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_access import bind_aliases
from opal.distributed.federation_registry import bootstrap_config, git_cache, private_directory, private_json, refresh_projection, registry_lock
from opal.distributed.relay_protocol import canonical, digest, require


def _legacy_inventory(root):
    root = Path(root)
    require(root.is_dir() and root.absolute() == root.resolve(), 'invalid_migration_root')
    files = []
    directories = [('.', stat.S_IMODE(root.stat().st_mode))]
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if relative.parts[0] == 'federation' or relative.as_posix() == '.federation-installed':
            continue
        require(not path.is_symlink(), 'migration_symlink')
        mode = stat.S_IMODE(path.stat().st_mode)
        if path.is_dir():
            directories.append((relative.as_posix(), mode))
        else:
            require(path.is_file(), 'migration_special_file')
            with path.open('rb') as stream:
                files.append((relative.as_posix(), mode, hashlib.file_digest(stream, 'sha256').hexdigest()))
    return dict(files=len(files), directories=len(directories), sha256=digest(canonical([files, directories])))


def migration_witnesses(report):
    """Return every reviewed accepted commit and alias pin indexed by stable feed ID."""
    pins = {}
    for row in report['transport']['feed_pins']:
        require(not row['fault'], 'legacy_feed_fault')
        if row['accepted_commit']:
            pins.setdefault(row['feed_id'], set()).add(row['accepted_commit'])
    for row in report['transport']['checkpoint_bindings']:
        pins.setdefault(row['feed_id'], set()).add(row['witness'])
    for item in report['workspace']['aliases']:
        _, feed_id, commit, _, _ = item['route']
        pins.setdefault(feed_id, set()).add(commit)
    return pins


def migrate_checkpoint(checkpoint, bootstrap_path, state_dir, workspace_root, *, local_routes=None):
    """Preserve every alias and reviewed accepted pin without changing the original knowledge records."""
    from evals.multisite.upgrade import verify_checkpoint

    checkpoint = Path(checkpoint)
    report = verify_checkpoint(checkpoint)
    bindings = json.loads((checkpoint / 'bindings.json').read_bytes())
    trust, root = bootstrap_config(bootstrap_path), private_directory(state_dir)
    require(report['transport']['directory_fault'] is None and trust['registry_id'] == bindings['registry_id']
            and trust['projection_id'] != 'public', 'invalid_migration_authority')
    require(_legacy_inventory(workspace_root) == report['inventory']['workspace'], 'changed_restored_workspace')
    view = refresh_projection(bootstrap_path, state_dir, workspace_root, local_routes=local_routes)
    with registry_lock(root):
        receipt = private_json(root / 'accepted.json')
        require(not (root / 'revoked.json').exists() and receipt['commit'] == view['commit'], 'changed_migration_authority')
        pins = migration_witnesses(report)
        for row in bindings['feeds']:
            feed = view['feeds'].get(row['feed_id'])
            require(feed is not None and all(feed[key] == row[key] for key in
                                            ('organization_id', 'workspace_id', 'site', 'workspace', 'url')),
                    'unverified_migration_binding')
            git = git_cache(root / ('legacy-' + row['feed_id']), feed['url'], trust, local_routes)
            tip = git.tip()
            require(git.descendant(feed['initial_commit'], tip)
                    and all(git.descendant(pin, tip) for pin in pins.get(row['feed_id'], set())), 'lost_legacy_pin')
        result = dict(format=1, registry_id=trust['registry_id'], projection_id=trust['projection_id'],
                      directory_commit=bindings['directory_commit'], network=bindings['network'],
                      feed_ids=sorted(row['feed_id'] for row in bindings['feeds']), checkpoint_sha256=digest(canonical(report)),
                      transport=report['transport'], workspace=report['workspace'])
        path = root / 'legacy-migration.json'
        require(not path.exists() or private_json(path) == result, 'different_migration_checkpoint')
        bind_aliases(workspace_root, result['workspace']['aliases'])
        atomic_write(path, canonical(result))
        return result
