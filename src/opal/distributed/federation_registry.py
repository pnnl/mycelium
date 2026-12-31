"""Accept a pinned enterprise Git projection and derive grants for one local workspace.

The protected bootstrap binds one independent main ref, exact service identity and a local
viewer-to-subject mapping. A fresh fetch validates the full advance before replacing the
projection's grants. Offline inspection reads the last accepted operator receipt.
Start with refresh_projection for a live decision or accepted_projection for recovery.
"""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import time

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_access import replace_grants
from opal.distributed.federation_registry_schema import MAX_REGISTRY, exact, git_url, hosts, identifier, origin, validate_projection
from opal.distributed.relay_git import BareFeed, GitRoute, OID, request_deadline
from opal.distributed.relay_protocol import canonical, digest, parse, require


def private_directory(path):
    path = Path(path).absolute()
    path.mkdir(exist_ok=True, mode=0o700)
    info = path.lstat()
    require(path.resolve() == path and stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and not info.st_mode & 0o077, 'registry_directory_permissions')
    return path


def private_json(path):
    path = Path(path).absolute()
    info = path.lstat()
    require(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_uid in (0, os.geteuid())
            and not info.st_mode & 0o077 and 0 < info.st_size <= MAX_REGISTRY, 'registry_file_permissions')
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), 'duplicate_registry_field')
        return result
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


@contextmanager
def registry_lock(root, *, shared=False):
    fd = os.open(root / 'registry.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def bootstrap_config(path):
    """Load the operator-installed trust pin and locally authenticated identity mappings."""
    value = private_json(path)
    fields = {'registry_id', 'projection_id', 'url', 'initial_commit', 'allowed_hosts', 'organization_id',
              'workspace_id', 'service_identity', 'subjects'}
    require(isinstance(value, dict) and fields <= value.keys() <= fields | {'credential_helper'}, 'invalid_bootstrap')
    hosts(value['allowed_hosts'])
    git_url(value['url'], value['allowed_hosts'])
    require(isinstance(value['initial_commit'], str) and OID.fullmatch(value['initial_commit'])
            and all(identifier(value[k]) for k in ('registry_id', 'projection_id', 'organization_id',
                                                   'workspace_id', 'service_identity')), 'invalid_bootstrap_identity')
    subjects = value['subjects']
    require(isinstance(subjects, dict) and len(subjects) <= 512, 'invalid_bootstrap_subjects')
    for viewer, subject in subjects.items():
        exact(subject, {'organization_id', 'subject_id'})
        require(identifier(viewer) and identifier(subject['organization_id']) and identifier(subject['subject_id']),
                'invalid_bootstrap_subjects')
    require(len({(row['organization_id'], row['subject_id']) for row in subjects.values()}) == len(subjects),
            'duplicate_local_subject')
    helper = value.get('credential_helper')
    if helper is not None:
        require(isinstance(helper, str) and re.fullmatch(r'/[A-Za-z0-9_./-]+', helper)
                and Path(helper).resolve() == Path(helper) and os.access(helper, os.X_OK), 'credential_helper')
    return value


def git_cache(cache, url, trust, local_routes):
    git_url(url, trust['allowed_hosts'])
    if local_routes is None:
        return BareFeed(cache, GitRoute(url, credential_helper=trust.get('credential_helper')))
    require(url in local_routes, 'unmapped_fixture_route')
    return BareFeed(cache, GitRoute(str(Path(local_routes[url]).resolve()), local=True))


def _authority(trust):
    fields = ('registry_id', 'projection_id', 'organization_id', 'workspace_id', 'url', 'initial_commit')
    return digest(canonical([trust[key] for key in fields]))


def _snapshot(git, commit, trust):
    tree = git.tree(commit)
    require(tree.keys() == {'projection.json'}, 'unexpected_projection_tree')
    _, parents = git.run('rev-list', '--parents', '-n', '1', commit)
    require(len(parents.split()) <= 2, 'merged_registry_history')
    value = parse(git.read(tree['projection.json'], MAX_REGISTRY), MAX_REGISTRY)
    validate_projection(value, trust['registry_id'], trust['projection_id'], trust['allowed_hosts'])
    return value


def _accepted(root, trust):
    path = root / 'accepted.json'
    if path.exists():
        value = private_json(path)
        require(value['authority'] == _authority(trust), 'changed_registry_bootstrap')
        return value
    return None


def accepted_projection(bootstrap_path, state_dir):
    """Return an operator-only offline receipt, preserving the time of its last verification."""
    trust, root = bootstrap_config(bootstrap_path), private_directory(state_dir)
    with registry_lock(root, shared=True):
        saved = _accepted(root, trust)
        require(saved is not None, 'projection_unverified')
        require(saved['trust_sha256'] == digest(canonical(trust)), 'refresh_changed_local_identity')
        view = _visible(saved['snapshot'], trust, saved['commit'], saved['observed_at'])[0]
        return dict(view, feeds={}, members=[]) if (root / 'revoked.json').exists() else view


def _visible(snapshot, trust, commit, observed):
    view = dict(snapshot, commit=commit, observed_at=observed)
    if snapshot['projection_id'] == 'public':
        return view, dict.fromkeys(snapshot['feeds'])
    member = next((row for row in snapshot['members'] if origin(row) == origin(trust)
                   and row['service_identity'] == trust['service_identity']), None)
    if member is None:
        return dict(view, members=[], feeds={}), {}
    viewers = [viewer for viewer, subject in trust['subjects'].items()
               if subject['organization_id'] == member['organization_id'] and subject['subject_id'] in member['subjects']]
    return view, {feed_id: viewers for feed_id in snapshot['feeds']}


def verify_authority(trust, state_dir, *, workspace_root=None, restore=False, local_routes=None):
    """Verify the transport-owned projection. A separate worker may install the returned grant observation."""
    root = private_directory(state_dir)
    with registry_lock(root), request_deadline():
        observed = time.time()
        revoked = root / 'revoked.json'
        require(restore or not revoked.exists(), 'projection_revoked')
        saved = _accepted(root, trust)
        git = git_cache(root / 'git', trust['url'], trust, local_routes)
        commit = git.tip()
        prior = saved['commit'] if saved else trust['initial_commit']
        snapshot = _snapshot(git, prior, trust)
        for revision in git.revisions(prior, commit):
            update = _snapshot(git, revision, trust)
            require(update['version'] == snapshot['version'] + 1, 'projection_version_jump')
            snapshot = update
        require(time.time() - observed < 300, 'expired_registry_verification')
        view, grants = _visible(snapshot, trust, commit, observed)
        receipt = dict(authority=_authority(trust), trust_sha256=digest(canonical(trust)), commit=commit,
                       observed_at=observed, snapshot=snapshot)
        atomic_write(root / 'accepted.json', canonical(receipt))
        if restore and revoked.exists():
            revoked.unlink()
        if workspace_root is not None:
            replace_grants(workspace_root, trust['registry_id'], trust['projection_id'], grants, observed_at=observed)
        return view, grants


def refresh_projection(bootstrap_path, state_dir, workspace_root, *, local_routes=None, restore=False):
    """Verify live main and replace this projection's grants. Local routes are available to isolated Git fixtures."""
    trust = bootstrap_config(bootstrap_path)
    return verify_authority(trust, state_dir, workspace_root=workspace_root, restore=restore, local_routes=local_routes)[0]


def revoke_projection(bootstrap_path, state_dir, workspace_root=None):
    """Invalidate a notified projection's local grants immediately and preserve its last accepted Git pin."""
    trust, root = bootstrap_config(bootstrap_path), private_directory(state_dir)
    with registry_lock(root):
        atomic_write(root / 'revoked.json', canonical(dict(authority=_authority(trust))))
        if workspace_root is not None:
            replace_grants(workspace_root, trust['registry_id'], trust['projection_id'], {}, observed_at=time.time())


def authorized_feed(trust, view, grants, feed_id, purpose, viewer):
    """Check the effective task viewer or publisher against the very snapshot that was just verified."""
    require(purpose in ('publish', 'subscribe', 'dispatch', 'ask'), 'unknown_registry_purpose')
    feed = view['feeds'].get(feed_id)
    require(feed is not None, 'feed_unavailable')
    if purpose == 'publish':
        require(origin(feed) == origin(trust) and feed['writer_identity'] == trust['service_identity'],
                'wrong_feed_writer')
        if viewer is not None:
            require(identifier(viewer), 'unknown_local_release_signer')
            subject = trust['subjects'].get(viewer)
            require(subject is not None and subject['organization_id'] == trust['organization_id'],
                    'unknown_local_release_signer')
    if purpose == 'ask':
        require(view['projection_id'] != 'public', 'peer_authority_unavailable')
    if view['projection_id'] != 'public' and (viewer is not None or purpose in ('ask', 'dispatch')):
        require(identifier(viewer) and viewer in grants.get(feed_id, ()), 'viewer_outside_audience')
    return feed


def authorize_feed(bootstrap_path, state_dir, workspace_root, feed_id, purpose, *, viewer=None, local_routes=None):
    """Resolve a feed for a single fresh action. Protected dispatch and peer requests require a named viewer."""
    trust = bootstrap_config(bootstrap_path)
    view, grants = verify_authority(trust, state_dir, workspace_root=workspace_root, local_routes=local_routes)
    return authorized_feed(trust, view, grants, feed_id, purpose, viewer)
