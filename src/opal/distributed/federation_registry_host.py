"""Provision the authoritative registry, its independent Git projections and single-writer feeds.

The administrator reviews a full policy against an exact canonical main pin. Changes hold
a process lock and persist their input before touching Git, so interrupted provisioning can
resume with identical bytes. Each projection stores only its own scoped history.
Use apply_policy to enroll or revise a registry and serve_git for the authenticated CGI.
"""

from pathlib import Path
import re
import subprocess
import tempfile
import copy
from urllib.parse import urlsplit

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_registry import private_directory, private_json, registry_lock
from opal.distributed.federation_registry_schema import MAX_REGISTRY, identifier, origin, validate_policy
from opal.distributed.relay_git import BareFeed, GitRoute, OID
from opal.distributed.relay_protocol import canonical, digest, parse, require


HOOK = b'''#!/bin/sh
set -eu
read -r old new ref
test "$ref" = refs/heads/main
test "$old" != 0000000000000000000000000000000000000000
test "$new" != 0000000000000000000000000000000000000000
test "$(git rev-list --parents -n 1 "$new")" = "$new $old"
if read -r more; then exit 1; fi
'''


def _tip(repo):
    code, result = repo.run('rev-parse', '--verify', 'refs/heads/main', check=False)
    return None if code else result.strip().decode('ascii')


def _stage_blob(repo, path, data, previous):
    if previous:
        prior = repo.tree(previous)
        require(prior.keys() == {path}, 'unexpected_admin_tree')
        if repo.read(prior[path], MAX_REGISTRY) == data:
            return previous
        tip = repo.commit_files(previous, {path: data})
    else:
        with tempfile.TemporaryDirectory(dir=repo.cache) as scratch:
            index = Path(scratch) / 'index'
            _, blob = repo.run('hash-object', '-w', '--stdin', data=data)
            repo.run('update-index', '--add', '--cacheinfo', '100644,' + blob.strip().decode() + ',' + path, index=index)
            _, tree = repo.run('write-tree', index=index)
            _, commit = repo.run('commit-tree', tree.strip().decode(), '-m', 'Initialize repository')
            tip = commit.strip().decode()
    return tip


def _repo(root, name):
    path = root / 'repos' / (name + '.git')
    return BareFeed(path, GitRoute(str(path), local=True))


def _feed(root, feed_id):
    repo = _repo(root, 'feed-' + feed_id)
    if not _tip(repo):
        initial = _stage_blob(repo, 'released.jsonl', b'', None)
        repo.run('update-ref', 'refs/heads/main', initial, '0' * 40)
    repo.run('config', 'receive.denyNonFastForwards', 'true')
    repo.run('config', 'receive.denyDeletes', 'true')
    repo.run('config', 'receive.fsckObjects', 'true')
    hook_dir = repo.cache / 'hooks'
    hook_dir.mkdir(exist_ok=True, mode=0o700)
    hook = hook_dir / 'pre-receive'
    atomic_write(hook, HOOK)
    hook.chmod(0o700)
    _, roots = repo.run('rev-list', '--max-parents=0', 'refs/heads/main', maximum=42)
    pins = roots.decode().splitlines()
    require(len(pins) == 1, 'unverified_feed_history')
    return pins[0]


def _acl(name, readers, writer=None):
    return dict(repo=name + '.git', readers=readers, writer=writer)


def _read_policy(root, commit):
    repo = _repo(root, 'canonical')
    return parse(repo.path(repo.tree(commit), 'registry.json', MAX_REGISTRY), MAX_REGISTRY)


def _ledger(previous, policy):
    ledger = copy.deepcopy(previous.get('ledger', {'feed_owners': {}, 'urls': {}, 'identities': {}, 'projects': [],
                                                  'peer_bindings': {}, 'feed_bindings': {}}))
    for project_id, members in sorted(policy['projects'].items()):
        if project_id not in ledger['projects']:
            ledger['projects'].append(project_id)
        for member in members:
            owner = list(origin(member))
            ledger['peer_bindings'][canonical([project_id, *owner]).decode()] = [member['endpoint'], member['service_identity']]
            require(ledger['identities'].setdefault(member['service_identity'], owner) == owner, 'service_identity_rebound')
    for feed_id, row in policy['feeds'].items():
        ledger['feed_bindings'][feed_id] = [row['url'], row['writer_identity']]
        immutable = [row[key] for key in ('organization_id', 'workspace_id', 'site', 'workspace', 'audience')]
        require(ledger['feed_owners'].setdefault(feed_id, immutable) == immutable, 'feed_identity_rebound')
        require(ledger['urls'].setdefault(row['url'], feed_id) == feed_id, 'feed_url_reused')
        require(ledger['identities'].setdefault(row['writer_identity'], immutable[:2]) == immutable[:2],
                'writer_identity_rebound')
    return ledger


def _membership(members):
    result = set()
    for row in members:
        result.add((*origin(row), None))
        result.update((*origin(row), subject) for subject in row['subjects'])
    return result


def _review(previous, policy, review):
    old = previous.get('policy', {'projects': {}, 'feeds': {}})
    if previous:
        require((old['registry_id'], old['host']) == (policy['registry_id'], policy['host']), 'registry_identity_rebound')
    for project_id, members in policy['projects'].items():
        before = old['projects'].get(project_id, [])
        if project_id in previous.get('ledger', {}).get('projects', []) and _membership(members) - _membership(before):
            require(project_id in review['admit_history'], 'explicit_history_admission_required')
        for row in members:
            locator = canonical([project_id, *origin(row)]).decode()
            known = previous.get('ledger', {}).get('peer_bindings', {}).get(locator)
            if known and known != [row['endpoint'], row['service_identity']]:
                require(review['approve_rotation'], 'explicit_rotation_required')
    for feed_id, row in policy['feeds'].items():
        before = old['feeds'].get(feed_id)
        if row['audience'] == 'public' and row != before:
            require(review['clear_public'], 'separate_public_clearance_required')
        known = previous.get('ledger', {}).get('feed_bindings', {}).get(feed_id)
        if known and known != [row['url'], row['writer_identity']]:
            require(review['approve_rotation'], 'explicit_rotation_required')
        if not before and feed_id in previous.get('ledger', {}).get('feed_owners', {}):
            require(row['audience'] in review['admit_history'], 'explicit_history_admission_required')


def _prepare(root, policy, projections, previous, review, expected, active):
    registry = dict(format=1, version=previous.get('version', 0) + 1, policy=policy, review=review,
                    previous=expected, ledger=_ledger(previous, policy))
    canonical_bytes = canonical(registry)
    require(len(canonical_bytes) <= MAX_REGISTRY, 'registry_size')
    paths = {'/authority/registry.git': _acl('canonical', policy['maintainers'])}
    for project_id, view in projections.items():
        readers = None if project_id == 'public' else [row['service_identity'] for row in view['members']]
        paths[f'/registry/{project_id}.git'] = _acl('projection-' + project_id, readers)
    for feed_id, row in policy['feeds'].items():
        repo_path = urlsplit(row['url']).path
        require(not repo_path.startswith(('/registry/', '/authority/')), 'reserved_registry_path')
        require(repo_path not in paths, 'shared_repository')
        project_id = row['audience']
        readers = paths[f'/registry/{project_id}.git']['readers']
        paths[repo_path] = _acl('feed-' + feed_id, readers, row['writer_identity'])
        projections[project_id]['feeds'][feed_id] = dict(row, initial_commit=_feed(root, feed_id))

    refs = []
    retained = dict(active.get('retained', {}))
    pins = {}
    for project_id, view in projections.items():
        name = 'projection-' + project_id
        repo = _repo(root, name)
        old = retained.get(project_id)
        require(_tip(repo) == old, 'changed_projection_main')
        if old:
            prior = parse(repo.path(repo.tree(old), 'projection.json', MAX_REGISTRY), MAX_REGISTRY)
            view['version'] = prior['version']
            if prior != view:
                view['version'] += 1
        raw = canonical(view)
        require(len(raw) <= MAX_REGISTRY - 2048, 'registry_size')
        tip = _stage_blob(repo, 'projection.json', raw, old)
        refs.append([name, old, tip])
        retained[project_id] = pins[project_id] = tip
    repo = _repo(root, 'canonical')
    old = active.get('commit')
    require(_tip(repo) == old, 'changed_canonical_main')
    commit = _stage_blob(repo, 'registry.json', canonical_bytes, old)
    refs.append(['canonical', old, commit])
    return refs, dict(commit=commit, projections=pins, retained=retained, paths=paths)


def apply_policy(root, policy, expected, *, admit_history=(), approve_rotation=False, clear_public=False):
    """Review against a canonical pin or 'new'. Retry identical input to finish a crash-interrupted installation."""
    projections = validate_policy(policy)
    require(all(identifier(k) for k in admit_history), 'invalid_history_admission')
    root = private_directory(root)
    private_directory(root / 'repos')
    review = dict(admit_history=sorted(set(admit_history)), approve_rotation=approve_rotation, clear_public=clear_public)
    request_digest = digest(canonical(dict(policy=policy, expected=expected, review=review)))
    with registry_lock(root):
        active_path, pending = root / 'active.json', root / 'pending.json'
        active = private_json(active_path) if active_path.exists() else {}
        if pending.exists():
            plan = private_json(pending)
            require(plan['active']['request_sha256'] == request_digest, 'resume_pending_policy')
        elif active.get('request_sha256') == request_digest:
            return active
        else:
            require(expected == active.get('commit', 'new'), 'unexpected_canonical_pin')
            previous = _read_policy(root, expected) if active else {}
            _review(previous, policy, review)
            refs, updated = _prepare(root, policy, projections, previous, review, expected, active)
            updated['request_sha256'] = request_digest
            plan = dict(refs=refs, active=updated)
            raw = canonical(plan)
            require(len(raw) <= MAX_REGISTRY, 'registry_size')
            atomic_write(pending, raw)
        for name, previous, target in plan['refs']:
            repo = _repo(root, name)
            actual = _tip(repo)
            if actual != target:
                require(actual == previous, 'unexpected_recovery_ref')
                repo.run('update-ref', 'refs/heads/main', target, previous or '0' * 40)
        atomic_write(active_path, canonical(plan['active']))
        pending.unlink()
        return plan['active']


def rollback_policy(root, target, expected, **review):
    """Reapply a historical policy as a new forward revision with current historical admission review."""
    root = private_directory(root)
    with registry_lock(root, shared=True):
        active = private_json(root / 'active.json')
        repo = _repo(root, 'canonical')
        require(active['commit'] == expected and repo.descendant(target, expected), 'unverified_rollback_revision')
        policy = _read_policy(root, target)['policy']
    return apply_policy(root, policy, expected, **review)


def _git_request(active, env):
    path = env.get('PATH_INFO', '')
    match = re.fullmatch(r'(/[A-Za-z0-9_/-]+\.git)/(info/refs|git-(?:upload|receive)-pack)', path)
    if not match:
        return None
    repo = active['paths'].get(match[1])
    if repo is None:
        return None
    resource = match[2]
    method, query = env.get('REQUEST_METHOD'), env.get('QUERY_STRING', '')
    if resource == 'info/refs':
        if method != 'GET' or query not in ('service=git-upload-pack', 'service=git-receive-pack'):
            return None
        operation = query.removeprefix('service=')
    else:
        if method != 'POST' or query or env.get('CONTENT_TYPE') != 'application/x-' + resource + '-request':
            return None
        size = env.get('CONTENT_LENGTH', '')
        if not re.fullmatch(r'[0-9]{1,8}', size) or int(size) > 8 * 1024 * 1024:
            return None
        operation = resource
    principal = env.get('REMOTE_USER') or None
    if operation == 'git-receive-pack':
        if not principal or repo['writer'] != principal:
            return None
    elif repo['readers'] is not None and principal not in repo['readers']:
        return None
    return '/' + repo['repo'] + '/' + resource


def serve_git(root, env, incoming, outgoing):
    """Serve a fixed smart-HTTP Git operation using a web-server-authenticated REMOTE_USER."""
    root = private_directory(root)
    with registry_lock(root, shared=True):
        allowed = None
        if not (root / 'pending.json').exists() and (root / 'active.json').exists():
            allowed = _git_request(private_json(root / 'active.json'), env)
        if allowed is None:
            outgoing.write(b'Status: 404 Not Found\r\nCache-Control: no-store\r\nContent-Length: 0\r\n\r\n')
            return
        forwarded = {k: env[k] for k in ('REQUEST_METHOD', 'QUERY_STRING', 'REMOTE_USER', 'CONTENT_TYPE',
                                          'CONTENT_LENGTH') if k in env}
        forwarded.update(PATH='/usr/bin:/bin', HOME='/nonexistent', GIT_PROJECT_ROOT=str(root / 'repos'),
                         GIT_HTTP_EXPORT_ALL='1', PATH_INFO=allowed, GIT_CONFIG_NOSYSTEM='1',
                         GIT_CONFIG_GLOBAL='/dev/null', LC_ALL='C')
        subprocess.run(['/usr/bin/git', 'http-backend'], stdin=incoming, stdout=outgoing, env=forwarded,
                       timeout=35, check=True)


def stage_legacy_feed(root, feed_id, source_repo, approved_tip):
    """Copy only the reviewed legacy main into a new private feed before its first registry enrollment."""
    require(identifier(feed_id) and isinstance(approved_tip, str) and OID.fullmatch(approved_tip), 'invalid_legacy_pin')
    root = private_directory(root)
    private_directory(root / 'repos')
    source = Path(source_repo).resolve(strict=True)
    with registry_lock(root):
        require(not (root / 'pending.json').exists(), 'resume_pending_policy')
        if (root / 'active.json').exists():
            active = private_json(root / 'active.json')
            require(feed_id not in _read_policy(root, active['commit'])['ledger']['feed_owners'], 'feed_already_bound')
        path = root / 'repos' / ('feed-' + feed_id + '.git')
        repo = BareFeed(path, GitRoute(str(source), local=True))
        tip = repo.tip()
        require(tip == approved_tip and _tip(repo) in (None, tip), 'changed_approved_legacy_tip')
        previous = None
        for commit in repo.revisions(None, tip):
            _, parents = repo.run('rev-list', '--parents', '-n', '1', commit)
            require(len(parents.split()) <= 2, 'merged_legacy_feed')
            repo.validate_history(previous, commit)
            previous = commit
        repo.run('update-ref', 'refs/heads/main', tip)
        repo.run('update-ref', '-d', 'refs/private/fetched', tip)
        return tip
