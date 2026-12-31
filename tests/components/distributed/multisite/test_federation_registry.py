"""Verify that enterprise Git provisioning and pinned site acceptance enforce scoped readership.

The tests operate real local bare repositories and exercise Git's smart HTTP backend through
the same authenticated gateway used by the deployment. The deployment's TLS authenticator
and independent credential owners require separate host evidence.
"""

from copy import deepcopy
import json
import subprocess
import tempfile

import pytest

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_access import bind_route, can_read, edition_key
from opal.distributed.federation_registry import accepted_projection, authorize_feed, refresh_projection, revoke_projection
from opal.distributed.federation_registry_host import apply_policy, rollback_policy, serve_git
from opal.distributed.relay_protocol import InvalidFeed, canonical


pytestmark = pytest.mark.gate
HOST = 'registry.example'
PEER = 'peer.example'
PROJECT = 'research'
BASE = 'https://' + HOST
EDITION = ['enterprise', 'org-a', 'lab', 'method', '1' * 64]


def member(org, identity):
    return dict(organization_id=org, workspace_id='lab', service_identity=identity, subjects=['jeff'],
                endpoint=f'https://{PEER}/{identity}', protocol_versions=[1])


def descriptor(feed_id, audience):
    return dict(feed_id=feed_id, organization_id='org-a', workspace_id='lab', site='a', workspace='legacy-a',
                audience=audience, url=f'{BASE}/feeds/{feed_id}.git', writer_identity='service-a')


def policy():
    return dict(registry_id='enterprise', host=HOST, allowed_hosts=[HOST, PEER], maintainers=['maintainer'],
                projects={PROJECT: [member('org-a', 'service-a'), member('org-b', 'service-b')]},
                feeds={k: descriptor(k, p) for k, p in [('restricted', PROJECT), ('cleared', 'public')]})


def config(folder, pins, *, project=PROJECT):
    path = folder / ('bootstrap-' + project + '.json')
    trust = dict(registry_id='enterprise', projection_id=project, organization_id='org-b', workspace_id='lab',
                 service_identity='service-b', url=f'{BASE}/registry/{project}.git', initial_commit=pins[project],
                 allowed_hosts=[HOST, PEER], subjects={
                     'local-jeff': dict(organization_id='org-b', subject_id='jeff'),
                     'other-jeff': dict(organization_id='org-a', subject_id='jeff')})
    atomic_write(path, canonical(trust))
    return path


def routes(host, active):
    return {BASE + path: host / 'repos' / item['repo'] for path, item in active['paths'].items()}


def git(repo, *args, incoming=None):
    return subprocess.run(['/usr/bin/git', '--git-dir', str(repo), *args], input=incoming,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=15).stdout


def cgi(host, path, principal, *, service='git-upload-pack', data=None, spoof=None):
    env = dict(PATH_INFO=path + '/info/refs', QUERY_STRING='service=' + service, REQUEST_METHOD='GET')
    if data is not None:
        env.update(PATH_INFO=path + '/' + service, QUERY_STRING='', REQUEST_METHOD='POST',
                   CONTENT_TYPE='application/x-' + service + '-request', CONTENT_LENGTH=str(len(data)))
    if principal:
        env['REMOTE_USER'] = principal
    if spoof:
        env['HTTP_REMOTE_USER'] = spoof
    with tempfile.TemporaryFile() as incoming, tempfile.TemporaryFile() as outgoing:
        if data:
            incoming.write(data)
            incoming.seek(0)
        serve_git(host, env, incoming, outgoing)
        outgoing.seek(0)
        return outgoing.read()


def _packet(raw):
    return f'{len(raw) + 4:04x}'.encode() + raw


def wanted(commit):
    return _packet(f'want {commit}\n'.encode()) + b'0000' + _packet(b'done\n')


def reachable_bytes(repo):
    objects = git(repo, 'rev-list', '--objects', '--all', '--no-object-names').splitlines()
    return b'\n'.join(git(repo, 'cat-file', '-p', oid.decode()) for oid in objects)


def test_gateway_matches_real_git_discovery_and_full_public_object_history(tmp_path):
    """The host serves the public pack anonymously and conceals the entire project and canonical namespace. Every refusal
    is byte for byte the empty answer given for a repository that does not exist, and neither the public history nor the
    anonymous answers for public repositories name a protected identity."""
    root = tmp_path.resolve() / 'authority'
    rules = policy()
    first = apply_policy(root, rules, 'new', clear_public=True)
    updated = deepcopy(rules)
    updated['projects'][PROJECT][1]['subjects'].append('hidden-history-subject')
    last = apply_policy(root, updated, first['commit'], admit_history=[PROJECT])
    public = '/registry/public.git'
    pin = last['projections']['public']
    absent = cgi(root, '/registry/absent.git', None)
    assert absent.startswith(b'Status: 404') and absent.endswith(b'\r\n\r\n')

    assert pin == first['projections']['public']
    assert b'PACK' in cgi(root, public, None, data=wanted(pin))
    assert b'git-upload-pack-advertisement' in cgi(root, '/authority/registry.git', 'maintainer')
    assert absent == cgi(root, '/authority/registry.git', 'service-a')
    assert absent == cgi(root, '/registry/research.git', None, spoof='service-a')
    assert absent == cgi(root, '/registry/research.git', None, data=wanted(last['projections'][PROJECT]))
    assert b'git-upload-pack-advertisement' in cgi(root, '/registry/research.git', 'service-b')
    assert absent == cgi(root, '/feeds/restricted.git', 'unknown')
    assert absent == cgi(root, '/feeds/restricted.git', 'service-b', service='git-receive-pack')
    assert b'git-receive-pack-advertisement' in cgi(root, '/feeds/restricted.git', 'service-a', service='git-receive-pack')
    assert absent == cgi(root, public, 'maintainer', service='git-receive-pack')
    assert absent == cgi(root, '/feeds/cleared.git', None, service='git-receive-pack')
    exposed = reachable_bytes(root / 'repos/projection-public.git') + cgi(root, public, None) + cgi(root, '/feeds/cleared.git', None)
    for protected in (b'org-b', b'service-b', b'hidden-history-subject', b'restricted', PEER.encode(), b'maintainer'):
        assert protected not in exposed


def test_exact_subjects_live_writer_rotation_and_forward_rollback(tmp_path):
    """A matching local subject can read, an unrelated namesake cannot, and rotation removes the prior Git writer."""
    root = tmp_path.resolve() / 'authority'
    workspace = tmp_path.resolve() / 'workspace'
    workspace.mkdir()
    rules = policy()
    first = apply_policy(root, rules, 'new', clear_public=True)
    path = config(workspace, first['projections'])
    state = workspace / 'state'
    links = routes(root, first)
    view = refresh_projection(path, state, workspace, local_routes=links)
    bind_route(workspace, EDITION, 'restricted')
    assert can_read(workspace, edition_key(EDITION), 'local-jeff', now=view['observed_at'])
    assert not can_read(workspace, edition_key(EDITION), 'other-jeff', now=view['observed_at'])
    assert not can_read(workspace, edition_key(EDITION), 'local-jeff', now=view['observed_at'] + 300)
    with pytest.raises(InvalidFeed, match='wrong_feed_writer'):
        authorize_feed(path, state, workspace, 'restricted', 'publish', local_routes=links)

    updated = deepcopy(rules)
    updated['projects'][PROJECT][0]['service_identity'] = 'new-writer'
    updated['projects'][PROJECT][0]['endpoint'] = f'https://{PEER}/new-route'
    updated['feeds']['restricted']['url'] = BASE + '/feeds/rotated.git'
    updated['feeds']['restricted']['writer_identity'] = 'new-writer'
    with pytest.raises(InvalidFeed, match='explicit_rotation'):
        apply_policy(root, updated, first['commit'])
    rotated = apply_policy(root, updated, first['commit'], approve_rotation=True)
    advanced = refresh_projection(path, state, workspace, local_routes=routes(root, rotated))
    assert advanced['version'] == 2 and advanced['feeds']['restricted']['writer_identity'] == 'new-writer'
    assert b'404' in cgi(root, '/feeds/restricted.git', 'service-a', service='git-receive-pack')
    assert b'404' in cgi(root, '/feeds/rotated.git', 'service-a', service='git-receive-pack')
    assert b'git-receive-pack-advertisement' in cgi(root, '/feeds/rotated.git', 'new-writer', service='git-receive-pack')
    restored = rollback_policy(root, first['commit'], rotated['commit'], approve_rotation=True)
    assert restored['commit'] != first['commit']
    assert refresh_projection(path, state, workspace, local_routes=routes(root, restored))['version'] == 3


def test_removal_explicit_rejoin_and_immediate_local_notification(tmp_path):
    """Removing membership denies Git and retained reads, and a durable notification blocks automatic reactivation."""
    root = tmp_path.resolve() / 'authority'
    workspace = tmp_path.resolve() / 'workspace'
    workspace.mkdir()
    original = policy()
    first = apply_policy(root, original, 'new', clear_public=True)
    path = config(workspace, first['projections'])
    state = workspace / 'state'
    links = routes(root, first)
    refresh_projection(path, state, workspace, local_routes=links)
    bind_route(workspace, EDITION, 'restricted')
    updated = deepcopy(original)
    updated['projects'][PROJECT].pop()
    removed = apply_policy(root, updated, first['commit'])
    assert b'404' in cgi(root, '/registry/research.git', 'service-b')
    revoke_projection(path, state, workspace)
    assert not accepted_projection(path, state)['feeds']
    assert not can_read(workspace, edition_key(EDITION), 'local-jeff')
    with pytest.raises(InvalidFeed, match='projection_revoked'):
        refresh_projection(path, state, workspace, local_routes=links)
    with pytest.raises(InvalidFeed, match='explicit_history_admission'):
        apply_policy(root, original, removed['commit'])
    rejoined = apply_policy(root, original, removed['commit'], admit_history=[PROJECT])
    assert refresh_projection(path, state, workspace, local_routes=routes(root, rejoined), restore=True)['version'] == 3


def test_offline_receipt_survives_without_accepting_a_rewritten_projection(tmp_path):
    """A failed fetch or forced rewind preserves the complete accepted pin and the exact earlier lease time."""
    root = tmp_path.resolve() / 'authority'
    workspace = tmp_path.resolve() / 'workspace'
    workspace.mkdir()
    original = policy()
    first = apply_policy(root, original, 'new', clear_public=True)
    updated = deepcopy(original)
    updated['projects'][PROJECT][1]['subjects'] = []
    second = apply_policy(root, updated, first['commit'])
    path = config(workspace, first['projections'])
    state = workspace / 'state'
    links = routes(root, second)
    good = refresh_projection(path, state, workspace, local_routes=links)
    with pytest.raises(InvalidFeed, match='unmapped_fixture_route'):
        refresh_projection(path, state, workspace, local_routes={})
    git(root / 'repos/projection-research.git', 'update-ref', 'refs/heads/main', first['projections'][PROJECT])
    with pytest.raises(InvalidFeed, match='rewritten_history'):
        refresh_projection(path, state, workspace, local_routes=links)
    assert accepted_projection(path, state) == good


def test_separate_public_clearance_and_permanent_origin_ownership(tmp_path):
    """Initial public release needs separate clearance and an old feed ID can never be reassigned."""
    root = tmp_path.resolve() / 'authority'
    original = policy()
    with pytest.raises(InvalidFeed, match='separate_public_clearance'):
        apply_policy(root, original, 'new')
    first = apply_policy(root, original, 'new', clear_public=True)
    reduced = deepcopy(original)
    del reduced['feeds']['restricted']
    second = apply_policy(root, reduced, first['commit'])
    rebound = deepcopy(original)
    rebound['feeds']['restricted'].update(organization_id='org-b', writer_identity='service-b')
    with pytest.raises(InvalidFeed, match='feed_identity_rebound'):
        apply_policy(root, rebound, second['commit'], approve_rotation=True, admit_history=[PROJECT])
    assert b'404' in cgi(root, '/feeds/restricted.git', 'service-b')
    assert not (root / 'pending.json').exists()


def test_git_receive_pack_enforces_single_writer_and_main_history(tmp_path):
    """One writer can push an actual Git pack to main, while sibling writers and additional refs are denied."""
    from opal.distributed.relay_git import BareFeed, GitRoute

    root = tmp_path.resolve() / 'authority'
    active = apply_policy(root, policy(), 'new', clear_public=True)
    remote = root / 'repos/feed-restricted.git'
    repo = BareFeed(tmp_path.resolve() / 'writer', GitRoute(str(remote), local=True))
    initial = repo.tip()
    child = repo.commit_files(initial, {'released.jsonl': b''})
    pack = git(repo.cache, 'pack-objects', '--stdout', '--revs', incoming=f'{child}\n^{initial}\n'.encode())
    def command(old, ref):
        return _packet(f'{old} {child} {ref}\0report-status\n'.encode()) + b'0000' + pack
    path = '/feeds/restricted.git'
    request = command(initial, 'refs/heads/main')
    assert active['paths'][path]['writer'] == 'service-a'
    assert b'404' in cgi(root, path, 'service-b', service='git-receive-pack', data=request)
    refusal = cgi(root, path, 'service-a', service='git-receive-pack', data=command('0' * 40, 'refs/heads/other'))
    assert b'ng refs/heads/other' in refusal
    assert git(remote, 'rev-parse', 'main').strip().decode() == initial
    assert b'ok refs/heads/main' in cgi(root, path, 'service-a', service='git-receive-pack', data=request)
    assert git(remote, 'rev-parse', 'main').strip().decode() == child


def test_worker_observation_contains_fresh_grants_and_requires_a_named_dispatch_viewer(tmp_path):
    """The configured worker bridge returns scoped grants, withholds route URLs and rejects service-only dispatch."""
    from opal.distributed.federation_registry_bridge import verify_request

    root = tmp_path.resolve() / 'authority'
    folder = tmp_path.resolve()
    first = apply_policy(root, policy(), 'new', clear_public=True)
    path = config(folder, first['projections'])
    keys = dict(workspace_id='receiving-lab', registry_id='enterprise', projection_id=PROJECT)
    bindings = dict(bindings=[dict(keys, bootstrap=str(path), state_dir=str(folder / 'transport-state'))])
    request = dict(keys, purpose='dispatch', feed_id='restricted', viewer='local-jeff')
    links = routes(root, first)
    positive = verify_request(bindings, request, local_routes=links)
    assert positive['authorized'] and positive['grants'] == {'restricted': ['local-jeff']}
    assert b'https://' not in canonical(positive) and b'credential' not in canonical(positive)
    for viewer in (None, 'other-jeff'):
        assert not verify_request(bindings, dict(request, viewer=viewer), local_routes=links)['authorized']
    with pytest.raises(InvalidFeed, match='invalid_registry_fields'):
        verify_request(bindings, dict(request, url='https://untrusted.example/elsewhere.git'), local_routes=links)
    revoke_projection(path, folder / 'transport-state')
    removed = verify_request(bindings, request, local_routes=links)
    assert removed['commit'] is None and not removed['grants'] and not removed['authorized']


@pytest.mark.parametrize('stopped', ['projection-research.git', 'canonical.git'])
def test_interrupted_install_never_serves_mixed_policy_and_retries_exact_refs(tmp_path, monkeypatch, stopped):
    """Interrupting before the project's or the canonical ref update blocks ref discovery, fetches and pushes until the
    exact reviewed policy finishes. Every repository then serves its history again, each registry repository at the accepted
    commit, and the project view drops the removed subject."""
    from opal.distributed.relay_git import BareFeed

    root = tmp_path.resolve() / 'authority'
    initial = policy()
    first = apply_policy(root, initial, 'new', clear_public=True)
    updated = deepcopy(initial)
    updated['projects'][PROJECT][1]['subjects'] = []
    real_run = BareFeed.run
    readers = {'/authority/registry.git': 'maintainer', '/registry/research.git': 'service-b', '/registry/public.git': None,
               '/feeds/restricted.git': 'service-b', '/feeds/cleared.git': None}
    assert readers.keys() == first['paths'].keys()

    def interrupt(repo, *args, **options):
        if repo.cache.name == stopped and args[0] == 'update-ref':
            raise OSError('interrupted')
        return real_run(repo, *args, **options)

    def fetch_main(path):
        tip = git(root / 'repos' / first['paths'][path]['repo'], 'rev-parse', 'main').strip().decode()
        return cgi(root, path, readers[path], data=wanted(tip))

    with monkeypatch.context() as patch:
        patch.setattr(BareFeed, 'run', interrupt)
        with pytest.raises(OSError, match='interrupted'):
            apply_policy(root, updated, first['commit'])
    for path, reader in readers.items():
        assert cgi(root, path, reader).startswith(b'Status: 404')
        assert fetch_main(path).startswith(b'Status: 404')
    for path in ('/feeds/restricted.git', '/feeds/cleared.git'):
        assert cgi(root, path, 'service-a', service='git-receive-pack').startswith(b'Status: 404')
        assert cgi(root, path, 'service-a', service='git-receive-pack', data=b'0000').startswith(b'Status: 404')
    with pytest.raises(InvalidFeed, match='resume_pending_policy'):
        apply_policy(root, initial, first['commit'])
    last = apply_policy(root, updated, first['commit'])
    assert last == apply_policy(root, updated, first['commit'])
    assert git(root / 'repos/canonical.git', 'rev-list', '--count', 'main').strip() == b'2'
    for path, reader in readers.items():
        assert b'git-upload-pack-advertisement' in cgi(root, path, reader)
        assert b'PACK' in fetch_main(path)
    assert last['commit'].encode() in cgi(root, '/authority/registry.git', 'maintainer')
    assert last['projections'][PROJECT].encode() in cgi(root, '/registry/research.git', 'service-b')
    assert last['projections']['public'].encode() in cgi(root, '/registry/public.git', None)
    served = json.loads(git(root / 'repos/projection-research.git', 'show', 'main:projection.json'))
    assert [row['subjects'] for row in served['members']] == [['jeff'], []]


def test_publisher_reports_transport_capacity_refusal_for_operator(tmp_path,monkeypatch):
    """A confirmed capacity refusal records the affected local feed and bounded reason before retrying its publication."""
    from opal.distributed import federation_registry_bridge as bridge
    root = tmp_path.resolve()
    monkeypatch.setattr(bridge,'_worker_request',lambda *args:dict(publication=dict(status='capacity_hold',reason='event_limit')))
    with pytest.raises(InvalidFeed,match='event_limit'):
        bridge.publish_workspace_feed(root,'source','enterprise',PROJECT,'restricted',{'action':'prepare'})
    record = json.loads((root/'federation-publication-health/restricted.json').read_bytes())
    assert record['feed'] == 'restricted' and record['reason'] == 'event_limit' and record['last_capacity_hold'] > 0
