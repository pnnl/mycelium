"""Verify release, receipt and recovery behavior against actual local bare Git remotes.

Build isolated directory and feed repositories, pass the production requests
through the relay and inspect the reachable Git objects after successful and
interrupted exchanges. Production credentials and remote server permissions
require the deployment-host evaluation.
"""

import base64
import json
import subprocess

import pytest
from opal.distributed.git_relay_service import _read_config, Relay
from opal.distributed.relay_git import BareFeed
from opal.distributed.relay_protocol import canonical, digest, directory, InvalidFeed, MAX_BODY

pytestmark = pytest.mark.gate
URL = 'https://relay.example/'
FINGERPRINT = digest(b'approved scientific input')


class Repo:
    def __init__(self, root, name, files):
        self.path = root / (name + '.git')
        self.work = root / (name + '-source')
        self.work.mkdir()
        self.git('init', '-q', '--initial-branch=main')
        self.save(files)
        self.git('clone', '-q', '--bare', str(self.work), str(self.path))

    def git(self, *args):
        result = subprocess.run(
            [
                '/usr/bin/git',
                '-c',
                'user.name=Test',
                '-c',
                'user.email=test@example.invalid',
                '-c',
                'core.hooksPath=/dev/null',
                *args,
            ],
            cwd=self.work,
            env=dict(PATH='/usr/bin:/bin', HOME='/nonexistent', GIT_CONFIG_NOSYSTEM='1', LC_ALL='C'),
            capture_output=True,
            check=True,
        )
        return result.stdout

    def save(self, files):
        for name, data in files.items():
            path = self.work / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        self.git('add', '.')
        self.git('commit', '-qm', 'Controlled change')
        if self.path.exists():
            self.git('push', '-q', str(self.path), 'main')

    def sync(self):
        self.git('fetch', '-q', str(self.path), 'main')
        self.git('merge', '--ff-only', 'FETCH_HEAD')

    def remote(self, *args):
        return self.git('--git-dir', str(self.path), *args)


class Network:
    def __init__(self, root):
        self.root = root
        self.a = Repo(root, 'a', {'released.jsonl': b''})
        self.b = Repo(root, 'b', {'released.jsonl': b''})
        self.members = b'a ws-a https://relay.example/a.git\nb ws-b https://relay.example/b.git\n'
        self.directory = Repo(root, 'directory', {'members.txt': self.members})
        self.routes = {URL + r + '.git': getattr(self, r).path for r in ('a', 'b', 'directory')}
        self.sender = self.client('a')
        self.receiver = self.client('b')
        self.receiver.request('directory', {})

    def client(self, site, *, checkpoints=None, suffix=''):
        config = dict(
            network='network',
            site=site,
            workspace='ws-' + site,
            allowed_hosts=['relay.example'],
            directory_url=URL + 'directory.git',
            own_feed_url=URL + site + '.git',
            checkpoints=checkpoints or {},
        )
        return Relay(self.root / ('cache-' + site + suffix), config, local_routes=self.routes)

    def submit(self, page='test', text='selected control', fingerprints=None):
        payload = publication(page, text, fingerprints)
        proposal = self.sender.request('publish', payload)
        return self.sender.request('publish', push(proposal))


@pytest.fixture
def network(tmp_path):
    return Network(tmp_path.resolve())


def publication(page, text, fingerprints=None):
    raw = canonical(
        dict(
            type='finding',
            author='researcher',
            text=text,
            condition='',
            limitations='fixture',
            method=None,
            result=None,
            decision=None,
            file_hashes=[FINGERPRINT] if fingerprints is None else fingerprints,
            deps=[],
            links=[],
        )
    )
    record = json.loads(raw)
    event = dict(
        protocol=1,
        network='network',
        site='a',
        workspace='ws-a',
        page=page,
        version=digest(raw),
        kind='page',
        review='unreviewed',
        file_hashes=record['file_hashes'],
        links=[],
        deps=[],
    )
    return dict(
        action='prepare',
        publication_id='action-' + page,
        event=event,
        body_b64=base64.b64encode(raw).decode(),
    )


def readdress(job, **fields):
    """Change page fields and keep the announced version equal to the digest of the resulting bytes."""
    raw = canonical(json.loads(base64.b64decode(job['body_b64'])) | fields)
    job['body_b64'] = base64.b64encode(raw).decode()
    job['event']['version'] = digest(raw)


def push(proposal):
    return {k: proposal[k] for k in ('ticket', 'approval_sha256', 'publication_id')} | {'action': 'push'}


def read_body(client, row, selection):
    target = {k: row[k] for k in ('commit', 'seq', 'digest')}
    return client.request('body', dict(site='a', selection=selection, **target))


def applied(row):
    return {k: row[k] for k in ('commit', 'seq', 'digest')} | {'status': 'applied'}


def address(event):
    return {k: event[k] for k in ('site', 'workspace', 'page', 'version')}


def supersession(original, replacement):
    event = {k: original[k] for k in ('protocol', 'network', 'site', 'workspace', 'page', 'version')}
    return dict(event, kind='superseded', replacement=address(replacement))


def test_later_supersession_selects_replacement_only_at_new_pin(network):
    """A later notice selects its replacement at the newer pin and leaves the earlier response skipped."""
    old = publication('old', 'previous', [])
    new = publication('new', 'replacement', [])
    for job in (old, new):
        proposal = network.sender.request('publish', job)
        network.sender.request('publish', push(proposal))
    selection = dict(held=[address(old['event'])], replacements=[address(new['event'])])
    before = network.receiver.request('scan', dict(site='a', after=1))['events'][0]
    assert read_body(network.receiver, before, selection)['status'] == 'skipped'

    notice = dict(action='prepare', publication_id='later', event=supersession(old['event'], new['event']))
    network.sender.request('publish', push(network.sender.request('publish', notice)))
    after = network.receiver.request('scan', dict(site='a', after=1))['events'][0]

    restart = network.client('b')
    assert read_body(restart, after, selection)['reasons'] == ['replacement']
    assert read_body(restart, before, selection) == dict(status='skipped', reasons=[])


def test_late_body_acknowledgement_uses_the_selected_pin(network):
    """Admit the applied receipt only at the selected pin after restart and preserve an entire failed ack batch.

    The accepted batch returns both announcements in feed order, each applied with no remaining pending reason.
    """
    network.submit('first', 'available')
    network.a.sync()
    late = publication('late', 'delayed body')
    manifest = network.a.remote('show', 'main:released.jsonl')
    manifest += canonical(late['event'] | {'seq': 2}) + b'\n'
    network.a.save({'released.jsonl': manifest})
    selection = dict(file_hashes=[FINGERPRINT])
    first, missing = network.receiver.request('scan', dict(site='a'))['events']
    read_body(network.receiver, first, selection)
    assert read_body(network.receiver, missing, selection) == dict(
        status='pending', reason='body_unavailable'
    )
    network.a.save({'pages/late@' + late['event']['version'] + '.json': base64.b64decode(late['body_b64'])})
    available = network.receiver.request('scan', dict(site='a', after=1))['events'][0]
    assert 'reason' not in available
    assert read_body(network.receiver, available, selection)['status'] == 'selected'
    assert read_body(network.receiver, missing, selection)['status'] == 'pending'

    restart = network.client('b')
    with pytest.raises(InvalidFeed, match='body_not_selected'):
        restart.request('scan', dict(site='a', ack=[applied(first), applied(missing)]))
    assert restart.request('status', dict(site='a'))['dispositions'] == {'pending': 2}

    result = restart.request('scan', dict(site='a', ack=[applied(first), applied(available)]))
    assert [(row['event']['page'], row['status'], 'reason' in row) for row in result['events']] == [
        ('first', 'applied', False),
        ('late', 'applied', False),
    ]
    assert restart.request('scan', dict(site='a', ack=[applied(available)])) == result


@pytest.mark.parametrize('scoped', [False, True])
def test_join_witness_stays_with_reviewed_route(network, scoped):
    """Bind the witness on directory acceptance, then admit the separately reviewed new feed after a restart."""
    first = network.submit()['commit']
    witness = dict(workspace='ws-a', url=URL + 'a.git', commit=first) if scoped else first
    config = dict(checkpoints={'a': witness}, suffix='-joiner')
    joiner = network.client('b', **config)
    joiner.request('directory', {})
    # The member can move before a joiner gets a chance to poll the old route.
    if scoped:
        assert joiner.request('scan', dict(site='a'))['commit'] == first
    moved = Repo(network.root, 'moved', {'released.jsonl': b''})
    network.routes[URL + 'moved.git'] = moved.path
    network.directory.save({'members.txt': b'b ws-b https://relay.example/b.git\n'})
    network.directory.save({'members.txt': network.members.replace(b'/a.git', b'/moved.git')})

    fresh = network.client('b', **config)
    assert fresh.request('scan', dict(site='a'))['events'] == []
    fresh_anchor = fresh.request('status', dict(site='a'))['feed']['anchor']
    assert fresh_anchor == moved.remote('rev-parse', 'main').strip().decode()


@pytest.mark.parametrize('unavailable', ['a', 'directory'])
def test_cancel_without_network_access(network, unavailable):
    """Retire a prepared ticket during either route outage and require fresh approval when service resumes."""
    proposal = network.sender.request('publish', publication('draft', 'held'))
    cancel = dict(action='cancel', publication_id=proposal['publication_id'])
    remote = getattr(network, unavailable).path
    offline = remote.rename(network.root / 'offline.git')
    try:
        assert network.sender.request('publish', cancel)['status'] == 'held'
        restarted = network.client('a')
        assert restarted.request('status', dict(publication_id=proposal['publication_id']))['status'] == 'held'
        assert restarted.request('publish', cancel)['status'] == 'held'
    finally:
        offline.rename(remote)
    with pytest.raises(InvalidFeed, match='fresh_approval_required'):
        restarted.request('publish', push(proposal))
    assert network.a.remote('show', 'main:released.jsonl') == b''


def test_cancel_reconciles_attempt_after_outage(network, monkeypatch):
    """A cancellation after a lost push acknowledgement recovers the one commit already present on the feed."""
    proposal = network.sender.request('publish', publication('landed', 'confirmed after outage'))
    real_push = BareFeed.push

    def lose_ack(feed, parent, commit):
        real_push(feed, parent, commit)
        raise InvalidFeed('ack_lost')

    with monkeypatch.context() as patch:
        patch.setattr(BareFeed, 'push', lose_ack)
        with pytest.raises(InvalidFeed, match='ack_lost'):
            network.sender.request('publish', push(proposal))
    cancel = dict(action='cancel', publication_id=proposal['publication_id'])
    offline = network.a.path.rename(network.root / 'paused.git')
    try:
        with pytest.raises(InvalidFeed, match='git_unavailable'):
            network.sender.request('publish', cancel)
        restart = network.client('a')
        assert restart.request('status', dict(publication_id=proposal['publication_id']))['status'] == 'uncertain'
    finally:
        offline.rename(network.a.path)
    result = restart.request('publish', cancel)
    assert result['status'] == 'confirmed' and result['commit'] == proposal['commit']
    assert network.a.remote('show', 'main:released.jsonl').count(b'\n') == 1


def test_service_identity_can_read_private_configuration(tmp_path):
    """Read the installation's owner-only mode and reject a configuration opened to other accounts."""
    path = tmp_path.resolve() / 'relay.json'
    path.write_text('{"site":"a"}')
    path.chmod(0o600)
    assert _read_config(path) == {'site': 'a'}
    path.chmod(0o644)
    with pytest.raises(InvalidFeed, match='configuration_permissions'):
        _read_config(path)


def test_atomic_publication_and_selected_import(network):
    """Commit the exact approved page and announcement together, return only a selected body, and persist its applied receipt."""
    approved = publication('test', 'selected control')
    sent = network.submit('test', 'selected control')
    batch = network.receiver.request('scan', {'site': 'a'})
    (row,) = batch['events']
    assert sent['commit'] == batch['commit']
    assert read_body(network.receiver, row, {}) == {'status': 'skipped', 'reasons': []}
    selected = read_body(network.receiver, row, {'file_hashes': [FINGERPRINT]})
    raw = base64.b64decode(selected['body_b64'])
    assert row['event'] == approved['event'] | {'seq': 1} and raw == base64.b64decode(approved['body_b64'])
    assert digest(raw) == row['event']['version'] and selected['reasons'] == ['file_hash']
    assert network.a.remote('show', sent['commit'] + ':pages/test@' + digest(raw) + '.json') == raw
    assert (
        network.a.remote('log', '-1', '--format=%an <%ae> %s', sent['commit']).strip()
        == b'Relay <relay@example.invalid> Publish release'
    )
    network.receiver.request('scan', dict(site='a', ack=[applied(row)]))
    assert network.client('b').request('status', dict(site='a'))['dispositions'] == {'applied': 1}


def test_pinned_selection_and_self_binding(network):
    """Reject a requested host path, unknown pin, wrong digest and the receiver's own feed."""
    network.submit()
    (row,) = network.receiver.request('scan', {'site': 'a'})['events']
    with pytest.raises(InvalidFeed, match='foreign_binding_required'):
        network.receiver.request('scan', {'site': 'b'})
    for field, value in [('commit', '0' * 40), ('digest', '0' * 64)]:
        with pytest.raises(InvalidFeed, match='unknown_receipt'):
            read_body(network.receiver, row | {field: value}, {'file_hashes': [FINGERPRINT]})
    with pytest.raises(InvalidFeed, match='invalid_request'):
        network.receiver.request('body', dict(site='a', path='released.jsonl'))
    assert (
        read_body(
            network.receiver,
            row,
            {'replacements': [{k: row['event'][k] for k in ('site', 'workspace', 'page', 'version')}]},
        )['status']
        == 'skipped'
    )


def test_uncertain_push_reconciles_once_after_restart(network, monkeypatch):
    """Lose the acknowledgement after a real successful push, then recover the same commit and exactly one publication."""
    job = publication('uncertain', 'controlled')
    proposal = network.sender.request('publish', job)
    real = BareFeed.push

    def lose_ack(feed, parent, commit):
        real(feed, parent, commit)
        raise InvalidFeed('ack_lost')

    with monkeypatch.context() as patch:
        patch.setattr(BareFeed, 'push', lose_ack)
        with pytest.raises(InvalidFeed, match='ack_lost'):
            network.sender.request('publish', push(proposal))
    restarted = network.client('a')
    assert restarted.request('status', {'publication_id': job['publication_id']})['status'] == 'uncertain'
    recovered = restarted.request('publish', job)
    assert recovered['status'] == 'confirmed' and recovered['commit'] == proposal['commit']
    assert len(network.a.remote('show', 'main:released.jsonl').splitlines()) == 1


def test_cancel_and_reconstruct_from_remote_parent(network):
    """A held unpublished page never enters reachable history when another action takes its old sequence position."""
    held = network.sender.request('publish', publication('held', 'must-remain-in-private-cache'))
    kept_job = publication('kept', 'allowed')
    kept = network.sender.request('publish', kept_job)
    network.sender.request('publish', dict(action='cancel', publication_id=held['publication_id']))
    network.submit('other', 'allowed independent work')
    with pytest.raises(InvalidFeed, match='remote_tip_changed'):
        network.sender.request('publish', push(kept))
    rebuilt = network.sender.request('publish', kept_job)
    assert rebuilt['seq'] == 2 and rebuilt['parent'] != kept['parent']
    done = network.sender.request('publish', push(rebuilt))
    assert network.sender.request('publish', kept_job)['commit'] == done['commit']
    history = network.a.remote('rev-list', '--objects', '--all')
    reachable = [
        network.a.remote('cat-file', '-p', line.split()[0].decode()) for line in history.splitlines()
    ]
    assert all(b'must-remain-in-private-cache' not in object_bytes for object_bytes in reachable)
    assert (
        b'pages/held@' not in history and network.a.remote('show', 'main:released.jsonl').count(b'\n') == 2
    )
    with pytest.raises(InvalidFeed, match='fresh_approval_required'):
        network.sender.request('publish', push(held))


def test_malformed_line_missing_body_and_later_correction(network):
    """Record a rejected line and pending body at their pins, then deliver the later available bytes at a new pin."""
    job = publication('late', 'late authorized material')
    event = canonical(job['event'] | {'seq': 2})
    manifest = b'{invalid}\n' + event + b'\n'
    network.a.save({'released.jsonl': manifest})
    rows = network.receiver.request('scan', dict(site='a'))['events']
    assert rows[0]['digest'] == digest(b'{invalid}') and rows[0]['status'] == 'rejected'
    assert read_body(network.receiver, rows[1], {'file_hashes': [FINGERPRINT]})['status'] == 'pending'
    other = publication('corrected', 'later valid')
    new_line = canonical(other['event'] | {'seq': 3}) + b'\n'
    pages = {
        'pages/' + j['event']['page'] + '@' + j['event']['version'] + '.json': base64.b64decode(
            j['body_b64']
        )
        for j in (job, other)
    }
    network.a.save({'released.jsonl': manifest + new_line, **pages})
    again = network.receiver.request('scan', dict(site='a'))['events']
    assert read_body(network.receiver, rows[1], {'file_hashes': [FINGERPRINT]})['status'] == 'pending'
    delivered = [read_body(network.receiver, row, {'file_hashes': [FINGERPRINT]}) for row in again[1:]]
    assert [(body['status'], body.get('body_b64')) for body in delivered] == [
        ('selected', job['body_b64']),
        ('selected', other['body_b64']),
    ]


@pytest.mark.parametrize('changed', ['prefix', 'body', 'rewind'])
def test_every_previously_accepted_byte_is_checked(network, changed):
    """A rewritten tip, modified accepted event or changed prior body faults only its own feed."""
    network.submit()
    first = network.receiver.request('scan', dict(site='a'))
    network.a.sync()
    event = first['events'][0]['event']
    if changed == 'rewind':
        network.a.remote('update-ref', 'refs/heads/main', first['commit'] + '^')
    elif changed == 'prefix':
        network.a.save({'released.jsonl': canonical(event | {'review': 'approved'}) + b'\n'})
    else:
        network.a.save({'pages/test@' + event['version'] + '.json': b'changed'})
    with pytest.raises(InvalidFeed, match='rewritten_history|changed_prefix|changed_prior_body'):
        network.receiver.request('scan', dict(site='a'))
    assert network.receiver.request('directory', {})['members'][1]['site'] == 'b'
    with pytest.raises(InvalidFeed, match='feed_fault'):
        read_body(network.receiver, first['events'][0], {'file_hashes': [FINGERPRINT]})


def test_oversized_body_rejects_one_event(network):
    """A page one byte over the limit and otherwise valid is rejected while the next valid event remains retrievable."""
    bad = publication('bad', 'bad')
    good = publication('good', 'good')
    overhead = len(base64.b64decode(bad['body_b64'])) - len('fixture')
    readdress(bad, limitations='x' * (MAX_BODY + 1 - overhead))
    jobs = [bad, good]
    manifest = b''.join(canonical(j['event'] | {'seq': i + 1}) + b'\n' for i, j in enumerate(jobs))
    files = {
        'pages/' + j['event']['page'] + '@' + j['event']['version'] + '.json': base64.b64decode(
            j['body_b64']
        )
        for j in jobs
    }
    assert len(files['pages/bad@' + bad['event']['version'] + '.json']) == MAX_BODY + 1
    network.a.save({'released.jsonl': manifest, **files})
    rows = network.receiver.request('scan', dict(site='a'))['events']
    assert read_body(network.receiver, rows[0], {'file_hashes': [FINGERPRINT]})['status'] == 'rejected'
    assert read_body(network.receiver, rows[1], {'file_hashes': [FINGERPRINT]})['status'] == 'selected'


@pytest.mark.parametrize('scoped', [False, True])
def test_joiner_pins_existing_checkpoint_and_one_directory_line(network, scoped):
    """One additional directory line admits the third site; its accepted commit matches the existing receiver's anchor."""
    network.submit()
    current = network.receiver.request('scan', dict(site='a'))['commit']
    third = Repo(network.root, 'c', {'released.jsonl': b''})
    network.routes[URL + 'c.git'] = third.path
    network.directory.save({'members.txt': network.members + b'c ws-c https://relay.example/c.git\n'})
    witness = dict(workspace='ws-a', url=URL + 'a.git', commit=current) if scoped else current
    joined = network.client('c', checkpoints={'a': witness})
    roster = joined.request('directory', {})['members']
    assert [m['site'] for m in roster] == ['a', 'b', 'c']
    assert joined.request('scan', dict(site='a'))['commit'] == current
    network.a.remote('update-ref', 'refs/heads/main', current + '^')
    late = network.client('c', checkpoints={'a': witness}, suffix='-late')
    late.request('directory', {})
    with pytest.raises(InvalidFeed, match='rewritten_history'):
        late.request('scan', dict(site='a'))


def test_removal_then_rebinding_uses_new_feed_generation(network):
    """Removing a member closes reads at its old pin, and they stay closed when a new URL starts with isolated receipts."""
    network.submit()
    (row,) = network.receiver.request('scan', dict(site='a'))['events']
    b_only = b'b ws-b https://relay.example/b.git\n'
    network.directory.save({'members.txt': b_only})
    network.receiver.request('directory', {})
    with pytest.raises(InvalidFeed, match='inactive_binding'):
        read_body(network.receiver, row, {'file_hashes': [FINGERPRINT]})
    moved = Repo(network.root, 'a-new', {'released.jsonl': b''})
    network.routes[URL + 'a-new.git'] = moved.path
    network.directory.save({'members.txt': b_only + b'a ws-a https://relay.example/a-new.git\n'})
    network.receiver.request('directory', {})
    assert network.receiver.request('scan', dict(site='a'))['events'] == []
    with pytest.raises(InvalidFeed, match='unknown_receipt'):
        read_body(network.receiver, row, {'file_hashes': [FINGERPRINT]})


def test_directory_rewrite_and_in_place_url_change_halt_consumption(network):
    """A changed route without removal and a non-descendant directory tip leave previously granted bodies inaccessible."""
    network.submit()
    (row,) = network.receiver.request('scan', dict(site='a'))['events']
    network.directory.save({'members.txt': network.members.replace(b'/a.git', b'/fresh.git')})
    with pytest.raises(InvalidFeed, match='changed_binding'):
        network.receiver.request('directory', {})
    with pytest.raises(InvalidFeed, match='directory_fault|changed_binding'):
        read_body(network.receiver, row, {'file_hashes': [FINGERPRINT]})
    # Return to the original, previously reviewed directory and advance it once.
    original = network.directory.remote('rev-parse', 'main^').strip().decode()
    network.directory.remote('update-ref', 'refs/heads/main', original)
    network.receiver.request('directory', {})
    network.directory.git('checkout', '-q', '-b', 'recovery', original)
    network.directory.git('commit', '--allow-empty', '-qm', 'Reviewed checkpoint')
    network.directory.git('push', '-q', str(network.directory.path), 'HEAD:main')
    network.receiver.request('directory', {})
    assert read_body(network.receiver, row, {'file_hashes': [FINGERPRINT]})['status'] == 'selected'
    network.directory.remote('update-ref', 'refs/heads/main', original)
    with pytest.raises(InvalidFeed, match='rewritten_history'):
        network.receiver.request('directory', {})
    with pytest.raises(InvalidFeed, match='directory_fault|rewritten_history'):
        read_body(network.receiver, row, {'file_hashes': [FINGERPRINT]})


@pytest.mark.parametrize(
    'bad',
    [
        b'a ws-a https://relay.example/a.git\na ws-b https://relay.example/b.git\n',
        b'a ws-a https://relay.example/a.git\nb ws-b https://relay.example/a.git\n',
        b'a ws-a https://user@relay.example/a.git\n',
        b'a ws-a file:///tmp/a.git\n',
        b'a ws-a https://outside.example/a.git\n',
        b'local ws-a https://relay.example/a.git\n',
    ],
)
def test_directory_rejects_ambiguous_or_unauthorized_routes(bad):
    """Reject duplicate identities or routes and noncanonical, unapproved, credentialled or local origins."""
    with pytest.raises(InvalidFeed):
        directory(bad, ['relay.example'])


@pytest.mark.parametrize('site', ['local', '', None])
def test_publisher_requires_configured_identity(tmp_path, site):
    """The publisher cannot initialize with an unset or reserved local site identity."""
    with pytest.raises(InvalidFeed, match='site_identity'):
        Relay(tmp_path.resolve(), dict(network='network', site=site, workspace='ws'))


def test_atomic_replacement_and_notice_pending(network):
    """Publish a replacement and supersession together; the consumer can defer the notice independently of the page."""
    original = publication('old', 'original')
    network.submit('old', 'original')
    new = publication('new', 'correction')
    notice = supersession(original['event'], new['event'])
    items = [dict(event=new['event'], body_b64=new['body_b64']), dict(event=notice)]
    job = dict(action='prepare', publication_id='replace-old', items=items)
    proposal = network.sender.request('publish', job)
    assert [json.loads(base64.b64decode(e))['seq'] for e in proposal['events_b64']] == [2, 3]
    confirmed = network.sender.request('publish', push(proposal))
    manifest = network.a.remote('show', confirmed['commit'] + ':released.jsonl')
    assert (
        len(manifest.splitlines()) == 3
        and len(network.a.remote('show', confirmed['commit'] + '^:released.jsonl').splitlines()) == 1
    )
    rows = network.receiver.request('scan', dict(site='a'))['events']
    target = {k: rows[2][k] for k in ('commit', 'seq', 'digest')}
    network.receiver.request('scan', dict(site='a', ack=[target | {'status': 'pending'}]))
    assert (
        'replacement'
        in read_body(
            network.receiver,
            rows[1],
            dict(held=[address(original['event'])], replacements=[address(new['event'])]),
        )['reasons']
    )
    assert network.client('b').request('scan', dict(site='a', after=2))['events'][0]['status'] == 'pending'


@pytest.mark.parametrize('after_commit', [False, True])
def test_interrupted_prepare_leaves_no_reachable_page(network, monkeypatch, after_commit):
    """Interrupt preparation on either side of writing the local commit; no remote ref gains an object and a retry appears once."""
    reachable = network.a.remote('rev-list', '--objects', '--all')
    real = BareFeed.commit_files

    def interrupted(feed, parent, files):
        if after_commit:
            real(feed, parent, files)
        raise InvalidFeed('interrupted')

    with monkeypatch.context() as patch:
        patch.setattr(BareFeed, 'commit_files', interrupted)
        with pytest.raises(InvalidFeed, match='interrupted'):
            network.submit()
    assert network.a.remote('rev-list', '--objects', '--all') == reachable
    assert network.a.remote('show', 'main:released.jsonl') == b''
    assert network.submit()['status'] == 'confirmed'
    assert len(network.a.remote('show', 'main:released.jsonl').splitlines()) == 1


def test_feed_failure_leaves_other_bindings_available(network):
    """An unavailable peer does not block reading another peer's validated feed or its operational metrics."""
    third = Repo(network.root, 'c', {'released.jsonl': b''})
    network.routes[URL + 'c.git'] = third.path
    network.directory.save({'members.txt': network.members + b'c ws-c https://relay.example/c.git\n'})
    network.receiver.request('directory', {})
    network.submit()
    del network.routes[URL + 'c.git']
    with pytest.raises(InvalidFeed, match='unconfigured_fixture_route'):
        network.receiver.request('scan', dict(site='c'))
    network.receiver.request('scan', dict(site='a'))
    status = network.receiver.request('status', dict(site='a'))
    metrics = status['feed']
    print(
        'Git fixture metrics',
        json.dumps({k: metrics[k] for k in ('cache_bytes', 'pack_bytes', 'polls', 'last_ms')}),
    )
    assert metrics['pack_bytes'] > 0 and metrics['cache_bytes'] > 0 and metrics['polls'] == 1
    assert status['dispositions'] == {'pending': 1}


def test_invalid_event_claiming_receiver_does_not_bind_its_identity(network):
    """Reject a foreign announcement claiming the recipient's own site while accepting the next valid bound header."""
    j = publication('ok', 'ok')
    network.a.save(
        {
            'released.jsonl': canonical(j['event'] | {'seq': 1, 'site': 'b'})
            + b'\n'
            + canonical(j['event'] | {'seq': 2})
            + b'\n'
        }
    )
    rows = network.receiver.request('scan', dict(site='a'))['events']
    assert (
        rows[0]['reason'] == 'wrong_binding'
        and rows[0]['status'] == 'rejected'
        and rows[1]['status'] == 'pending'
    )


def test_close_decision_requires_configured_author_and_audience(network):
    """Only a decision from a permitted close project's named authority for this audience travels without another match."""
    job = publication('choice', 'Scientific decision', [])
    readdress(
        job,
        type='decision',
        author='Jon',
        decision=dict(state='active', audience=['team'], rationale='Approved for the team'),
    )
    network.sender.request('publish', push(network.sender.request('publish', job)))
    (row,) = network.receiver.request('scan', {'site': 'a'})['events']
    network.receiver.close = {'a': dict(authors=['Jon'], audiences=['someone-else'])}
    assert read_body(network.receiver, row, {}) == dict(status='skipped', reasons=[])
    # Jon's authority at another site does not carry over to this feed.
    network.receiver.close = {
        'a': dict(authors=['Ada'], audiences=['team']),
        'c': dict(authors=['Jon'], audiences=['team']),
    }
    assert read_body(network.receiver, row, {}) == dict(status='skipped', reasons=[])
    network.receiver.close = {'a': dict(authors=['Jon'], audiences=['team'])}
    assert read_body(network.receiver, row, {})['reasons'] == ['close_decision']


def test_different_feed_can_progress_while_another_is_busy(network):
    """Holding one feed's operation lock leaves another binding, status and local policy-checked publication usable."""
    from opal.distributed.git_relay_service import _lock, _route_key

    c = Repo(network.root, 'c', {'released.jsonl': b''})
    network.routes[URL + 'c.git'] = c.path
    network.directory.save({'members.txt': network.members + b'c ws-c https://relay.example/c.git\n'})
    network.receiver.request('directory', {})
    busy_key = _route_key('network', 'a', 'ws-a', URL + 'a.git')
    with _lock(network.receiver.root, busy_key):
        with pytest.raises(InvalidFeed, match='busy'):
            network.receiver.request('scan', {'site': 'a'})
        assert network.receiver.request('status', {'site': 'a'})['status'] == 'known'
        assert network.receiver.request('scan', {'site': 'c'})['events'] == []
        job = publication('own', 'local')
        job['event'].update(site='b', workspace='ws-b')
        assert (
            network.receiver.request('publish', push(network.receiver.request('publish', job)))['status']
            == 'confirmed'
        )


@pytest.mark.parametrize(
    'variant', ['digest', 'noncanonical', 'duplicate', 'surrogate', 'nonintegral', 'unknown_field']
)
def test_page_validation_holds_changed_or_noncanonical_bytes(variant):
    """A stale address, noncanonical encoding, duplicate field, surrogate, fractional number or extra field holds the page."""
    from opal.distributed.relay_protocol import body

    job = publication('control', 'marker')
    event = job['event'] | {'seq': 1}
    raw = base64.b64decode(job['body_b64'])
    if variant == 'digest':
        event['version'] = 'f' * 64
    elif variant == 'noncanonical':
        raw = b' ' + raw
    elif variant == 'duplicate':
        raw = b'{"author":"another",' + raw[1:]
    elif variant == 'surrogate':
        raw = raw.replace(b'marker', rb'\ud800')
    elif variant == 'nonintegral':
        raw = raw.replace(b'"method":null', b'"method":1.2')
    else:
        raw = canonical(json.loads(raw) | {'extra': 'unsupported'})
    if variant != 'digest':
        event['version'] = digest(raw)
    with pytest.raises(InvalidFeed):
        body(raw, event)
