"""Serve a single site's authenticated Git relay operations in the transport process.

A reviewed directory maps sites to URLs. Each feed has its own process lock,
immutable accepted commits and durable event dispositions. Workers receive
validated headers and only selected pinned bodies. Start with handle_request;
Relay with explicit local route fixtures exercises the identical Git operations.
"""

import base64
import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import time

from opal.distributed.relay_git import BareFeed, GitRoute, OID, request_deadline
from opal.distributed.relay_protocol import (
    ID,
    SHA256,
    MAX_BODY,
    MAX_DIRECTORY,
    MAX_EVENTS,
    InvalidFeed,
    _address,
    announcement,
    body,
    canonical,
    digest,
    directory,
    require,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS site_state(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS members(site TEXT PRIMARY KEY, workspace TEXT NOT NULL, url TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS checkpoint_bindings(site TEXT, witness TEXT, binding TEXT NOT NULL,
    PRIMARY KEY(site,witness));
CREATE TABLE IF NOT EXISTS feeds(binding TEXT PRIMARY KEY, anchor TEXT, fetched TEXT, polls INTEGER DEFAULT 0,
    cache_bytes INTEGER DEFAULT 0, pack_bytes INTEGER DEFAULT 0, received_growth INTEGER DEFAULT 0, last_ms INTEGER DEFAULT 0, fault TEXT);
CREATE TABLE IF NOT EXISTS anchors(binding TEXT, oid TEXT, count INTEGER, PRIMARY KEY(binding,oid));
CREATE TABLE IF NOT EXISTS events(binding TEXT, seq INTEGER, first_commit TEXT, digest TEXT, header TEXT,
    status TEXT NOT NULL, reason TEXT, PRIMARY KEY(binding,seq));
CREATE TABLE IF NOT EXISTS dispositions(binding TEXT, oid TEXT, seq INTEGER, digest TEXT, status TEXT, reason TEXT,
    PRIMARY KEY(binding,oid,seq,digest,status));
CREATE TABLE IF NOT EXISTS actions(id TEXT PRIMARY KEY, binding TEXT, intent TEXT, state TEXT, parent TEXT,
    commit_oid TEXT, ticket TEXT, approval TEXT, expires INTEGER, first_seq INTEGER, events TEXT, hashes TEXT);
CREATE TABLE IF NOT EXISTS attempts(id TEXT, oid TEXT, parent TEXT, first_seq INTEGER, PRIMARY KEY(id,oid));
"""
MAX_WINDOW = 24
MAX_REVISIONS = 8


def _identifier(value):
    return isinstance(value, str) and ID.fullmatch(value)


def _route_key(network, site, workspace, url):
    return digest(canonical([network, site, workspace, url]))


@contextlib.contextmanager
def _lock(root, name, shared=False):
    with (root / (name + '.lock')).open('ab') as file:
        try:
            fcntl.flock(file, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise InvalidFeed('busy') from None
        yield


def _selection(event, selection):
    require(
        type(selection) is dict
        and not set(selection) - {'file_hashes', 'held', 'released', 'replacements'},
        'invalid_selection',
    )
    hashes = selection.get('file_hashes', [])
    references = {name: selection.get(name, []) for name in ('held', 'released', 'replacements')}
    require(
        type(hashes) is list
        and len(hashes) <= 256
        and all(type(h) is str and SHA256.fullmatch(h) for h in hashes),
        'invalid_selection',
    )
    for refs in references.values():
        require(
            type(refs) is list and len(refs) <= 256 and all(_address(ref) for ref in refs),
            'invalid_selection',
        )
    exact = {k: event[k] for k in ('site', 'workspace', 'page', 'version')}
    known = references['held'] + references['released']
    reasons = []
    if set(hashes).intersection(event['file_hashes']):
        reasons.append('file_hash')
    if any(ref in known for ref in event['deps']):
        reasons.append('dependency')
    if any(link['target'] in known for link in event['links']):
        reasons.append('link')
    if any(all(ref[k] == exact[k] for k in ('site', 'workspace', 'page')) for ref in references['held']):
        reasons.append('held_page')
    return reasons


class FeedHistory:
    """Walk and persist the immutable history of a separately pinned writer feed."""

    def __init__(self, network, checkpoints, *, required_pins=()):
        self.network = network
        self.checkpoints = checkpoints
        self.required_pins = required_pins

    def _feed_checkpoint(self, db, key, member):
        checkpoint = self.checkpoints.get(member['site'])
        if isinstance(checkpoint, dict):
            if (member['workspace'], member['url']) == (checkpoint['workspace'], checkpoint['url']):
                return checkpoint['commit']
            return None
        witness = db.execute(
            'SELECT witness FROM checkpoint_bindings WHERE site=? AND witness=? AND binding=?',
            (member['site'], checkpoint, key),
        ).fetchone()
        return witness[0] if witness else None

    def refresh_feed(self, db, key, member, feed):
        db.execute('INSERT OR IGNORE INTO feeds(binding) VALUES(?)', (key,))
        db.execute('UPDATE feeds SET polls=polls+1 WHERE binding=?', (key,))
        db.commit()
        started = time.monotonic()
        before = feed.cache_bytes()
        local = db.execute('SELECT anchor FROM feeds WHERE binding=?', (key,)).fetchone()[0]
        previous = local or self._feed_checkpoint(db, key, member)
        try:
            current = feed.tip()
            if not local:
                require(all(feed.descendant(pin, current) for pin in self.required_pins),
                        'unconfirmed_feed_migration')
            with db:
                db.execute('UPDATE feeds SET fetched=? WHERE binding=?', (current, key))
            commits = feed.revisions(previous, current)
            if previous and not local:
                commits.insert(0, previous)
                previous = None
            for commit in commits[:MAX_REVISIONS]:
                _, raw = feed.validate_history(previous, commit)
                lines = raw.split(b'\n')[:-1]
                require(len(lines) <= MAX_EVENTS, 'event_limit')
                prev = db.execute(
                    'SELECT count FROM anchors WHERE binding=? AND oid=?', (key, previous)
                ).fetchone()
                count = prev[0] if prev else 0
                with db:
                    for index in range(count, len(lines)):
                        self.record_event(db, key, member, commit, index + 1, lines[index])
                    db.execute('INSERT OR REPLACE INTO anchors VALUES(?,?,?)', (key, commit, len(lines)))
                    db.execute('UPDATE feeds SET anchor=?,fault=NULL WHERE binding=?', (commit, key))
                previous = commit
            with db:
                db.execute(
                    'UPDATE feeds SET fault=? WHERE binding=?',
                    (None if previous == current else 'feed_catching_up', key),
                )
        except InvalidFeed as error:
            with db:
                db.execute('UPDATE feeds SET fault=? WHERE binding=?', (str(error), key))
            raise
        finally:
            size = feed.cache_bytes()
            with db:
                db.execute(
                    'UPDATE feeds SET cache_bytes=?, received_growth=received_growth+?, pack_bytes=pack_bytes+?, last_ms=? WHERE binding=?',
                    (
                        size,
                        max(0, size - before),
                        getattr(feed, 'last_pack_bytes', 0),
                        round((time.monotonic() - started) * 1000),
                        key,
                    ),
                )
        require(previous == current, 'feed_catching_up')
        return current

    def record_event(self, db, key, member, commit, seq, raw):
        try:
            header = announcement(
                raw, network=self.network, site=member['site'], workspace=member['workspace'], sequence=seq
            )
            saved, state, reason = canonical(header).decode(), 'pending', None
        except InvalidFeed as error:
            saved, state, reason = None, 'rejected', str(error)
        db.execute(
            'INSERT INTO dispositions VALUES(?,?,?,?,?,?)', (key, commit, seq, digest(raw), state, reason)
        )
        db.execute(
            'INSERT INTO events(binding,seq,first_commit,digest,header,status,reason) VALUES(?,?,?,?,?,?,?)',
            (key, seq, commit, digest(raw), saved, state, reason),
        )


class Relay(FeedHistory):
    def __init__(self, root, config, *, local_routes=None):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(
            self.root.absolute() == self.root.resolve()
            and self.root.stat().st_uid == os.geteuid()
            and self.root.stat().st_mode & 0o077 == 0,
            'state_permissions',
        )
        self.network, self.site, self.workspace = (config.get(k) for k in ('network', 'site', 'workspace'))
        require(
            all(_identifier(k) for k in (self.network, self.site, self.workspace)) and self.site != 'local',
            'site_identity',
        )
        self.hosts = config['allowed_hosts']
        require(
            type(self.hosts) is list
            and 1 <= len(self.hosts) <= 16
            and all(type(host) is str and re.fullmatch(r'[a-z0-9.-]+', host) for host in self.hosts),
            'allowed_hosts',
        )
        self.directory_url = config['directory_url']
        self.own_url = config['own_feed_url']
        for url in (self.directory_url, self.own_url):
            directory(f'{self.site} {self.workspace} {url}\n'.encode(), self.hosts)
        require(self.directory_url != self.own_url, 'invalid_binding')
        self.helper = config.get('credential_helper')
        if self.helper:
            require(
                isinstance(self.helper, str)
                and re.fullmatch(r'/[A-Za-z0-9_./-]+', self.helper)
                and Path(self.helper).resolve() == Path(self.helper)
                and os.access(self.helper, os.X_OK),
                'credential_helper',
            )
        self.local_routes = local_routes
        super().__init__(self.network, config.get('checkpoints', {}))
        require(isinstance(self.checkpoints, dict), 'invalid_checkpoint')
        for site, checkpoint in self.checkpoints.items():
            require(_identifier(site), 'invalid_checkpoint')
            if isinstance(checkpoint, str):
                require(OID.fullmatch(checkpoint), 'invalid_checkpoint')
                continue
            require(
                site != 'directory'
                and isinstance(checkpoint, dict)
                and set(checkpoint) == {'workspace', 'url', 'commit'}
                and _identifier(checkpoint['workspace'])
                and isinstance(checkpoint['url'], str)
                and isinstance(checkpoint['commit'], str)
                and OID.fullmatch(checkpoint['commit']),
                'invalid_checkpoint',
            )
            line = f"{site} {checkpoint['workspace']} {checkpoint['url']}\n".encode()
            require(
                directory(line, self.hosts) == {site: (checkpoint['workspace'], checkpoint['url'])},
                'invalid_checkpoint',
            )
        self.close = config.get('close_decisions', {})

    def git(self, url, key):
        if self.local_routes is None:
            route = GitRoute(url, credential_helper=self.helper)
        else:
            require(url in self.local_routes, 'unconfigured_fixture_route')
            path = Path(self.local_routes[url]).resolve()
            require(path.is_dir() and (path / 'HEAD').is_file(), 'git_unavailable')
            route = GitRoute(str(path), local=True)
        cache = self.root / ('cache-' + key)
        if not cache.exists():
            require(sum(1 for unused in self.root.glob('cache-*')) < 256, 'cache_count_limit')
        return BareFeed(cache, route)

    def request(self, operation, payload):
        """Dispatch one authenticated request; errors contain bounded dispositions only."""
        require(isinstance(payload, dict), 'invalid_request')
        with (
            request_deadline(),
            contextlib.closing(sqlite3.connect(self.root / 'relay.sqlite', timeout=2)) as db,
        ):
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript(SCHEMA)
            identity = digest(
                canonical([self.network, self.site, self.workspace, self.directory_url, self.own_url])
            )
            with db:
                db.execute("INSERT OR IGNORE INTO site_state VALUES('identity',?)", (identity,))
            require(
                db.execute("SELECT value FROM site_state WHERE key='identity'").fetchone()[0] == identity,
                'configuration_identity_changed',
            )
            if operation == 'status':
                return self.status(db, payload)
            if operation == 'directory':
                require(not payload, 'invalid_request')
                with _lock(self.root, 'directory-refresh'):
                    return self.refresh_directory(db)
            require(operation in ('scan', 'body', 'publish'), 'invalid_operation')
            if operation == 'publish' and payload.get('action') == 'cancel':
                from opal.distributed.relay_publication import revoke_ticket

                key = _route_key(self.network, self.site, self.workspace, self.own_url)
                with _lock(self.root, key):
                    result = revoke_ticket(db, key, payload)
                if result is not None:
                    return result
                # A previous push may already have landed. Reconcile it on the reviewed route.
            # Recheck membership before any poll, body disclosure or outbound attempt.
            with _lock(self.root, 'directory-refresh'):
                self.refresh_directory(db)
            with _lock(self.root, 'directory', shared=True):
                require(
                    not db.execute("SELECT 1 FROM site_state WHERE key='directory_fault'").fetchone(),
                    'directory_fault',
                )
                site = self.site if operation == 'publish' else payload.get('site')
                require(
                    _identifier(site) and (operation == 'publish' or site != self.site),
                    'foreign_binding_required',
                )
                member = db.execute('SELECT * FROM members WHERE site=?', (site,)).fetchone()
                require(member is not None, 'inactive_binding')
                key = _route_key(self.network, *member)
                with _lock(self.root, key):
                    feed = self.git(member['url'], key)
                    if operation == 'scan':
                        return self.scan(db, key, member, feed, payload)
                    if operation == 'body':
                        return self.selected_body(db, key, member, feed, payload)
                    from opal.distributed.relay_publication import publish

                    return publish(self, db, key, member, feed, payload)

    def refresh_directory(self, db):
        key = _route_key(self.network, 'directory', 'directory', self.directory_url)
        feed = self.git(self.directory_url, key)
        row = db.execute("SELECT value FROM site_state WHERE key='directory'").fetchone()
        prior = row[0] if row else self.checkpoints.get('directory')
        try:
            current = feed.tip()
            commits = feed.revisions(prior, current)
            if prior and not row:
                commits.insert(0, prior)
            old = {r[0]: (r[1], r[2]) for r in db.execute('SELECT * FROM members')}
            fault = db.execute("SELECT value FROM site_state WHERE key='directory_fault'").fetchone()
            previously_reviewed = old if row and not fault else {}
            if not commits:
                with db:
                    self._bind_legacy_checkpoints(db, old)
                    db.execute("DELETE FROM site_state WHERE key='directory_fault'")
                return dict(
                    commit=current,
                    members=[dict(site=s, workspace=w, url=u) for s, (w, u) in sorted(old.items())],
                )
            batch = commits[:MAX_REVISIONS]
            for commit in batch:
                tree = feed.tree(commit)
                require(set(tree) == {'members.txt'}, 'invalid_directory_tree')
                members = directory(feed.path(tree, 'members.txt', MAX_DIRECTORY), self.hosts)
                require(all(url != self.directory_url for _, url in members.values()), 'changed_binding')
                if self.site in members:
                    require(members[self.site] == (self.workspace, self.own_url), 'changed_binding')
                prior_urls = {url: site for site, (_, url) in old.items()}
                for site, binding in members.items():
                    require(site not in old or old[site] == binding, 'changed_binding')
                    require(prior_urls.get(binding[1], site) == site, 'changed_binding')
                old = members
                if commit == prior and not row:
                    # The prepared directory witness identifies the original reviewed routes.
                    previously_reviewed = members
        except InvalidFeed as error:
            with db:
                db.execute("INSERT OR REPLACE INTO site_state VALUES('directory_fault',?)", (str(error),))
            raise
        with _lock(self.root, 'directory'), db:
            self._bind_legacy_checkpoints(db, previously_reviewed)
            db.execute('DELETE FROM members')
            db.executemany('INSERT INTO members VALUES(?,?,?)', [(s, *b) for s, b in old.items()])
            db.execute("INSERT OR REPLACE INTO site_state VALUES('directory',?)", (batch[-1],))
            if batch[-1] != current:
                db.execute("INSERT OR REPLACE INTO site_state VALUES('directory_fault','catching_up')")
                return dict(status='catching_up', commit=batch[-1], members=[], more=True)
            self._bind_legacy_checkpoints(db, old)
            db.execute("DELETE FROM site_state WHERE key='directory_fault'")
        return dict(
            commit=current, members=[dict(site=s, workspace=w, url=u) for s, (w, u) in sorted(old.items())]
        )

    def _bind_legacy_checkpoints(self, db, members):
        """Attach a site-only witness once, even when the member is removed before its first poll."""
        for site, (workspace, url) in members.items():
            witness = self.checkpoints.get(site)
            if site == 'directory' or not isinstance(witness, str):
                continue
            bound = db.execute(
                'SELECT 1 FROM checkpoint_bindings WHERE site=? AND witness=?', (site, witness)
            ).fetchone()
            if bound:
                continue
            # Older caches stored the accepted witness and its validated site headers before
            # the explicit assignment table existed. Recover that original binding on upgrade.
            seen = db.execute(
                """SELECT a.binding FROM anchors a WHERE a.oid=? AND EXISTS
                   (SELECT 1 FROM events e WHERE e.binding=a.binding AND json_extract(e.header,'$.site')=?)
                   ORDER BY a.rowid LIMIT 1""",
                (witness, site),
            ).fetchone()
            binding = seen[0] if seen else _route_key(self.network, site, workspace, url)
            db.execute('INSERT OR IGNORE INTO checkpoint_bindings VALUES(?,?,?)', (site, witness, binding))

    def receipt(self, db, key, payload):
        commit, seq, fingerprint = (payload.get(k) for k in ('commit', 'seq', 'digest'))
        require(
            isinstance(commit, str)
            and OID.fullmatch(commit)
            and type(seq) is int
            and seq > 0
            and isinstance(fingerprint, str)
            and SHA256.fullmatch(fingerprint),
            'invalid_receipt',
        )
        row = db.execute(
            """SELECT e.*, a.count AS pin_count FROM events e JOIN anchors a ON a.binding=e.binding
            WHERE e.binding=? AND e.seq=? AND e.digest=? AND a.oid=? AND e.seq<=a.count""",
            (key, seq, fingerprint, commit),
        ).fetchone()
        require(row is not None, 'unknown_receipt')
        return row

    def scan(self, db, key, member, feed, payload):
        require(not set(payload) - {'site', 'after', 'limit', 'ack'}, 'invalid_request')
        after, limit, ack = payload.get('after', 0), payload.get('limit', 16), payload.get('ack', [])
        require(
            type(after) is int
            and 0 <= after <= MAX_EVENTS
            and type(limit) is int
            and 1 <= limit <= MAX_WINDOW
            and type(ack) is list
            and len(ack) <= MAX_WINDOW,
            'scan_limit',
        )
        current = self.refresh_feed(db, key, member, feed)
        with db:
            for receipt in ack:
                require(
                    type(receipt) is dict and set(receipt) == {'commit', 'seq', 'digest', 'status'},
                    'invalid_ack',
                )
                row = self.receipt(db, key, receipt)
                status = receipt['status']
                require(status in ('applied', 'pending', 'skipped', 'rejected'), 'invalid_ack')
                require(
                    row['status'] not in ('applied', 'rejected') or row['status'] == status,
                    'terminal_receipt',
                )
                if status == 'applied' and json.loads(row['header'])['kind'] == 'page':
                    selected = db.execute(
                        """SELECT 1 FROM dispositions
                           WHERE binding=? AND oid=? AND seq=? AND digest=? AND status='selected'""",
                        (key, receipt['commit'], row['seq'], row['digest']),
                    ).fetchone()
                    require(selected, 'body_not_selected')
                db.execute(
                    'INSERT OR IGNORE INTO dispositions VALUES(?,?,?,?,?,?)',
                    (key, receipt['commit'], row['seq'], row['digest'], status, None),
                )
                db.execute(
                    'UPDATE events SET status=? WHERE binding=? AND seq=?', (status, key, row['seq'])
                )
        rows = db.execute(
            """SELECT e.*, p.reason AS pending_reason FROM events e LEFT JOIN dispositions p
               ON p.binding=e.binding AND p.seq=e.seq AND p.digest=e.digest AND p.oid=? AND p.status='pending'
               WHERE e.binding=? AND e.seq>? ORDER BY e.seq LIMIT ?""",
            (current, key, after, limit + 1),
        ).fetchall()
        events = []
        for row in rows[:limit]:
            item = dict(commit=current, seq=row['seq'], digest=row['digest'], status=row['status'])
            if row['header'] is not None:
                item['event'] = json.loads(row['header'])
            if row['status'] == 'rejected' and row['reason']:
                item['reason'] = row['reason']
            if row['status'] == 'pending' and row['pending_reason']:
                item['reason'] = row['pending_reason']
            events.append(item)
        return dict(
            site=member['site'],
            workspace=member['workspace'],
            commit=current,
            events=events,
            more=len(rows) > limit,
        )

    def selected_body(self, db, key, member, feed, payload):
        require(set(payload) == {'site', 'commit', 'seq', 'digest', 'selection'}, 'invalid_request')
        feed_state = db.execute('SELECT fault,anchor FROM feeds WHERE binding=?', (key,)).fetchone()
        require(feed_state and not feed_state['fault'], 'feed_fault')
        row = self.receipt(db, key, payload)
        require(row['header'] and row['status'] != 'rejected', 'rejected_receipt')
        event = json.loads(row['header'])
        require(event['kind'] == 'page', 'not_a_page')
        reasons = _selection(event, payload['selection'])
        exact = {k: event[k] for k in ('site', 'workspace', 'page', 'version')}
        selection = payload['selection']
        if exact in selection.get('replacements', []):
            for (notice,) in db.execute(
                """SELECT header FROM events WHERE binding=? AND seq<=? AND status!='rejected'
                   AND json_extract(header,'$.kind')='superseded'""",
                (key, row['pin_count']),
            ):
                notice = json.loads(notice)
                target = {k: notice[k] for k in exact}
                if target in selection.get('held', []) and notice['replacement'] == exact:
                    reasons.append('replacement')
                    break
        authority = self.close.get(member['site'], {})
        if not reasons and not authority:
            return dict(status='skipped', reasons=[])
        path = 'pages/' + event['page'] + '@' + event['version'] + '.json'
        try:
            raw = feed.path(feed.tree(payload['commit']), path, MAX_BODY)
            parsed = body(raw, event)
        except InvalidFeed as error:
            state = (
                'pending'
                if str(error) in ('body_unavailable', 'git_unconfirmed', 'git_timeout')
                else 'rejected'
            )
            with db:
                db.execute(
                    'INSERT OR REPLACE INTO dispositions VALUES(?,?,?,?,?,?)',
                    (key, payload['commit'], row['seq'], row['digest'], state, str(error)),
                )
                if state == 'rejected':
                    db.execute(
                        "UPDATE events SET status='rejected',reason=? WHERE binding=? AND seq=? AND status!='applied'",
                        (str(error), key, row['seq']),
                    )
                elif payload['commit'] == feed_state['anchor'] and row['status'] == 'skipped':
                    db.execute(
                        "UPDATE events SET status='pending' WHERE binding=? AND seq=?", (key, row['seq'])
                    )
            return dict(status=state, reason=str(error))
        if (
            parsed['decision']
            and parsed['author'] in authority.get('authors', [])
            and set(parsed['decision']['audience']).intersection(authority.get('audiences', []))
        ):
            reasons.append('close_decision')
        if not reasons:
            return dict(status='skipped', reasons=[])
        with db:
            db.execute(
                'INSERT OR REPLACE INTO dispositions VALUES(?,?,?,?,?,?)',
                (key, payload['commit'], row['seq'], row['digest'], 'selected', None),
            )
            db.execute(
                """UPDATE dispositions SET reason=NULL
                   WHERE binding=? AND oid=? AND seq=? AND digest=? AND status='pending'""",
                (key, payload['commit'], row['seq'], row['digest']),
            )
        return dict(
            status='selected',
            commit=payload['commit'],
            seq=row['seq'],
            digest=row['digest'],
            event=event,
            body_b64=base64.b64encode(raw).decode(),
            reasons=reasons,
        )

    def status(self, db, payload):
        require(not set(payload) - {'site', 'publication_id'}, 'invalid_request')
        if 'publication_id' in payload:
            row = db.execute(
                'SELECT state,commit_oid,first_seq FROM actions WHERE id=?', (payload['publication_id'],)
            ).fetchone()
            return dict(status=row[0], commit=row[1], seq=row[2]) if row else dict(status='unknown')
        site = payload.get('site', self.site)
        member = db.execute('SELECT * FROM members WHERE site=?', (site,)).fetchone()
        if not member:
            return dict(status='inactive')
        key = _route_key(self.network, *member)
        feed = db.execute('SELECT * FROM feeds WHERE binding=?', (key,)).fetchone()
        frontier = db.execute('SELECT max(seq) FROM events WHERE binding=?', (key,)).fetchone()[0] or 0
        states = dict(
            db.execute('SELECT status,count(*) FROM events WHERE binding=? GROUP BY status', (key,))
        )
        return dict(
            status='known',
            site=site,
            feed=dict(feed) if feed else {},
            scanned_seq=frontier,
            dispositions=states,
        )


def _read_config(path):
    info = path.stat()
    require(
        path.resolve() == path.absolute()
        and stat.S_ISREG(info.st_mode)
        and info.st_uid == os.geteuid()
        and stat.S_IMODE(info.st_mode) in (0o400, 0o600),
        'configuration_permissions',
    )
    return json.loads(path.read_bytes())


def handle_request(operation, payload):
    """Process one UID-authenticated service request using only the installed HTTPS relay configuration."""
    path = Path(os.environ.get('MYCELIUM_RELAY_CONFIG', '/etc/mycelium/transport/relay.json'))
    try:
        config = _read_config(path)
        return Relay('/var/lib/mycelium-transport', config).request(operation, payload)
    except InvalidFeed as error:
        return dict(status='unconfirmed', reason=str(error))
