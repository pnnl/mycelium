"""Apply verified Git delivery routes to stable, attributed Knowledge Store editions.

The private receiver SQLite journal retains canonical edition bytes and each route's pinned
event receipt. Durable operations can replay around the independent Knowledge Store append.
A withdrawal suppresses just its route. Scientific corrections attach to the exact edition.
Use apply_window with a window from the local registry transport.
"""

import base64
from datetime import datetime, timezone
import json

from opal.distributed.federation_access import bind_route, edition_key, migrated_edition, migrated_entry_id, remove_route
from opal.distributed.relay_git import OID
from opal.distributed.relay_import import _prepared_output
from opal.distributed.relay_protocol import ADDRESS, announcement, body, canonical, digest, require


IMPORT_SCHEMA = """
CREATE TABLE IF NOT EXISTS editions (
    edition TEXT PRIMARY KEY, mirror TEXT NOT NULL UNIQUE, body BLOB NOT NULL, output BLOB
);
CREATE TABLE IF NOT EXISTS receipts (
    registry TEXT, feed TEXT, seq INTEGER, pin TEXT NOT NULL, digest TEXT NOT NULL,
    edition TEXT NOT NULL, kind TEXT NOT NULL, header BLOB NOT NULL,
    PRIMARY KEY(registry, feed, seq)
);
CREATE TABLE IF NOT EXISTS apply_intents (
    registry TEXT, feed TEXT, seq INTEGER, pin TEXT NOT NULL, digest TEXT NOT NULL, edition TEXT NOT NULL,
    kind TEXT NOT NULL, header BLOB NOT NULL, PRIMARY KEY(registry, feed, seq)
);
CREATE INDEX IF NOT EXISTS edition_deliveries ON receipts(edition,kind);
CREATE INDEX IF NOT EXISTS wire_addresses ON receipts(kind, json_extract(header,'$.site'),
    json_extract(header,'$.workspace'), json_extract(header,'$.page'), json_extract(header,'$.version'));
"""


def _position(registry, feed, row, key):
    return (registry, feed, row['seq'], row['commit'], row['digest'], key, row['event']['kind'], canonical(row['event']))


def _prepare_window(db, registry, feed, after, verified):
    positions = [_position(registry, feed, row, key) for row, _, key, _, _ in verified]
    with db:
        # Losing a commit after a partial apply is a conflicting replay, even if the new head has zero events.
        pending = db.execute('SELECT seq FROM apply_intents WHERE registry=? AND feed=?', (registry, feed)).fetchall()
        require(all(after < row['seq'] <= after + len(positions) for row in pending), 'changed_delivery_receipt')
        for position in positions:
            old = db.execute("""SELECT * FROM receipts WHERE registry=? AND feed=? AND seq=?
                                UNION ALL SELECT * FROM apply_intents WHERE registry=? AND feed=? AND seq=?""",
                             position[:3] * 2)
            require(all(tuple(row) == position for row in old), 'changed_delivery_receipt')
            db.execute('INSERT OR IGNORE INTO apply_intents VALUES(?,?,?,?,?,?,?,?)', position)


def _receipt(db, registry, feed, row, key):
    values = _position(registry, feed, row, key)
    db.execute('INSERT OR IGNORE INTO receipts VALUES(?,?,?,?,?,?,?,?)', values)
    actual = db.execute('SELECT * FROM receipts WHERE registry=? AND feed=? AND seq=?', values[:3]).fetchone()
    require(tuple(actual) == values, 'changed_delivery_receipt')


def _remember_page(ctx, db, key, page, raw, event, edition):
    saved = db.execute('SELECT mirror,body,output FROM editions WHERE edition=?', (key,)).fetchone()
    if saved:
        require(saved['body'] == raw, 'changed_edition_bytes')
        return saved['mirror'], saved['output']
    retained = migrated_entry_id(ctx.root, edition)
    prepared = None
    if retained:
        old = ctx.store.get_entry(retained)
        remote = old.metadata.get('remote', {})
        require(old.source_user == 'remote_import' and remote.get('page') == edition[3]
                and remote.get('version') == edition[4] and old.content == page['text'], 'changed_legacy_mirror')
        mirror = retained
    else:
        address = {field: event[field] for field in ADDRESS}
        # The public copy of an edition must not reveal the first delivering project's private route aliases.
        address.update(site=edition[1], workspace=edition[2])
        output = _prepared_output(ctx, address, edition[0], page, event['review'], [],
                                  datetime.now(timezone.utc).isoformat())
        output['metadata']['federation_edition'] = edition
        prepared = canonical(output)
        mirror = ctx.store.publication_entry_id(_operation(key), 'mirror', source_user='remote_import')
    db.execute('INSERT INTO editions VALUES(?,?,?,?)', (key, mirror, raw, prepared))
    # The exact first output survives a crash after the store append, including its review state.
    db.commit()
    return mirror, prepared


def _normalize_retained_origin(ctx, mirror, edition):
    record = ctx.store.get_entry(mirror)
    remote = record.metadata['remote']
    safe = dict(remote, network=edition[0], site=edition[1], workspace=edition[2])
    if safe != remote:
        ctx.store.update_entry_metadata_fields(mirror, {'remote': safe})


def _operation(key):
    return 'federation-import:' + digest(key.encode())


def _apply_scientific_state(ctx, db, key):
    saved = db.execute('SELECT mirror FROM editions WHERE edition=?', (key,)).fetchone()
    if saved is None:
        return
    mirror = ctx.store._stored_entry(saved['mirror'])
    if mirror is None:
        return
    notices = db.execute("""SELECT r.feed,r.header,f.projection FROM receipts r JOIN feeds f ON r.feed=f.feed
                            WHERE edition=? ORDER BY r.feed,r.seq""", (key,))
    reviews = {}
    projections = {}
    changed = False
    withdrawn = set()
    for row in notices:
        notice = json.loads(row['header'])
        projections[row['feed']] = row['projection']
        # Persist only the public scientific state on the common mirror. A
        # protected correction is projected from the original feed receipt.
        public = row['projection'] == 'public'
        changed |= public and (notice.get('reason') == 'basis_changed' or notice['kind'] == 'superseded')
        if public and notice['kind'] == 'superseded' and not mirror.stale:
            ctx.store.flag_stale(mirror.entry_id, 'Origin superseded this edition', mirror.entry_id)
            mirror = ctx.store.get_entry(mirror.entry_id)
        if notice['kind'] == 'page':
            reviews.setdefault(row['feed'], notice['review'])
        elif notice['kind'] == 'qualified':
            reviews[row['feed']] = notice['review']
        elif notice['kind'] == 'withdrawn':
            withdrawn.add(row['feed'])
    for feed in withdrawn:
        reviews.pop(feed, None)
    updates = {}
    if changed and not mirror.metadata.get('basis_changed'):
        updates['basis_changed'] = True
    if reviews:
        # Every reader sees this local field. A private notification may not
        # change a separately cleared public review or reveal a sibling project's status.
        public = [state for feed, state in reviews.items() if projections[feed] == 'public']
        scopes = {projections[feed] for feed in reviews}
        shared = public or (list(reviews.values()) if len(scopes) == 1 else ['unreviewed'])
        review = next(state for state in ('pending', 'unreviewed', 'approved') if state in shared)
        remote = mirror.metadata['remote']
        if remote['review'] != review or bool(mirror.metadata.get('pending_review')) != (review == 'pending'):
            updates.update(remote=dict(remote, review=review), pending_review=review == 'pending')
    if updates:
        ctx.store.update_entry_metadata_fields(mirror.entry_id, updates)


def repair_scoped_corrections(ctx, db):
    """Restore older global mirror flags from public receipts in bounded, replayable worker batches."""
    schedule = 'scoped-corrections-v2'
    prior = db.execute("SELECT last FROM schedule WHERE kind=?", (schedule,)).fetchone()
    if prior and prior[0] == 'done':
        return
    rows = db.execute("""
        SELECT e.edition,e.mirror,e.body,
               MAX(f.projection='public' AND r.kind='superseded') AS public_retired,
               MAX(f.projection='public') AS public_changed
        FROM receipts r JOIN editions e ON e.edition=r.edition JOIN feeds f ON f.feed=r.feed
        WHERE e.edition>? AND (r.kind='superseded' OR (r.kind='qualified' AND json_extract(r.header,'$.reason')='basis_changed'))
        GROUP BY e.edition,e.mirror ORDER BY e.edition LIMIT 32
    """, (prior[0] if prior else '',)).fetchall()
    with ctx.store.locked():
        legacy_notices = None
        for row in rows:
            entry = ctx.store._stored_entry(row['mirror'])
            if entry is None or entry.source_user != 'remote_import':
                continue
            historical = ()
            operation = entry.metadata.get('publication_operation', '')
            if operation != _operation(row['edition']):
                if legacy_notices is None:
                    from opal.knowledge.scientific_premises import premise_state
                    legacy_notices = premise_state(ctx.store).legacy_notices
                historical = _retained_legacy_notices(ctx, row, entry, legacy_notices)
                if historical is None:
                    continue
            retired = entry.stale_reason == f'Origin superseded this edition (triggered by {entry.entry_id})'
            restore = retired and not row['public_retired']
            clear = entry.metadata.get('basis_changed') and not row['public_changed'] and 'basis_changed' not in historical
            if restore or clear:
                if restore:
                    retirement = next((kind for kind in ('withdrawn', 'superseded') if kind in historical), None)
                    entry.stale = bool(retirement)
                    entry.stale_reason = f'Origin {retirement} (triggered by {entry.entry_id})' if retirement else None
                if clear:
                    entry.metadata.pop('basis_changed', None)
                ctx.store._replace_entry(entry)
    with db:
        cursor = rows[-1]['edition'] if len(rows) == 32 else 'done'
        db.execute("INSERT OR REPLACE INTO schedule VALUES(?,?)", (schedule, cursor))


def _retained_legacy_notices(ctx, row, entry, legacy_notices):
    edition = json.loads(row['edition'])
    remote = entry.metadata.get('remote') or {}
    address = [remote.get(field) for field in ('network', 'site', 'workspace', 'page', 'version')]
    page = json.loads(row['body'])
    operation = entry.metadata.get('publication_operation', '')
    if (not operation.startswith('relay-import:') or entry.metadata.get('publication_output') != 'mirror'
            or ctx.store.publication_entry_id(operation, 'mirror', source_user='remote_import') != entry.entry_id
            or migrated_edition(ctx.root, entry.entry_id) != edition or address != edition
            or remote.get('author') != page['author'] or entry.content != page['text']):
        return None
    # Only a verified legacy import manifest whose deterministic mirror UUID
    # resolves in this store appears in this map. Its original notices retain
    # their scientific effect independently of the new enterprise routes.
    return legacy_notices.get(entry.entry_id)


def apply_window(ctx, db, registry, feed, window, after):
    """Apply notices before new pages, then allow the caller to advance its durable feed cursor."""
    require(window['feed_id'] == feed and OID.fullmatch(window['commit']) and OID.fullmatch(window['head'])
            and after <= window['after'] <= window['total'] and window['after'] - after == len(window['events'])
            and len(window['events']) <= 8 and window['current'] == (
                window['commit'] == window['head'] and window['after'] == window['total']), 'invalid_feed_window')
    require(ctx.store.hub_id != 'local' and 'remote_import' not in ctx.project_config.users,
            'invalid_receiving_workspace')
    verified = []
    for seq, row in enumerate(window['events'], after + 1):
        raw_header = canonical(row['event'])
        require(row['seq'] == seq and OID.fullmatch(row['commit']) and digest(raw_header) == row['digest'],
                'changed_header_pin')
        event = announcement(raw_header, network=window['network'], site=window['site'],
                             workspace=window['workspace'], sequence=seq)
        edition = [registry, window['organization_id'], window['workspace_id'], event['page'], event['version']]
        key = edition_key(edition)
        if event['kind'] != 'page':
            verified.append((row, edition, key, None, None))
            continue
        raw = base64.b64decode(row['body_b64'], validate=True)
        verified.append((row, edition, key, raw, body(raw, event)))

    _prepare_window(db, registry, feed, after, verified)
    with ctx.store.locked():
        for row, edition, key, raw, page in sorted(verified, key=lambda item: item[3] is not None):
            if page is None:
                if row['event']['kind'] == 'withdrawn':
                    remove_route(ctx.root, edition, feed)
                _receipt(db, registry, feed, row, key)
            else:
                mirror, output = _remember_page(ctx, db, key, page, raw, row['event'], edition)
                if output is None:
                    _normalize_retained_origin(ctx, mirror, edition)
                else:
                    actual, = ctx.store.publish(_operation(key), [json.loads(output)], source_user='remote_import')
                    require(actual == mirror, 'changed_mirror_identity')
                _receipt(db, registry, feed, row, key)
            _apply_scientific_state(ctx, db, key)
            if page is not None:
                bind_route(ctx.root, edition, feed)
