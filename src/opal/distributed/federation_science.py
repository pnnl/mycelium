"""Read attributable scientific context from a receiving site's verified edition receipts.

Direction remains advice until the receiving site explicitly adopts a local objective.
Each release must be currently readable by the actual viewer. Use directions for operator
prompts and measurement_basis for provenance comparisons across editions and acquisition groups.
"""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from opal.distributed.federation_access import can_read, edition_key
from opal.distributed.federation_premises import inputs
from opal.distributed.relay_protocol import canonical, digest
from opal.knowledge.scientific_premises import premise_state


def _receipt_path(store, registry):
    return Path(store.store_path).parent / 'federation' / ('subscriptions-' + registry) / 'receiver.sqlite'


def _receipt(store, entry, viewer):
    edition = entry.metadata['federation_edition']
    key = edition_key(edition)
    root = store.store_path.parent
    path = _receipt_path(store, edition[0])
    if (entry.source_user != 'remote_import' or not can_read(root, key, viewer)
            or not path.is_file() or path.absolute() != path.resolve()):
        return None
    with closing(sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True)) as db:
        row = db.execute('SELECT body FROM editions WHERE edition=? AND mirror=?', (key, entry.entry_id)).fetchone()
        if not row or digest(row[0]) != edition[4]:
            return None
        # A protected project's pending review cannot be promoted by copying its
        # edition through a different protected route whose reviewer approved it.
        routes = db.execute("""
            SELECT r.feed, json_extract(r.header,'$.review') FROM receipts r JOIN feeds f ON f.feed=r.feed
            WHERE r.edition=? AND r.kind IN ('page','qualified') AND f.present AND f.current AND f.fault IS NULL
            AND r.seq=(SELECT MAX(last.seq) FROM receipts last WHERE last.edition=r.edition
                       AND last.feed=r.feed AND last.kind IN ('page','qualified'))
        """, (key,))
        reviewed = any(review == 'approved' and can_read(root, key, viewer, feed=feed) for feed, review in routes)
        if reviewed:
            return json.loads(row[0]), inputs(db, row[0])
    return None


def _active(entry, state, viewer):
    m = entry.metadata
    return (not entry.stale and not m.get('revoked') and not m.get('basis_changed')
            and not state.is_affected(entry.entry_id, viewer) and m.get('remote', {}).get('review') == 'approved')


def _direction(store, viewer, entry, state, now):
    if entry.entry_type not in ('open_question', 'objective', 'communication_strategy'):
        return None
    if not entry.metadata.get('federation_edition') or not _active(entry, state, viewer):
        return None
    receipt = _receipt(store, entry, viewer)
    if not receipt:
        return None
    page, dependencies = receipt
    kind = page['type']
    if kind not in ('question', 'objective', 'communication_strategy'):
        return None
    role = page.get(kind, {})
    if kind != 'question' and role['owner'] != page['author']:
        return None
    if kind == 'communication_strategy' and now >= datetime.fromisoformat(role['expires_at'].replace('Z', '+00:00')):
        return None
    # Do not expose inaccessible dependencies, even by counting them.
    visible = [key for key in dependencies if key and store.get_visible_entry(key, viewer)]
    return dict(id=entry.entry_id, edition=entry.metadata['federation_edition'], type=kind,
                text=page['text'], author=page['author'], review='approved', condition=page['condition'],
                limitations=page['limitations'], dependencies=sorted(visible), **role)


def directions(store, viewer='', *, snapshot=None, now=None):
    """Return complete, bounded peer questions, objectives and strategies visible to this reader."""
    if not store._index.has_federation_editions():
        return []
    now = now or datetime.now(timezone.utc)
    with store.locked():
        if snapshot is None:
            grants, params = store._index.federation_filter(viewer, column='entries.id')
            rows = store._index.rows("user='remote_import' AND type IN ('open_question','objective','communication_strategy') AND active=1 AND " + grants,
                                     params, 256, newest=True)
            snapshot = (store.get_visible_entry(row['id'], viewer) for row in rows)
        state = premise_state(store)
        result = []
        size = 0
        for entry in snapshot:
            if entry is None or entry.source_user != 'remote_import':
                continue
            try:
                item = _direction(store, viewer, entry, state, now)
            except (KeyError, TypeError, ValueError, OSError, sqlite3.Error):
                continue
            if item:
                added = len(canonical(item))
                if size + added <= 8192:
                    result.append(item)
                    size += added
                if len(result) >= 24:
                    break
        return result


def measurement_basis(store, entry, viewer=''):
    """Trace reviewed input fingerprints through actual released dependencies of a visible measurement."""
    unknown = dict(ancestry_complete=False, interpretation='Scientific ancestry could not be verified.')
    try:
        if not store.get_visible_entry(entry.entry_id, viewer):
            return unknown
        edition = entry.metadata['federation_edition']
        hashes, sources, visited = set(), set(), set()
        pending = [entry]
        complete = True
        while pending:
            record = pending.pop()
            if record.entry_id in visited:
                continue
            visited.add(record.entry_id)
            if len(visited) > 64:
                return unknown
            receipt = _receipt(store, record, viewer)
            if not receipt or not _active(record, premise_state(store), viewer):
                return unknown
            page, parents = receipt
            hashes.update(page['file_hashes'])
            if page['file_hashes']:
                sources.add(tuple(record.metadata['federation_edition']))
            if not parents and not page['file_hashes'] and not page['method']:
                complete = False
            for key in parents:
                parent = store.get_visible_entry(key, viewer) if key else None
                if parent is None:
                    complete = False
                else:
                    pending.append(parent)
        settings = store.current_browser_config().raw.get('enterprise_federation', {}) if hashes else {}
        labels = settings.get('reviewed_acquisitions', {})
        groups = {labels[h] for h in hashes if isinstance(labels.get(h), str) and labels[h]}
        return dict(origin=edition[1], author=entry.metadata['remote']['author'], origin_review='approved',
                    source_editions=sorted(map(list, sources)), input_groups=[digest(canonical(['input', h])) for h in sorted(hashes)],
                    acquisition_groups=sorted(digest(canonical(['acquisition', group])) for group in groups),
                    ancestry_complete=bool(hashes) and complete, limitation=entry.metadata['remote']['limitations'],
                    interpretation='Compare distinct reviewed acquisition groups. Repeated routes, paraphrases and reused inputs add no independent acquisition.')
    except (AttributeError, LookupError, TypeError, ValueError, OSError, sqlite3.Error):
        return unknown


def configured_direction(store, edition, viewer, *, now=None):
    """Resolve one exact reviewed direction regardless of how many more recent advisory pages exist."""
    try:
        key = edition_key(edition)
        path = _receipt_path(store, edition[0])
        if not path.is_file() or path.absolute() != path.resolve():
            return None
        with closing(sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True)) as db:
            mirror = db.execute('SELECT mirror FROM editions WHERE edition=?', (key,)).fetchone()
        entry = store.get_visible_entry(mirror[0], viewer) if mirror else None
        if entry:
            return _direction(store, viewer, entry, premise_state(store), now or datetime.now(timezone.utc))
    except (LookupError, TypeError, ValueError, OSError, sqlite3.Error):
        return None


def adopted_objectives(store, objectives, viewer=''):
    """Resolve configured adoptions against visible reviewed objective editions at the point of prompt assembly."""
    if not store._index.has_federation_editions():
        return objectives
    try:
        config = store.current_browser_config()
    except LookupError:
        return objectives
    if not hasattr(config, 'objectives_for_editions'):
        return objectives
    configured = config.raw.get('project', {}).get('objectives', [])
    editions = []
    for objective in configured:
        adoption = objective.get('adopted_from') if isinstance(objective, dict) else None
        if isinstance(adoption, dict):
            peer = configured_direction(store, adoption.get('edition'), viewer)
            if peer and peer['type'] == 'objective':
                editions.append(peer['edition'])
    local_ids = {row['id'] for row in config.project_objectives}
    return [*objectives, *(row for row in config.objectives_for_editions(editions) if row['id'] not in local_ids)]
