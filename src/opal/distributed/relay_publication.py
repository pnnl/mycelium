"""Prepare and conditionally publish exact relay bytes as one atomic Git commit.

An approved proposal contains one commit directly above the last observed
remote tip. Each attempt consumes its one-use approval before pushing. Retry
consults remote ancestry and rebuilds unapplied work on the current confirmed
tip. Start with publish, called under the service's per-feed lock.
"""

import base64
import binascii
import json
import secrets
import time

from opal.distributed.relay_protocol import (
    MAX_BODY,
    MAX_EVENTS,
    MAX_FEED,
    ID,
    announcement,
    body,
    canonical,
    digest,
    require,
    InvalidFeed,
)


def _items(payload):
    if 'items' in payload:
        require(set(payload) == {'action', 'publication_id', 'items'}, 'invalid_request')
        items = payload['items']
    else:
        require(
            set(payload)
            in ({'action', 'publication_id', 'event'}, {'action', 'publication_id', 'event', 'body_b64'}),
            'invalid_request',
        )
        items = [{k: v for k, v in payload.items() if k in ('event', 'body_b64')}]
    require(type(items) is list and 1 <= len(items) <= 8, 'publication_limit')
    for item in items:
        require(
            type(item) is dict
            and set(item) in ({'event'}, {'event', 'body_b64'})
            and type(item['event']) is dict
            and 'seq' not in item['event'],
            'invalid_publication',
        )
        require(('body_b64' in item) == (item['event'].get('kind') == 'page'), 'invalid_publication')
    return items


def _candidate(relay, member, feed, parent, items):
    tree, manifest = feed.validate_history(None, parent)
    first = manifest.count(b'\n') + 1
    require(first + len(items) - 1 <= MAX_EVENTS, 'event_limit')
    files, events, hashes = {}, [], []
    for offset, item in enumerate(items):
        seq = first + offset
        raw = canonical(dict(item['event'], seq=seq))
        event = announcement(
            raw, network=relay.network, site=member['site'], workspace=member['workspace'], sequence=seq
        )
        events.append(base64.b64encode(raw).decode())
        manifest += raw + b'\n'
        if event['kind'] != 'page':
            hashes.append(None)
            continue
        try:
            encoded = item['body_b64']
            require(type(encoded) is str and len(encoded) <= 4 * ((MAX_BODY + 2) // 3), 'body_size')
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error):
            raise InvalidFeed('invalid_body_encoding') from None
        body(data, event)
        path = 'pages/' + event['page'] + '@' + event['version'] + '.json'
        require(path not in files, 'duplicate_body')
        if path in tree:
            require(feed.read(tree[path], MAX_BODY) == data, 'immutable_body_conflict')
        hashes.append(digest(data))
        files[path] = data
    require(len(manifest) <= MAX_FEED, 'feed_size')
    files['released.jsonl'] = manifest
    return feed.commit_files(parent, files), first, events, hashes


def _remote_confirmation(db, feed, publication, current):
    # Only a commit actually attempted for this stable action can confirm it.
    # Similar public wording at another position does not establish identity.
    for attempt in db.execute('SELECT oid,first_seq FROM attempts WHERE id=?', (publication,)):
        if feed.descendant(attempt['oid'], current):
            with db:
                db.execute(
                    "UPDATE actions SET state='confirmed',commit_oid=?,first_seq=?,ticket=NULL WHERE id=?",
                    (attempt['oid'], attempt['first_seq'], publication),
                )
            return dict(
                status='confirmed',
                publication_id=publication,
                commit=attempt['oid'],
                seq=attempt['first_seq'],
            )
    return None


def _prepare(relay, db, key, member, feed, current, payload, prior):
    items = _items(payload)
    publication = payload['publication_id']
    intent = digest(canonical(items))
    require(
        not prior or (prior['binding'] == key and prior['intent'] == intent),
        'publication_identity_conflict',
    )
    if prior:
        confirmed = _remote_confirmation(db, feed, publication, current)
        if confirmed:
            return confirmed
        require(prior['state'] != 'confirmed', 'confirmed_history_fault')
    commit, first, events, hashes = _candidate(relay, member, feed, current, items)
    ticket = secrets.token_hex(24)
    approval_fields = dict(
        publication_id=publication,
        network=relay.network,
        site=member['site'],
        workspace=member['workspace'],
        commit=commit,
        parent=current,
        events_b64=events,
        body_sha256s=hashes,
    )
    approval = digest(canonical(approval_fields))
    with db:
        db.execute(
            'INSERT OR REPLACE INTO actions VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
            (
                publication,
                key,
                intent,
                'prepared',
                current,
                commit,
                ticket,
                approval,
                int(time.time()) + 60,
                first,
                json.dumps(events),
                json.dumps(hashes),
            ),
        )
    return dict(
        status='prepared',
        ticket=ticket,
        approval_sha256=approval,
        seq=first,
        event_b64=events[0],
        body_sha256=hashes[0],
        **approval_fields,
    )


def revoke_ticket(db, key, payload):
    """Revoke locally under the feed lock. Return None if a previous push still needs reconciliation."""
    require(set(payload) == {'action', 'publication_id'}, 'invalid_request')
    publication = payload['publication_id']
    require(type(publication) is str and ID.fullmatch(publication), 'invalid_publication_id')
    prior = db.execute('SELECT * FROM actions WHERE id=? AND binding=?', (publication, key)).fetchone()
    require(prior, 'unknown_publication')
    if prior['state'] == 'confirmed':
        return dict(
            status='confirmed', publication_id=publication, commit=prior['commit_oid'], seq=prior['first_seq']
        )
    if prior['state'] == 'held':
        return dict(status='held', publication_id=publication)
    attempted = db.execute('SELECT 1 FROM attempts WHERE id=? LIMIT 1', (publication,)).fetchone()
    with db:
        db.execute(
            'UPDATE actions SET state=?,ticket=NULL WHERE id=?',
            ('uncertain' if attempted else 'held', publication),
        )
    if attempted:
        return None
    return dict(status='held', publication_id=publication)


def publish(relay, db, key, member, feed, payload):
    """Return a local proposal or a remotely confirmed publication for one durable action."""
    publication = payload.get('publication_id')
    require(type(publication) is str and ID.fullmatch(publication), 'invalid_publication_id')
    action = payload.get('action')
    require(action in ('prepare', 'push', 'cancel'), 'invalid_publish_action')
    current = relay.refresh_feed(db, key, member, feed)
    prior = db.execute('SELECT * FROM actions WHERE id=?', (publication,)).fetchone()
    if action == 'prepare':
        return _prepare(relay, db, key, member, feed, current, payload, prior)
    require(prior and prior['binding'] == key, 'unknown_publication')
    if action == 'cancel':
        require(set(payload) == {'action', 'publication_id'}, 'invalid_request')
    else:
        require(
            set(payload) == {'action', 'publication_id', 'ticket', 'approval_sha256'}, 'invalid_request'
        )
    confirmed = _remote_confirmation(db, feed, publication, current)
    if confirmed:
        return confirmed
    require(prior['state'] != 'confirmed', 'confirmed_history_fault')
    if action == 'cancel':
        with db:
            db.execute("UPDATE actions SET state='held',ticket=NULL WHERE id=?", (publication,))
        return dict(status='held', publication_id=publication)
    require(
        prior['state'] == 'prepared'
        and prior['ticket'] == payload['ticket']
        and prior['approval'] == payload['approval_sha256']
        and prior['expires'] >= time.time(),
        'fresh_approval_required',
    )
    require(current == prior['parent'], 'remote_tip_changed')
    # The private commit is unreachable from main until this single conditional
    # push. No previous unpublished commit can be its parent.
    with db:
        db.execute("UPDATE actions SET state='uncertain',ticket=NULL WHERE id=?", (publication,))
        db.execute(
            'INSERT OR IGNORE INTO attempts VALUES(?,?,?,?)',
            (publication, prior['commit_oid'], current, prior['first_seq']),
        )
    feed.push(current, prior['commit_oid'])
    # A completed push without this later acknowledgement is resolved by ancestry at restart.
    tip = relay.refresh_feed(db, key, member, feed)
    confirmed = _remote_confirmation(db, feed, publication, tip)
    require(confirmed, 'push_unconfirmed')
    return confirmed
