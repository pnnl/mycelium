"""Manage explicit Git subscriptions and bounded, independent reconciliation in one workspace.

Project subscriptions expand at each registry refresh. Public subscriptions identify a single
feed. A durable round-robin position advances before each attempt so crashes and offline peers
cannot starve another feed. Only the transport process opens Git repositories.
Use buckets, change_subscription, status and tick with a configured workspace context.
"""

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import time

from opal.distributed.federation_import import IMPORT_SCHEMA, apply_window, repair_scoped_corrections
from opal.distributed.federation_registry import private_directory, registry_lock
from opal.distributed.federation_registry_bridge import fetch_workspace_feed, sync_workspace
from opal.distributed.federation_registry_schema import identifier
from opal.distributed.relay_protocol import MAX_EVENTS, InvalidFeed, require
from opal.distributed.transport_ipc import TransportError


SCHEMA = """
CREATE TABLE IF NOT EXISTS subscriptions (
    projection TEXT NOT NULL, feed TEXT NOT NULL, PRIMARY KEY(projection,feed)
);
CREATE TABLE IF NOT EXISTS feeds (
    feed TEXT PRIMARY KEY, projection TEXT NOT NULL, present INTEGER DEFAULT 1,
    commit_oid TEXT, seq INTEGER DEFAULT 0, head TEXT, total INTEGER,
    current INTEGER DEFAULT 0, last_success REAL, fault TEXT
);
CREATE TABLE IF NOT EXISTS schedule (kind TEXT PRIMARY KEY, last TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS authority (
    projection TEXT PRIMARY KEY, last_success REAL, fault TEXT
);
"""
RECOVERY_ERRORS = (InvalidFeed, TransportError, OSError, KeyError, ValueError, RuntimeError, sqlite3.Error)


def configuration(ctx):
    """Return an enabled workspace's reviewed registry and bounded projection IDs."""
    try:
        raw = ctx.store.current_browser_config().raw
    except (AttributeError, LookupError):
        return None
    settings = raw.get('enterprise_federation', {})
    if settings.get('enabled') is not True:
        return None
    registry, projections = settings.get('registry_id'), settings.get('projections')
    require(identifier(registry) and isinstance(projections, list) and 1 <= len(projections) <= 32
            and all(identifier(p) for p in projections) and len(set(projections)) == len(projections),
            'invalid_subscription_configuration')
    return registry, sorted(projections)


@contextmanager
def journal(ctx, registry):
    """Open the operator-private receiver journal; each registry has its own scheduling lock."""
    base = private_directory(Path(ctx.root) / 'federation')
    root = private_directory(base / ('subscriptions-' + registry))
    path = root / 'receiver.sqlite'
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    os.close(fd)
    db = sqlite3.connect(path, timeout=3)
    try:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA + IMPORT_SCHEMA)
        yield root, db
    finally:
        db.close()


def _config(ctx):
    settings = configuration(ctx)
    require(settings is not None, 'federation_disabled')
    return settings


def _feed_ids(view, viewer):
    foreign = set(view['feeds']) - set(view['own_feed_ids'])
    if viewer is None:
        return sorted(foreign)
    return sorted(key for key, subjects in view['grants'].items()
                  if key in foreign and (subjects is None or viewer in subjects))


def _sync(ctx, registry, projection, viewer, db):
    view = sync_workspace(ctx.root, ctx.workspace_id, registry, projection)
    available = _feed_ids(view, None)
    with db:
        db.execute('UPDATE feeds SET present=0 WHERE projection=?', (projection,))
        for feed in available:
            old = db.execute('SELECT projection FROM feeds WHERE feed=?', (feed,)).fetchone()
            require(old is None or old[0] == projection, 'feed_audience_changed')
            db.execute("""INSERT INTO feeds(feed,projection) VALUES(?,?)
                          ON CONFLICT(feed) DO UPDATE SET present=1""", (feed, projection))
        db.execute('INSERT OR REPLACE INTO authority VALUES(?,?,NULL)', (projection, view['observed_at']))
    member = view['project_member'] and (viewer is None or viewer in view['project_viewers'])
    return _feed_ids(view, viewer), member


def buckets(ctx, *, viewer=None):
    """List the supplied operator or local viewer's freshly authorized subscription choices."""
    registry, projections = _config(ctx)
    result = []
    with journal(ctx, registry) as (root, db), registry_lock(root):
        for projection in projections:
            try:
                available, member = _sync(ctx, registry, projection, viewer, db)
            except RECOVERY_ERRORS as error:
                if viewer is None:
                    result.append(dict(projection=projection, fault=_fault(error)))
                continue
            if projection == 'public':
                result.extend(dict(projection=projection, feed=key) for key in available)
            elif member:
                result.append(dict(projection=projection, feeds=available))
    return result


def change_subscription(ctx, projection, *, feed=None, subscribe=True, viewer=None):
    """Follow a project or one named public feed. Stopping delivery keeps existing route receipts."""
    registry, projections = _config(ctx)
    require(projection in projections and ((projection == 'public' and identifier(feed)) or
            (projection != 'public' and feed is None)), 'invalid_subscription')
    with journal(ctx, registry) as (root, db), registry_lock(root):
        if subscribe or viewer is not None:
            available, member = _sync(ctx, registry, projection, viewer, db)
            require(feed in available if feed else member, 'bucket_unavailable')
        with db:
            if subscribe:
                db.execute('INSERT OR IGNORE INTO subscriptions VALUES(?,?)', (projection, feed or ''))
                require(db.execute('SELECT COUNT(*) FROM subscriptions').fetchone()[0] <= 64, 'subscription_limit')
            else:
                db.execute('DELETE FROM subscriptions WHERE projection=? AND feed=?', (projection, feed or ''))
    return dict(projection=projection, feed=feed, subscribed=subscribe)


def status(ctx, *, viewer=None):
    """Report the last applied cursor, observed head, event lag and last fault for authorized feeds."""
    registry, projections = _config(ctx)
    result = []
    with journal(ctx, registry) as (root, db), registry_lock(root):
        for projection in projections:
            if viewer is not None:
                try:
                    available, _ = _sync(ctx, registry, projection, viewer, db)
                except RECOVERY_ERRORS:
                    continue
            else:
                available = None
            rows = db.execute("""SELECT f.*,s.projection IS NOT NULL AS subscribed FROM feeds f
                                 LEFT JOIN subscriptions s ON s.projection=f.projection AND (s.feed='' OR s.feed=f.feed)
                                 WHERE f.projection=? ORDER BY f.feed""", (projection,))
            auth = db.execute('SELECT fault FROM authority WHERE projection=?', (projection,)).fetchone()
            for row in rows:
                if available is not None and row['feed'] not in available:
                    continue
                total = row['total']
                result.append(dict(row, authority_fault=auth[0] if auth else None,
                                   remaining_events=None if total is None else MAX_EVENTS-total,
                                   lag=None if total is None else total-row['seq']))
    return result


def _next(db, kind, keys):
    prior = db.execute('SELECT last FROM schedule WHERE kind=?', (kind,)).fetchone()
    key = next((key for key in keys if not prior or key > prior[0]), keys[0])
    with db:
        db.execute('INSERT OR REPLACE INTO schedule VALUES(?,?)', (kind, key))
    return key


def _fault(error):
    return str(error) if isinstance(error, InvalidFeed) else 'temporarily_unavailable'


def tick(ctx):
    """Refresh one configured projection and process one explicit subscription window, independently."""
    registry, projections = _config(ctx)
    with journal(ctx, registry) as (root, db), registry_lock(root):
        repair_scoped_corrections(ctx, db)
        projection = _next(db, 'projection', projections)
        try:
            _sync(ctx, registry, projection, None, db)
        except RECOVERY_ERRORS as error:
            with db:
                db.execute("""INSERT INTO authority(projection,fault) VALUES(?,?)
                              ON CONFLICT(projection) DO UPDATE SET fault=excluded.fault""", (projection, _fault(error)))
        active = db.execute("""SELECT f.* FROM feeds f JOIN subscriptions s ON s.projection=f.projection
                               AND (s.feed='' OR s.feed=f.feed) WHERE f.present=1 ORDER BY f.feed""")
        feeds = {row['feed']: row for row in active if row['projection'] in projections}
        if not feeds:
            return dict(status='idle')
        feed = _next(db, 'feed', list(feeds))
        saved = feeds[feed]
        try:
            window = fetch_workspace_feed(ctx.root, ctx.workspace_id, registry, saved['projection'], feed,
                                          saved['commit_oid'], saved['seq'])
            with db:
                apply_window(ctx, db, registry, feed, window, saved['seq'])
                db.execute('DELETE FROM apply_intents WHERE registry=? AND feed=?', (registry, feed))
                db.execute("""UPDATE feeds SET commit_oid=?,seq=?,head=?,total=?,current=?,last_success=?,fault=NULL
                              WHERE feed=?""", (window['commit'], window['after'], window['head'], window['total'],
                                               window['current'], time.time(), feed))
        except RECOVERY_ERRORS as error:
            reason = _fault(error)
            with db:
                db.execute('UPDATE feeds SET current=0,fault=? WHERE feed=?', (reason, feed))
            return dict(status='deferred', feed=feed, reason=reason)
        return dict(status='current' if window['current'] else 'catching_up', feed=feed,
                    applied=len(window['events']), lag=window['total'] - window['after'])
