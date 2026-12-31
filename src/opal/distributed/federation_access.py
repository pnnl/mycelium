"""Resolve a local viewer's current entitlement to a received federation edition.

A verified registry refresh replaces a projection's readable feeds and exact
local subjects as one transaction. A verified import binds the edition to the
feed that actually delivered it. The Knowledge Store can therefore filter an
edition and its descendants on every read, including after a grant is revoked.
Use replace_grants at registry acceptance and bind_route at import.
"""

from contextlib import closing, contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import sqlite3
import time

from opal.distributed.relay_protocol import ID, SHA256, canonical, digest
from opal.distributed.relay_git import OID

MAX_READ_LEASE = 300
_UNVERIFIED = ContextVar("federation_unverified_caller", default=False)


@contextmanager
def unverified_caller():
    """Use public readership when the transport cannot bind a requested viewer to a verified principal."""
    reset = _UNVERIFIED.set(True)
    try:
        yield
    finally:
        _UNVERIFIED.reset(reset)


def installed(root):
    """Keep migrated workspace protection active when only the disposable grant database is lost."""
    root = Path(root)
    return (root / ".federation-installed").exists() or (root / "federation").exists()


def opaque_authoring_history(author, metadata):
    """Identify historic model outputs whose complete authoring inputs cannot be reconstructed."""
    if metadata.get('federation_reader_version') == 1 and isinstance(metadata.get('federation_input_ids'), list):
        return False
    operation = str(metadata.get('publication_operation') or '')
    output = str(metadata.get('publication_output') or '')
    if metadata.get('producer') == 'investigator' and metadata.get('validation_status') == 'generated':
        return True
    if metadata.get('investigation_notebook_path'):
        return True
    if operation.startswith(('review:', 'review-task:')) or metadata.get('session_review_operation'):
        return True
    if author != 'system':
        return False
    if operation.startswith('mycelium-model:run:'):
        return not output.startswith(('seed:', 'approved:seed:'))
    if operation.startswith(('pollinate-prepared:', 'pollinate-authored-v4:')):
        return output == 'result'
    if operation.startswith('thread-version:'):
        return output == 'thread' and metadata.get('origin') == 'pollinate_batch'
    if operation.startswith('germinate-step:'):
        return output == 'task'
    return ((operation.startswith('delivery-messages:') and output == 'messages') or
            (operation.startswith('germinate-decision:') and output == 'decision'))


SCHEMA = """
CREATE TABLE IF NOT EXISTS projections (
    registry TEXT, projection TEXT, observed REAL NOT NULL, grants_digest TEXT NOT NULL,
    PRIMARY KEY(registry, projection)
);
CREATE TABLE IF NOT EXISTS grants (
    registry TEXT, projection TEXT, feed TEXT, subject TEXT, public INTEGER,
    observed REAL NOT NULL, expires REAL NOT NULL,
    PRIMARY KEY(registry, projection, feed, subject)
);
CREATE TABLE IF NOT EXISTS legacy_aliases (
    entry_id TEXT PRIMARY KEY, edition TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS routes (
    edition TEXT, registry TEXT, feed TEXT, PRIMARY KEY(edition, registry, feed)
);
CREATE TABLE IF NOT EXISTS withdrawn (
    edition TEXT, registry TEXT, feed TEXT, PRIMARY KEY(edition, registry, feed)
);
CREATE TABLE IF NOT EXISTS private_replies (
    delivery TEXT PRIMARY KEY, edition TEXT NOT NULL, feed TEXT NOT NULL, viewer TEXT NOT NULL,
    checked REAL NOT NULL, closed INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS grant_lookup ON grants(registry, feed, subject);
"""


def _key(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def edition_key(edition):
    """Return the canonical key for registry, origin org/workspace, record and body digest."""
    if (not isinstance(edition, (list, tuple)) or len(edition) != 5
            or not all(_key(value) for value in edition[:4])
            or not isinstance(edition[4], str) or not SHA256.fullmatch(edition[4])):
        raise ValueError("Invalid federation edition")
    return canonical(list(edition)).decode()


def _path(root):
    return Path(root) / "federation" / "access.sqlite"


def _open_writer(root):
    root = Path(root)
    marker = root / ".federation-installed"
    if not marker.exists():
        # The separate marker survives loss of the grant cache. Install it first
        # so a partially completed transition withholds old mirrors.
        fd = os.open(marker, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        parent = os.open(root, os.O_RDONLY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    path = _path(root)
    path.parent.mkdir(exist_ok=True, mode=0o700)
    if path.parent.resolve() != path.parent.absolute() or path.is_symlink():
        raise ValueError("Unexpected federation access path")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    os.close(fd)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def replace_grants(root, registry, projection, feeds, *, observed_at, lease_seconds=MAX_READ_LEASE):
    """Replace one verified projection's feed grants for this workspace, including removals.

    Each feed maps to None for a separately cleared public repository, or to
    exact local viewer IDs derived from the authenticated workspace identity.
    Supply the actual successful refresh time. Offline loads retain that time.
    """
    if not _key(registry) or not _key(projection):
        raise ValueError("Invalid federation authority")
    if not math.isfinite(observed_at) or not 0 < lease_seconds <= MAX_READ_LEASE:
        raise ValueError("Invalid federation authorization lease")
    grants = []
    for feed, subjects in feeds.items():
        if not _key(feed):
            raise ValueError("Invalid federation feed")
        public = subjects is None
        if not public and (not isinstance(subjects, (list, set, tuple)) or not all(_key(s) for s in subjects)):
            raise ValueError("Invalid local federation subjects")
        for subject in ([""] if public else sorted(set(subjects))):
            grants.append((registry, projection, feed, subject, public, observed_at, observed_at + lease_seconds))
    version = digest(canonical(sorted(grants)))
    with closing(_open_writer(root)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute("SELECT observed,grants_digest FROM projections WHERE registry=? AND projection=?",
                           (registry, projection)).fetchone()
        if prior and (observed_at < prior[0] or (observed_at == prior[0] and version != prior[1])):
            raise ValueError("Out-of-order federation authority observation")
        db.execute("INSERT OR REPLACE INTO projections VALUES (?,?,?,?)",
                   (registry, projection, observed_at, version))
        db.execute("DELETE FROM grants WHERE registry=? AND projection=?", (registry, projection))
        db.executemany("INSERT INTO grants VALUES (?,?,?,?,?,?,?)", grants)


def bind_route(root, edition, feed):
    """Record a validated delivery. A withdrawal on this route survives all delivery retries."""
    key = edition_key(edition)
    if not _key(feed):
        raise ValueError("Invalid federation feed")
    with closing(_open_writer(root)) as db, db:
        db.execute("INSERT OR IGNORE INTO routes VALUES (?,?,?)", (key, edition[0], feed))


def bind_aliases(root, aliases):
    """Install a verified migration receipt atomically, preserving existing record and citation IDs."""
    with closing(_open_writer(root)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        for alias in aliases:
            edition = alias["edition"]
            key = edition_key(edition)
            registry, feed, commit, sequence, event = alias["route"]
            entry_id = alias["entry_id"]
            if (not _key(entry_id) or registry != edition[0] or not _key(feed) or
                    type(sequence) is not int or sequence < 1 or
                    not isinstance(commit, str) or not OID.fullmatch(commit) or
                    not isinstance(event, str) or not SHA256.fullmatch(event)):
                raise ValueError("Invalid verified legacy route")
            row = db.execute("SELECT edition FROM legacy_aliases WHERE entry_id=?", (entry_id,)).fetchone()
            if row and row[0] != key:
                raise ValueError("Conflicting historical mirror identity")
            db.execute("INSERT OR IGNORE INTO legacy_aliases VALUES (?,?)", (entry_id, key))
            db.execute("INSERT OR IGNORE INTO routes VALUES (?,?,?)", (key, registry, feed))


def migrated_entry_id(root, edition):
    """Resolve the retained local identity for an edition previously imported from a legacy feed."""
    path = _path(root)
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT entry_id FROM legacy_aliases WHERE edition=? ORDER BY entry_id LIMIT 1",
                         (edition_key(edition),)).fetchone()
        return row[0] if row else None


def migrated_edition(root, entry_id):
    """Resolve a retained mirror to the canonical origin bound by the verified migration."""
    path = _path(root)
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT edition FROM legacy_aliases WHERE entry_id=?", (entry_id,)).fetchone()
        return json.loads(row[0]) if row else None


def remove_route(root, edition, feed):
    """Withdraw the specified edition on one route while retaining independently granted routes."""
    if not _key(feed):
        raise ValueError("Invalid federation feed")
    with closing(_open_writer(root)) as db, db:
        db.execute("INSERT OR IGNORE INTO withdrawn VALUES (?,?,?)",
                   (edition_key(edition), edition[0], feed))


def observe_reply(root, delivery, edition, feed, viewer, *, checked, closed=False):
    """Record the last authenticated source disposition and its exact local recipient."""
    require_fields = isinstance(delivery, str) and SHA256.fullmatch(delivery) and _key(feed) and _key(viewer)
    if not require_fields or not math.isfinite(checked):
        raise ValueError("Invalid private reply binding")
    binding = (edition_key(edition), feed, viewer)
    with closing(_open_writer(root)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT edition,feed,viewer FROM private_replies WHERE delivery=?", (delivery,)).fetchone()
        if old and old != binding:
            raise ValueError("Changed private reply binding")
        db.execute("""INSERT INTO private_replies VALUES (?,?,?,?,?,?) ON CONFLICT(delivery) DO UPDATE
                    SET checked=excluded.checked,closed=MAX(closed,excluded.closed) WHERE excluded.checked>=checked""",
                   (delivery, *binding, checked, bool(closed)))


def can_read(root, encoded, viewer, *, now=None, configured=False, feed=None):
    """Return current read authority only; fresh authorization is required for any outbound action."""
    try:
        legacy = encoded.startswith("legacy/")
        instant = time.time() if now is None else now
        path = _path(root)
        if _UNVERIFIED.get():
            viewer = ""
        if feed is not None and not _key(feed):
            return False
        if encoded == "opaque":
            return feed is None and not configured and not installed(root)
        if legacy and not configured and not installed(root):
            return feed is None
        if not path.is_file() or path.is_symlink() or path.parent.resolve() != path.parent.absolute():
            return False
        with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as db:
            if legacy:
                alias = db.execute("SELECT edition FROM legacy_aliases WHERE entry_id=?", (encoded[7:],)).fetchone()
                if not alias:
                    return False
                key = alias[0]
            elif encoded.startswith("reply/"):
                reply = db.execute("SELECT edition,feed,viewer,checked,closed FROM private_replies WHERE delivery=?",
                                   (encoded[6:],)).fetchone()
                if (not reply or reply[4] or viewer != reply[2] or
                        not reply[3] <= instant < reply[3] + MAX_READ_LEASE or feed not in (None, reply[1])):
                    return False
                key, feed = reply[:2]
            else:
                key = edition_key(json.loads(encoded))
            row = db.execute("""
                SELECT 1 FROM routes r JOIN grants g ON g.registry=r.registry AND g.feed=r.feed
                WHERE r.edition=? AND (? IS NULL OR r.feed=?) AND NOT EXISTS (
                  SELECT 1 FROM withdrawn w WHERE (w.edition,w.registry,w.feed)=(r.edition,r.registry,r.feed)
                ) AND (g.public=1 OR
                  (g.subject=? AND g.observed<=? AND ?<g.expires)) LIMIT 1
            """, (key, feed, feed, viewer, instant, instant)).fetchone()
            return row is not None
    except (TypeError, ValueError, OSError, sqlite3.Error):
        return False


def withdrawal_applies(root, encoded, viewer):
    """A viewer may see a withdrawal from their own feed only after their last eligible route is gone."""
    if _UNVERIFIED.get():
        viewer = ''
    try:
        path = _path(root)
        if not path.is_file() or path.resolve() != path.absolute():
            return False
        with closing(sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True)) as db:
            withdrawn, live = db.execute("""
                WITH allowed AS (
                    SELECT registry,feed FROM grants WHERE public=1 OR (subject=:viewer AND observed<=:now AND :now<expires)
                ), retired AS (
                    SELECT w.registry,w.feed FROM withdrawn w JOIN allowed a USING(registry,feed) WHERE w.edition=:edition
                ), retained AS (
                    SELECT r.registry,r.feed FROM routes r JOIN allowed a USING(registry,feed) WHERE r.edition=:edition
                    EXCEPT SELECT registry,feed FROM retired
                )
                SELECT EXISTS(SELECT 1 FROM retired), EXISTS(SELECT 1 FROM retained)
            """, dict(viewer=viewer, now=time.time(), edition=encoded)).fetchone()
            return bool(withdrawn and not live)
    except (ValueError, OSError, sqlite3.Error):
        return False
