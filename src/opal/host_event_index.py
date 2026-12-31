"""Resolve host event identities from append-only session logs without retaining history in memory.

SQLite stores disposable event hashes and per-file scan offsets. New log bytes
are streamed on demand; replacement, truncation, or cache deletion rebuilds the
affected projection. Session JSONL remains authoritative. Start with event_digest
and find_host_event; callers serialize recording and lookup for their workspace.
"""

import hashlib
import json
import sqlite3
from pathlib import Path


def event_digest(role, content, tool_calls):
    return hashlib.sha256(json.dumps([role, content, tool_calls or []], sort_keys=True).encode()).hexdigest()


def find_host_event(user_sessions: Path, conversation_id: str, event_id: str):
    """Find an existing event hash; missing caches are rebuilt from durable turns."""
    user_sessions.mkdir(parents=True, exist_ok=True)
    cache = user_sessions / 'host_events.sqlite'
    try:
        return _lookup(cache, user_sessions, conversation_id, event_id)
    except sqlite3.DatabaseError as error:
        if getattr(error, 'sqlite_errorcode', None) not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            raise
        cache.unlink(missing_ok=True)
        return _lookup(cache, user_sessions, conversation_id, event_id)


def _lookup(cache, directory, conversation_id, event_id):
    connection = sqlite3.connect(cache)
    try:
        with connection:
            connection.execute('CREATE TABLE IF NOT EXISTS files (name TEXT PRIMARY KEY, device INTEGER, inode INTEGER, offset INTEGER, modified INTEGER, conversation TEXT)')
            connection.execute('CREATE TABLE IF NOT EXISTS events (conversation TEXT, id TEXT, digest TEXT, file TEXT, PRIMARY KEY(conversation,id,file))')
            for path in directory.glob('*.jsonl'):
                _refresh_file(connection, path)
            for row in connection.execute('SELECT name FROM files'):
                if not (directory / row[0]).exists():
                    _remove_file(connection, row[0])
            rows = connection.execute('SELECT DISTINCT digest FROM events WHERE conversation=? AND id=?',
                                      (conversation_id, event_id)).fetchmany(2)
            if len(rows) > 1:
                raise ValueError('Host event identity reused with different content in session logs')
            return rows[0][0] if rows else None
    finally:
        connection.close()


def _remove_file(connection, name):
    connection.execute('DELETE FROM events WHERE file=?', (name,))
    connection.execute('DELETE FROM files WHERE name=?', (name,))


def _refresh_file(connection, path):
    stat = path.stat()
    prior = connection.execute('SELECT device,inode,offset,modified,conversation FROM files WHERE name=?',
                               (path.name,)).fetchone()
    unchanged = prior and tuple(prior[:4]) == (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if unchanged:
        return
    append = prior and prior[0:2] == (stat.st_dev, stat.st_ino) and prior[2] < stat.st_size
    if not append:
        _remove_file(connection, path.name)
    with path.open('rb') as source:
        if append:
            offset, conversation = prior[2], prior[4]
            source.seek(offset)
        else:
            header = source.readline()
            if not header.endswith(b'\n'):
                return
            conversation = json.loads(header).get('conversation_id', 'default')
            offset = source.tell()
        while True:
            line = source.readline()
            if not line or not line.endswith(b'\n'):
                break
            event = json.loads(line)
            if event.get('event') == 'turn' and event.get('event_id'):
                digest = event_digest(event['role'], event['content'], event.get('tool_calls', []))
                previous = connection.execute('SELECT digest FROM events WHERE conversation=? AND id=? AND file=?',
                                              (conversation, event['event_id'], path.name)).fetchone()
                if previous and previous[0] != digest:
                    raise ValueError('Host event identity reused with different content in session logs')
                connection.execute('INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                                   (conversation, event['event_id'], digest, path.name))
            offset = source.tell()
        if path.stat().st_ino != stat.st_ino:
            raise RuntimeError('Session log changed during event indexing; retry')
    connection.execute('INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?)',
                       (path.name, stat.st_dev, stat.st_ino, offset, stat.st_mtime_ns, conversation))
