"""Index authoritative knowledge positions without owning published content.

SQLite stores disposable offsets and routing fields. Source identity and version
are checked before reads; an unknown source change rebuilds the index. Appends
advance it incrementally only after the owning store has made JSONL durable.
KnowledgeIndex is used under the store's shared lock.
"""

import json
import os
import sqlite3
import re
from datetime import datetime, timezone
from pathlib import Path


class KnowledgeIndex:
    def __init__(self, source: Path):
        self.source = source
        self.path = source.with_suffix(source.suffix + '.index.sqlite')
        self.connection = None
        self.signature = None
        self.scanned_records = 0
        self.cache_identity = None

    def _signature(self):
        stat = self.source.stat()
        return (8, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def ensure(self):
        try:
            self._ensure()
        except sqlite3.DatabaseError as error:
            if getattr(error, 'sqlite_errorcode', None) not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                raise
            if self.connection is not None:
                self.connection.close()
            self.connection = None
            self.signature = None
            self.path.unlink(missing_ok=True)
            self._ensure()

    def _ensure(self):
        signature = self._signature()
        identity = (self.path.stat().st_dev, self.path.stat().st_ino) if self.path.exists() else None
        if self.connection is not None and identity == self.cache_identity and identity is not None and signature == self.signature:
            return
        if self.connection is not None:
            self.connection.close()
        self.connection = sqlite3.connect(self.path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.cache_identity = (self.path.stat().st_dev, self.path.stat().st_ino)
        if self.connection.execute('PRAGMA user_version').fetchone()[0] != 8:
            self.connection.executescript("""
                DROP TABLE IF EXISTS entry_state;
                DROP TABLE IF EXISTS work_queue;
                DROP TABLE IF EXISTS entries;
                DROP TABLE IF EXISTS refs;
                DROP TABLE IF EXISTS source_version;
                DROP TABLE IF EXISTS entry_search;
                DROP TABLE IF EXISTS thread_latest;
                DROP TABLE IF EXISTS members;
                DROP TABLE IF EXISTS processed;
                DROP TABLE IF EXISTS thread_versions;
                PRAGMA user_version=8;
            """)
        self.connection.executescript('''
            CREATE TABLE IF NOT EXISTS entries (
                position INTEGER PRIMARY KEY, id TEXT UNIQUE, offset INTEGER,
                length INTEGER, type TEXT, user TEXT, scope TEXT, timestamp TEXT,
                operation TEXT, output TEXT, summary TEXT, active INTEGER);
            CREATE INDEX IF NOT EXISTS by_type ON entries(type, position);
            CREATE INDEX IF NOT EXISTS by_user ON entries(user, position);
            CREATE INDEX IF NOT EXISTS by_operation ON entries(operation, output);
            CREATE TABLE IF NOT EXISTS refs (parent TEXT, child TEXT);
            CREATE INDEX IF NOT EXISTS by_parent ON refs(parent, child);
            CREATE INDEX IF NOT EXISTS by_child ON refs(child, parent);
            CREATE TABLE IF NOT EXISTS entry_state (entry_id TEXT PRIMARY KEY, revoked INTEGER, requester TEXT, pending_review INTEGER);
            CREATE TABLE IF NOT EXISTS source_version (signature TEXT);
            CREATE VIRTUAL TABLE IF NOT EXISTS entry_search USING fts5(summary, tokenize='porter unicode61');
            CREATE TABLE IF NOT EXISTS thread_latest (thread_id TEXT PRIMARY KEY, entry_id TEXT, position INTEGER, state TEXT);
            CREATE TABLE IF NOT EXISTS members (
                thread_id TEXT, entry_id TEXT, kind TEXT, position INTEGER,
                PRIMARY KEY (thread_id, entry_id));
            CREATE TABLE IF NOT EXISTS thread_versions (thread_id TEXT, entry_id TEXT PRIMARY KEY, position INTEGER);
            CREATE INDEX IF NOT EXISTS thread_history ON thread_versions(thread_id, position);
            CREATE TABLE IF NOT EXISTS processed (entry_id TEXT PRIMARY KEY, operation_id TEXT);
            CREATE TABLE IF NOT EXISTS work_queue (entry_id TEXT PRIMARY KEY, kind TEXT, status TEXT, position INTEGER, requester TEXT, source_mode TEXT, started_at TEXT);
            CREATE INDEX IF NOT EXISTS queue_status ON work_queue(kind, status, position);
            CREATE INDEX IF NOT EXISTS queue_requester ON work_queue(kind, requester, source_mode, started_at);
            CREATE INDEX IF NOT EXISTS member_entry ON members(entry_id, thread_id);
            CREATE INDEX IF NOT EXISTS member_position ON members(thread_id, position, entry_id);
        ''')
        saved = self.connection.execute('SELECT signature FROM source_version').fetchone()
        if saved is None or json.loads(saved[0]) != list(signature):
            self.rebuild()
        else:
            self.signature = signature

    def rebuild(self):
        with self.connection:
            self.connection.execute('DELETE FROM entries')
            self.connection.execute('DELETE FROM refs')
            self.connection.execute('DELETE FROM entry_search')
            self.connection.execute('DELETE FROM thread_latest')
            self.connection.execute('DELETE FROM thread_versions')
            self.connection.execute('DELETE FROM members')
            self.connection.execute('DELETE FROM processed')
            self.connection.execute('DELETE FROM work_queue')
            self.connection.execute('DELETE FROM entry_state')
            with self.source.open('rb') as source:
                stat = os.fstat(source.fileno())
                signature = (8, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                position = 0
                while True:
                    offset = source.tell()
                    line = source.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        self._insert(record, position + 1, offset, len(line))
                    except (ValueError, KeyError) as exc:
                        raise ValueError(f'Corrupt entry at byte {offset} in {self.source}') from exc
                    position += 1
                    self.scanned_records += 1
            if self._signature() != signature:
                raise RuntimeError('Knowledge source changed during index rebuild; retry')
            self._save_signature(signature)
        self.signature = signature

    def _insert(self, record, position, offset, length):
        metadata = record.get('metadata', {})
        if not isinstance(metadata, dict):
            metadata = {}
        summary = metadata.get('summary_text') or metadata.get('tldr') or record['content']
        self.connection.execute(
            'INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
            (position, record['entry_id'], offset, length, record['entry_type'],
             record['source_user'], record.get('share_scope', 'workspace'),
             _utc_timestamp(record['timestamp']), metadata.get('publication_operation'),
             metadata.get('publication_output'), str(summary)[:2000],
             int(not record.get('stale') and not metadata.get('revoked'))),
        )
        references = list(record.get('derived_from') or [])
        state = metadata.get('thread_state')
        if isinstance(state, dict):
            references.extend(state.get('material_evidence_ids') or [])
        self.connection.executemany('INSERT INTO refs VALUES (?,?)',
                                    [(parent, record['entry_id']) for parent in dict.fromkeys(references)])
        self.connection.execute('INSERT OR REPLACE INTO entry_state VALUES (?,?,?,?)',
                                (record['entry_id'], bool(metadata.get('revoked')),
                                 metadata.get('requester') or metadata.get('derived_from_user') or '',
                                 bool(metadata.get('pending_review'))))
        self.connection.execute('INSERT INTO entry_search(rowid,summary) VALUES (?,?)',
                                (position, str(summary)[:2000] + ' ' + str(metadata.get('title', '')) + ' ' + str(metadata.get('synthesis', ''))[:2000]))
        self._index_threads(record, metadata, position)
        self._index_queue(record, metadata, position)


    def _index_threads(self, record, metadata, position):
        changes = list(metadata.get('membership_changes') or [])
        processed = metadata.get('processed_entry_ids', [])
        if record['entry_type'] == 'background_task' and metadata.get('pollination_status') == 'completed':
            try:
                processed = json.loads(record['content']).get('candidate_entry_ids', [])
            except (ValueError, AttributeError):
                processed = []
        self.connection.executemany('INSERT OR IGNORE INTO processed VALUES (?,?)',
                                    [(entry_id, record['entry_id']) for entry_id in processed])
        state = metadata.get('thread_state')
        if record['entry_type'] == 'thread' and isinstance(state, dict):
            thread_id = state['thread_id']
            self.connection.execute('INSERT OR REPLACE INTO thread_versions VALUES (?,?,?)',
                                    (thread_id, record['entry_id'], position))
            self.connection.execute('INSERT OR REPLACE INTO thread_latest VALUES (?,?,?,?)',
                                    (thread_id, record['entry_id'], position, json.dumps(state)))
            for kind, key in [('observed', 'observed_entry_ids'), ('material', 'material_evidence_ids')]:
                changes.extend(dict(thread_id=thread_id, entry_id=entry_id, kind=kind)
                               for entry_id in state.get(key, []))
        for change in changes:
            self.connection.execute(
                "INSERT INTO members VALUES (?,?,?,?) ON CONFLICT(thread_id,entry_id) DO UPDATE SET kind=CASE WHEN members.kind='material' THEN 'material' ELSE excluded.kind END",
                (change['thread_id'], change['entry_id'], change['kind'], position))

    def _index_queue(self, record, metadata, position):
        if record['entry_type'] != 'background_task':
            return
        self.connection.execute('DELETE FROM work_queue WHERE entry_id=?', (record['entry_id'],))
        try:
            content = json.loads(record['content'])
        except (ValueError, TypeError):
            return
        if not isinstance(content, dict):
            return
        for flag, kind in [('pending_investigation', 'investigation'), ('pending_pollination', 'pollination'),
                           ('pending_thread_delivery', 'delivery')]:
            if not content.get(flag):
                continue
            status = metadata.get(kind + '_status') or 'pending'
            if kind == 'delivery' and status == 'failed' and metadata.get('delivery_attempts', 0) >= 3:
                status = 'exhausted'
            if record.get('stale'):
                status = 'stale'
            scope = content.get('scope') or {}
            if not isinstance(scope, dict):
                continue
            requester = scope.get('consumer') or metadata.get('requester') or record['source_user']
            source_mode = scope.get('source', 'explicit')
            started_at = metadata.get('started_at') or metadata.get('delivery_started_at')
            started_at = _utc_timestamp(started_at) if started_at else ''
            self.connection.execute('INSERT INTO work_queue VALUES (?,?,?,?,?,?,?)',
                                    (record['entry_id'], kind, status, position, requester, source_mode, started_at))
            break

    def search(self, query, *, viewer, limit=40, thread_id=None, threads_only=False, cutoff=None, user=None, types=None):
        self.ensure()
        cutoff = _utc_timestamp(cutoff) if cutoff else None
        stop = {'the', 'and', 'for', 'with', 'that', 'this', 'from', 'what', 'how', 'should', 'about',
                'please', 'using', 'use', 'our', 'are', 'was', 'were', 'can', 'will', 'have', 'has'}
        terms = dict.fromkeys(term for term in re.findall(r'[\w]+', query.lower())
                              if len(term) >= 3 and term not in stop)
        terms = list(terms)[:32]
        if not terms:
            return []
        match = ' OR '.join('"' + term + '"' for term in dict.fromkeys(terms))
        where = ["entry_search MATCH ?", "(e.scope != 'private' OR e.user=?)"]
        params = [match, viewer]
        if threads_only:
            if cutoff:
                where.append('e.position IN (SELECT MAX(h.position) FROM thread_versions h JOIN entries old ON old.id=h.entry_id WHERE old.timestamp<=? GROUP BY h.thread_id)')
                params.append(cutoff)
            else:
                where.append('e.id IN (SELECT entry_id FROM thread_latest)')
        elif thread_id is not None:
            where.append('e.id IN (SELECT entry_id FROM members WHERE thread_id=?)')
            params.append(thread_id)
        if types:
            where.append('e.type IN (' + ','.join('?' for _ in types) + ')')
            params.extend(types)
        where.append('e.active=1')
        if cutoff:
            where.append('e.timestamp<=?')
            params.append(cutoff)
        if user:
            where.append('e.user=?')
            params.append(user)
        sql = ('SELECT e.*, bm25(entry_search) AS rank FROM entry_search JOIN entries e ON e.position=entry_search.rowid '
               'WHERE ' + ' AND '.join(where) + ' ORDER BY rank, e.position DESC LIMIT ?')
        return self.connection.execute(sql, [*params, limit]).fetchall()

    def _save_signature(self, signature):
        self.connection.execute('DELETE FROM source_version')
        self.connection.execute('INSERT INTO source_version VALUES (?)', (json.dumps(signature),))

    def appended(self, record, offset, length):
        signature = self._signature()
        with self.connection:
            position = self.connection.execute('SELECT COALESCE(MAX(position), 0)+1 FROM entries').fetchone()[0]
            self._insert(record, position, offset, length)
            self._save_signature(signature)
        self.signature = signature

    def context_lineage(self, entry_id, viewer, mode, cutoff):
        self.ensure()
        row = self.connection.execute("""
            WITH RECURSIVE lineage(id) AS (
                SELECT ? UNION SELECT r.parent FROM refs r JOIN lineage l ON r.child=l.id LIMIT 5001
            )
            SELECT COUNT(*), COALESCE(SUM(e.scope='private' AND e.user!=?),0),
                   COALESCE(SUM(e.id IS NULL),0), COALESCE(SUM(s.revoked),0), MAX(e.timestamp),
                   COALESCE(SUM(e.user NOT IN (?, 'system')),0),
                   COALESCE(SUM(e.user='system' AND s.requester!=? AND NOT EXISTS (
                       SELECT 1 FROM refs r WHERE r.child=e.id)),0),
                   COALESCE(MAX(s.pending_review),0), GROUP_CONCAT(DISTINCT e.user)
            FROM lineage l LEFT JOIN entries e ON e.id=l.id LEFT JOIN entry_state s ON s.entry_id=e.id
        """, (entry_id, viewer, viewer, viewer)).fetchone()
        allowed = row[0] <= 5000 and row[1] == 0 and row[2] == 0 and row[3] == 0
        if cutoff and row[4] and row[4] > _utc_timestamp(cutoff):
            allowed = False
        if mode == 'solo' and (row[5] or row[6]):
            allowed = False
        authors = sorted(set((row[8] or '').split(',')) - {'', 'system'})
        return allowed, dict(lineage_nodes=row[0], pending_review=bool(row[7]),
                             source_authors=authors[:12], additional_authors=max(0, len(authors)-12))

    def lineage_access(self, entry_id, viewer):
        self.ensure()
        row = self.connection.execute("""
            WITH RECURSIVE lineage(id) AS (
                SELECT ? UNION SELECT r.parent FROM refs r JOIN lineage l ON r.child=l.id LIMIT 5001
            )
            SELECT COUNT(*), COALESCE(SUM(e.scope='private' AND e.user!=?),0),
                   COALESCE(SUM(e.id IS NULL),0), COALESCE(SUM(e.scope='private'),0)
            FROM lineage l LEFT JOIN entries e ON e.id=l.id
        """, (entry_id, viewer)).fetchone()
        return row[0] <= 5000 and row[1] == 0 and row[2] == 0, row[3] > 0

    def replaced(self, record, previous_row, length):
        # Only administrative edits to relationship/thread state require derived
        # membership reconstruction. Queue transitions and ordinary metadata
        # corrections preserve every unrelated indexed row and byte range.
        if record['entry_type'] in ('thread', 'relationship'):
            self.signature = None
            return
        delta = length - previous_row['length']
        signature = self._signature()
        with self.connection:
            self.connection.execute('UPDATE entries SET offset=offset+? WHERE position>?',
                                    (delta, previous_row['position']))
            self.connection.execute('DELETE FROM entries WHERE id=?', (record['entry_id'],))
            self.connection.execute('DELETE FROM entry_search WHERE rowid=?', (previous_row['position'],))
            self.connection.execute('DELETE FROM refs WHERE child=?', (record['entry_id'],))
            self._insert(record, previous_row['position'], previous_row['offset'], length)
            self._save_signature(signature)
        self.signature = signature

    def rows(self, where='1', params=(), limit=None, *, newest=False):
        self.ensure()
        query = 'SELECT * FROM entries WHERE ' + where + ' ORDER BY position'
        if newest:
            query += ' DESC'
        if limit is not None:
            query += ' LIMIT ?'
            params = (*params, limit)
        return self.connection.execute(query, params).fetchall()

    def read(self, rows):
        records = []
        with self.source.open('rb') as source:
            stat = os.fstat(source.fileno())
            signature = (8, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if signature != self.signature:
                raise RuntimeError('Knowledge source changed during read; retry with refreshed offsets')
            for row in rows:
                source.seek(row['offset'])
                record = json.loads(source.read(row['length']))
                if record['entry_id'] != row['id']:
                    raise RuntimeError('Knowledge index offset no longer resolves its expected entry')
                records.append(record)
        return records


def _utc_timestamp(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()
