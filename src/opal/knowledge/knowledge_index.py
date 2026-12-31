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

from opal.knowledge.knowledge_append import is_pending_tail
from opal.networking.germinate_history import unfinished_historical_job

# Bump when indexed derivation rules change so existing disposable indexes rebuild.
INDEX_VERSION = 31

# SQLite can answer whether there is any local correction without replaying routine writes.
PREMISE_TRANSITION = """json_extract(event, '$.entry_type') NOT IN ('task', 'background_task') AND (
    json_extract(event, '$.previous_version') != json_extract(event, '$.effective_version') OR
    json_extract(event, '$.relation.predicate') IN ('challenges', 'refines') OR
    json_extract(event, '$.qualification.basis_changed') = 1 OR
    json_extract(event, '$.stale') = 1 OR json_extract(event, '$.revoked') = 1)"""

# Scientific-model publications stay out of full-text search so they cannot
# change the BM25 statistics Pollinate uses to rank candidate threads.
FULL_TEXT_EXCLUDED_OPERATION_PREFIX = 'mycelium-model:'


# An unbound parent follows all response dependencies. An exact parent edition
# follows only dependencies present by that edition. The empty root token reads
# the decision itself, whose remaining history is projected for the viewer.
def _lineage(*, include_planning):
    # A record the planner saw can restrict access without becoming evidence.
    restriction = "" if include_planning else " AND x.planning=0"
    return f"""
    WITH RECURSIVE lineage(id, token) AS (
        SELECT ?, ?
        UNION SELECT r.parent, b.token FROM refs r JOIN lineage l ON r.child=l.id
            LEFT JOIN decision_bindings b ON b.child=r.child AND b.decision=r.parent
        UNION SELECT x.parent, NULL FROM browser_exposures x JOIN lineage l ON x.child=l.id{restriction}
        UNION SELECT d.parent, NULL FROM decision_bases d JOIN lineage l ON d.child=l.id
            LEFT JOIN decision_editions v ON v.decision=l.id AND v.token=l.token
            WHERE l.token IS NOT '' AND (v.version IS NULL OR d.version<=v.version)
        LIMIT 5001
    )
"""


_ACCESS_LINEAGE = _lineage(include_planning=True)
_EVIDENCE_LINEAGE = _lineage(include_planning=False)


class KnowledgeIndex:
    def __init__(self, source: Path, browser_config=None, *, protected_bootstrap=False, store=None):
        self._store = store
        self.trial_files = {}
        self._browser_config = browser_config
        self._protected_bootstrap = protected_bootstrap
        self.source = source
        self.artifact_root = source.parent
        self.path = source.with_suffix(source.suffix + '.index.sqlite')
        self.connection = None
        self.signature = None
        self.scanned_records = 0
        self.cache_identity = None

    def _signature(self):
        stat = self.source.stat()
        return (INDEX_VERSION, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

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
        self.connection.create_function("browser_file_scope", 3, self._browser_file_scope)
        from opal.distributed.federation_access import can_read
        self.connection.create_function("federation_read", 2, lambda edition, viewer:
                                        can_read(self.artifact_root, edition, viewer,
                                                 configured=self._protected_bootstrap))

        from opal.knowledge.browser_artifacts import published_basis
        self.connection.create_function("published_basis", 5, lambda *args: published_basis(self.artifact_root, *args))
        self.connection.row_factory = sqlite3.Row
        self.cache_identity = (self.path.stat().st_dev, self.path.stat().st_ino)
        if self.connection.execute('PRAGMA user_version').fetchone()[0] != INDEX_VERSION:
            # Pre-v14 caches used the public relation itself for storage.
            old = self.connection.execute("SELECT type FROM sqlite_master WHERE name='entries'").fetchone()
            if old:
                self.connection.execute('DROP VIEW entries' if old[0] == 'view' else 'DROP TABLE entries')
            self.connection.executescript(f"""
                DROP TABLE IF EXISTS local_changes;
                DROP TABLE IF EXISTS entry_state;
                DROP TABLE IF EXISTS work_queue;
                DROP TABLE IF EXISTS deferred_pollinate_inputs;
                DROP TABLE IF EXISTS entry_rows;
                DROP TABLE IF EXISTS refs;
                DROP TABLE IF EXISTS browser_exposures;
                DROP TABLE IF EXISTS decision_bases;
                DROP TABLE IF EXISTS decision_editions;
                DROP TABLE IF EXISTS decision_bindings;
                DROP TABLE IF EXISTS source_version;
                DROP TABLE IF EXISTS entry_search;
                DROP TABLE IF EXISTS thread_latest;
                DROP TABLE IF EXISTS members;
                DROP TABLE IF EXISTS material_memberships;
                DROP TABLE IF EXISTS processed;
                DROP TABLE IF EXISTS thread_versions;
                PRAGMA user_version={INDEX_VERSION};
            """)
        self.connection.executescript('''
            CREATE TABLE IF NOT EXISTS local_changes (sequence INTEGER PRIMARY KEY, entry_id TEXT, event TEXT);
            CREATE INDEX IF NOT EXISTS changes_by_entry ON local_changes(entry_id, sequence);
            CREATE INDEX IF NOT EXISTS task_changes ON local_changes(entry_id)
                WHERE json_extract(event,'$.entry_type')='task';
            CREATE TABLE IF NOT EXISTS entry_rows (
                position INTEGER PRIMARY KEY, id TEXT UNIQUE, offset INTEGER,
                length INTEGER, type TEXT, user TEXT, scope TEXT, timestamp TEXT,
                operation TEXT, output TEXT, summary TEXT, active INTEGER,
                browser_task TEXT, standalone INTEGER, basis_hash TEXT,
                task_state TEXT, completed_finding TEXT, requires_basis INTEGER, browser_request INTEGER);
            CREATE VIEW IF NOT EXISTS entries AS
                SELECT r.* FROM entry_rows r WHERE r.browser_task IS NULL OR (
                    (r.requires_basis=0 AND NOT EXISTS (
                        SELECT 1 FROM entry_rows t WHERE t.id=r.browser_task AND t.browser_request=1))
                    OR ((EXISTS (SELECT 1 FROM entry_rows t WHERE t.id=r.browser_task
                             AND t.type='background_task' AND t.active=1 AND t.user=r.user
                             AND t.task_state='completed' AND t.completed_finding=r.id)
                     OR (r.standalone=1 AND NOT EXISTS (
                         SELECT 1 FROM entry_rows t WHERE t.id=r.browser_task AND t.task_state IS NOT NULL)))
                    AND published_basis(r.id,r.browser_task,r.user,r.scope,r.basis_hash)=1));
            CREATE INDEX IF NOT EXISTS by_type ON entry_rows(type, position);
            CREATE INDEX IF NOT EXISTS by_user ON entry_rows(user, position);
            CREATE INDEX IF NOT EXISTS by_operation ON entry_rows(operation, output);
            CREATE TABLE IF NOT EXISTS refs (parent TEXT, child TEXT);
            CREATE INDEX IF NOT EXISTS by_parent ON refs(parent, child);
            CREATE INDEX IF NOT EXISTS by_child ON refs(child, parent);
            CREATE TABLE IF NOT EXISTS decision_bases (child TEXT, parent TEXT, version INTEGER, PRIMARY KEY(child, parent, version));
            CREATE TABLE IF NOT EXISTS decision_editions (decision TEXT, token TEXT, version INTEGER, pending INTEGER,
                                                        PRIMARY KEY(decision, token));
            CREATE TABLE IF NOT EXISTS decision_bindings (child TEXT, decision TEXT, token TEXT, PRIMARY KEY(child, decision, token));
            CREATE TABLE IF NOT EXISTS browser_exposures (
                child TEXT, parent TEXT, planning INTEGER DEFAULT 0, PRIMARY KEY(child, parent));
            CREATE TABLE IF NOT EXISTS entry_state (entry_id TEXT PRIMARY KEY, revoked INTEGER, requester TEXT, pending_review INTEGER, browser_inputs TEXT, federation_edition TEXT);
            CREATE INDEX IF NOT EXISTS federated_records ON entry_state(entry_id)
                WHERE federation_edition IS NOT NULL;
            CREATE TABLE IF NOT EXISTS source_version (signature TEXT);
            CREATE VIRTUAL TABLE IF NOT EXISTS entry_search USING fts5(summary, tokenize='porter unicode61');
            CREATE TABLE IF NOT EXISTS thread_latest (thread_id TEXT PRIMARY KEY, entry_id TEXT, position INTEGER, state TEXT);
            CREATE TABLE IF NOT EXISTS members (
                thread_id TEXT, entry_id TEXT, kind TEXT, position INTEGER,
                PRIMARY KEY (thread_id, entry_id));
            CREATE TABLE IF NOT EXISTS material_memberships (
                entry_id TEXT, thread_id TEXT, origin TEXT,
                PRIMARY KEY (entry_id, thread_id, origin)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS thread_versions (thread_id TEXT, entry_id TEXT PRIMARY KEY, position INTEGER);
            CREATE INDEX IF NOT EXISTS thread_history ON thread_versions(thread_id, position);
            CREATE TABLE IF NOT EXISTS processed (entry_id TEXT PRIMARY KEY, operation_id TEXT);
            CREATE TABLE IF NOT EXISTS work_queue (entry_id TEXT PRIMARY KEY, kind TEXT, status TEXT, position INTEGER, requester TEXT, source_mode TEXT, started_at TEXT);
            CREATE TABLE IF NOT EXISTS deferred_pollinate_inputs (task TEXT, input TEXT, PRIMARY KEY(task,input));
            CREATE INDEX IF NOT EXISTS deferred_inputs ON deferred_pollinate_inputs(input);
            CREATE INDEX IF NOT EXISTS queue_status ON work_queue(kind, status, position);
            CREATE INDEX IF NOT EXISTS queue_requester ON work_queue(kind, requester, source_mode, started_at);
            CREATE INDEX IF NOT EXISTS member_entry ON members(entry_id, thread_id);
            CREATE INDEX IF NOT EXISTS member_position ON members(thread_id, position, entry_id);
        ''')
        self.connection.execute(
            f'CREATE INDEX IF NOT EXISTS premise_transitions ON local_changes(sequence) WHERE {PREMISE_TRANSITION}')
        saved = self.connection.execute('SELECT signature FROM source_version').fetchone()
        if saved is None or json.loads(saved[0]) != list(signature):
            self.rebuild()
        else:
            self.signature = signature

    def rebuild(self):
        with self.connection:
            self.connection.execute('DELETE FROM entry_rows')
            self.connection.execute('DELETE FROM refs')
            self.connection.execute('DELETE FROM browser_exposures')
            self.connection.execute('DELETE FROM decision_bases')
            self.connection.execute('DELETE FROM decision_editions')
            self.connection.execute('DELETE FROM decision_bindings')
            self.connection.execute('DELETE FROM entry_search')
            self.connection.execute('DELETE FROM thread_latest')
            self.connection.execute('DELETE FROM thread_versions')
            self.connection.execute('DELETE FROM members')
            self.connection.execute('DELETE FROM material_memberships')
            self.connection.execute('DELETE FROM processed')
            self.connection.execute('DELETE FROM work_queue')
            self.connection.execute('DELETE FROM deferred_pollinate_inputs')
            self.connection.execute('DELETE FROM entry_state')
            self.connection.execute('DELETE FROM local_changes')
            with self.source.open('rb') as source:
                stat = os.fstat(source.fileno())
                signature = (INDEX_VERSION, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                position = 0
                while True:
                    offset = source.tell()
                    line = source.readline()
                    if not line:
                        break
                    if not line.endswith(b'\n') and is_pending_tail(self.source, source, offset):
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
        self.connection.executemany(
            'INSERT INTO local_changes(sequence,entry_id,event) VALUES (?,?,?)',
            [(event['sequence'], record['entry_id'], json.dumps(event)) for event in record.get('_local_changes', ())],
        )
        metadata = record.get('metadata', {})
        if not isinstance(metadata, dict):
            metadata = {}
        # Imported here because knowledge_store imports this module. An author's revision is
        # indexed ahead of a stored summary, so search finds a record by its current wording.
        from opal.knowledge.knowledge_store import revised_text
        summary = (revised_text(record['entry_type'], metadata) or metadata.get('summary_text')
                   or metadata.get('tldr') or record['content'])
        browser_task = None
        operation = str(metadata.get('publication_operation') or '')
        if record['entry_type'] == 'finding':
            browser_task = metadata.get('task_id') or None
            if operation.startswith('browser-result:'):
                browser_task = operation.removeprefix('browser-result:')
            if metadata.get('browser_result') is True and not browser_task:
                browser_task = ''
        self.connection.execute(
            'INSERT INTO entry_rows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (position, record['entry_id'], offset, length, record['entry_type'],
             record['source_user'], record.get('share_scope', 'workspace'),
             _utc_timestamp(record['timestamp']), metadata.get('publication_operation'),
             metadata.get('publication_output'), str(summary)[:2000],
             int(not record.get('stale') and not metadata.get('revoked')),
             browser_task, metadata.get('browser_standalone') is True, metadata.get('browser_basis_sha256'),
             metadata.get('investigation_status'), metadata.get('investigation_finding_id'),
             metadata.get('browser_result') is True, metadata.get('request_origin') == 'browser'),
        )
        references = list(record.get('derived_from') or [])
        # A versioned decision can restore its independently readable wording.
        # Derivatives that copied that decision still inherit the complete basis.
        if record["entry_type"] == "decision":
            for response in metadata.get("browser_history", ()):
                if "_decision_before" in response:
                    basis = (*response.get("evidence", ()), *response.get("required_basis", ()))
                    state = response["_decision_before"]
                    prior = state.get("decision_version", 1)
                    self.connection.execute("INSERT OR IGNORE INTO decision_editions VALUES (?, ?, ?, ?)",
                                            (record["entry_id"], response.get("target_token"), prior, bool(state.get("pending_review"))))
                    self.connection.executemany("INSERT OR IGNORE INTO decision_bases VALUES (?, ?, ?)",
                                                [(record["entry_id"], ref["id"], prior + 1) for ref in basis])
                elif response.get("action") == "decision.respond":
                    references.extend(ref["id"] for ref in response["evidence"])
        if record["entry_type"] == "relationship":
            self._index_decision_bindings(record)
        successor = metadata.get("replaced_by")
        if isinstance(successor, str) and successor:
            self.connection.execute('INSERT OR IGNORE INTO browser_exposures(child,parent) VALUES (?, ?)',
                                    (record['entry_id'], successor))
        browser_inputs = None
        # Authoring exposure constrains future readers without creating a
        # scientific citation or crediting an uncited source as evidence.
        exposure_ids = metadata.get('federation_input_ids', [])
        invalid_inputs = not isinstance(exposure_ids, list) or not all(isinstance(key, str) and key for key in exposure_ids)
        if invalid_inputs:
            exposure_ids = []
        self.connection.executemany('INSERT OR IGNORE INTO browser_exposures(child,parent) VALUES (?, ?)',
                                    [(record['entry_id'], key) for key in exposure_ids])
        if metadata.get('browser_result') is True:
            self.connection.executemany('INSERT OR IGNORE INTO browser_exposures(child,parent) VALUES (?, ?)',
                                        [(record['entry_id'], key) for key in metadata.get('browser_exposure_ids', [])])
            browser_inputs = json.dumps(metadata.get('browser_files') or metadata.get('browser_input_ids', []))
        planning = metadata.get("planning_exposure_ids", [])
        if not isinstance(planning, list) or not all(isinstance(key, str) and key for key in planning):
            invalid_inputs = True
        elif planning:
            self.connection.executemany(
                "INSERT OR IGNORE INTO browser_exposures(child,parent,planning) VALUES(?,?,1)",
                [(record["entry_id"], key) for key in planning])
        if operation.startswith('paired-trial-finding:') or (
                record["entry_type"] == "finding" and "trial_file_grants" in metadata):
            browser_inputs = json.dumps(dict(trial=metadata.get("trial_file_grants", [])))
        if operation.startswith('federation-followup:') and metadata.get('publication_output') == 'measurement':
            inputs = metadata.get('measurement') or {}
            browser_inputs = json.dumps([dict(id=inputs.get('dataset'), path=inputs.get('path'))])
        state = metadata.get('thread_state')
        if isinstance(state, dict):
            references.extend(state.get('material_evidence_ids') or [])
        self.connection.executemany('INSERT INTO refs VALUES (?,?)',
                                    [(parent, record['entry_id']) for parent in dict.fromkeys(references)])
        edition = None
        from opal.distributed.federation_access import opaque_authoring_history
        from opal.knowledge.authoritative_changes import disclosure_intact
        if invalid_inputs or not disclosure_intact(record):
            edition = 'invalid'
        elif 'federation_private_reply' in metadata:
            edition = 'reply/' + str(metadata['federation_private_reply'])
        elif 'federation_edition' in metadata:
            edition = json.dumps(metadata['federation_edition'])
        elif record['source_user'] == 'remote_import':
            edition = 'legacy/' + record['entry_id']
        elif opaque_authoring_history(record['source_user'], metadata):
            edition = 'opaque'
        self.connection.execute('INSERT OR REPLACE INTO entry_state VALUES (?,?,?,?,?,?)',
                                (record['entry_id'], bool(metadata.get('revoked')),
                                 metadata.get('requester') or metadata.get('derived_from_user') or '',
                                 bool(metadata.get('pending_review')), browser_inputs,
                                 edition))
        if not operation.startswith((FULL_TEXT_EXCLUDED_OPERATION_PREFIX, 'mycelium-plan:')):
            self.connection.execute('INSERT INTO entry_search(rowid,summary) VALUES (?,?)',
                                    (position, str(summary)[:2000] + ' ' + str(metadata.get('title', '')) + ' ' + str(metadata.get('synthesis', ''))[:2000]))
        self._index_threads(record, metadata, position)
        self._index_queue(record, metadata, position)


    def _index_decision_bindings(self, record):
        """Retain structural edition pins. Consumers verify current authority and the journal seal."""
        from opal.knowledge.knowledge_store import KnowledgeStore

        meta = record.get("metadata") or {}
        if not isinstance(meta, dict):
            return
        origin = meta.get("origin")
        operation = meta.get("publication_operation", "")
        output = meta.get("publication_output")
        author = record["source_user"]
        if not isinstance(operation, str):
            return
        legacy = origin == "germinate_decision" and operation.startswith("germinate-decision:")
        planning = (origin == "planning_decision" and meta.get("planning_version") == 1
                    and meta.get("workspace_id") and meta.get("request_id")
                    and operation.startswith("mycelium-plan:journal:"))
        journal = (legacy or planning) and author == "system" and output == "decision"
        estimate = (origin in ("impact_estimate", "impact_outcome")
                    and operation.startswith("browser-command:") and output == "receipt")
        if not (journal or estimate):
            return
        if record["entry_id"] != KnowledgeStore.publication_entry_id(operation, output, source_user=author):
            return
        try:
            data = json.loads(record["content"])
        except (TypeError, ValueError):
            return
        if not isinstance(data, dict):
            return
        refs = [data.get("decision")]
        if journal:
            if not isinstance(data.get("steps"), list):
                return
            if planning and (data.get("status") != "proposed" or not isinstance(data.get("sources"), dict)
                             or sorted(data["sources"]) != record.get("derived_from")):
                return
            refs = []
            for step in data["steps"]:
                if not isinstance(step, dict):
                    return
                if "decision_id" not in step and "decision_ref" not in step:
                    continue
                ref = step.get("decision_ref")
                if (not isinstance(ref, dict) or not isinstance(ref.get("id"), str)
                        or ref["id"] != step.get("decision_id")):
                    return
                refs.append(ref)
        for ref in refs:
            if (isinstance(ref, dict) and ref.get("id") in record.get("derived_from", ())
                    and isinstance(ref.get("record_token"), str)
                    and re.fullmatch(r"r1:[a-f0-9]{64}", ref["record_token"])):
                self.connection.execute("INSERT OR IGNORE INTO decision_bindings VALUES (?, ?, ?)",
                                        (record["entry_id"], ref["id"], ref["record_token"]))

    def decision_binding(self, journal_id, decision_id, token):
        """Confirm the exact publication and decision reference used by the lineage query."""
        self.ensure()
        return self.connection.execute("""
            SELECT 1 FROM decision_bindings WHERE child=? AND decision=? AND token=?
        """, (journal_id, decision_id, token)).fetchone() is not None

    def _index_threads(self, record, metadata, position):
        changes = list(metadata.get('membership_changes') or [])
        processed = metadata.get('processed_entry_ids', [])
        if record['entry_type'] == 'background_task' and metadata.get('pollination_status') == 'completed':
            try:
                processed = metadata.get('pollination_ready_ids', json.loads(record['content']).get('candidate_entry_ids', []))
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
            # The legacy cursor keeps the first observation. Every later material
            # promotion has its own authorizing lineage, including repeated links.
            if change['kind'] == 'material' and record['entry_type'] in ('thread', 'relationship'):
                self.connection.execute(
                    'INSERT OR IGNORE INTO material_memberships VALUES (?,?,?)',
                    (change['entry_id'], change['thread_id'], record['entry_id']))

    def _index_queue(self, record, metadata, position):
        if record['entry_type'] != 'background_task':
            return
        self.connection.execute('DELETE FROM work_queue WHERE entry_id=?', (record['entry_id'],))
        self.connection.execute('DELETE FROM deferred_pollinate_inputs WHERE task=?', (record['entry_id'],))
        if unfinished_historical_job(metadata):
            return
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
            if kind == 'delivery' and status == 'failed' and metadata.get(kind + '_attempts', 0) >= 3:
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
            if kind == 'pollination' and status in ('awaiting_peer_changes', 'planning_deferred', 'planning_retry'):
                locked = metadata.get('pollination_ready_ids', content.get('candidate_entry_ids', []))
                self.connection.executemany('INSERT OR IGNORE INTO deferred_pollinate_inputs VALUES (?,?)',
                                           ((record['entry_id'], key) for key in locked if isinstance(key, str)))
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
        permitted, grant_params = self.federation_filter(viewer)
        where.append(permitted)
        params.extend(grant_params)
        sql = ('SELECT e.*, bm25(entry_search) AS rank FROM entry_search JOIN entries e ON e.position=entry_search.rowid '
               'WHERE ' + ' AND '.join(where) + ' ORDER BY rank, e.position DESC LIMIT ?')
        return self.connection.execute(sql, [*params, limit]).fetchall()

    def _save_signature(self, signature):
        self.connection.execute('DELETE FROM source_version')
        self.connection.execute('INSERT INTO source_version VALUES (?)', (json.dumps(signature),))

    def appended(self, record, offset, length):
        signature = self._signature()
        with self.connection:
            position = self.connection.execute('SELECT COALESCE(MAX(position), 0)+1 FROM entry_rows').fetchone()[0]
            self._insert(record, position, offset, length)
            self._save_signature(signature)
        self.signature = signature

    def active_lineage(self, entry_id):
        """Check every inherited source, including earlier versions outside a display excerpt."""
        self.ensure()
        size, inactive = self.connection.execute(_ACCESS_LINEAGE + """
            SELECT COUNT(*), SUM(CASE WHEN e.active=1 THEN 0 ELSE 1 END)
            FROM lineage l LEFT JOIN entries e ON e.id=l.id
        """, (entry_id, None)).fetchone()
        return size <= 5000 and not inactive

    def context_lineage(self, entry_id, viewer, mode, cutoff, *, include_decision_basis=False):
        self.ensure()
        row = self.connection.execute(_ACCESS_LINEAGE + """
            SELECT COUNT(*), COALESCE(SUM(e.scope='private' AND e.user!=?),0),
                   COALESCE(SUM(e.id IS NULL),0), COALESCE(SUM(s.revoked),0), MAX(e.timestamp),
                   COALESCE(SUM(e.user NOT IN (?, 'system')),0),
                   COALESCE(SUM(e.user='system' AND s.requester!=? AND NOT EXISTS (
                       SELECT 1 FROM refs r WHERE r.child=e.id)),0),
                   COALESCE(MAX(COALESCE(v.pending,s.pending_review)),0), GROUP_CONCAT(DISTINCT e.user),
                   MAX(CASE WHEN s.browser_inputs IS NULL THEN 0 ELSE browser_file_scope(s.browser_inputs, ?, e.id) END),
                   MAX(CASE WHEN s.federation_edition IS NULL THEN 0 ELSE 1-federation_read(s.federation_edition, ?) END),
                   EXISTS(SELECT 1 FROM lineage z JOIN browser_exposures p ON z.id=p.child WHERE p.planning=1)
            FROM lineage l LEFT JOIN entries e ON e.id=l.id LEFT JOIN entry_state s ON s.entry_id=e.id
                 LEFT JOIN decision_editions v ON v.decision=l.id AND v.token=l.token
        """, (entry_id, None if include_decision_basis else '', viewer, viewer, viewer, viewer, viewer)).fetchone()
        allowed = row[0] <= 5000 and row[1] == 0 and row[2] == 0 and row[3] == 0 and row[9] < 2 and not row[10]
        if cutoff and row[4] and row[4] > _utc_timestamp(cutoff):
            allowed = False
        if mode == 'solo' and (row[5] or row[6]):
            allowed = False
        size, pending, credited = row[0], row[7], row[8]
        if row[11]:
            size, pending, credited = self.connection.execute(_EVIDENCE_LINEAGE + """
                SELECT COUNT(*), MAX(COALESCE(v.pending,s.pending_review)), GROUP_CONCAT(DISTINCT e.user)
                FROM lineage l LEFT JOIN entries e ON e.id=l.id LEFT JOIN entry_state s ON s.entry_id=e.id
                     LEFT JOIN decision_editions v ON v.decision=l.id AND v.token=l.token
            """, (entry_id, None if include_decision_basis else '')).fetchone()
        authors = sorted(set((credited or '').split(',')) - {'', 'system'})
        return allowed, dict(lineage_nodes=size, pending_review=bool(pending),
                             source_authors=authors[:12], additional_authors=max(0, len(authors)-12))

    def has_federation_editions(self):
        self.ensure()
        from opal.distributed.federation_access import installed
        if self._protected_bootstrap or installed(self.artifact_root):
            return True
        return self.connection.execute("""
            SELECT 1 FROM entry_state WHERE federation_edition IS NOT NULL
              AND federation_edition NOT LIKE 'legacy/%' AND federation_edition != 'opaque' LIMIT 1
        """).fetchone() is not None

    def has_protected_editions(self):
        """Return whether the workspace holds a federation edition without any current public route."""
        if not self.has_federation_editions():
            return False
        return self.connection.execute("""
            SELECT 1 FROM entry_state WHERE federation_edition IS NOT NULL
              AND federation_read(federation_edition, '')=0 LIMIT 1
        """).fetchone() is not None

    def federation_filter(self, viewer, column='e.id'):
        """Filter denied roots and their descendants before ranking, grouping or limiting a reader query."""
        if column not in ('e.id', 'id', 'entries.id'):
            raise ValueError("Unknown federation reader column")
        if not self.has_federation_editions():
            return "1", ()
        return f"""{column} NOT IN (
            WITH RECURSIVE denied(id) AS (
                SELECT entry_id FROM entry_state WHERE federation_edition IS NOT NULL
                  AND federation_read(federation_edition, ?)=0
                UNION SELECT r.child FROM refs r JOIN denied d ON r.parent=d.id
                UNION SELECT x.child FROM browser_exposures x JOIN denied d ON x.parent=d.id
            ) SELECT id FROM denied
        )""", (viewer or "",)

    def federation_permits(self, entry_id, viewer):
        """Test current route authority for every received edition used by a local record."""
        self.ensure()
        count, denied = self.connection.execute("""
            WITH RECURSIVE lineage(id) AS (
                SELECT ? UNION SELECT r.parent FROM refs r JOIN lineage l ON r.child=l.id
                UNION SELECT x.parent FROM browser_exposures x JOIN lineage l ON x.child=l.id LIMIT 5001
            )
            SELECT COUNT(*), MAX(CASE WHEN s.federation_edition IS NULL THEN 0
                         ELSE 1-federation_read(s.federation_edition, ?) END)
            FROM lineage l LEFT JOIN entry_state s ON s.entry_id=l.id
        """, (entry_id, viewer)).fetchone()
        return count <= 5000 and not denied

    def _personal_trial(self, finding, viewer):
        """An original human publication can use its author's file grant, never a worker admission."""
        from opal.knowledge.knowledge_store import Entry
        from opal.knowledge.planning_integrity import recorded_state

        meta = finding["metadata"]
        actor = finding["source_user"]
        if actor != viewer or actor in {"system", "agent", "remote_import"}:
            return False
        if {"task_id", "planning_request", "planning_journal"} & meta.keys():
            return False
        if not re.fullmatch(r"[0-9a-f]{64}", meta["imported_execution_sha256"]):
            return False
        grants = meta.get("trial_file_grants")
        if not isinstance(grants, list) or not grants:
            return False
        if not all(isinstance(grant, dict) and set(grant) == {"id", "path"} for grant in grants):
            return False
        if not all(isinstance(value, str) and value.strip() for grant in grants for value in grant.values()):
            return False
        key = self._store.publication_entry_id(meta["publication_operation"], "finding", source_user=actor)
        return finding["entry_id"] == key and recorded_state(self._store, Entry.from_dict(finding))

    def _planned_trial_file(self, entry_id, config, viewer):
        """Resolve a planned trial's separate grant. Only an identified legacy trial uses ordinary file access."""
        from opal.distributed.trial_finding import shared_planned_file

        row = self.connection.execute("""
            SELECT * FROM entry_rows WHERE id=? AND active=1 AND type='finding'
              AND scope='workspace' AND operation LIKE 'paired-trial-finding:%' AND output='finding'
        """, (entry_id,)).fetchone()
        if row is None:
            return False
        finding, = self.read([row])
        meta = finding["metadata"]
        if not meta.get("imported_execution_sha256"):
            return False
        if finding["source_user"] != "system":
            return "personal" if self._personal_trial(finding, viewer) else False
        if "planning_request" not in meta and "planning_journal" not in meta:
            task = self.connection.execute("SELECT operation FROM entry_rows WHERE id=?", (meta["task_id"],)).fetchone()
            if task and not str(task[0]).startswith("imported-trial:mycelium-plan:"):
                return None
        return shared_planned_file(self._store, config, finding)

    def _browser_file_scope(self, input_ids, viewer, entry_id=None):
        """Return the narrowest current dataset scope: shared (0), viewer-private (1) or unavailable (2)."""
        if self._browser_config is None:
            return 2
        try:
            config = self._browser_config()
            narrowest = 0
            keys = json.loads(input_ids)
            if isinstance(keys, dict) and set(keys) == {"trial"}:
                permitted = self._planned_trial_file(entry_id, config, viewer)
                if permitted == "personal":
                    narrowest = 1
                elif permitted is not None:
                    return 0 if permitted and (viewer == "system" or viewer in config.users) else 2
                keys = keys["trial"]
            if not keys or viewer == "system":
                return 2
            if viewer not in config.users:
                return 2
            for grant in keys:
                key = grant['id'] if isinstance(grant, dict) else grant
                dataset = config.datasets[key]
                if isinstance(grant, dict) and dataset.get('file') != grant['path']:
                    return 2
                scope = dataset.get('share_scope', 'workspace')
                if scope == 'private' and dataset.get('source_user') == viewer:
                    narrowest = 1
                elif scope != 'workspace':
                    return 2
            return narrowest
        except Exception:
            return 2

    def lineage_permits_scope(self, entry_id, scope):
        """Check whether all cited and opened records allow this inherited broader scope."""
        allowed = {"org": ("org", "federation", "public"),
                   "federation": ("federation", "public"), "public": ("public",)}[scope]
        placeholders = ",".join("?" for _ in allowed)
        self.ensure()
        count, narrower = self.connection.execute(_ACCESS_LINEAGE + f"""
            SELECT COUNT(*), SUM(CASE WHEN e.scope IN ({placeholders}) AND (s.federation_edition IS NULL
                OR (s.federation_edition LIKE 'legacy/%' AND ?=0)) THEN 0 ELSE 1 END)
            FROM lineage l LEFT JOIN entries e ON l.id=e.id LEFT JOIN entry_state s ON e.id=s.entry_id
        """, (entry_id, None, *allowed, self.has_federation_editions())).fetchone()
        return count <= 5000 and not narrower

    def lineage_access(self, entry_id, viewer, *, honor_revocation=False, include_decision_basis=False):
        self.ensure()
        row = self.connection.execute(_ACCESS_LINEAGE + """
            SELECT COUNT(*), COALESCE(SUM(e.scope='private' AND e.user!=?),0),
                   COALESCE(SUM(e.id IS NULL),0), COALESCE(SUM(e.scope='private'),0),
                   MAX(CASE WHEN s.browser_inputs IS NULL THEN 0 ELSE browser_file_scope(s.browser_inputs, ?, e.id) END),
                   COUNT(s.browser_inputs), COALESCE(MAX(s.revoked),0),
                   MAX(CASE WHEN s.federation_edition IS NULL THEN 0 ELSE 1-federation_read(s.federation_edition, ?) END)
            FROM lineage l LEFT JOIN entries e ON e.id=l.id LEFT JOIN entry_state s ON s.entry_id=e.id
        """, (entry_id, None if include_decision_basis else '', viewer, viewer, viewer)).fetchone()
        revoked_result = (honor_revocation or row[5]) and row[6]
        visible = row[0] <= 5000 and row[1] == 0 and row[2] == 0 and row[4] < 2 and not revoked_result and not row[7]
        private = row[3] > 0 or row[4] == 1
        return visible, private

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
            self.connection.execute('UPDATE entry_rows SET offset=offset+? WHERE position>?',
                                    (delta, previous_row['position']))
            self.connection.execute('DELETE FROM entry_rows WHERE id=?', (record['entry_id'],))
            self.connection.execute('DELETE FROM entry_search WHERE rowid=?', (previous_row['position'],))
            self.connection.execute('DELETE FROM local_changes WHERE entry_id=?', (record['entry_id'],))
            self.connection.execute('DELETE FROM refs WHERE child=?', (record['entry_id'],))
            self.connection.execute('DELETE FROM browser_exposures WHERE child=?', (record['entry_id'],))
            self.connection.execute('DELETE FROM decision_bases WHERE child=?', (record['entry_id'],))
            self.connection.execute('DELETE FROM decision_editions WHERE decision=?', (record['entry_id'],))
            self.connection.execute('DELETE FROM decision_bindings WHERE child=?', (record['entry_id'],))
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

    def read(self, rows, *, include_local_changes=False):
        records = []
        with self.source.open('rb') as source:
            stat = os.fstat(source.fileno())
            signature = (INDEX_VERSION, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if signature != self.signature:
                raise RuntimeError('Knowledge source changed during read; retry with refreshed offsets')
            for row in rows:
                source.seek(row['offset'])
                record = json.loads(source.read(row['length']))
                if record['entry_id'] != row['id']:
                    raise RuntimeError('Knowledge index offset no longer resolves its expected entry')
                if not include_local_changes:
                    record.pop('_local_changes', None)
                records.append(record)
        from opal.distributed.federation_readers import observe_worker_sources
        observe_worker_sources(self, records)
        return records


def _utc_timestamp(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()
