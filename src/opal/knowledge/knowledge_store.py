"""Own attributable, replayable knowledge publication for one workspace.

JSONL preserves entry identity and content. A disposable offset index accelerates
reads. Each primary write also preserves its local transition receipt, and appends
are fsynced before the index advances. Narrow metadata corrections
still atomically replace the authoritative file and invalidate cached offsets.
Start with KnowledgeStore.write_entry, publish, atomic_publication, get_entries and read_page.
revised_text and current_plan read the wording and plan an author's merge stored
in a record's metadata, so readers show a revised record in its new wording.
person_notes reads the #note records a person wrote, the notes routing and Germinate's roster
honor.

One process owns writes to a workspace, enforced by an operating-system lease.
Independent instances in that process share a lock. Truncated tails require the
explicit recover_truncated_tail operation; interior corruption is never skipped.
"""

import json
import os
import tempfile
import uuid
import hashlib
import shutil
from contextlib import ExitStack, contextmanager
from itertools import islice

from opal.knowledge.authoritative_changes import disclosure_intact, journal_record
from opal.knowledge.knowledge_index import KnowledgeIndex
from opal.knowledge.knowledge_append import clear_intent, finish_pending_append, has_pending_append, prepare_append
from opal.knowledge.tag_taxonomy import TAG_ENTRY_TYPE
from opal.workspace_writer import writer_for
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

VALID_ENTRY_TYPES = {
    "dataset", "observation", "interpretation", "hypothesis",
    "finding", "open_question", "recommendation", "task", "decision",
    "objective", "communication_strategy",
    "background_task", "relationship", "experiment_proposal",
    # Scientific model: a named topic whose first content line is its name.
    "concept",
    # Pollinate: the user-facing unit. Lens + ProjectionResult stay
    # in the discovery sidecar (derived/regenerable); Threads live in the
    # store so greeter/retriever read from one source.
    "thread",
}

# Federation-prep: access scope on every entry. Default "workspace" preserves
# pre-federation behavior (any user in the workspace can read). Stricter or
# broader scopes are opt-in by the writer.
VALID_SHARE_SCOPES = {"private", "workspace", "org", "federation", "public"}
DEFAULT_SHARE_SCOPE = "workspace"
DEFAULT_HUB_ID = "local"

# Content never changes, so a session review's merge stores an author's new
# wording for their own hypothesis or open question in metadata.
_REVISED_TEXT_KEY = {"hypothesis": "statement", "open_question": "need"}
# The plan is written when the record is created and replaced by a merge.
_PLAN_KEY = {"hypothesis": "tests", "open_question": "success"}
# A person's notes as person_notes returns them.
MAX_NOTES = 6
MAX_NOTE_CHARS = 300


def revised_text(entry_type: str, metadata: Optional[Dict[str, Any]]) -> str:
    """Return the wording an author's merge set on this record, or "" when there is none."""
    return _non_empty_string(metadata, _REVISED_TEXT_KEY.get(entry_type))


def current_plan(entry_type: str, metadata: Optional[Dict[str, Any]]) -> str:
    """Return the author's current test plan or success criterion, original or revised, or "" when there is none."""
    return _non_empty_string(metadata, _PLAN_KEY.get(entry_type))


def _non_empty_string(metadata: Optional[Dict[str, Any]], key: Optional[str]) -> str:
    """A whitespace-only value counts as empty, so it never replaces a record's text."""
    if key is None or not metadata:
        return ""
    value = metadata.get(key)
    if isinstance(value, str) and value.strip():
        return value
    return ""


class Entry:
    def __init__(
        self,
        entry_type: str,
        content: str,
        source_user: str,
        derived_from: List[str],
        entry_id: str,
        timestamp: str,
        metadata: Dict[str, Any],
        stale: bool = False,
        stale_reason: Optional[str] = None,
        share_scope: str = DEFAULT_SHARE_SCOPE,
        source_hub: str = DEFAULT_HUB_ID,
    ):
        self.entry_type = entry_type
        self.content = content
        self.source_user = source_user
        self.derived_from = derived_from
        self.entry_id = entry_id
        self.timestamp = timestamp
        self.metadata = metadata
        self.stale = stale
        self.stale_reason = stale_reason
        # share_scope and source_hub are first-class fields, not metadata.
        # share_scope governs cross-user visibility (and later cross-org).
        # source_hub identifies which OPAL hub authored the entry; relevant
        # once entries flow between federated hubs.
        self.share_scope = share_scope
        self.source_hub = source_hub

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "entry_id": self.entry_id,
            "entry_type": self.entry_type,
            "content": self.content,
            "source_user": self.source_user,
            "derived_from": self.derived_from,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "stale": self.stale,
            "share_scope": self.share_scope,
            "source_hub": self.source_hub,
        }
        if self.stale_reason:
            d["stale_reason"] = self.stale_reason
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Entry":
        return cls(
            entry_type=d["entry_type"],
            content=d["content"],
            source_user=d["source_user"],
            derived_from=d.get("derived_from", []),
            entry_id=d["entry_id"],
            timestamp=d["timestamp"],
            metadata=d.get("metadata", {}),
            stale=d.get("stale", False),
            stale_reason=d.get("stale_reason"),
            # Older entries written before share_scope/source_hub existed
            # default to "workspace"/"local" — same effective behavior as today.
            share_scope=d.get("share_scope", DEFAULT_SHARE_SCOPE),
            source_hub=d.get("source_hub", DEFAULT_HUB_ID),
        )

    def __repr__(self) -> str:
        return f"Entry({self.entry_id[:8]}, {self.entry_type}, {self.source_user})"


class KnowledgeStore:
    def __init__(
        self,
        store_path: str,
        hub_id: str = DEFAULT_HUB_ID,
        on_background_task: Callable[[], None] | None = None,
        browser_config: Callable | None = None,
        federation_required: bool = False,
        *,
        workspace_id: str | None = None,
        data_dir: Path | None = None,
    ):
        self.store_path = Path(store_path)
        self.workspace_id = workspace_id
        self.data_dir = data_dir
        self._writer = writer_for(self.store_path)
        self._lock = self._writer.lock
        self._browser_config = browser_config
        self._index = KnowledgeIndex(self.store_path, browser_config, protected_bootstrap=federation_required,
                                     store=self)
        with self._lock:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.store_path.exists():
                self.store_path.touch()
        # hub_id is stamped onto every new entry's source_hub. Plumbed in by
        # WorkspaceContext from project.yaml. Stays "local" until federation.
        self.hub_id = hub_id
        self._on_background_task = on_background_task

    def _claim_writer(self):
        self._writer.claim()
        finish_pending_append(self.store_path, self._index.ensure)

    def recover_pending_append(self):
        """Finish a verified interrupted append before reconciling a stale browser claim."""
        with self._lock:
            self._claim_writer()

    def current_browser_config(self):
        """Resolve the current browser access policy, failing closed if no resolver is bound."""
        if self._browser_config is None:
            raise LookupError("No browser workspace policy")
        return self._browser_config()

    def set_background_task_callback(self, callback: Callable[[], None] | None) -> None:
        """Register the process-local worker wake callback for new queue rows."""
        self._on_background_task = callback

    @contextmanager
    def atomic_publication(self) -> Iterator["KnowledgeStore"]:
        """Append dependent publications together under the writer lease. Use the yielded
        store only inside this block and let exceptions escape to discard the group.
        """
        wake = False

        def remember_work():
            nonlocal wake
            wake = True

        with self._lock:
            self._claim_writer()
            original = self._index._signature()
            with self._publication_copy(remember_work) as staged:
                yield staged
                committed = self._commit_publication(staged, original)
        if committed and wake and self._on_background_task is not None:
            self._on_background_task()

    @contextmanager
    def _publication_copy(self, remember_work):
        """Keep the workspace directory for grant and artifact lookups, with a private index."""
        from opal.distributed.federation_readers import publication_sources

        with ExitStack() as cleanup:
            with tempfile.NamedTemporaryFile(dir=self.store_path.parent, prefix='.mycelium-publication-',
                                             suffix='.tmp', delete=False) as target:
                path = Path(target.name)
                cleanup.callback(path.unlink, missing_ok=True)
                with self.store_path.open('rb') as source:
                    shutil.copyfileobj(source, target)

            staged = KnowledgeStore(str(path), hub_id=self.hub_id, on_background_task=remember_work,
                                    browser_config=self._browser_config,
                                    workspace_id=self.workspace_id, data_dir=self.data_dir,
                                    federation_required=self._index._protected_bootstrap)
            staged._writer = self._writer
            staged._lock = self._lock
            staged._index.path.touch(mode=0o600, exist_ok=False)
            cleanup.callback(staged._index.path.unlink, missing_ok=True)
            try:
                with publication_sources(self._index, staged._index):
                    yield staged
            finally:
                if staged._index.connection is not None:
                    staged._index.connection.close()
                if has_pending_append(path):
                    clear_intent(path)

    def _check_publication_source(self, original):
        if self._index._signature() != original or has_pending_append(self.store_path):
            raise RuntimeError('Knowledge source changed during atomic publication')

    def _commit_publication(self, staged, original):
        self._check_publication_source(original)
        if has_pending_append(staged.store_path):
            raise RuntimeError('Incomplete staged publication')
        staged._index.ensure()
        with self.store_path.open('rb') as source, staged.store_path.open('r+b') as target:
            while chunk := source.read(1024 * 1024):
                if target.read(len(chunk)) != chunk:
                    raise RuntimeError('Atomic publication cannot replace existing records')
            changed = bool(target.read(1))
            if changed:
                os.fsync(target.fileno())
        self._check_publication_source(original)
        if changed:
            os.replace(staged.store_path, self.store_path)
            _sync_directory(self.store_path.parent)
        return changed

    def write_entry(
        self,
        entry_type: str,
        content: str,
        source_user: str,
        derived_from: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        share_scope: str = DEFAULT_SHARE_SCOPE,
        viewer: str | None = None,
    ) -> str:
        if entry_type not in VALID_ENTRY_TYPES:
            raise ValueError(
                f"Invalid entry_type '{entry_type}'. "
                f"Must be one of: {sorted(VALID_ENTRY_TYPES)}"
            )
        if not content or not content.strip():
            raise ValueError("content is required and cannot be empty")
        if not source_user or not source_user.strip():
            raise ValueError("source_user is required and cannot be empty")
        if share_scope not in VALID_SHARE_SCOPES:
            raise ValueError(
                f"Invalid share_scope '{share_scope}'. "
                f"Must be one of: {sorted(VALID_SHARE_SCOPES)}"
            )

        with self._lock:
            self._claim_writer()
            self._index.ensure()
            reported = None
            if entry_type == "finding":
                from opal.knowledge.planning_report import bind_report
                reported, derived_from, metadata = bind_report(self, source_user, derived_from, metadata)
            references = self._publication_references(derived_from, metadata)
            self._validate_lineage(references, viewer or source_user, share_scope)
            if viewer and viewer != source_user:
                self._validate_lineage(references, source_user, share_scope)

            entry_id = str(uuid.uuid4())
            timestamp = datetime.now(timezone.utc).isoformat()
            entry = Entry(
                entry_type=entry_type,
                content=content,
                source_user=source_user,
                derived_from=derived_from or [],
                entry_id=entry_id,
                timestamp=timestamp,
                metadata=metadata or {},
                share_scope=share_scope,
                source_hub=self.hub_id,
            )

            self._append_entry(entry)
            if reported is not None:
                reported.add(entry_id)

        if entry_type == "background_task" and self._on_background_task is not None:
            self._on_background_task()
        return entry_id

    def _validate_lineage(self, references, viewer, share_scope):
        for reference in references:
            visible, private_source = self._index.lineage_access(reference, viewer)
            if not visible:
                raise ValueError('derived_from references non-existent entry or non-visible entry')
            if private_source and share_scope != 'private':
                raise ValueError('Output scope cannot broaden private source scope')

    @staticmethod
    def _publication_references(derived_from, metadata):
        references = list(derived_from or [])
        if isinstance(metadata, dict) and 'federation_input_ids' in metadata:
            inputs = metadata['federation_input_ids']
            if not isinstance(inputs, list) or not all(isinstance(key, str) and key for key in inputs):
                raise ValueError("Expected a list of federation input record IDs")
            references.extend(inputs)
        if isinstance(metadata, dict) and metadata.get("browser_result") is True:
            references.extend(metadata.get("browser_exposure_ids", []))
        state = metadata.get('thread_state') if isinstance(metadata, dict) else None
        if isinstance(state, dict):
            references.extend(state.get('material_evidence_ids') or [])
        return list(dict.fromkeys(references))

    def _append_entry(self, entry: Entry) -> None:
        self._claim_writer()
        self._index.ensure()
        for reference in self._publication_references(entry.derived_from, entry.metadata):
            source = self.get_entry(reference)
            source_metadata = source.metadata if isinstance(source.metadata, dict) else {}
            if source_metadata.get('pending_review'):
                if not isinstance(entry.metadata, dict):
                    entry.metadata = {}
                entry.metadata['pending_review'] = True
        record = journal_record(entry.to_dict(), None, self._index)
        payload = (json.dumps(record) + "\n").encode()
        prepare_append(self.store_path, payload)
        with self.store_path.open("ab") as target:
            offset = target.tell()
            if target.write(payload) != len(payload):
                raise OSError('Incomplete knowledge append')
            target.flush()
            os.fsync(target.fileno())
        clear_intent(self.store_path)
        self._index.appended(record, offset, len(payload))

    def publish(self, operation_id: str, outputs: list[dict], *, source_user: str,
                share_scope: str = DEFAULT_SHARE_SCOPE) -> list[str]:
        """Validate a bounded publication, then replay each stable output once.

        Callers persist the proposed payload before applying it when model retries
        could change its content. A reused output identity with changed content fails.
        """
        if not operation_id or len(outputs) > 100:
            raise ValueError("Publication requires an operation ID and at most 100 outputs")
        with self._lock:
            self._claim_writer()
            prepared = []
            seen = set()
            for output in outputs:
                output_id = str(output["output_id"])
                if output_id in seen:
                    raise ValueError("Duplicate publication output ID")
                seen.add(output_id)
                scope = output.get("share_scope", share_scope)
                references = self._publication_references(output.get('derived_from'), output.get('metadata'))
                self._validate_lineage(references, source_user, scope)
                if output['entry_type'] not in VALID_ENTRY_TYPES or not output['content'].strip():
                    raise ValueError("Invalid publication entry")
                if scope not in VALID_SHARE_SCOPES:
                    raise ValueError("Invalid publication scope")
                entry_id = self.publication_entry_id(operation_id, output_id, source_user=source_user)
                digest = hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()
                metadata = dict(output.get("metadata", {}))
                metadata.update(schema_version=1, publication_operation=operation_id,
                                publication_output=output_id, publication_digest=digest)
                entry = Entry(output['entry_type'], output['content'], source_user,
                              output.get('derived_from', []), entry_id,
                              datetime.now(timezone.utc).isoformat(), metadata,
                              share_scope=scope, source_hub=self.hub_id)
                previous = self._stored_entry(entry_id)
                if previous and previous.metadata.get('publication_digest') != digest:
                    raise ValueError("Publication output identity was reused with changed payload")
                prepared.append((entry, previous))
            for entry, previous in prepared:
                if previous is None:
                    self._append_entry(entry)
            ids = [entry.entry_id for entry, _ in prepared]
        if any(e.entry_type == 'background_task' and old is None for e, old in prepared):
            if self._on_background_task:
                self._on_background_task()
        return ids

    def get_entry(self, entry_id: str) -> Entry:
        """Resolve one authoritative record using a validated offset index."""
        with self._lock:
            rows = self._index.rows('id=?', (entry_id,))
            if not rows:
                raise KeyError(f"Entry '{entry_id}' not found")
            return Entry.from_dict(self._index.read(rows)[0])

    @staticmethod
    def publication_entry_id(operation_id: str, output_id: str, *, source_user: str = 'system') -> str:
        """Return the deterministic entry ID that ``publish`` assigns to one output."""
        identity = json.dumps([operation_id, source_user, output_id])
        return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))

    def get_publication(self, operation_id: str, output_id: str, *, source_user: str = 'system') -> Entry | None:
        """Resolve a known producer output without scanning historical publications."""
        entry_id = self.publication_entry_id(operation_id, output_id, source_user=source_user)
        try:
            return self.get_entry(entry_id)
        except KeyError:
            return None

    def staged_browser_finding(self, task_id: str, viewer: str) -> Entry | None:
        """Resolve a producer's durable row before its queue completion, solely for reconciliation."""
        entry_id = self.publication_entry_id('browser-result:' + task_id, 'finding', source_user=viewer)
        with self._lock:
            return self._stored_entry(entry_id)

    def _stored_entry(self, entry_id):
        self._index.ensure()
        row = self._index.connection.execute('SELECT * FROM entry_rows WHERE id=?', (entry_id,)).fetchone()
        return Entry.from_dict(self._index.read([row])[0]) if row else None

    def get_entries(self, entry_ids: list[str], *, viewer: str) -> list[Entry]:
        """Resolve at most 100 visible IDs, preserving request order without duplicates."""
        if len(entry_ids) > 100:
            raise ValueError("At most 100 IDs per read")
        with self._lock:
            result = []
            for entry_id in dict.fromkeys(entry_ids):
                entry = self.get_visible_entry(entry_id, viewer)
                if entry is not None:
                    result.append(entry)
            return result

    def read_page(self, *, viewer: str, limit: int = 50, cursor: int | None = None,
                  entry_type: str | None = None, user: str | None = None) -> dict:
        """Read a bounded position window, filtering hidden ancestry before reading bodies.

        A filtered window may be empty; continue while next_cursor is present.
        Metadata rewrites preserve positions.
        """
        if not 1 <= limit <= 100:
            raise ValueError("Page limit must be between 1 and 100")
        where = ["position > ?", "(scope != 'private' OR user=?)"]
        params = [cursor or 0, viewer]
        for column, value in [('type', entry_type), ('user', user)]:
            if value is not None:
                where.append(column + '=?')
                params.append(value)
        with self._lock:
            rows = self._index.rows(' AND '.join(where), tuple(params), limit + 1)
            window = rows[:limit]
            selected = [row for row in window if self._index.lineage_access(row['id'], viewer, honor_revocation=True)[0]]
            return dict(entries=self._entries_for_viewer(selected, viewer),
                        next_cursor=window[-1]['position'] if len(rows) > limit else None)

    def _viewer_entry(self, data, viewer):
        entry = Entry.from_dict(data)
        return self._project_viewer_entry(entry, viewer)

    def _project_viewer_entry(self, entry, viewer):
        if entry.entry_type == "decision" and entry.metadata.get("browser_history"):
            from opal.optimization.impact_visibility import project_decision
            return project_decision(self, viewer, entry)
        return entry

    @staticmethod
    def is_visible_to(entry: Entry, viewer: str) -> bool:
        """Return whether an entry is visible to this in-workspace viewer."""
        return entry.share_scope != "private" or entry.source_user == viewer

    def _entries_for_viewer(self, rows, viewer):
        entries = [Entry.from_dict(record) for record in self._index.read(rows)]
        received = [entry for entry in entries if entry.source_user == 'remote_import']
        if received and self._index.has_federation_editions():
            from opal.knowledge.scientific_premises import premise_state
            premises = premise_state(self)
            for entry in received:
                premises.project_edition(entry, viewer or "")
        if viewer is None:
            return entries
        return [self._project_viewer_entry(entry, viewer) for entry in entries]

    def get_visible_entry(self, entry_id: str, viewer: str) -> Optional[Entry]:
        """Resolve visible lineage before returning content; missing and hidden IDs are indistinguishable."""
        with self._lock:
            visible, _ = self._index.lineage_access(entry_id, viewer, honor_revocation=True)
            if not visible:
                return None
            rows = self._index.rows('id=?', (entry_id,))
            entries = self._entries_for_viewer(rows, viewer)
            return entries[0] if entries else None

    def read_entries(
        self,
        user: Optional[str] = None,
        entry_type: Optional[str] = None,
        since: Optional[str] = None,
        related_to: Optional[str] = None,
        viewer: Optional[str] = None,
    ) -> List[Entry]:
        """Read records with current viewer and lineage checks when a viewer is supplied.

        Unscoped callers retain access to local records. Received federation
        editions and their descendants require an eligible public route in a
        shared snapshot.
        """
        where, params = [], []
        for column, value in [('user', user), ('type', entry_type)]:
            if value is not None:
                where.append(column + '=?')
                params.append(value)
        if since:
            where.append('timestamp>=?')
            params.append(since)
        if related_to:
            where.append('id IN (SELECT child FROM refs WHERE parent=?)')
            params.append(related_to)
        if viewer is not None:
            where.append("(scope != 'private' OR user=?)")
            params.append(viewer)
        with self._lock:
            rows = self._index.rows(' AND '.join(where) or '1', tuple(params))
            if viewer is not None:
                visible = []
                for row in rows:
                    if self._index.lineage_access(row["id"], viewer, honor_revocation=True)[0]:
                        visible.append(row)
                rows = visible
            elif self._index.has_federation_editions():
                # An unscoped snapshot can be used in a shared operator prompt.
                rows = [row for row in rows if self._index.federation_permits(row['id'], "")]
            return self._entries_for_viewer(rows, viewer)

    def person_notes(self, user_id: str) -> tuple[str, ...]:
        """The person's own current, shared #note records, the newest six, each cut to 300 characters.

        A note is a record the person tagged `#note` themselves: `metadata.tag` is "note" and
        `metadata.capture` is "explicit", whether the tag_entry tool or a session review wrote it.
        """
        return tuple(record["content"][:MAX_NOTE_CHARS] for record in self.person_note_records(user_id))

    def person_note_records(self, user_id: str) -> list[dict]:
        """Return the exact source records in the same order as the user's rendered notes.

        A note is withheld when it or any record it derives from is revoked or closed to its author.
        """
        with self._lock:
            rows = self._index.rows("user=? AND type=? AND active=1 AND scope!='private'",
                                    (user_id, TAG_ENTRY_TYPE["note"]), newest=True)
            notes = [record for record in self._index.read(rows)
                     if (record.get("metadata") or {}).get("tag") == "note"
                     and record["metadata"].get("capture") == "explicit"]
            # Filter before limiting so a withheld note cannot displace a readable one.
            readable = (note for note in notes
                        if self._index.lineage_access(note["entry_id"], user_id, honor_revocation=True)[0])
            return list(islice(readable, MAX_NOTES))

    def read_entries_by_metadata(
        self,
        key: str,
        value: Any,
        entry_type: Optional[str] = None,
    ) -> List[Entry]:
        """Query entries where metadata[key] == value."""
        results = []
        for entry in self.read_entries(entry_type=entry_type):
            if entry_type and entry.entry_type != entry_type:
                continue
            if entry.metadata.get(key) == value:
                results.append(entry)
        return results

    def flag_stale(self, entry_id: str, reason: str, triggering_entry_id: str) -> None:
        """Mark a superseded entry stale while preserving its identity and content."""
        if not reason or not reason.strip():
            raise ValueError("reason is required for staleness flag")
        with self._lock:
            entry = self._required_entry(entry_id)
            entry.stale = True
            entry.stale_reason = f"{reason} (triggered by {triggering_entry_id})"
            self._replace_entry(entry)

    def update_entry_metadata(self, entry_id: str, key: str, value: Any) -> None:
        """Update one metadata field; raise KeyError for an unknown entry."""
        self.update_entry_metadata_fields(entry_id, {key: value})

    def update_entry_metadata_fields(self, entry_id: str, updates: Dict[str, Any], *, change_context=None) -> None:
        """Apply metadata corrections in one atomic file replacement without parsing unrelated records."""
        if not updates:
            return
        with self._lock:
            entry = self._required_entry(entry_id)
            entry.metadata.update(updates)
            self._replace_entry(entry, change_context=change_context)

    def finalize_entry(self, entry_id: str, updates: dict, *, source_user: str | None = None) -> None:
        """Apply completion metadata and compatible attribution in one replacement."""
        with self._lock:
            entry = self._required_entry(entry_id)
            if source_user is not None:
                if not source_user.strip():
                    raise ValueError('source_user cannot be empty')
                if entry.share_scope == 'private' and entry.source_user != source_user:
                    raise ValueError('Cannot transfer private source scope during finalization')
                entry.source_user = source_user
            entry.metadata.update(updates)
            self._replace_entry(entry)

    def compare_and_update_entry_metadata(self, entry_id: str, expected: Dict[str, tuple[Any, ...]],
                                         updates: Dict[str, Any]) -> bool:
        """Claim a metadata transition under the shared writer lock when current values match."""
        with self._lock:
            entry = self._required_entry(entry_id)
            if any(entry.metadata.get(key) not in allowed for key, allowed in expected.items()):
                return False
            if updates:
                entry.metadata.update(updates)
                self._replace_entry(entry)
            return True

    def update_entry_source_user(self, entry_id: str, new_source_user: str) -> None:
        """Correct compatible attribution without transferring ownership of private material."""
        if not new_source_user or not new_source_user.strip():
            raise ValueError('new_source_user is required and cannot be empty')
        self.finalize_entry(entry_id, {}, source_user=new_source_user)

    def _required_entry(self, entry_id):
        entry = self.get_entry(entry_id)
        if entry is None:
            raise KeyError(f"Entry '{entry_id}' not found")
        return entry

    def _replace_entry(self, entry, *, change_context=None):
        self._claim_writer()
        row = self._index.rows('id=?', (entry.entry_id,))[0]
        previous = self._index.read([row], include_local_changes=True)[0]
        if (not disclosure_intact(previous)
                or entry.metadata.get("planning_exposure_ids") != previous["metadata"].get("planning_exposure_ids")):
            raise ValueError("Planning disclosure dependencies are immutable")
        record = journal_record(entry.to_dict(), previous, self._index, context=change_context)
        encoded = (json.dumps(record) + '\n').encode()
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(mode='wb', dir=self.store_path.parent,
                                             prefix='.' + self.store_path.name, suffix='.tmp', delete=False) as target:
                temporary_path = Path(target.name)
                with self.store_path.open('rb') as source:
                    _copy_prefix(source, target, row['offset'])
                    target.write(encoded)
                    source.seek(row['offset'] + row['length'])
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary_path, self.store_path)
            temporary_path = None
            _sync_directory(self.store_path.parent)
            self._index.replaced(record, row, len(encoded))
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def read_work_queue(self, kind: str, statuses: tuple[str, ...], *, limit: int = 100) -> list[Entry]:
        """Resolve a bounded operational queue page without parsing completed task history."""
        if kind not in ('investigation', 'pollination', 'delivery') or not 1 <= limit <= 100:
            raise ValueError('Invalid queue kind or page limit')
        placeholders = ','.join('?' for _ in statuses)
        with self._lock:
            allowed, grants = self._index.federation_filter('', 'id')
            selection = f'id IN (SELECT entry_id FROM work_queue WHERE kind=? AND status IN ({placeholders}))'
            rows = self._index.rows(f'{selection} AND {allowed}', (kind, *statuses, *grants), limit)
            return [Entry.from_dict(record) for record in self._index.read(rows)]

    def next_investigation(self, *, now: str, permitted=None) -> Entry | None:
        """Select due work fairly, limiting inferred launches to one per user per hour."""
        from datetime import timedelta
        current = datetime.fromisoformat(now.replace('Z', '+00:00'))
        cutoff = (current - timedelta(hours=1)).astimezone(timezone.utc).isoformat()
        where = """id IN (
            SELECT q.entry_id FROM work_queue q
            WHERE q.kind='investigation' AND q.status='pending'
            AND (q.source_mode!='inferred' OR NOT EXISTS (
                SELECT 1 FROM work_queue recent
                WHERE recent.kind='investigation' AND recent.requester=q.requester
                AND recent.source_mode='inferred' AND recent.started_at>=?)))"""
        with self._lock:
            allowed, grants = self._index.federation_filter('', 'id')
            rows = self._index.rows(f'{where} AND {allowed}', (cutoff, *grants), 1 if permitted is None else None)
            for row in rows:
                entry = Entry.from_dict(self._index.read([row])[0])
                if permitted is None or permitted(entry):
                    return entry
            return None

    def change_frontier(self) -> int:
        """Return the latest committed change sequence for a local revisit or authoring snapshot."""
        with self._lock:
            self._index.ensure()
            return self._index.connection.execute("SELECT COALESCE(MAX(sequence),0) FROM local_changes").fetchone()[0]

    def read_changes(self, after: int = 0, limit: int = 100) -> list[dict]:
        """Resume the owning worker's private change stream, completing a verified interrupted append first."""
        if type(after) is not int or after < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Expected a nonnegative sequence and a limit between 1 and 100")
        with self._lock:
            if has_pending_append(self.store_path):
                self._claim_writer()
            self._index.ensure()
            rows = self._index.connection.execute(
                'SELECT event FROM local_changes WHERE sequence>? ORDER BY sequence LIMIT ?', (after, limit))
            return [json.loads(row[0]) for row in rows]

    def has_change_action(self, entry_id: str, operation: str) -> bool:
        """Check a trusted primary-write receipt when recovering an interrupted browser command."""
        with self._lock:
            self._index.ensure()
            row = self._index.connection.execute(
                "SELECT 1 FROM local_changes WHERE entry_id=? AND json_extract(event,'$.action.operation')=? LIMIT 1",
                (entry_id, operation)).fetchone()
            return row is not None

    def exact_finding_replacement(self, old, new):
        """Resolve the authenticated replacement writer's two exact scientific versions."""
        from opal.knowledge.authoritative_changes import effective_version
        with self._lock:
            intent = new.metadata.get("replacement_intent")
            if not isinstance(intent, dict) or old.metadata.get("replaced_by") != new.entry_id or not old.stale:
                return None
            self._index.ensure()
            rows = self._index.connection.execute(
                "SELECT event FROM local_changes WHERE entry_id=? AND json_extract(event,'$.action.operation')=?",
                (old.entry_id, intent.get("operation")))
            for row in rows:
                action = json.loads(row[0]).get("action", {})
                expected = {**intent, "replacement_id":new.entry_id, "replacement_version":effective_version(new)}
                if (action == expected and action.get("kind") == "finding.replace"
                        and action.get("target_id") == old.entry_id
                        and action.get("target_version") == effective_version(old)):
                    return action
            return None

    def current_finding_review(self, entry_id: str) -> dict | None:
        """Return the exact clearance from a review writer until another review or scientific change intervenes."""
        with self._lock:
            self._index.ensure()
            rows = self._index.connection.execute(
                'SELECT event FROM local_changes WHERE entry_id=? ORDER BY sequence DESC', (entry_id,))
            from opal.knowledge.authoritative_changes import latest_exact_review
            return latest_exact_review(json.loads(row[0]) for row in rows)

    def count(self) -> int:
        with self._lock:
            self._index.ensure()
            return self._index.connection.execute('SELECT COUNT(*) FROM entries').fetchone()[0]

    def locked(self):
        """Hold this store's process-local lock across a compound operation."""
        return self._lock

    def _read_all(self):
        with self._lock:
            with open(self.store_path, "r") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                        yield Entry.from_dict(d)
                    except (json.JSONDecodeError, KeyError) as e:
                        raise ValueError(
                            f"Corrupt entry at line {line_num} in {self.store_path}: {e}. "
                            f"Raw line: {line[:200]}"
                        )

    def recover_truncated_tail(self) -> int:
        """Explicitly quarantine an invalid final fragment; reject interior corruption."""
        with self._lock:
            self._claim_writer()
            payload = self.store_path.read_bytes()
            lines = payload.splitlines(keepends=True)
            offset = 0
            for index, line in enumerate(lines):
                if not line.strip():
                    offset += len(line)
                    continue
                try:
                    Entry.from_dict(json.loads(line))
                except (ValueError, KeyError) as exc:
                    if index != len(lines) - 1 or line.endswith(b'\n'):
                        raise ValueError('Interior or complete-record corruption requires operator repair') from exc
                    quarantine = self.store_path.with_suffix('.truncated-tail')
                    with quarantine.open('ab') as backup:
                        backup.write(line)
                        backup.flush()
                        os.fsync(backup.fileno())
                    with self.store_path.open('r+b') as target:
                        target.truncate(offset)
                        target.flush()
                        os.fsync(target.fileno())
                    return len(line)
                offset += len(line)
            if payload and not payload.endswith(b'\n'):
                with self.store_path.open('ab') as target:
                    target.write(b'\n')
                    target.flush()
                    os.fsync(target.fileno())
            return 0

def _copy_prefix(source, target, length):
    remaining = length
    while remaining:
        chunk = source.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise ValueError('Authoritative source changed during replacement')
        target.write(chunk)
        remaining -= len(chunk)


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
