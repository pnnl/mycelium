"""
Session Integration — connects the agent loop to the session lifecycle pipeline.

Provides:
  1. SessionFileWriter: append-only JSONL log per session.
  2. SessionTurn / SessionLifecycle: in-memory turn accumulator, file persistence.
  3. SessionManager: creates and manages SessionLifecycle instances per user,
     dispatches intent_review on session-close events.

Active-session contract:
  - The server owns process-local active-session tracking. The append-only
    session log is the durable record; there is no second active-session file.
  - `start_session` always mints a new session_id. If a prior session is
    active for the same user, it is finalized (session_end event written,
    in-memory state cleared) BEFORE the new one is minted. Any review is
    dispatched asynchronously and never joins the session-start critical path.
  - `record_*_turn` and `log_tool_call` auto-start a session if none is
    active. There is no staleness/timeout — sessions live until the next
    `start_session` cascades them closed or `end_session` is called.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from contextvars import ContextVar
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any

from opal import llm_credentials
from opal.core_utils import server_llm_scope, workspace_llm_scope
from opal.inbox import InboxStore
from opal.intent_review import IntentReviewResult, review_user_intent
from opal.review_scheduler import submit_review, enable_capture
from opal.review_journal import SessionReviewJournal, append_session_event
from opal.session_updates import (
    CursorInput,
    render_session_briefing,
    select_session_update_batch,
)


def _serialized(method):
    """Serialize one public SessionManager operation within its workspace."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._session_lock:
            conversation = kwargs.pop('conversation_id', 'default')
            if not isinstance(conversation, str) or not conversation or len(conversation) > 200:
                raise ValueError('conversation_id must contain 1 to 200 characters')
            token = self._conversation.set(conversation)
            try:
                return method(self, *args, **kwargs)
            finally:
                self._conversation.reset(token)
    return wrapped


# Matches a v4 UUID. Tool executors return JSON whose entry_id values are
# UUIDs; we use this to harvest the set of entry_ids the assistant actually
# saw during the session so intent_review's prompt has the IDs the LLM
# needs to cite when populating derived_from / cross_user_links.
_UUID_REGEX = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)


def _extract_referenced_entry_ids(session_file: Path) -> set[str]:
    """Walk a session JSONL file and return every UUID that appears inside a
    tool_call result string or argument payload. Some matches will be incidental
    UUIDs (task ids, run ids); the caller resolves each against the store and
    silently drops the ones that do not name a real entry.
    """
    if not session_file.exists():
        return set()
    ids: set[str] = set()
    for line in session_file.read_text().splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") != "tool_call":
            continue
        result = event.get("result", "")
        if isinstance(result, str):
            ids.update(_UUID_REGEX.findall(result))
        arguments = event.get("arguments", {})
        if arguments:
            ids.update(_UUID_REGEX.findall(json.dumps(arguments)))
    return ids


def _closed_as_server_work() -> bool:
    """Whether the code closing this session runs as the server's own development or setup work."""
    scope = llm_credentials.current_scope()
    return scope is not None and scope.server_work


def _load_referenced_store_entries(store: Any, ids: set[str], viewer: str | None = None) -> list[dict]:
    """Resolve each id against the store and return the lightweight records
    intent_review's prompt uses. Ids that do not resolve are dropped — they
    are typically run/task ids that pattern-match a UUID but are not store
    entry_ids.
    """
    out: list[dict] = []
    for entry_id in sorted(ids)[:40]:
        try:
            entry = store.get_visible_entry(entry_id, viewer) if viewer is not None else store.get_entry(entry_id)
            if entry is None:
                continue
        except KeyError:
            continue
        content = entry.content if isinstance(entry.content, str) else json.dumps(entry.content)
        out.append({
            "entry_id":     entry.entry_id,
            "source_user":  entry.source_user,
            "entry_type":   entry.entry_type,
            "content_head": content[:1200],
            "capture": (entry.metadata or {}).get("capture", "unknown"),
            "pending_review": bool((entry.metadata or {}).get("pending_review")),
        })
    return out


def _has_user_turn(transcript: list[dict]) -> bool:
    """Return true when a transcript contains user content worth reviewing."""
    for turn in transcript:
        if turn.get("role") != "user":
            continue
        if str(turn.get("content") or "").strip():
            return True
    return False


def _prior_open_statement_tag(entry: Any, metadata: dict) -> str | None:
    """Return the canonical statement tag if this entry belongs in prior-open state.

    Prior-open state feeds the merge / resolution validators in
    intent_review, which key off canonical tag values (`idea` /
    `question`). This function bridges both sources:

      - Explicit-tagged entries: read `metadata.tag` and accept only the
        two canonical tags that participate in merges (`idea`,
        `question`). Other canonical tags (result/note/share) do not
        merge; legacy aliases are rejected silently here so a stale
        fixture cannot smuggle a legacy tag back into the validator.
      - Inferred intents: derive the tag from `entry_type` —
        `hypothesis` → `idea`, `open_question` → `question`. Only after
        the user has cleared `pending_review`.
    """
    raw_tag = metadata.get("tag")
    if isinstance(raw_tag, str):
        tag = raw_tag.lstrip("#").strip().lower()
        if tag in ("idea", "question"):
            return tag

    if metadata.get("capture") != "inferred":
        return None
    if metadata.get("pending_review") is True:
        return None
    entry_type = getattr(entry, "entry_type", None)
    if entry_type == "hypothesis":
        return "idea"
    if entry_type == "open_question":
        return "question"
    return None


# ---------------------------------------------------------------------------
# Session turn + lifecycle (moved from the retired task_search.py)
# ---------------------------------------------------------------------------

@dataclass
class SessionTurn:
    """One turn in a session log."""
    role: str                            # "user" or "assistant"
    content: str
    tool_calls: list[dict] = field(default_factory=list)
    surfaced_delivery_ids: list[str] = field(default_factory=list)
    event_id: str | None = None


class SessionLifecycle:
    """In-memory turn accumulator for one active session.

    Persists each turn through the SessionFileWriter and writes a
    session_end event on finalize. The post-session LLM pipeline lives
    in opal.intent_review.review_user_intent and is dispatched from
    SessionManager — not here.
    """

    def __init__(
        self,
        knowledge_store: Any,
        user_id: str,
        file_writer: Any = None,
    ):
        self._store = knowledge_store
        self._user_id = user_id
        self._turns: list[SessionTurn] = []
        self._turn_count = 0
        self._closed = False
        self._file_writer = file_writer
        self._referenced_entry_ids: set[str] = set()

    def record_turn(self, turn: SessionTurn) -> None:
        if self._closed:
            raise ValueError(
                f"Session for user '{self._user_id}' is already closed. "
                f"Cannot record turn: {turn.content[:100]}"
            )
        if self._file_writer is not None:
            self._file_writer.write_turn(self._turn_count, turn)
        self._turn_count += 1
        from dataclasses import replace
        self._turns.append(replace(turn, content=turn.content[-32000:]))
        self._turns = self._turns[-64:]

    def add_referenced_entry_ids(self, entry_ids: list[str]) -> None:
        """Remember store entries surfaced outside normal tool-call results."""
        self._referenced_entry_ids.update(eid for eid in entry_ids if eid)

    def finalize(self) -> None:
        """Write the session_end event and mark closed. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._file_writer is not None:
            self._file_writer.write_session_end(
                summary_entry_id="", turn_count=self._turn_count,
            )

    @property
    def turn_count(self) -> int:
        return self._turn_count

    @property
    def is_closed(self) -> bool:
        return self._closed

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Session file persistence
# ---------------------------------------------------------------------------

class SessionFileWriter:
    """Append-only JSONL writer for raw session turns.

    Each session produces one file: {sessions_dir}/{user_id}/{session_id}.jsonl
    Lines are flushed immediately for crash safety.
    """

    def __init__(
        self,
        sessions_dir: Path,
        user_id: str,
        *,
        delivery_pull_requested: bool = False,
        conversation_id: str = 'default',
    ):
        # Microsecond precision: cascade-close + immediate new start can fall in
        # the same wall-clock second. Without it, both sessions collide on one file.
        now = datetime.now(timezone.utc)
        self._started_at = now.isoformat()
        self._session_id = now.strftime("%Y-%m-%dT%H_%M_%S.%fZ")
        user_dir = sessions_dir / user_id
        user_dir.mkdir(parents=True, exist_ok=True)
        self._path = user_dir / f"{self._session_id}.jsonl"
        self._write_event({
            "event": "session_start",
            "user_id": user_id,
            "session_id": self._session_id,
            "timestamp": self._started_at,
            "delivery_pull_requested": delivery_pull_requested,
            "conversation_id": conversation_id,
            "capture_coverage": "recorded_events_only",
        })

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def path(self) -> str:
        return str(self._path)

    @property
    def started_at(self) -> str:
        return self._started_at

    def write_turn(self, index: int, turn: SessionTurn) -> None:
        self._write_event({
            "event": "turn",
            "index": index,
            "role": turn.role,
            "content": turn.content,
            "tool_calls": turn.tool_calls,
            "surfaced_delivery_ids": turn.surfaced_delivery_ids,
            "event_id": turn.event_id,
        })

    def write_tool_call(
        self,
        tool_name: str,
        arguments: dict,
        result: str,
        duration_ms: int,
        error: str | None = None,
    ) -> None:
        """Append a tool invocation to the session file.

        Result is stored in full (no truncation) — the whole point of the
        unified log is to capture every computational step of the session
        so session_view can reconstruct the conversation faithfully.
        """
        self._write_event({
            "event": "tool_call",
            "tool_name": tool_name,
            "arguments": arguments,
            "result": result,
            "duration_ms": duration_ms,
            "error": error,
        })

    def write_session_end(self, summary_entry_id: str, turn_count: int) -> None:
        self._write_event({
            "event": "session_end",
            "summary_entry_id": summary_entry_id,
            "turn_count": turn_count,
        })

    def write_session_idle(self) -> None:
        """Persist an idle boundary without closing the session."""
        self._write_event({"event": "session_idle"})

    def write_delivery_pull(self, cursor: dict[str, dict[str, str]]) -> None:
        """Persist the bounded availability frontier consumed by this session."""
        self._write_event({"event": "delivery_pull", "cursor": cursor})

    def _write_event(self, event: dict) -> None:
        append_session_event(self._path, event)


# ---------------------------------------------------------------------------
# Session manager
# ---------------------------------------------------------------------------

def _combine_prepared_updates(
    user_id: str,
    store_updates: list,
    inbox_items: tuple,
) -> str:
    """Render one primary item and compactly acknowledge every other surfaced item."""
    parts = []
    if store_updates:
        primary = render_session_briefing(user_id, store_updates[:1]).message
        parts.append(_without_welcome(primary))
        secondary = [
            _compact_secondary(
                _without_welcome(render_session_briefing(user_id, [update]).message)
            )
            for update in store_updates[1:]
        ]
        for item in inbox_items:
            secondary.append(item.secondary_summary)
            if item.alternative_summary:
                secondary.append(item.alternative_summary)
    elif inbox_items:
        parts.append(inbox_items[0].message)
        secondary = []
        if inbox_items[0].alternative_summary:
            secondary.append(inbox_items[0].alternative_summary)
        for item in inbox_items[1:]:
            secondary.append(item.secondary_summary)
            if item.alternative_summary:
                secondary.append(item.alternative_summary)
    else:
        secondary = []
    if secondary:
        parts.append("Other potentially relevant updates: " + "; ".join(secondary))
    if not parts:
        return "Welcome back. Nothing new is ready for you."
    return "Welcome back. " + " ".join(parts)


def _without_welcome(message: str) -> str:
    prefix = "Welcome back. "
    return message[len(prefix):] if message.startswith(prefix) else message


def _compact_secondary(message: str) -> str:
    normalized = " ".join(message.split())
    first_sentence = normalized.split(". ", 1)[0].rstrip(".")
    return first_sentence[:240] + "."


class SessionManager:
    """Creates and manages session lifecycle instances per user.

    See module docstring for the active-session contract. Constructor takes
    only what's needed for that contract — no bye_patterns, no timeout.
    """

    def __init__(
        self,
        knowledge_store: Any,
        tool_executors: dict[str, Any],
        tool_definitions: list[dict],
        sessions_dir: Path,
        project_config: Any = None,
        schema_dir: Path | None = None,
        *,
        workspace_id: str | None = None,
        workspace_root: Path | None = None,
    ):
        self._store = knowledge_store
        self._project_config = project_config
        self._schema_dir = schema_dir
        self._sessions_dir = sessions_dir
        self._workspace_root = Path(workspace_root or sessions_dir.parent)
        self._workspace_id = workspace_id
        self._inbox = InboxStore(self._workspace_root, sessions_dir)
        self._session_lock = threading.RLock()
        self._conversation = ContextVar(f"conversation_{id(self)}", default="default")

        self._active_sessions: dict[str, SessionLifecycle] = {}
        self._last_session_pull: dict[str, CursorInput] = {}

        # Lazy. Created on first async-review dispatch.
        self._review_executor: ThreadPoolExecutor | None = None
        self._review_futures: list[Future] = []
        self._review_journals = {}
        self._review_inflight = {}
        self._review_errors = []
        self._review_scan = None

    def _session_key(self, user_id):
        conversation = self._conversation.get()
        return user_id if conversation == 'default' else (user_id, conversation)

    @_serialized
    def start_session(self, user_id: str, *, conversation_id: str = 'default') -> str:
        """Open and persist a session, then render prepared updates deterministically."""
        return self._open_session(user_id, pull_updates=True)

    def _open_session(self, user_id: str, *, pull_updates: bool) -> str:
        """Mint one session, optionally performing the explicit delivery pull."""
        if self._session_key(user_id) in self._active_sessions:
            self._cascade_finalize(user_id)

        last_cursor = self._last_session_pull.get(user_id)
        if pull_updates and not last_cursor:
            last_cursor = self._recover_last_session_pull(user_id)

        file_writer = SessionFileWriter(
            self._sessions_dir,
            user_id,
            delivery_pull_requested=pull_updates,
            conversation_id=self._conversation.get(),
        )
        lifecycle = SessionLifecycle(
            knowledge_store=self._store,
            user_id=user_id,
            file_writer=file_writer,
        )
        self._active_sessions[self._session_key(user_id)] = lifecycle
        if not pull_updates:
            return ""

        snapshot = self._store.read_entries(viewer=user_id)
        batch = select_session_update_batch(
            snapshot,
            user_id,
            last_cursor,
            through=file_writer.started_at,
        )
        updates = list(batch.updates)
        briefing = render_session_briefing(user_id, updates)
        inbox_items = self._inbox.unread(
            user_id,
            limit=3,
        )
        message = _combine_prepared_updates(
            user_id,
            updates,
            inbox_items,
        )
        if updates or inbox_items:
            lifecycle.record_turn(SessionTurn(
                role="assistant",
                content=message,
                surfaced_delivery_ids=[item.delivery_id for item in inbox_items],
            ))
            referenced_ids = list(briefing.entry_ids)
            referenced_ids.extend(item.source_entry_id for item in inbox_items)
            lifecycle.add_referenced_entry_ids(referenced_ids)
        file_writer.write_delivery_pull(batch.next_cursor)
        self._last_session_pull[user_id] = batch.next_cursor
        return message

    def _cascade_finalize(self, user_id: str) -> None:
        """Close the user's prior active session: write session_end event,
        clear in-memory state, and dispatch intent review asynchronously.
        """
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        if lifecycle is None:
            return
        session_id = lifecycle._file_writer.session_id if lifecycle._file_writer else None
        transcript_snapshot = [
            {"role": t.role, "content": t.content}
            for t in lifecycle._turns
        ]
        lifecycle.finalize()
        del self._active_sessions[self._session_key(user_id)]
        if session_id and _has_user_turn(transcript_snapshot):
            self._dispatch_async_review(
                user_id,
                session_id,
                transcript_snapshot,
                set(lifecycle._referenced_entry_ids),
            )

    # ------------------------------------------------------------------
    # User-idle signal — thread stays open, intent review runs in background
    # ------------------------------------------------------------------

    @_serialized
    def mark_idle(self, user_id: str, *, conversation_id: str = 'default') -> None:
        """Mark the user's active session idle. Triggers intent review in a
        background thread. Does NOT close the session — turns can still be
        recorded; the next record_*_turn flips state back to 'active'.

        Idempotent. No-op if no active session.
        """
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        if lifecycle is None:
            return
        session_id = lifecycle._file_writer.session_id if lifecycle._file_writer else None
        transcript_snapshot = [
            {"role": t.role, "content": t.content}
            for t in lifecycle._turns
        ]
        if lifecycle._file_writer is not None:
            lifecycle._file_writer.write_session_idle()
        if session_id and _has_user_turn(transcript_snapshot):
            self._dispatch_async_review(
                user_id,
                session_id,
                transcript_snapshot,
                set(lifecycle._referenced_entry_ids),
            )

    # ------------------------------------------------------------------
    # Async intent review
    # ------------------------------------------------------------------

    def _dispatch_async_review(
        self,
        user_id: str,
        session_id: str,
        transcript: list[dict],
        referenced_entry_ids: set[str] | None = None,
    ) -> Future:
        """Submit review_user_intent to a background thread. Returns the
        Future so callers (e.g. tests) can wait on it; production code
        ignores the return value and lets the callback log results."""
        with self._session_lock:
            key = (user_id, session_id)
            if key in self._review_inflight:
                return self._review_inflight[key]
            if self._review_inflight:
                return None
            submit = self._review_executor.submit if self._review_executor else submit_review
            future = submit(self._run_intent_review, user_id, session_id,
                            transcript, referenced_entry_ids or set(), _closed_as_server_work())
            if future is None:
                return None
            self._review_inflight[key] = future
            self._review_futures.append(future)
            future.add_done_callback(lambda done: self._review_finished(key, done))
            return future

    def _review_finished(self, key, future):
        with self._session_lock:
            self._review_inflight.pop(key, None)
            if future in self._review_futures:
                self._review_futures.remove(future)
            error = future.exception()
            if error is not None:
                self._review_errors.append(error)
                self._review_errors = self._review_errors[-16:]
                journal = self._review_journals.get(key)
                if journal is not None and journal.path.exists():
                    journal.append(dict(event='review_failed', schema_version=1,
                                        error_type=type(error).__name__))
                log.error('Intent review failed for %s/%s: %s', *key, error)

    def enable_automatic_review(self):
        """Opt an owned client into bounded quiet-period scheduling."""
        enable_capture(self)

    def schedule_recorded_reviews(self, *, now=None) -> int:
        """Scan at most 64 session paths and dispatch at most one due interval."""
        now = now or datetime.now(timezone.utc)
        with self._session_lock:
            if self._review_inflight:
                return 0
            if self._review_scan is None:
                self._review_scan = iter(self._sessions_dir.glob('*/*.jsonl'))
            for _ in range(64):
                path = next(self._review_scan, None)
                if path is None:
                    self._review_scan = None
                    break
                key = (path.parent.name, path.stem)
                journal = self._review_journals.get(key)
                if journal is None:
                    journal = SessionReviewJournal(path)
                    if len(self._review_journals) >= 128:
                        self._review_journals.pop(next(iter(self._review_journals)))
                    self._review_journals[key] = journal
                journal.refresh()
                if journal.failures >= 3:
                    continue
                if journal.last_failure:
                    elapsed = (now - datetime.fromisoformat(journal.last_failure)).total_seconds()
                    if elapsed < 60 * (2 ** (journal.failures - 1)):
                        continue
                if journal.last_activity is None:
                    continue
                quiet = (now - datetime.fromisoformat(journal.last_activity)).total_seconds() >= 60
                sizeable = journal.user_turns - journal.covered_turns >= 12
                if not (quiet or sizeable or journal.pending):
                    continue
                # No request means no recorded interval remains; do not call a model.
                request = journal.next_interval(user_id=key[0], session_id=key[1])
                if request is None:
                    continue
                future = self._dispatch_async_review(*key, request['transcript'], set(request['references']))
                return int(future is not None)
            return 0

    def _run_intent_review(
        self,
        user_id: str,
        session_id: str,
        transcript: list[dict],
        referenced_entry_ids: set[str],
        server_work: bool = False,
    ) -> None:
        """Worker-thread body. Loads prior open Statements from the store
        and calls review_user_intent. Side effects land in the store.
        server_work bills the review to the server's credential, because the
        session was closed by development or setup work (ADR-022)."""
        key = (user_id, session_id)
        journal = self._review_journals.setdefault(key, SessionReviewJournal(
            self._sessions_dir / user_id / f"{session_id}.jsonl"))
        request = journal.next_interval(user_id=user_id, session_id=session_id)
        if request is None and journal.path.exists():
            return
        if request is not None:
            transcript = request['transcript']
            referenced_entry_ids = set(request['references'])
            if not transcript:
                from dataclasses import asdict
                journal.complete(asdict(IntentReviewResult()))
                return
        prior = self._load_prior_open_statements(user_id)[-30:]
        referenced_entries = _load_referenced_store_entries(
            self._store, referenced_entry_ids, viewer=user_id)
        # Review runs on a pool thread, so it binds the session's credential itself.
        if server_work:
            llm_scope = server_llm_scope(self._workspace_id)
        else:
            llm_scope = workspace_llm_scope(self._workspace_id, self._project_config)
        with llm_scope:
            result = review_user_intent(
                transcript=transcript,
                prior_open_statements=prior,
                user_id=user_id,
                session_id=session_id,
                knowledge_store=self._store,
                project_config=self._project_config,
                schema_dir=str(self._schema_dir) if self._schema_dir else None,
                referenced_entries=referenced_entries,
                journal=journal if request is not None else None,
                overlap=request.get('overlap', []) if request else [],
            )
        log.info(
            "Intent review for %s/%s: %d new, %d resolved, %d implicit, "
            "%d scopes, %d cross_user_links",
            user_id, session_id,
            len(result.new_statement_ids),
            len(result.resolved_statement_ids),
            len(result.implicit_intent_ids),
            len(result.task_scope_ids),
            len(result.cross_user_link_ids),
        )

    def _load_prior_open_statements(self, user_id: str) -> list[dict]:
        """Read this user's outstanding hypotheses/issues from the store.

        Open := explicit tag is hypothesis/issue OR a reviewed inferred
        candidate has the equivalent entry_type, source_user matches, not
        stale, no resolved_by_session_id metadata yet.
        """
        out = []
        for entry_type in ("hypothesis", "open_question"):
            for e in self._store.read_entries(entry_type=entry_type, user=user_id, viewer=user_id):
                if getattr(e, "source_user", None) != user_id:
                    continue
                if getattr(e, "stale", False):
                    continue
                meta = getattr(e, "metadata", None) or {}
                if meta.get("resolved_by_session_id"):
                    continue
                tag = _prior_open_statement_tag(e, meta)
                if tag is None:
                    continue
                out.append({
                    "entry_id": e.entry_id,
                    "tag":      tag,
                    "content":  e.content,
                })
        return out

    @staticmethod
    def _review_done_callback(future: Future) -> None:
        """Runs in the worker thread after _run_intent_review returns. Logs
        any exception loudly so background failures aren't silent."""
        exc = future.exception()
        if exc is not None:
            log.exception("Intent review failed", exc_info=exc)

    def wait_for_reviews(self, *, raise_errors: bool = False) -> None:
        """Block until all dispatched intent-review jobs complete. Test/eval
        helper. After the wait, the executor is reset so subsequent dispatches
        get a fresh pool. When raise_errors=True, re-raises the first worker
        exception after every dispatched job has finished."""
        from concurrent.futures import wait
        futures = list(self._review_futures)
        wait(futures)
        if self._review_executor is not None:
            self._review_executor.shutdown(wait=True)
            self._review_executor = None
        errors = list(self._review_errors)
        self._review_errors.clear()
        if raise_errors and errors:
            raise errors[0]
        if raise_errors:
            for future in futures:
                future.result()

    def _recover_last_session_pull(self, user_id: str) -> CursorInput:
        """Recover the newest completed delivery pull from existing session logs."""
        user_dir = self._sessions_dir / user_id
        if not user_dir.is_dir():
            return None
        session_files = sorted(user_dir.glob("*.jsonl"))
        for session_file in reversed(session_files):
            cursor, legacy_timestamp = self._delivery_cursor_from_session(session_file)
            if cursor is not None:
                self._last_session_pull[user_id] = cursor
                return cursor
            if legacy_timestamp is not None:
                self._last_session_pull[user_id] = legacy_timestamp
                return legacy_timestamp
        return None

    @staticmethod
    def _delivery_cursor_from_session(
        session_file: Path,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Read a new cursor event or a pre-cursor-contract start timestamp."""
        try:
            events = [json.loads(line) for line in session_file.read_text().splitlines() if line]
        except (OSError, json.JSONDecodeError):
            return None, None
        for event in reversed(events):
            if event.get("event") != "delivery_pull":
                continue
            cursor = event.get("cursor")
            return (cursor if isinstance(cursor, dict) else None), None
        if not events or events[0].get("event") != "session_start":
            return None, None
        if "delivery_pull_requested" in events[0]:
            return None, None
        timestamp = events[0].get("timestamp")
        legacy = timestamp if isinstance(timestamp, str) and timestamp else None
        return None, legacy

    @_serialized
    def record_context_packet(self, user_id: str, packet: dict, *, phase: str,
                              conversation_id: str = 'default') -> None:
        """Persist bounded owned-client retrieval and declared-use traces in the session log."""
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        if lifecycle is None or lifecycle._file_writer is None:
            raise ValueError('Context logging requires an active recorded conversation')
        lifecycle._file_writer._write_event(dict(event='context_packet', phase=phase, packet=packet))

    @_serialized
    def record_host_turn(self, user_id: str, role: str, content: str, *,
                         event_id: str, conversation_id: str = 'default', tool_calls=None) -> dict:
        """Ingest a host event idempotently within a user's client conversation."""
        if role not in ('user', 'assistant'):
            raise ValueError('role must be user or assistant')
        if not event_id or len(event_id) > 200:
            raise ValueError('event_id must contain 1 to 200 characters')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', user_id) or user_id in ('.', '..'):
            raise ValueError('Invalid user_id')
        key = self._session_key(user_id)
        from opal.host_event_index import event_digest, find_host_event
        seen = find_host_event(self._sessions_dir / user_id, self._conversation.get(), event_id)
        digest = event_digest(role, content, tool_calls)
        if seen is not None:
            if seen != digest:
                raise ValueError('Host event identity reused with different content')
            return dict(recorded=False, duplicate=True, capture_coverage='recorded_events_only')
        lifecycle = self._active_sessions.get(key)
        if lifecycle is None:
            self._open_session(user_id, pull_updates=False)
            lifecycle = self._active_sessions[key]
        lifecycle.record_turn(SessionTurn(role=role, content=content, event_id=event_id,
                                         tool_calls=tool_calls or []))
        return dict(recorded=True, duplicate=False, session_id=lifecycle._file_writer.session_id,
                    capture_coverage='recorded_events_only')

    @_serialized
    def record_user_turn(self, user_id: str, content: str, *, conversation_id: str = 'default') -> None:
        """Record a user message. Auto-starts a session if none is active."""
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        if lifecycle is None:
            self._open_session(user_id, pull_updates=False)
            lifecycle = self._active_sessions[self._session_key(user_id)]
        lifecycle.record_turn(SessionTurn(role="user", content=content))

    @_serialized
    def record_assistant_turn(
        self,
        user_id: str,
        content: str,
        tool_calls: list[dict] | None = None,
        surfaced_delivery_ids: list[str] | None = None,
        *, conversation_id: str = 'default',
    ) -> None:
        """Record an assistant turn. Auto-starts a session if none is active."""
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        if lifecycle is None:
            self._open_session(user_id, pull_updates=False)
            lifecycle = self._active_sessions[self._session_key(user_id)]
        lifecycle.record_turn(SessionTurn(
            role="assistant",
            content=content,
            tool_calls=tool_calls or [],
            surfaced_delivery_ids=surfaced_delivery_ids or [],
        ))

    @_serialized
    def end_session(self, user_id: str, *, conversation_id: str = 'default') -> bool:
        """Explicitly end a session. Triggers intent review asynchronously;
        returns whether a review was dispatched. Results land in the knowledge
        store when the worker thread finishes."""
        return self._end_session(user_id)

    @_serialized
    def has_active_session(self, user_id: str, *, conversation_id: str = 'default') -> bool:
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        return lifecycle is not None and not lifecycle.is_closed

    @_serialized
    def active_session_id(self, user_id: str, *, conversation_id: str = 'default') -> str | None:
        """Return the session_id for the user's active session, or None."""
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        if lifecycle is None or lifecycle.is_closed:
            return None
        fw = lifecycle._file_writer
        return fw.session_id if fw is not None else None

    @_serialized
    def log_tool_call(
        self,
        user_id: str,
        tool_name: str,
        arguments: dict,
        result: str,
        duration_ms: int,
        error: str | None = None,
        *, conversation_id: str = 'default',
    ) -> None:
        """Route a tool invocation to the user's active session file.

        Auto-starts a session if none is active. Orphan fallback retained
        only for the case where sessions_dir is not configured (test/dev).
        """
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        if lifecycle is None:
            self._open_session(user_id, pull_updates=False)
            lifecycle = self._active_sessions[self._session_key(user_id)]
        lifecycle._file_writer.write_tool_call(tool_name, arguments, result, duration_ms, error)

    def _end_session(self, user_id: str) -> bool:
        """Explicit close. Finalizes the session (lightweight) and dispatches
        intent review asynchronously. Returns immediately — results land in
        the knowledge store when the worker thread finishes."""
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        if lifecycle is None or lifecycle.is_closed:
            return False

        session_id = lifecycle._file_writer.session_id if lifecycle._file_writer else None
        transcript_snapshot = [
            {"role": t.role, "content": t.content}
            for t in lifecycle._turns
        ]
        lifecycle.finalize()
        del self._active_sessions[self._session_key(user_id)]
        if session_id and _has_user_turn(transcript_snapshot):
            self._dispatch_async_review(
                user_id,
                session_id,
                transcript_snapshot,
                set(lifecycle._referenced_entry_ids),
            )
            return True
        return False
