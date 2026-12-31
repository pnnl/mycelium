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
  - A session pulls its prepared updates at the first user turn of each
    sitting: `start_session` pulls as it opens, an auto-started session pulls
    at its first `record_user_turn`, and any session pulls again at a
    `record_user_turn` that comes SITTING_GAP or more after the session's last
    pull or previous `record_user_turn`, whichever came later; each of these
    pulls runs after the turn is recorded. That time is held in memory only: a
    restart leaves no active session, so the next turn auto-starts one.
    `record_host_turn` never pulls and never moves that time, because its
    result goes to a host hook and nobody would see the message.
  - Every time SessionManager writes to a session log comes from its clock.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from contextlib import nullcontext
from contextvars import ContextVar
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from opal.networking import session_direction
from opal.networking.inbox import InboxItem, InboxStore
from opal import llm_credentials
from opal.core_utils import server_llm_scope, workspace_llm_scope
from opal.intent_review import IntentReviewResult, review_user_intent
from opal.knowledge.knowledge_store import current_plan, revised_text
from opal.distributed.federation_readers import review_history_allowed, shared_work
from opal.knowledge.mycelium_model import SYSTEM_WRITER, qualification_index
from opal.review_scheduler import submit_review, enable_capture
from opal.review_journal import SessionReviewJournal, append_session_event
from opal.networking.signal_stage import current_inbox_item
from opal.session_updates import (
    CursorInput,
    PlannedReportHistory,
    RETURNED_RESULT,
    delivery_pull_order,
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
    """Whether the trusted current context belongs to server-owned development or setup work."""
    scope = llm_credentials.current_scope()
    return scope is not None and scope.server_work


def _load_referenced_store_entries(store: Any, ids: set[str], viewer: str | None = None, *, capture=None) -> list[dict]:
    """Resolve each id against the store and return the lightweight records
    intent_review's prompt uses. Ids that do not resolve are dropped — they
    are typically run/task ids that pattern-match a UUID but are not store
    entry_ids. content_head is cut from the author's revised wording when a
    merge set one, and from content otherwise. A record that later evidence
    challenges or refines carries qualified=True; links are those the viewer
    may see, or only shared ones when no viewer is given.
    """
    qualified_ids = qualification_index(store, viewer if viewer is not None else SYSTEM_WRITER)
    out: list[dict] = []
    for entry_id in sorted(ids)[:40]:
        try:
            entry = store.get_visible_entry(entry_id, viewer) if viewer is not None else store.get_entry(entry_id)
            if entry is None:
                continue
        except KeyError:
            continue
        content = entry.content if isinstance(entry.content, str) else json.dumps(entry.content)
        content = revised_text(entry.entry_type, entry.metadata) or content
        record = {
            "entry_id":     entry.entry_id,
            "source_user":  entry.source_user,
            "entry_type":   entry.entry_type,
            "content_head": content[:1200],
            "capture": (entry.metadata or {}).get("capture", "unknown"),
            "pending_review": bool((entry.metadata or {}).get("pending_review")),
        }
        if entry.entry_id in qualified_ids:
            record["qualified"] = True
        from opal.knowledge.scientific_premises import premise_state
        premise = premise_state(store).qualification(entry_id, viewer or SYSTEM_WRITER)
        if premise:
            record["basis_changed"] = True
        if capture is not None:
            from opal.distributed.session_release_basis import snapshot_receipt
            from opal.knowledge.browser_basis import canonical
            records = {entry.entry_id: entry}
            for reason in premise.get("reasons", ()):
                for field in ("source_id", "relationship_id", "correcting_record_id"):
                    if field in reason:
                        key = reason[field]
                        records[key] = store.get_entry(key)
            for link in qualified_ids.get(entry.entry_id, ()):
                for key in (link['source_id'], link['relationship_id']):
                    records[key] = store.get_entry(key)
            capture.append(snapshot_receipt(store, viewer, records, canonical(record), unknown=bool(premise)))
        out.append(record)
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
    release_exposure: dict | None = None
    authenticated_member: dict | None = None
    surfaced_record_ids: list[str] = field(default_factory=list)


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
        *,
        clock: Callable[[], datetime],
    ):
        self._store = knowledge_store
        self._user_id = user_id
        self._turns: list[SessionTurn] = []
        self._turn_count = 0
        self._closed = False
        self._file_writer = file_writer
        self._clock = clock
        self._referenced_entry_ids: set[str] = set()
        self._has_pulled = False
        self._present_at: datetime | None = None

    def record_turn(self, turn: SessionTurn) -> datetime:
        """Record one turn and return the time it was recorded at, which its log event carries."""
        if self._closed:
            raise ValueError(
                f"Session for user '{self._user_id}' is already closed. "
                f"Cannot record turn: {turn.content[:100]}"
            )
        recorded_at = self._clock()
        if self._file_writer is not None:
            self._file_writer.write_turn(self._turn_count, turn, timestamp=recorded_at.isoformat())
        self._turn_count += 1
        from dataclasses import replace
        self._turns.append(replace(turn, content=turn.content[-32000:]))
        self._turns = self._turns[-64:]
        return recorded_at

    @property
    def present_at(self) -> datetime | None:
        """The session's last pull or last user turn recorded through record_user_turn, whichever came later."""
        return self._present_at

    def mark_present(self, at: datetime) -> None:
        self._present_at = at

    def mark_pulled(self, through: datetime) -> None:
        self._has_pulled = True
        self._present_at = through

    @property
    def has_pulled(self) -> bool:
        return self._has_pulled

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
        clock: Callable[[], datetime],
        delivery_pull_requested: bool = False,
        conversation_id: str = 'default',
        release_policies: dict | None = None,
    ):
        self._clock = clock
        # Microsecond precision: cascade-close + immediate new start can fall in
        # the same wall-clock second. Without it, both sessions collide on one file.
        now = clock()
        self._started_at = now
        self._session_id = now.strftime("%Y-%m-%dT%H_%M_%S.%fZ")
        user_dir = sessions_dir / user_id
        user_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._path = user_dir / f"{self._session_id}.jsonl"
        self._write_event({
            "event": "session_start",
            "user_id": user_id,
            "session_id": self._session_id,
            "timestamp": now.isoformat(),
            "delivery_pull_requested": delivery_pull_requested,
            "conversation_id": conversation_id,
            "capture_coverage": "recorded_events_only",
            "server_work": _closed_as_server_work(),
            **({'release_policies':release_policies} if release_policies is not None else {}),
        })

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def path(self) -> str:
        return str(self._path)

    @property
    def started_at(self) -> datetime:
        return self._started_at

    def write_turn(self, index: int, turn: SessionTurn, *, timestamp: str) -> None:
        """Append one turn event stamped with the time the session recorded it at."""
        self._write_event({
            "event": "turn",
            "timestamp": timestamp,
            "index": index,
            "role": turn.role,
            "content": turn.content,
            "tool_calls": turn.tool_calls,
            "surfaced_delivery_ids": turn.surfaced_delivery_ids,
            **({"surfaced_record_ids": turn.surfaced_record_ids} if turn.surfaced_record_ids else {}),
            "event_id": turn.event_id,
            **({"authenticated_member": turn.authenticated_member} if turn.authenticated_member else {}),
            **({"release_exposure":turn.release_exposure} if turn.release_exposure is not None else {}),
        })

    def write_tool_call(
        self,
        tool_name: str,
        arguments: dict,
        result: str,
        duration_ms: int,
        error: str | None = None,
        release_exposure: dict | None = None,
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
            **({"release_exposure":release_exposure} if release_exposure is not None else {}),
        })

    def write_session_end(self, summary_entry_id: str, turn_count: int) -> None:
        self._write_event({
            "event": "session_end",
            "server_work": _closed_as_server_work(),
            "summary_entry_id": summary_entry_id,
            "turn_count": turn_count,
        })

    def write_session_idle(self) -> None:
        """Persist an idle boundary without closing the session."""
        self._write_event({"event": "session_idle", "server_work": _closed_as_server_work()})

    def write_delivery_pull(self, cursor: dict[str, dict[str, str]], *, planned_ids: list[str] | None = None) -> None:
        """Persist the frontier and only the planned reports shown on this pull."""
        event = {"event": "delivery_pull", "cursor": cursor}
        if planned_ids is not None:
            event["surfaced_planned_result_ids"] = planned_ids
        self._write_event(event)

    def _write_event(self, event: dict) -> None:
        """Append one event, stamped by the session's clock unless it carries its own time."""
        append_session_event(self._path, {**event, "timestamp": event.get("timestamp") or self._clock().isoformat()})


# ---------------------------------------------------------------------------
# Session manager
# ---------------------------------------------------------------------------

_NOTHING_NEW_GREETING = "Welcome back. Nothing new is ready for you."

# A user turn this long or longer after the session's last pull or previous pullable user turn starts a new
# sitting, which pulls. Pilot sessions ran for days; the number comes from their shape, not from a study.
SITTING_GAP = timedelta(hours=6)


def _starts_sitting(lifecycle: SessionLifecycle, turned_at: datetime) -> bool:
    """A session that has not pulled was auto-started, so its first user turn starts a sitting; in any session,
    a user turn SITTING_GAP or more after the session's `present_at` starts another. Host-hook turns never
    move `present_at`, so a hook recording the same turn first cannot use up the sitting."""
    if not lifecycle.has_pulled:
        return True
    return turned_at - lifecycle.present_at >= SITTING_GAP


def _combine_prepared_updates(
    user_id: str,
    store_updates: list,
    inbox_item: InboxItem | None,
) -> str:
    """Render the investigation updates, then the one inbox item's whole message.

    The first investigation update is rendered in full and later ones as one
    sentence each under "Other potentially relevant updates", beside the inbox
    item's alternative summary when it has one.
    """
    parts = []
    secondary = []
    if store_updates:
        primary = render_session_briefing(user_id, store_updates[:1]).message
        parts.append(_without_welcome(primary))
        for update in store_updates[1:]:
            message = _without_welcome(render_session_briefing(user_id, [update]).message)
            # A remote result's origin and limitation must survive the preparing session's pull.
            secondary.append(message if update.kind == RETURNED_RESULT else _compact_secondary(message))
    if inbox_item is not None:
        parts.append(inbox_item.message)
        if inbox_item.alternative_summary:
            secondary.append(inbox_item.alternative_summary)
    if secondary:
        parts.append("Other potentially relevant updates: " + "; ".join(secondary))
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
        clock: Callable[[], datetime] | None = None,
    ):
        self._store = knowledge_store
        # Every time written to a session log comes from this clock. The default reads this module's `datetime`
        # at each call, so a replay that replaces it is followed.
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._project_config = project_config
        self._schema_dir = schema_dir
        self._sessions_dir = sessions_dir
        self._workspace_root = Path(workspace_root or sessions_dir.parent)
        self._workspace_id = workspace_id or self._workspace_root.name
        self._inbox = InboxStore(self._workspace_root, sessions_dir)
        self._session_lock = threading.RLock()
        self._conversation = ContextVar(f"conversation_{id(self)}", default="default")

        self._active_sessions: dict[str, SessionLifecycle] = {}
        self._last_session_pull: dict[str, CursorInput] = {}
        self._planned_reports: dict[str, PlannedReportHistory] = {}

        # Lazy. Created on first async-review dispatch.
        self._review_executor: ThreadPoolExecutor | None = None
        self._review_futures: list[Future] = []
        self._review_journals = {}
        self._review_inflight = {}
        self._review_errors = []
        self._review_scan = None

    def _now(self) -> datetime:
        now = self._clock()
        if now.utcoffset() is None:
            raise ValueError(f"SessionManager clock must return a timezone-aware datetime, not {now!r}")
        return now

    def _current_session_config(self):
        from opal.project_config import ProjectConfig
        config = self._project_config
        if isinstance(config, ProjectConfig) and ('session_decisions' in config.raw or 'release_destinations' in config.raw):
            return config.reload()
        return config

    def _capture_read_inputs(self):
        from opal.distributed.session_release_basis import session_capture_enabled
        with self._store.locked():
            return session_capture_enabled(self._current_session_config()) or self._store._index.has_federation_editions()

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

        from opal.distributed.session_release_basis import new_session_capture
        release = new_session_capture(self._current_session_config())
        file_writer = SessionFileWriter(
            self._sessions_dir,
            user_id,
            clock=self._now,
            delivery_pull_requested=pull_updates,
            conversation_id=self._conversation.get(),
            release_policies=release['policies'] if release is not None else None,
        )
        lifecycle = SessionLifecycle(
            knowledge_store=self._store,
            user_id=user_id,
            file_writer=file_writer,
            clock=self._now,
        )
        self._active_sessions[self._session_key(user_id)] = lifecycle
        if not pull_updates:
            return ""
        message = self._pull_prepared_updates(user_id, lifecycle, file_writer, through=file_writer.started_at)
        return message or _NOTHING_NEW_GREETING

    def _pull_prepared_updates(
        self,
        user_id: str,
        lifecycle: SessionLifecycle,
        file_writer: SessionFileWriter,
        *,
        through: datetime,
    ) -> str:
        """Show the user what is prepared for them in this session, advance their cursor through `through`,
        and return the message, or "" when nothing was prepared.

        The cursor lookup may read this session's own log. That log holds no
        delivery_pull event yet and its start records delivery_pull_requested,
        so it yields no cursor and the lookup falls through to earlier sessions.
        """
        last_cursor = self._last_session_pull.get(user_id)
        if not last_cursor:
            last_cursor = self._recover_last_session_pull(user_id)
        history = self._planned_reports.setdefault(user_id, PlannedReportHistory())

        # Select and record the visible message within one authorization snapshot.
        with self._store.locked():
            snapshot = self._store.read_entries(viewer=user_id)
            private_jobs = self._private_planned_jobs(user_id)
            batch = select_session_update_batch(
                [*snapshot, *private_jobs.values()],
                user_id,
                last_cursor,
                through=through.isoformat(),
                authorize_job=lambda task: task is private_jobs.get(task.entry_id) or self._job_visible(task, user_id),
                planned_history=history,
            )
            updates = list(batch.updates)
            briefing = render_session_briefing(user_id, updates)
            from opal.networking.guidance_delivery import prepare_guidance_updates
            prepare_guidance_updates(self._store, self._inbox, self._workspace_id, user_id, snapshot)
            inbox_item = current_inbox_item(self._store, self._inbox, user_id, workspace_id=self._workspace_id,
                                            config=self._project_config, now=self._now().isoformat())
            message = ""
            if updates or inbox_item is not None:
                message = _combine_prepared_updates(user_id, updates, inbox_item)
                referenced_ids = list(briefing.entry_ids)
                if inbox_item is not None:
                    referenced_ids.append(inbox_item.source_entry_id)
                lifecycle.add_referenced_entry_ids(referenced_ids)
                receipt = None
                if self._capture_read_inputs():
                    from opal.distributed.session_release_basis import prepared_receipt
                    receipt = prepared_receipt(self._store, user_id, snapshot, updates, inbox_item, message)
                lifecycle.record_turn(SessionTurn(
                    role="assistant", content=message, release_exposure=receipt,
                    surfaced_delivery_ids=[] if inbox_item is None else [inbox_item.delivery_id],
                    surfaced_record_ids=[u.entry_id for u in updates if u.kind == RETURNED_RESULT],
                ))
        planned_ids = [update.entry_id for update in updates if update.planned_result]
        file_writer.write_delivery_pull(batch.next_cursor, planned_ids=planned_ids)
        history.shown.update(planned_ids)
        self._last_session_pull[user_id] = batch.next_cursor
        lifecycle.mark_pulled(through)
        return message

    def _private_planned_jobs(self, viewer):
        """Authorize private queue updates without widening the session's memory or export snapshot."""
        from opal.knowledge.knowledge_store import Entry
        from opal.networking.planning_jobs import planned
        from opal.networking.session_direction import _private_investigations

        jobs = {}
        for raw in _private_investigations(self._store):
            task = Entry.from_dict(raw)
            if task.metadata.get("derived_from_user") == viewer and planned(task) and self._job_visible(task, viewer):
                jobs[task.entry_id] = task
        return jobs

    def _job_visible(self, task, viewer):
        from opal.knowledge.planning import planning_time
        from opal.networking.planning_delivery import current_config
        from opal.networking.planning_jobs import visible

        if task.metadata.get("germinate_trial") and getattr(self._store, "workspace_id", None) != self._workspace_id:
            return False
        ctx = SimpleNamespace(store=self._store, workspace_id=self._workspace_id, root=self._workspace_root,
                              data_dir=getattr(self._store, "data_dir", None))
        config = current_config(self._store, self._project_config)
        with planning_time(self._now):
            return config is not None and visible(ctx, config, task, viewer)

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
            journal = self._review_journals.setdefault(key, SessionReviewJournal(
                self._sessions_dir / user_id / f"{session_id}.jsonl"))
            journal.refresh()
            server_work = journal.server_work or _closed_as_server_work()
            submit = self._review_executor.submit if self._review_executor else submit_review
            future = submit(self._run_intent_review, user_id, session_id,
                            transcript, referenced_entry_ids or set(), server_work)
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
                                        error_type=type(error).__name__, timestamp=self._now().isoformat()))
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
                if not review_history_allowed(self._store, journal):
                    continue
                request = journal.next_interval(user_id=key[0], session_id=key[1])
                if request is None:
                    continue
                future = self._dispatch_async_review(*key, request['transcript'], set(request['references']))
                return int(future is not None)
            return 0

    @shared_work
    def _run_intent_review(
        self,
        user_id: str,
        session_id: str,
        transcript: list[dict],
        referenced_entry_ids: set[str],
        server_work: bool = False,
    ) -> None:
        """Worker-thread body. Loads prior open Statements from the store
        and calls review_user_intent, with the project's direction when the
        workspace enables Germinate. Side effects land in the store.
        server_work bills the review to the server's credential, because the
        session was closed by development or setup work (ADR-022)."""
        key = (user_id, session_id)
        journal = self._review_journals.setdefault(key, SessionReviewJournal(
            self._sessions_dir / user_id / f"{session_id}.jsonl"))
        if not review_history_allowed(self._store, journal):
            return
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
        from opal.distributed.session_release_basis import session_capture_enabled
        capture_inputs = bool(request and session_capture_enabled(self._current_session_config()))
        injections = []
        flags = dict(capture=injections) if capture_inputs else {}
        with self._store.locked() if capture_inputs else nullcontext():
            prior = self._load_prior_open_statements(user_id, **flags)[-30:]
            injections = injections[-30:]
            referenced_entries = _load_referenced_store_entries(
                self._store, referenced_entry_ids, viewer=user_id, **(dict(capture=injections) if capture_inputs else {}))
        # A prepared replay checks its saved answer against the direction it was shown, so none is built.
        replaying = request is not None and journal.prepared is not None
        direction_receipts = []
        if capture_inputs and not replaying:
            from opal.distributed.session_release_basis import direction_receipt
            with self._store.locked():
                def capture_direction(block, selection):
                    direction_receipts.append(direction_receipt(self._store, user_id, block, selection))
                direction = self._review_direction(user_id, referenced_entry_ids, capture=capture_direction)
        else:
            direction = None if replaying else self._review_direction(user_id, referenced_entry_ids)
        from opal.optimization.session_decisions import prepare_context
        decision_context = (prepare_context(self._store, self._project_config.reload(), user_id, self._workspace_id, journal)
                            if request and request.get('authenticated_turns') and not replaying else None)
        from opal.distributed.current_guidance import review_guidance
        guidance_context = None if replaying else review_guidance(self._store, user_id)
        # Recorded ownership survives neutral scheduling, busy closes and process restarts.
        # Only trusted session metadata sets it; user transcript text cannot change billing.
        server_work = server_work or journal.server_work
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
                project_config=self._current_session_config() if capture_inputs else self._project_config,
                schema_dir=str(self._schema_dir) if self._schema_dir else None,
                referenced_entries=referenced_entries,
                journal=journal if request is not None else None,
                overlap=request.get('overlap', []) if request else [],
                direction=direction,
                **(dict(injection_receipts=injections, direction_receipts=direction_receipts) if capture_inputs else {}),
                **(dict(guidance_context=guidance_context) if guidance_context else {}),
                **(dict(decision_context=decision_context, workspace_id=self._workspace_id)
                   if decision_context or replaying and journal.prepared.get('decision_context') else {}),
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

    def _review_direction(self, user_id: str, referenced_entry_ids: set[str], *, capture=None) -> dict | None:
        """The direction this user's review is shown, or None when the workspace does not enable Germinate.

        The project config is read again for every review, as the worker reads it every tick, so switching
        Germinate on or off takes effect at the next review. A malformed `germinate` section raises
        ValueError, failing the review.
        """
        if self._project_config is None:
            return None
        config = self._project_config.reload()
        if not config.germinate["enabled"]:
            return None
        return session_direction.direction(self._store, objectives=list(config.project_objectives),
                                           user_id=user_id, referenced_entry_ids=referenced_entry_ids,
                                           capture=capture)

    def _load_prior_open_statements(self, user_id: str, *, capture=None) -> list[dict]:
        """Read this user's outstanding hypotheses/issues from the store.

        Open := explicit tag is hypothesis/issue OR a reviewed inferred
        candidate has the equivalent entry_type, source_user matches, not
        stale, no resolved_by_session_id metadata yet. content is the wording
        of the author's latest merge when there is one, and plan is present
        when the record has a test plan or success criterion.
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
                statement = {
                    "entry_id": e.entry_id,
                    "tag":      tag,
                    "content":  revised_text(entry_type, meta) or e.content,
                }
                plan = current_plan(entry_type, meta)
                if plan:
                    statement["plan"] = plan
                if capture is not None:
                    from opal.distributed.session_release_basis import snapshot_receipt
                    from opal.knowledge.browser_basis import canonical
                    projection = {**statement, 'content': statement['content'][:1200]}
                    capture.append(snapshot_receipt(self._store, user_id, {e.entry_id: e}, canonical(projection)))
                out.append(statement)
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
        """An earlier conversation may have pulled last. Check receipts once per user after restart."""
        user_dir = self._sessions_dir / user_id
        if not user_dir.is_dir():
            return None
        history = PlannedReportHistory()
        latest = latest_order = legacy_order = None
        for session_file in user_dir.glob("*.jsonl"):
            for timestamp, cursor, planned_ids in self._delivery_pulls(session_file):
                order = delivery_pull_order(timestamp, cursor)
                if order is None:
                    continue
                if latest_order is None or order > latest_order:
                    latest_order, latest = order, cursor
                if isinstance(planned_ids, list):
                    history.shown.update(key for key in planned_ids if isinstance(key, str))
                elif legacy_order is None or order > legacy_order:
                    legacy_order, history.legacy_cursor = order, cursor
        self._planned_reports[user_id] = history
        if latest is not None:
            self._last_session_pull[user_id] = latest
        return latest

    @staticmethod
    def _delivery_pulls(session_file: Path):
        """Stream receipts or a legacy start without deserializing tool and turn history."""
        try:
            with session_file.open("rb") as stream:
                for index, line in enumerate(stream):
                    if index and b'"delivery_pull"' not in line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict) or not isinstance(event.get("timestamp"), str):
                        continue
                    timestamp = event["timestamp"]
                    if event.get("event") == "delivery_pull" and isinstance(event.get("cursor"), dict):
                        yield timestamp, event["cursor"], event.get("surfaced_planned_result_ids")
                    elif not index and event.get("event") == "session_start" and "delivery_pull_requested" not in event:
                        yield timestamp, timestamp, None
        except OSError:
            return

    @_serialized
    def present_browser_delivery(self, viewer, body, *, conversation_id="default", config=None):
        """Append a browser presentation under the same locks as an MCP session pull."""
        from opal.optimization.impact_presentation import record_presentation
        with self._store.locked():
            return record_presentation(self, viewer, body, config=config)

    @_serialized
    def record_context_packet(self, user_id: str, packet: dict, *, phase: str,
                              conversation_id: str = 'default') -> None:
        """Persist bounded owned-client retrieval and declared-use traces in the session log."""
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        if lifecycle is None or lifecycle._file_writer is None:
            raise ValueError('Context logging requires an active recorded conversation')
        event = dict(event='context_packet', phase=phase, packet=packet)
        if self._capture_read_inputs():
            from opal.distributed.session_release_basis import packet_receipt
            with self._store.locked():
                event['release_exposure'] = packet_receipt(self._store, user_id, packet)
        lifecycle._file_writer._write_event(event)

    @_serialized
    def read_member_projection(self, viewer, name, entry_id, render, *, conversation_id='default'):
        """Record a member's browser exposure before returning its projection or attachment."""
        from opal.knowledge.browser_basis import sha256
        from opal.distributed.session_release_basis import snapshot_receipt
        key = self._session_key(viewer)
        if key not in self._active_sessions:
            self._open_session(viewer, pull_updates=False)
        with self._store.locked():
            response = render()
            raw = response.body
            records = {}
            if entry_id:
                entry = self._store.get_visible_entry(entry_id, viewer)
                if entry:
                    records[entry_id] = entry
            # The view can also carry qualified sources, counts, or files. Their own typed
            # projections are required before release can regard the entire view as known.
            receipt = snapshot_receipt(self._store, viewer, records, raw, unknown=True)
            writer = self._active_sessions[key]._file_writer
            writer._write_event(dict(event='browser_exposure', projection=name,
                                     bytes_sha256=sha256(raw), release_exposure=receipt))
        return response

    @_serialized
    def record_member_message(self, user_id: str, content: str, event_id: str, *, conversation_id='default'):
        """Record plain text supplied by a server-authenticated workspace member; never take authorship from content."""
        from opal.optimization.session_decisions import member_authority
        from opal.host_event_index import event_digest, find_host_event
        if not isinstance(content, str) or not 0 < len(content.strip()) <= 6000:
            raise ValueError('Invalid message')
        if not isinstance(event_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', event_id):
            raise ValueError('Invalid event identity')
        config = self._project_config.reload()
        authority = member_authority(config, user_id, self._workspace_id)
        if not authority:
            raise KeyError('not_found')
        event_id = 'member:' + event_id
        seen = find_host_event(self._sessions_dir / user_id, self._conversation.get(), event_id)
        if seen is not None:
            if seen != event_digest('user', content, []):
                raise ValueError('Conflicting member message')
            return dict(recorded=False, duplicate=True)
        key = self._session_key(user_id)
        if key not in self._active_sessions:
            self._open_session(user_id, pull_updates=False)
        lifecycle = self._active_sessions[key]
        at = lifecycle.record_turn(SessionTurn(role='user', content=content, event_id=event_id, authenticated_member=authority))
        result = dict(recorded=True, session_id=lifecycle._file_writer.session_id)
        if _starts_sitting(lifecycle, at):
            updates = self._pull_prepared_updates(user_id, lifecycle, lifecycle._file_writer, through=at)
            if updates:
                result['prepared_updates'] = updates
        else:
            lifecycle.mark_present(at)
        return result

    @_serialized
    def record_host_turn(self, user_id: str, role: str, content: str, *,
                         event_id: str, conversation_id: str = 'default', tool_calls=None) -> dict:
        """Ingest a host event idempotently within a user's client conversation."""
        if role not in ('user', 'assistant'):
            raise ValueError('role must be user or assistant')
        reserved = (isinstance(event_id, str) and event_id.startswith('member:')
                    and self._conversation.get() == 'member-conversation'
                    and getattr(self._project_config, 'raw', {}).get('session_decisions', {}).get('enabled') is True)
        if not event_id or len(event_id) > 200 or reserved:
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
    def record_user_turn(self, user_id: str, content: str, *, conversation_id: str = 'default') -> str:
        """Record a user message, auto-starting a session if none is active, and return any prepared updates.

        The first user turn of a sitting pulls once the turn is recorded, through the turn's own time, so a
        failed pull never loses the turn, and a failed pull leaves the session's `present_at` where it was, so
        the next user turn tries again. The return is the prepared message, or "" when the turn starts no
        sitting or nothing was prepared.
        """
        lifecycle = self._active_sessions.get(self._session_key(user_id))
        if lifecycle is None:
            self._open_session(user_id, pull_updates=False)
            lifecycle = self._active_sessions[self._session_key(user_id)]
        turned_at = lifecycle.record_turn(SessionTurn(role="user", content=content))
        if not _starts_sitting(lifecycle, turned_at):
            lifecycle.mark_present(turned_at)
            return ""
        return self._pull_prepared_updates(user_id, lifecycle, lifecycle._file_writer, through=turned_at)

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
        receipt = None
        if self._capture_read_inputs():
            from opal.distributed.session_release_basis import read_receipt
            with self._store.locked():
                receipt = read_receipt(self._store, user_id, tool_name, result)
        lifecycle._file_writer.write_tool_call(tool_name, arguments, result, duration_ms, error, release_exposure=receipt)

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
