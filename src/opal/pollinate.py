"""Queue bounded Pollinate organization and continue an unfinished workspace backlog.

The scheduler locks oldest unprocessed source IDs into one durable background job.
The worker publishes semantic threads and memberships before optional recipient
delivery. Delivery failures have their own bounded queue and do not reverse
completed organization or prevent later backlog batches.

Start with run_pollinate_impl to queue work and dispatch_pollinate_task to execute
a claimed job. The active call budget covers synthesis and one inline delivery
chunk; remaining chunks use separate bounded delivery attempts."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

from opal.core_utils import (
    MAX_MODEL_OUTPUT_TOKENS,
    complete_structured,
    llm_usage_context,
)
from opal.inbox import InboxStore
from opal.pollinate_batch import ELIGIBLE_ENTRY_TYPES, MAX_EVIDENCE_ITEMS
from opal.pollinate_batch_runtime import dispatch_batch_task


POLLINATE_TASK_VERSION = 3
MAX_LLM_CALLS_PER_CYCLE = 2
MIN_SCHEDULE_INTERVAL_MINUTES = 60

_STATE_LOCKS_GUARD = threading.Lock()
_STATE_LOCKS: dict[str, threading.Lock] = {}
_ACTIVE_STATE_PATHS = threading.local()


class PollinateCallBudgetExceeded(RuntimeError):
    """Raised before a Pollinate drain exceeds its bounded inference contract."""


@dataclass
class PollinateCallBudget:
    """Count structured calls made by one Pollinate drain."""

    maximum: int = MAX_LLM_CALLS_PER_CYCLE
    used: int = 0

    def consume(self, stage: str) -> None:
        if self.used >= self.maximum:
            raise PollinateCallBudgetExceeded(
                f"Pollinate LLM-call budget exhausted before {stage}: "
                f"used={self.used}, maximum={self.maximum}."
            )
        self.used += 1


_ACTIVE_CALL_BUDGET: ContextVar[PollinateCallBudget | None] = ContextVar(
    "pollinate_call_budget",
    default=None,
)


@contextmanager
def _pollinate_call_budget(maximum: int) -> Iterator[PollinateCallBudget]:
    budget = PollinateCallBudget(maximum=maximum)
    token = _ACTIVE_CALL_BUDGET.set(budget)
    try:
        yield budget
    finally:
        _ACTIVE_CALL_BUDGET.reset(token)


def _complete_pollinate_structured(
    stage: str,
    prompt: str,
    *,
    schema: dict,
    reasoning_effort: str,
) -> dict:
    budget = _ACTIVE_CALL_BUDGET.get()
    if budget is not None:
        budget.consume(stage)
    with llm_usage_context(stage=stage):
        return complete_structured(
            prompt,
            schema=schema,
            reasoning_effort=reasoning_effort,
            max_output_tokens=MAX_MODEL_OUTPUT_TOKENS,
        )


def run_pollinate_impl(
    store,
    workspace_root: Path | str,
    triggered_by: str,
    session_id: str | None = None,
) -> dict:
    """Queue the exact new eligible frontier as one background task."""
    root = Path(workspace_root)
    with store.locked():
        state = _load_pollinate_state(root)
        since = _completed_cursor(state)
        blocked = _enqueue_blocker(state, store, since)
        if blocked is not None:
            return blocked

        candidates, scan_cursor = _candidate_entries_since(store, since if state.get("cursor_version") != 2 else None)
        candidate_ids = [entry.entry_id for entry in candidates]
        if not candidate_ids:
            return _not_queued(since, "Pollinate not queued; no new eligible entries.")

        fingerprint = _candidate_fingerprint(candidate_ids)
        blocked_fingerprints = dict(state.get("blocked_candidate_fingerprints") or {})
        if fingerprint in blocked_fingerprints:
            return {
                **_not_queued(
                    since,
                    "Pollinate not queued; this unchanged candidate set is blocked.",
                ),
                "candidates": len(candidate_ids),
                "candidate_fingerprint": fingerprint,
            }

        task_entry_id = _write_pollinate_task(
            store=store,
            since=since,
            scan_cursor=scan_cursor,
            candidate_ids=candidate_ids,
            candidate_fingerprint=fingerprint,
            triggered_by=triggered_by,
            session_id=session_id,
        )

    count = len(candidate_ids)
    noun = "entry" if count == 1 else "entries"
    return {
        "queued": True,
        "task_entry_id": task_entry_id,
        "candidates": count,
        "since": since,
        "scan_cursor": scan_cursor,
        "candidate_fingerprint": fingerprint,
        "message": (
            f"Pollinate queued. {count} new {noun} will be processed by the "
            "background worker; observed latency depends on worker load."
        ),
    }


def dispatch_pollinate_task(
    *,
    store,
    workspace_root: Path | str,
    workspace_id: str,
    project_description: str,
    project_objectives: list,
    task_entry,
    recipient_profiles: dict[str, dict] | None = None,
    inbox_store: InboxStore | None = None,
    max_llm_calls: int = MAX_LLM_CALLS_PER_CYCLE,
) -> dict:
    """Execute one queued batch and advance its cursor only after publication."""
    root = Path(workspace_root)
    task_data = _task_payload(task_entry)
    task_version = task_data.get("pollinate_task_version")
    if task_version != POLLINATE_TASK_VERSION:
        raise ValueError(
            f"Unsupported Pollinate task version {task_version!r}; "
            f"expected {POLLINATE_TASK_VERSION}."
        )

    candidate_ids = list(task_data.get("candidate_entry_ids") or [])
    fingerprint = str(
        task_data.get("candidate_fingerprint")
        or _candidate_fingerprint(candidate_ids)
    )
    if not candidate_ids:
        return {
            "candidates": 0,
            "events": 0,
            "llm_calls_used": 0,
            "skipped": True,
            "reason": "no candidates",
            "candidate_fingerprint": fingerprint,
        }

    usage_fields = {
        "component": "pollinate",
        "workspace_id": workspace_id,
        "task_id": task_entry.entry_id,
        "candidate_fingerprint": fingerprint,
    }
    with llm_usage_context(**usage_fields), _pollinate_call_budget(max_llm_calls) as budget:
        try:
            result = dispatch_batch_task(
                store=store,
                workspace_root=root,
                workspace_id=workspace_id,
                project_description=project_description,
                objectives=list(project_objectives or []),
                candidate_ids=candidate_ids,
                scan_cursor=task_data.get("scan_cursor"),
                recipient_profiles=dict(recipient_profiles or {}),
                inbox_store=inbox_store,
                complete=lambda prompt, schema, stage: _complete_pollinate_structured(
                    stage,
                    prompt,
                    schema=schema,
                    reasoning_effort="high",
                ),
            )
            _record_successful_pollinate_drain(root, task_data.get("scan_cursor"))
        except Exception as error:
            _open_pollinate_circuit(
                root,
                reason=f"{type(error).__name__}: {error}",
                task_entry_id=task_entry.entry_id,
                candidate_fingerprint=fingerprint,
            )
            raise

    result["llm_calls_used"] = budget.used
    result["candidate_fingerprint"] = fingerprint
    return result


def pollinate_circuit_status(workspace_root: Path | str) -> dict:
    """Return the durable workspace circuit state, defaulting to closed."""
    state = _load_pollinate_state(Path(workspace_root))
    circuit = dict(state.get("circuit") or {})
    circuit.setdefault("open", False)
    return circuit


def clear_pollinate_circuit(
    workspace_root: Path | str,
    *,
    allow_failed_candidate_retry: bool = False,
) -> dict:
    """Close the circuit and optionally allow its failed candidate set to retry."""
    cleared: dict = {}

    def clear_circuit(state: dict) -> None:
        nonlocal cleared
        previous = dict(state.get("circuit") or {})
        fingerprint = previous.get("candidate_fingerprint")
        if allow_failed_candidate_retry and fingerprint:
            blocked = dict(state.get("blocked_candidate_fingerprints") or {})
            blocked.pop(fingerprint, None)
            state["blocked_candidate_fingerprints"] = blocked
        cleared = {
            "open": False,
            "cleared_at": _now_iso(),
            "candidate_fingerprint": fingerprint,
            "previous": previous,
        }
        state["circuit"] = cleared

    _update_pollinate_state(Path(workspace_root), clear_circuit)
    return cleared


def pollinate_schedule_state(workspace_root: Path | str) -> dict:
    """Return only scheduler-owned timing bookmarks."""
    state = _load_pollinate_state(Path(workspace_root))
    keys = (
        "last_schedule_check_at",
        "last_interval_trigger_at",
        "last_scheduled_trigger_date",
    )
    return {key: state[key] for key in keys if key in state}


def record_pollinate_schedule_check(
    workspace_root: Path | str,
    checked_at: str,
) -> None:
    """Record one scheduler check without overwriting drain-owned fields."""
    def record_check(state: dict) -> None:
        state["last_schedule_check_at"] = checked_at

    _update_pollinate_state(Path(workspace_root), record_check)


def record_pollinate_schedule_trigger(
    workspace_root: Path | str,
    *,
    interval_trigger_at: str | None = None,
    scheduled_trigger_date: str | None = None,
) -> None:
    """Record successful interval and daily enqueue bookmarks."""
    def record_trigger(state: dict) -> None:
        if interval_trigger_at is not None:
            state["last_interval_trigger_at"] = interval_trigger_at
        if scheduled_trigger_date is not None:
            state["last_scheduled_trigger_date"] = scheduled_trigger_date

    _update_pollinate_state(Path(workspace_root), record_trigger)


def _enqueue_blocker(state: dict, store, since: str | None) -> dict | None:
    circuit = dict(state.get("circuit") or {})
    if circuit.get("open") is True:
        return {
            **_not_queued(since, "Pollinate not queued; the workspace circuit is open."),
            "circuit_open": True,
        }
    active_task = _active_pollination_task(store)
    if active_task is None:
        return None
    return _not_queued(
        since,
        "Pollinate not queued; active pollination task "
        f"{active_task.entry_id} is already pending or executing.",
    )


def _not_queued(since: str | None, message: str) -> dict:
    return {
        "queued": False,
        "task_entry_id": None,
        "candidates": 0,
        "since": since,
        "message": message,
    }


def _write_pollinate_task(
    *,
    store,
    since: str | None,
    scan_cursor: str | None,
    candidate_ids: list[str],
    candidate_fingerprint: str,
    triggered_by: str,
    session_id: str | None,
) -> str:
    content = json.dumps({
        "pollinate_task_version": POLLINATE_TASK_VERSION,
        "task_type": "pollinate",
        "pending_pollination": True,
        "since": since,
        "scan_cursor": scan_cursor,
        "candidate_entry_ids": candidate_ids,
        "candidate_fingerprint": candidate_fingerprint,
        "triggered_by": triggered_by,
        "session_id": session_id or "",
    })
    return store.write_entry(
        entry_type="background_task",
        content=content,
        source_user="system",
        metadata={
            "task_type": "pollinate",
            "pollinate_task_version": POLLINATE_TASK_VERSION,
            "candidate_fingerprint": candidate_fingerprint,
            "triggered_by": triggered_by,
            "session_id": session_id or "",
        },
    )


def _task_payload(task_entry) -> dict:
    try:
        payload = json.loads(task_entry.content)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"task_entry.content is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("task_entry.content must be a JSON object.")
    return payload


def _candidate_entries_since(store, since: str | None) -> tuple[list, str | None]:
    """Return current eligible entries and the upper bound of their locked snapshot."""
    with store.locked():
        types = sorted(ELIGIBLE_ENTRY_TYPES)
        placeholders = ','.join('?' for _ in types)
        where = f"type IN ({placeholders}) AND active=1 AND scope!='private' AND id NOT IN (SELECT entry_id FROM processed)"
        params = list(types)
        if since is not None:
            where += ' AND timestamp>=?'
            params.append(since)
        rows = store._index.rows(where, tuple(params), MAX_EVIDENCE_ITEMS)
        from opal.knowledge_store import Entry
        candidates = [Entry.from_dict(record) for record in store._index.read(rows)]
        from dataclasses import asdict
        from opal.pollinate_batch import _evidence_item
        bounded = []
        input_bytes = 0
        for entry in candidates:
            item = _evidence_item(entry)
            size = len(json.dumps(asdict(item)).encode()) if item is not None else 0
            if bounded and input_bytes + size > 48000:
                break
            bounded.append(entry)
            input_bytes += size
        candidates = bounded
        scan_cursor = max((entry.timestamp for entry in candidates), default=since)
        return candidates, scan_cursor


def _active_pollination_task(store):
    tasks = store.read_work_queue('pollination', ('pending', 'executing'), limit=1)
    return tasks[0] if tasks else None


def _record_successful_pollinate_drain(
    workspace_root: Path,
    completed_cursor: str | None,
) -> None:
    def record_success(state: dict) -> None:
        state["cursor_version"] = 2
        state["completed_cursor"] = completed_cursor
        state["last_pollinate_finish"] = _now_iso()

    _update_pollinate_state(workspace_root, record_success)


def _open_pollinate_circuit(
    workspace_root: Path,
    *,
    reason: str,
    task_entry_id: str,
    candidate_fingerprint: str,
) -> None:
    def open_circuit(state: dict) -> None:
        opened_at = _now_iso()
        state["circuit"] = {
            "open": True,
            "opened_at": opened_at,
            "reason": reason[:500],
            "task_entry_id": task_entry_id,
            "candidate_fingerprint": candidate_fingerprint,
        }
        blocked = dict(state.get("blocked_candidate_fingerprints") or {})
        blocked[candidate_fingerprint] = {
            "blocked_at": opened_at,
            "reason": reason[:500],
            "task_entry_id": task_entry_id,
        }
        state["blocked_candidate_fingerprints"] = blocked

    _update_pollinate_state(workspace_root, open_circuit)


def _candidate_fingerprint(candidate_ids: list[str]) -> str:
    encoded = json.dumps(sorted(candidate_ids), separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _completed_cursor(state: dict) -> str | None:
    if "completed_cursor" in state or state.get("cursor_version") in (1, 2):
        return state.get("completed_cursor")
    return state.get("last_pollinate_finish")


def _pollinate_state_path(workspace_root: Path) -> Path:
    return Path(workspace_root) / "pollinate" / "state.json"


def _load_pollinate_state(workspace_root: Path) -> dict:
    with _locked_pollinate_state(workspace_root) as state_path:
        return _read_pollinate_state_file(state_path)


def _update_pollinate_state(
    workspace_root: Path,
    update: Callable[[dict], None],
) -> dict:
    with _locked_pollinate_state(workspace_root) as state_path:
        state = _read_pollinate_state_file(state_path)
        update(state)
        _write_json_atomic(state_path, state)
        return state


@contextmanager
def _locked_pollinate_state(workspace_root: Path) -> Iterator[Path]:
    """Serialize state across threads/processes and reject nested transactions."""
    state_path = _pollinate_state_path(workspace_root)
    state_key = str(state_path.resolve())
    active_paths = _active_state_paths()
    if active_paths:
        active_path = next(iter(active_paths))
        raise RuntimeError(
            "Pollinate state transactions cannot be nested; "
            f"{active_path} is already active while opening {state_path}."
        )

    lock_path = state_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    active_paths.add(state_key)
    try:
        with _state_thread_lock(state_path):
            with lock_path.open("a+") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield state_path
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    finally:
        active_paths.remove(state_key)


def _state_thread_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _STATE_LOCKS_GUARD:
        lock = _STATE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _STATE_LOCKS[key] = lock
        return lock


def _active_state_paths() -> set[str]:
    paths = getattr(_ACTIVE_STATE_PATHS, "paths", None)
    if paths is None:
        paths = set()
        _ACTIVE_STATE_PATHS.paths = paths
    return paths


def _read_pollinate_state_file(path: Path) -> dict:
    if not path.exists():
        return {}
    loaded = json.loads(path.read_text())
    if not isinstance(loaded, dict):
        raise ValueError(f"Pollinate state must be a JSON object: {path}")
    return loaded


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, default=list)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


__all__ = [
    "MAX_LLM_CALLS_PER_CYCLE",
    "MIN_SCHEDULE_INTERVAL_MINUTES",
    "POLLINATE_TASK_VERSION",
    "PollinateCallBudget",
    "PollinateCallBudgetExceeded",
    "clear_pollinate_circuit",
    "dispatch_pollinate_task",
    "pollinate_circuit_status",
    "pollinate_schedule_state",
    "record_pollinate_schedule_check",
    "record_pollinate_schedule_trigger",
    "run_pollinate_impl",
]
