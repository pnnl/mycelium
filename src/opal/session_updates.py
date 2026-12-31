"""Select and render prepared updates for a user opening a session.

The selector consumes one viewer-scoped Knowledge Store snapshot. Durable
availability comes from explicit ``metadata.delivery`` records, with a narrow
legacy fallback for investigations completed before that record existed. A
per-kind cursor makes bounded pulls lossless for chronological updates.
Planning jobs require current authorization and can become visible out of
order. The session supplies the exact reports previously shown to this user.
The selector performs no generation or scientific writes.

Use ``select_session_update_batch`` when the caller must persist cursor state.
``select_session_updates`` is the list-only convenience surface for tests and
read-only consumers, and ``render_session_briefing`` produces the greeting.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

from opal.networking.germinate_history import unfinished_historical_job


log = logging.getLogger(__name__)

DELIVERY_METADATA_KEY = "delivery"
DELIVERY_STATUS_AVAILABLE = "available"
INVESTIGATION_RESULT = "investigation_result"
RETURNED_RESULT = "returned_result"
ACTIVE_INVESTIGATION = "active_investigation"

_ACTIVE_STATUSES = {"pending", "executing", "failed"}
_DURABLE_KINDS = (
    INVESTIGATION_RESULT,
    RETURNED_RESULT,
    ACTIVE_INVESTIGATION,
)
_PRIORITY = {
    INVESTIGATION_RESULT: 0,
    RETURNED_RESULT: 1,
    ACTIVE_INVESTIGATION: 2,
}
_CURSOR_ENTRY_CEILING = "\uffff"
_PLANNED_RESULT = "planned_investigation_result"

DeliveryCursor = dict[str, dict[str, str]]
CursorInput = str | dict[str, Any] | None


@dataclass
class PlannedReportHistory:
    """Keep the last pre-receipt position and just the IDs shown since then."""

    legacy_cursor: CursorInput = None
    shown: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class SessionUpdate:
    """One prepared update that session start may present."""

    kind: str
    entry_id: str
    timestamp: str
    source_user: str
    content: str
    status: str = DELIVERY_STATUS_AVAILABLE
    task_entry_id: str | None = None
    task_source: str | None = None
    task_origin: str | None = None
    task_requested_by: str | None = None
    pending_review: bool = False
    resolution: str | None = None
    origin_site: str | None = None
    origin_review: str | None = None
    limitation: str | None = None
    planned_result: bool = False


@dataclass(frozen=True)
class SessionUpdateBatch:
    """A bounded update set and the lossless cursor to persist after it."""

    updates: tuple[SessionUpdate, ...]
    next_cursor: DeliveryCursor


@dataclass(frozen=True)
class SessionBriefing:
    """Deterministic greeting text plus the scientific entries it exposed."""

    message: str
    entry_ids: tuple[str, ...]
    updates: tuple[SessionUpdate, ...]


def delivery_metadata(
    *,
    kind: str,
    recipient_user_ids: Iterable[str],
    available_at: str,
    source_task_id: str | None = None,
) -> dict[str, Any]:
    """Build the bounded metadata envelope used by availability queries."""
    recipients = sorted({str(user_id) for user_id in recipient_user_ids if user_id})
    payload: dict[str, Any] = {
        "kind": kind,
        "recipient_user_ids": recipients,
        "available_at": available_at,
        "status": DELIVERY_STATUS_AVAILABLE,
    }
    if source_task_id:
        payload["source_task_id"] = source_task_id
    return payload


def select_session_update_batch(
    entries: list[Any],
    user_id: str,
    cursor: CursorInput,
    *,
    limit: int = 3,
    through: str | None = None,
    authorize_job: Callable[[Any], bool] | None = None,
    planned_history: PlannedReportHistory | None = None,
) -> SessionUpdateBatch:
    """Select a bounded pull and return the per-kind cursor it safely consumed.

    ``through`` is the snapshot boundary. A kind advances through that boundary
    only when every eligible update of that kind fit in the batch. Otherwise it
    advances only through the last selected update, including its entry-id
    tie-breaker. Planned reports share the batch limit. Supply their session
    history to recover earlier reports after an individual permission change.
    """
    cursor = _normalized_cursor(cursor)
    by_id = {entry.entry_id: entry for entry in entries}
    updates = _investigation_updates(entries, by_id, user_id, cursor, authorize_job, planned_history)
    updates.extend(_returned_updates(entries, user_id, cursor))
    updates = _deduplicate_updates(updates)

    grouped = _group_updates(updates)
    selected = _select_by_priority(grouped, limit)
    next_cursor = _advance_cursor(cursor, grouped, selected, through)
    rendered_order = sorted(
        selected,
        key=lambda update: (
            _PRIORITY[update.kind],
            not update.pending_review,
            _delivery_position(update.timestamp, update.entry_id),
        ),
    )
    return SessionUpdateBatch(tuple(rendered_order), next_cursor)


def select_session_updates(
    entries: list[Any],
    user_id: str,
    since: CursorInput,
    *,
    limit: int = 3,
) -> list[SessionUpdate]:
    """Return only selected updates when cursor persistence is unnecessary."""
    batch = select_session_update_batch(entries, user_id, since, limit=limit)
    return list(batch.updates)


def render_session_briefing(user_id: str, updates: list[SessionUpdate]) -> SessionBriefing:
    """Render prepared updates without model inference or store access."""
    if not updates:
        return SessionBriefing(
            message="Welcome back. Nothing new is ready for you.",
            entry_ids=(),
            updates=(),
        )

    sentences = [_render_update(update, user_id) for update in updates]
    message = "Welcome back. " + " ".join(sentences)
    entry_ids = tuple(
        update.entry_id
        for update in updates
        if update.kind != ACTIVE_INVESTIGATION and update.entry_id
    )
    return SessionBriefing(
        message=message,
        entry_ids=entry_ids,
        updates=tuple(updates),
    )


def _returned_updates(entries, user_id, cursor):
    for entry in entries:
        if entry.source_user != "remote_import" or entry.entry_type != "finding" or entry.stale:
            continue
        metadata = _entry_metadata(entry) or {}
        remote = metadata.get("remote")
        delivery = metadata.get(DELIVERY_METADATA_KEY)
        if not isinstance(remote, dict) or not isinstance(delivery, dict):
            continue
        when = _matching_delivery_time(entry, delivery, RETURNED_RESULT, user_id, cursor)
        if when and all(isinstance(remote.get(key), str) for key in ("site", "author", "review", "limitations")):
            yield SessionUpdate(kind=RETURNED_RESULT, entry_id=entry.entry_id, timestamp=when,
                                source_user=remote["author"], origin_site=remote["site"],
                                origin_review=remote["review"], limitation=remote["limitations"],
                                pending_review=bool(metadata.get("pending_review")), content=entry.content)


def _investigation_updates(
    entries: list[Any],
    by_id: dict[str, Any],
    user_id: str,
    cursor: DeliveryCursor,
    authorize_job: Callable[[Any], bool] | None,
    planned_history: PlannedReportHistory | None,
) -> list[SessionUpdate]:
    from opal.networking.planning_jobs import planned

    # A later authorized report cannot acknowledge an earlier withheld one.
    prior = _normalized_cursor(planned_history.legacy_cursor) if planned_history is not None else cursor
    planned_cursor = {INVESTIGATION_RESULT: prior[_PLANNED_RESULT]}
    updates: list[SessionUpdate] = []
    for task in entries:
        if getattr(task, "entry_type", None) != "background_task":
            continue
        task_data = _task_data(task)
        if not task_data or not task_data.get("pending_investigation"):
            continue
        is_planned = planned(task)
        if is_planned and (authorize_job is None or not authorize_job(task)):
            continue

        raw_scope = task_data.get("scope")
        scope = raw_scope if isinstance(raw_scope, dict) else {}
        metadata = _entry_metadata(task)
        if metadata is None or unfinished_historical_job(metadata):
            continue
        status = metadata.get("investigation_status") or "pending"
        if status == "completed":
            update = _completed_investigation_update(
                task,
                by_id,
                scope,
                metadata,
                user_id,
                planned_cursor if is_planned else cursor,
                planned_result=is_planned,
            )
            if update is None:
                continue
            if is_planned and planned_history is not None and update.entry_id in planned_history.shown:
                continue
            updates.append(update)
            continue

        if scope.get("consumer") != user_id or status not in _ACTIVE_STATUSES:
            continue
        update = _active_investigation_update(task, scope, status, metadata, cursor)
        if update is not None:
            updates.append(update)
    return updates


def _completed_investigation_update(
    task: Any,
    by_id: dict[str, Any],
    scope: dict[str, Any],
    metadata: dict[str, Any],
    user_id: str,
    cursor: CursorInput,
    *,
    planned_result: bool,
) -> SessionUpdate | None:
    finding_id = metadata.get("investigation_finding_id")
    finding = by_id.get(finding_id)
    if finding is None or not _entry_is_current(finding):
        return None

    finding_metadata = _entry_metadata(finding)
    if finding_metadata is None:
        return None
    # A second, ordinary queue entry must not route around the job's grant.
    if not planned_result and ("planning_request" in finding_metadata or "planning_journal" in finding_metadata):
        return None
    delivery = finding_metadata.get(DELIVERY_METADATA_KEY)
    if isinstance(delivery, dict):
        if delivery.get("source_task_id", task.entry_id) != task.entry_id:
            return None
        available_at = _matching_delivery_time(
            finding,
            delivery,
            INVESTIGATION_RESULT,
            user_id,
            cursor,
        )
        if available_at is None:
            return None
    elif delivery is not None:
        return None
    else:
        # Compatibility for findings completed before delivery metadata existed.
        # An existing envelope is always authoritative.
        if scope.get("consumer") != user_id:
            return None
        available_at = metadata.get("completed_at") or finding.timestamp
        if not _is_after_cursor(
            available_at,
            finding.entry_id,
            INVESTIGATION_RESULT,
            cursor,
        ):
            return None

    return SessionUpdate(
        kind=INVESTIGATION_RESULT,
        entry_id=finding.entry_id,
        timestamp=available_at,
        source_user=finding.source_user,
        content=finding.content,
        task_entry_id=task.entry_id,
        planned_result=planned_result,
        task_source=scope.get("source"),
        task_origin=metadata.get("origin"),
        task_requested_by=scope.get("requested_by"),
        pending_review=finding_metadata.get("pending_review") is True,
        resolution=_report_resolution(finding_metadata),
    )


def _report_resolution(metadata: dict[str, Any]) -> str | None:
    outcome = metadata.get("outcome")
    if isinstance(outcome, dict):
        resolution = outcome.get("resolution")
        if isinstance(resolution, str) and resolution in {"complete", "partial", "blocked"}:
            return resolution
    return None


def _active_investigation_update(
    task: Any,
    scope: dict[str, Any],
    status: str,
    metadata: dict[str, Any],
    cursor: CursorInput,
) -> SessionUpdate | None:
    if status == "failed":
        if getattr(task, "stale", False):
            return None
        timestamp = metadata.get("completed_at") or task.timestamp
        if not _is_after_cursor(
            timestamp,
            task.entry_id,
            ACTIVE_INVESTIGATION,
            cursor,
        ):
            return None
    else:
        timestamp = metadata.get("started_at") or task.timestamp
        if _parse_timestamp(timestamp) is None:
            log.warning("Skipping active investigation with invalid timestamp: %r", timestamp)
            return None

    return SessionUpdate(
        kind=ACTIVE_INVESTIGATION,
        entry_id=task.entry_id,
        timestamp=timestamp,
        source_user="system",
        content=str(scope.get("description") or "the queued question"),
        status=status,
        task_entry_id=task.entry_id,
        task_source=scope.get("source"),
        task_origin=metadata.get("origin"),
        task_requested_by=scope.get("requested_by"),
    )


def _matching_delivery_time(
    entry: Any,
    delivery: dict[str, Any],
    expected_kind: str,
    user_id: str,
    cursor: CursorInput,
) -> str | None:
    if delivery.get("kind") != expected_kind:
        return None
    if delivery.get("status") != DELIVERY_STATUS_AVAILABLE:
        return None
    recipients = delivery.get("recipient_user_ids")
    if not isinstance(recipients, list) or user_id not in recipients:
        return None
    available_at = delivery.get("available_at") or entry.timestamp
    if not _is_after_cursor(available_at, entry.entry_id, expected_kind, cursor):
        return None
    return available_at


def _task_data(task: Any) -> dict[str, Any] | None:
    try:
        parsed = json.loads(task.content)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _entry_is_current(entry: Any) -> bool:
    return not getattr(entry, "stale", False)


def _entry_metadata(entry: Any) -> dict[str, Any] | None:
    metadata = getattr(entry, "metadata", None)
    return metadata if isinstance(metadata, dict) else None


def _is_after_cursor(
    available_at: Any,
    entry_id: str,
    kind: str,
    cursor: CursorInput,
) -> bool:
    position = _delivery_position(available_at, entry_id)
    if position is None:
        log.warning("Skipping delivery with invalid available_at: %r", available_at)
        return False
    prior = _cursor_position(cursor, kind)
    return prior is None or position > prior


def _delivery_position(available_at: Any, entry_id: str) -> tuple[datetime, str] | None:
    timestamp = _parse_timestamp(available_at)
    if timestamp is None:
        return None
    return timestamp, entry_id


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _cursor_position(cursor: CursorInput, kind: str) -> tuple[datetime, str] | None:
    if isinstance(cursor, str):
        return _delivery_position(cursor, _CURSOR_ENTRY_CEILING)
    if not isinstance(cursor, dict):
        return None
    raw_position = cursor.get(kind)
    if not isinstance(raw_position, dict):
        return None
    return _delivery_position(
        raw_position.get("available_at"),
        str(raw_position.get("entry_id") or ""),
    )


def delivery_pull_order(timestamp: str, cursor: CursorInput) -> tuple | None:
    """Order receipts across conversations by pull time, breaking ties with their monotonic frontiers."""
    when = _parse_timestamp(timestamp)
    if when is None:
        return None
    normalized = _normalized_cursor(cursor)
    empty = (datetime.min.replace(tzinfo=timezone.utc), "")
    positions = tuple(_cursor_position(normalized, kind) or empty for kind in (*_DURABLE_KINDS, _PLANNED_RESULT))
    return when, positions


def _group_updates(updates: list[SessionUpdate]) -> dict[str, list[SessionUpdate]]:
    grouped = {kind: [] for kind in _DURABLE_KINDS}
    for update in updates:
        grouped[update.kind].append(update)
    for group in grouped.values():
        group.sort(key=lambda update: _delivery_position(update.timestamp, update.entry_id))
    return grouped


def _select_by_priority(
    grouped: dict[str, list[SessionUpdate]],
    limit: int,
) -> list[SessionUpdate]:
    selected: list[SessionUpdate] = []
    remaining = max(0, limit)
    for kind in sorted(_DURABLE_KINDS, key=lambda candidate: _PRIORITY[candidate]):
        if remaining == 0:
            break
        chosen = grouped[kind][:remaining]
        selected.extend(chosen)
        remaining -= len(chosen)
    return selected


def _advance_cursor(
    cursor: DeliveryCursor,
    grouped: dict[str, list[SessionUpdate]],
    selected: list[SessionUpdate],
    through: str | None,
) -> DeliveryCursor:
    next_cursor = cursor.copy()
    for update in selected:
        if update.planned_result:
            _advance_kind_cursor(next_cursor, _PLANNED_RESULT, update.timestamp, update.entry_id)
    selected_ids = {(update.kind, update.entry_id) for update in selected}
    for kind in _DURABLE_KINDS:
        durable = [update for update in grouped[kind] if _uses_cursor(update)]
        consumed = [
            update
            for update in durable
            if (update.kind, update.entry_id) in selected_ids
        ]
        through_position = _delivery_position(through, _CURSOR_ENTRY_CEILING)
        if len(consumed) == len(durable) and through_position is not None:
            frontier_time = str(through)
            frontier_entry_id = _CURSOR_ENTRY_CEILING
            if consumed:
                last = consumed[-1]
                last_position = _delivery_position(last.timestamp, last.entry_id)
                if last_position is not None and last_position > through_position:
                    frontier_time = last.timestamp
                    frontier_entry_id = last.entry_id
            _advance_kind_cursor(
                next_cursor,
                kind,
                frontier_time,
                frontier_entry_id,
            )
            continue
        if consumed:
            last = consumed[-1]
            _advance_kind_cursor(
                next_cursor,
                kind,
                last.timestamp,
                last.entry_id,
            )
    return next_cursor


def _advance_kind_cursor(
    cursor: DeliveryCursor,
    kind: str,
    available_at: str,
    entry_id: str,
) -> None:
    """Move one kind's frontier forward, never behind its persisted position."""
    candidate = _delivery_position(available_at, entry_id)
    current = _cursor_position(cursor, kind)
    if candidate is None or (current is not None and candidate <= current):
        return
    cursor[kind] = {
        "available_at": available_at,
        "entry_id": entry_id,
    }


def _normalized_cursor(cursor: CursorInput) -> DeliveryCursor:
    if isinstance(cursor, str):
        cursor = {
            kind: {
                "available_at": cursor,
                "entry_id": _CURSOR_ENTRY_CEILING,
            }
            for kind in _DURABLE_KINDS
        }
    if not isinstance(cursor, dict):
        cursor = {}
    normalized: DeliveryCursor = {}
    for kind in (*_DURABLE_KINDS, _PLANNED_RESULT):
        raw_position = cursor.get(kind)
        if not isinstance(raw_position, dict):
            continue
        available_at = raw_position.get("available_at")
        if _parse_timestamp(available_at) is None:
            continue
        normalized[kind] = {
            "available_at": available_at,
            "entry_id": str(raw_position.get("entry_id") or ""),
        }
    # Older logs shared one frontier. An explicit empty position distinguishes
    # the first paused pull from that legacy format, even with no jobs at all.
    if _PLANNED_RESULT not in cursor:
        normalized[_PLANNED_RESULT] = normalized.get(INVESTIGATION_RESULT, {})
    else:
        normalized.setdefault(_PLANNED_RESULT, {})
    return normalized


def _uses_cursor(update: SessionUpdate) -> bool:
    return update.kind != ACTIVE_INVESTIGATION or update.status == "failed"


def _deduplicate_updates(updates: list[SessionUpdate]) -> list[SessionUpdate]:
    unique: dict[tuple[str, str], SessionUpdate] = {}
    for update in updates:
        key = (update.kind, update.entry_id)
        current = unique.get(key)
        if current is None or (current.task_entry_id is None and update.task_entry_id is not None):
            unique[key] = update
    return list(unique.values())


def _render_update(update: SessionUpdate, user_id: str) -> str:
    if update.kind == RETURNED_RESULT:
        review = "Pending review" if update.pending_review else f"Origin review is {update.origin_review}"
        return (f"{update.source_user} at {update.origin_site} returned a result. {review}. "
                f"{update.content} {update.limitation}").strip()
    if update.kind == ACTIVE_INVESTIGATION:
        rendered = _render_active_investigation(update)
    elif update.kind == INVESTIGATION_RESULT:
        rendered = _render_investigation_result(update, user_id)
    else:
        raise ValueError(f"Unsupported session update kind: {update.kind}")
    if update.pending_review:
        if update.task_source == "explicit":
            return f"Pending review. Please review it before relying on it. {rendered}"
        return (
            "Pending review — I created this on my own, so review it before "
            f"relying on it: {rendered}"
        )
    return rendered


def _render_investigation_result(update: SessionUpdate, user_id: str) -> str:
    summary = _one_line(update.content)
    state = {"partial": "has a partial result", "blocked": "is blocked"}.get(
        update.resolution, "is complete"
    )
    if update.source_user not in {"system", user_id}:
        return f"{update.source_user.capitalize()}'s investigation {state}: {summary}"
    if update.task_source == "explicit":
        requester = update.task_requested_by
        qualifier = f"{requester} requested" if requester and requester != user_id else "you requested"
    else:
        qualifier = f"started from {_inferred_work_source(update)}"
    return f"The investigation {qualifier} {state}: {summary}"


def _render_active_investigation(update: SessionUpdate) -> str:
    """A queued, running or failed task, shown to its owner; one a colleague asked for is named as theirs."""
    description = _one_line(update.content)
    inferred = update.task_source != "explicit"
    source = _inferred_work_source(update)
    asked = f"{update.task_requested_by.capitalize()}'s" if update.task_requested_by else "Your"
    if update.status == "pending":
        lead = f"Based on {source}, an investigation is queued" if inferred else f"{asked} investigation is queued"
    elif update.status == "executing":
        lead = f"Based on {source}, an investigation is still running" if inferred else f"{asked} investigation is still running"
    else:
        lead = f"An investigation started from {source} did not complete" if inferred else f"{asked} investigation did not complete"
    return f"{lead}: {description}"


def _inferred_work_source(update: SessionUpdate) -> str:
    """Where work nobody explicitly asked for came from: a Germinate step, or a session review, the viewer's own
    or, for a task a colleague's review queued for the viewer, that colleague's."""
    if update.task_origin in {"germinate", "planning_job"}:
        return "the team's open work"
    if update.task_requested_by:
        return f"{update.task_requested_by.capitalize()}'s session"
    return "your prior session"


def _one_line(content: Any, limit: int = 240) -> str:
    text = " ".join(str(content or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"
