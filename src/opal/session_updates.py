"""Select and render prepared updates for a user opening a session.

The selector consumes one viewer-scoped Knowledge Store snapshot. Durable
availability comes from explicit ``metadata.delivery`` records, with a narrow
legacy fallback for investigations completed before that record existed. A
per-kind cursor makes bounded pulls lossless without a per-entry surfacing
ledger. The module never traverses provenance, reads Pollinate sidecars, or
calls an LLM.

Use ``select_session_update_batch`` when the caller must persist cursor state.
``select_session_updates`` is the list-only convenience surface for tests and
read-only consumers, and ``render_session_briefing`` produces the greeting.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable


log = logging.getLogger(__name__)

DELIVERY_METADATA_KEY = "delivery"
DELIVERY_STATUS_AVAILABLE = "available"
INVESTIGATION_RESULT = "investigation_result"
ACTIVE_INVESTIGATION = "active_investigation"

_ACTIVE_STATUSES = {"pending", "executing", "failed"}
_DURABLE_KINDS = (
    INVESTIGATION_RESULT,
    ACTIVE_INVESTIGATION,
)
_PRIORITY = {
    INVESTIGATION_RESULT: 0,
    ACTIVE_INVESTIGATION: 1,
}
_CURSOR_ENTRY_CEILING = "\uffff"

DeliveryCursor = dict[str, dict[str, str]]
CursorInput = str | dict[str, Any] | None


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
    pending_review: bool = False
    resolution: str | None = None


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
) -> SessionUpdateBatch:
    """Select a bounded pull and return the per-kind cursor it safely consumed.

    ``through`` is the snapshot boundary. A kind advances through that boundary
    only when every eligible update of that kind fit in the batch. Otherwise it
    advances only through the last selected update, including its entry-id
    tie-breaker.
    """
    by_id = {entry.entry_id: entry for entry in entries}
    updates = _investigation_updates(entries, by_id, user_id, cursor)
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


def _investigation_updates(
    entries: list[Any],
    by_id: dict[str, Any],
    user_id: str,
    cursor: CursorInput,
) -> list[SessionUpdate]:
    updates: list[SessionUpdate] = []
    for task in entries:
        if getattr(task, "entry_type", None) != "background_task":
            continue
        task_data = _task_data(task)
        if not task_data or not task_data.get("pending_investigation"):
            continue

        raw_scope = task_data.get("scope")
        scope = raw_scope if isinstance(raw_scope, dict) else {}
        metadata = _entry_metadata(task)
        if metadata is None:
            continue
        status = metadata.get("investigation_status") or "pending"
        if status == "completed":
            update = _completed_investigation_update(
                task,
                by_id,
                scope,
                metadata,
                user_id,
                cursor,
            )
            if update is not None:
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
) -> SessionUpdate | None:
    finding_id = metadata.get("investigation_finding_id")
    finding = by_id.get(finding_id)
    if finding is None or not _entry_is_current(finding):
        return None

    finding_metadata = _entry_metadata(finding)
    if finding_metadata is None:
        return None
    delivery = finding_metadata.get(DELIVERY_METADATA_KEY)
    if isinstance(delivery, dict):
        available_at = _matching_delivery_time(
            finding,
            delivery,
            INVESTIGATION_RESULT,
            user_id,
            cursor,
        )
        if available_at is None:
            return None
        task_entry_id = delivery.get("source_task_id") or task.entry_id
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
        task_entry_id = task.entry_id

    return SessionUpdate(
        kind=INVESTIGATION_RESULT,
        entry_id=finding.entry_id,
        timestamp=available_at,
        source_user=finding.source_user,
        content=finding.content,
        task_entry_id=task_entry_id,
        task_source=scope.get("source"),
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
    cursor: CursorInput,
    grouped: dict[str, list[SessionUpdate]],
    selected: list[SessionUpdate],
    through: str | None,
) -> DeliveryCursor:
    next_cursor = _normalized_cursor(cursor)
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
        if _parse_timestamp(cursor) is None:
            return {}
        return {
            kind: {
                "available_at": cursor,
                "entry_id": _CURSOR_ENTRY_CEILING,
            }
            for kind in _DURABLE_KINDS
        }
    if not isinstance(cursor, dict):
        return {}
    normalized: DeliveryCursor = {}
    for kind in _DURABLE_KINDS:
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
    if update.kind == ACTIVE_INVESTIGATION:
        rendered = _render_active_investigation(update)
    elif update.kind == INVESTIGATION_RESULT:
        rendered = _render_investigation_result(update, user_id)
    else:
        raise ValueError(f"Unsupported session update kind: {update.kind}")
    if update.pending_review:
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
    qualifier = "you requested" if update.task_source == "explicit" else "started from your prior session"
    return f"The investigation {qualifier} {state}: {summary}"


def _render_active_investigation(update: SessionUpdate) -> str:
    description = _one_line(update.content)
    inferred = update.task_source != "explicit"
    if update.status == "pending":
        lead = "Based on your prior session, an investigation is queued" if inferred else "Your investigation is queued"
    elif update.status == "executing":
        lead = "Based on your prior session, an investigation is still running" if inferred else "Your investigation is still running"
    else:
        lead = "An investigation started from your prior session did not complete" if inferred else "Your investigation did not complete"
    return f"{lead}: {description}"


def _one_line(content: Any, limit: int = 240) -> str:
    text = " ".join(str(content or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"
