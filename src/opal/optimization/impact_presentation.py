"""Resolve recipient-private delivery presentation from the authenticated recipient's session logs.

Signal owns eligibility and the private inbox. MCP already records the delivery IDs
it surfaces. A visible browser item appends a presentation event to its recipient's
session through apply_action. presentation_for_response joins a linked response to
its earliest receipt across both channels under the same workspace lock.
"""
from datetime import datetime

from opal.optimization.browser_command_validation import CommandError, digest
from opal.networking.inbox import InboxStore, _read_jsonl
from opal.networking.signal_stage import current_items
from opal.workspace_writer import writer_for


def _events(sessions_dir, viewer):
    for path in sorted((sessions_dir / viewer).glob("*.jsonl")):
        with writer_for(path).lock:
            events = _read_jsonl(path)
        for index, event in enumerate(events):
            yield (path.name, index), event


def _receipt(events, item, request_id=None):
    first = None
    seen = False
    for position, event in events:
        kind = event.get("event")
        if kind in {"delivery_presented", "delivery_present_retry"}:
            if request_id and event.get("request_id") == request_id:
                if event.get("delivery_id") != item.delivery_id:
                    raise CommandError(409, "request_id_reused")
                seen = True
            if kind != "delivery_presented" or event.get("delivery_id") != item.delivery_id:
                continue
            channel = "browser"
        elif kind == "turn" and event.get("role") == "assistant" and item.delivery_id in (event.get("surfaced_delivery_ids") or []):
            channel = "mcp"
        else:
            continue
        try:
            timestamp = event["timestamp"]
            at = datetime.fromisoformat(timestamp)
            if at.tzinfo is None or at < datetime.fromisoformat(item.prepared_at):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        candidate = (at, channel, position, timestamp)
        if first is None or candidate < first:
            first = candidate
    return (dict(presented_at=first[3], channel=first[1]) if first else None), seen


def current_delivery(store, inbox, viewer, delivery_id, *, workspace_id=None, config=None, now=None):
    """Read the requested current Signal item for this recipient under the caller's store lock."""
    prepared = (row for row in inbox.prepared_items(viewer) if row.delivery_id == delivery_id)
    item = next(current_items(store, inbox, viewer, prepared, workspace_id=workspace_id,
                              config=config, now=now), None)
    if item is None:
        raise CommandError(404, "not_found")
    return item


def record_presentation(manager, viewer, body, *, config=None):
    item = current_delivery(manager._store, manager._inbox, viewer, body["delivery_id"],
                            workspace_id=manager._workspace_id, config=config or manager._project_config,
                            now=manager._now().isoformat())
    first, replay = _receipt(_events(manager._sessions_dir, viewer), item, body["request_id"])
    if replay and first is None:
        raise CommandError(409, "presentation_time_unavailable")
    if not replay:
        key = manager._session_key(viewer)
        if key not in manager._active_sessions:
            manager._open_session(viewer, pull_updates=False)
        writer = manager._active_sessions[key]._file_writer
        now = manager._now().isoformat()
        if first is None and datetime.fromisoformat(now) < datetime.fromisoformat(item.prepared_at):
            raise CommandError(409, "presentation_precedes_preparation")
        event = "delivery_present_retry" if first else "delivery_presented"
        writer._write_event(dict(event=event, timestamp=now, request_id=body["request_id"], delivery_id=item.delivery_id))
        if first is None:
            first = dict(channel="browser", presented_at=now)
    return dict(request_id=body["request_id"], delivery_id=item.delivery_id, **first)


def apply_action(ctx, viewer, body):
    """Validate the browser acknowledgement and serialize it with the recipient's MCP pulls."""
    try:
        if viewer == "system" or viewer not in ctx.project_config.users or ctx.session_mgr._workspace_id != ctx.workspace_id:
            raise CommandError(404, "not_found")
        if not isinstance(body, dict) or set(body) != {"action", "request_id", "delivery_id"} or body["action"] != "delivery.present":
            raise CommandError(422, "invalid_command")
        if any(not isinstance(v, str) or not v.strip() or len(v) > 256 for v in body.values()):
            raise CommandError(422, "invalid_field")
        return 200, ctx.session_mgr.present_browser_delivery(viewer, body, conversation_id="member-conversation",
                                                            config=ctx.project_config)
    except CommandError as error:
        return error.status, error.body


def presentation_for_response(ctx, viewer, decision, row):
    """Return the earliest eligible receipt only to the owner who explicitly used this delivery."""
    if viewer != decision.source_user or viewer != row.get("actor") or viewer not in ctx.project_config.users:
        return None
    with ctx.store.locked():
        operation = row.get("operation")
        if not operation or row.get("action") != "decision.respond":
            return None
        receipt = ctx.store.get_publication(operation, "receipt", source_user=viewer)
        if not receipt or not ctx.store._index.context_lineage(receipt.entry_id, viewer, "team", None)[0]:
            return None
        binding = receipt.metadata.get("delivery_binding")
        if not binding:
            return None
        inbox = InboxStore(ctx.root, ctx.sessions_dir)
        for item in inbox.prepared_items(viewer):
            if digest([operation, item.delivery_id]) != binding:
                continue
            if item.planned:
                from opal.networking.planning_delivery import committed_intent
                from opal.optimization.impact_responses import planning_response
                if not committed_intent(ctx.store, ctx.workspace_id, item):
                    return None
                key = (row.get("eligibility") or {}).get("id")
                journal = ctx.store.get_visible_entry(key, viewer) if key else None
                if not journal or not planning_response(ctx, viewer, decision, row, receipt, journal):
                    return None
            elif not next(current_items(ctx.store, inbox, viewer, [item]), None):
                return None
            first, _ = _receipt(_events(ctx.sessions_dir, viewer), item)
            if first and datetime.fromisoformat(first["presented_at"]) <= datetime.fromisoformat(row["timestamp"]):
                return dict(delivery_id=item.delivery_id, **first)
    return None
