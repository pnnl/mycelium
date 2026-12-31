"""Carry one authorized request to its recipient and verify it again on display.

deliver freezes the exact request privately before enqueue. An inbox row is
invisible until its completion receipt exists. sent proves an earlier dispatch
even after access is withdrawn. current_item also checks today's permission.
"""

from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

from yaml import YAMLError

from opal.knowledge.planning import PREFIX, as_of, canonical, current_sources, digest, planning_time
from opal.knowledge.planning_integrity import intact, recorded_state
from opal.networking.inbox import InboxItem, InboxStore


_OPERATION = PREFIX + "delivery:"
_UNAVAILABLE = (AttributeError, LookupError, OSError, TypeError, ValueError, YAMLError)


def current_config(store, config):
    """Resolve policy from the workspace's live resolver or the supplied server configuration."""
    try:
        if store._browser_config is not None:
            return store.current_browser_config()
        return config.reload() if callable(getattr(config, "reload", None)) else config
    except _UNAVAILABLE:
        return None


def _operation(workspace_id, request_id):
    return _OPERATION + digest([workspace_id, request_id])


def intent_id(store, workspace_id, request_id):
    """Link a private command receipt to its exact worker instruction without recording an inbox ID."""
    return store.publication_entry_id(_operation(workspace_id, request_id), "intent")


def _publish(store, workspace_id, request_id, output, content):
    # Receipts are private operational history. Revoking a cited record cannot
    # erase evidence that an effect already happened and cause a second send.
    row = dict(output_id=output, entry_type="relationship", content=canonical(content),
               metadata=dict(origin="planning_delivery", workspace_id=workspace_id,
                             planning_version=1, pollinate_eligible=False))
    store.publish(_operation(workspace_id, request_id), [row], source_user="system", share_scope="private")


def _receipt(store, workspace_id, request_id, output):
    operation = _operation(workspace_id, request_id)
    entry = store.get_publication(operation, output)
    if entry is None:
        return None
    meta = entry.metadata
    if (entry.entry_type != "relationship" or entry.source_user != "system" or entry.stale
            or entry.share_scope != "private" or meta.get("origin") != "planning_delivery"
            or meta.get("workspace_id") != workspace_id or meta.get("planning_version") != 1
            or meta.get("publication_operation") != operation or meta.get("publication_output") != output
            or meta.get("revoked") or not recorded_state(store, entry)):
        raise ValueError("Invalid private delivery receipt")
    return json.loads(entry.content)


def _committed(store, workspace_id, request_id, intent):
    completion = _receipt(store, workspace_id, request_id, "sent")
    if completion is None:
        return False
    if not intent or intent["payload_digest"] != digest(intent["payload"]) or completion != digest(intent):
        raise ValueError("Mismatched delivery receipts")
    return True


def sent(store, workspace_id, request_id):
    """Return the committed delivery ID independently of current display authorization."""
    with store.locked():
        intent = _receipt(store, workspace_id, request_id, "intent")
        if _committed(store, workspace_id, request_id, intent):
            return "mycelium:" + request_id
        return None


def _addressed_item(store, workspace_id, request_id, intent):
    payload = intent["payload"]
    purpose = payload["purpose"]
    message = payload["step"]
    source = payload.get("thread_entry_id")
    if purpose == "invite":
        source = source or payload["revision"]
        message = "Invitation to consider a task. " + message
    elif purpose == "review":
        subject = payload["subject"]
        source = source or subject
        caution = "Pending review. " if intent["pending"] else ""
        message = f"{caution}Review requested for ctx:{subject}. {message}"
    elif purpose == "escalate":
        message = "A decision is requested. " + message
    if not source:
        source = (payload.get("trigger_ids") or payload["record_ids"])[0]
    return InboxItem(
        delivery_id="mycelium:" + request_id, recipient_user_id=payload["actor"], purpose=purpose,
        thread_id=payload.get("thread_id", ""), source_entry_id=source,
        material_version=payload["sources"][source], message=message,
        alternative_summary="", reason=payload["reason"], target_advanced="",
        evidence_entry_ids=tuple(payload["record_ids"]), utility=1.0, prepared_at=intent["prepared_at"],
        authoring_id=intent_id(store, workspace_id, request_id),
    )


def _mandatory(ctx, config, request_id, payload, now):
    from opal.networking import planning_effects
    from opal.networking.planning_journal import read_decision

    journal = payload["journal_id"]
    group = read_decision(ctx.store, ctx.workspace_id, payload["actor"], journal)
    if not group or group["status"] != "proposed":
        return False
    occurrence = payload.get("occurrence", "initial")
    selected = [step for step in group["steps"]
                if planning_effects.request_id(ctx.workspace_id, step, occurrence) == request_id]
    if len(selected) != 1:
        return False
    step = selected[0]
    expected = dict(step, journal_id=journal, sources=group["sources"], reason=group["reason"],
                    occurrence=occurrence)
    if canonical(expected) != canonical(dict(payload, occurrence=occurrence)):
        return False
    return planning_effects.authorized(ctx, config, journal, step, occurrence, now=now)


def _authority(ctx, config, request_id, payload, now):
    options = config.raw["planning"]
    actor = payload["actor"]
    purpose = payload["purpose"]
    contacts = options["contacts"].get(actor)
    if (config.raw.get("project", {}).get("workspace_id", ctx.workspace_id) != ctx.workspace_id
            or options["mode"] != "active" or options.get("signal") is not True
            or actor in ("system", "agent", "remote_import") or actor not in config.users
            or not isinstance(contacts, list) or purpose not in contacts):
        return False
    if "journal_id" in payload:
        return purpose in {"invite", "review", "escalate"} and _mandatory(ctx, config, request_id, payload, now)
    if purpose == "notice":
        from opal.networking.planning_effects import notice_current
        return notice_current(ctx, config, request_id, payload)
    if purpose in {"update", "escalate"}:
        from opal.networking.planning_signal import optional_current
        return optional_current(ctx, config, request_id, payload)
    return False


def _pending_subject(store, payload):
    if payload["purpose"] != "review":
        return False
    return bool(store.get_entry(payload["subject"]).metadata.get("pending_review"))


def _review_scope(store, viewer, subject):
    """An invitation to review a child cannot release other pending ancestors."""
    from opal.knowledge.knowledge_index import _EVIDENCE_LINEAGE
    from opal.knowledge.scientific_premises import premise_state

    if premise_state(store).visible_causes(subject, viewer):
        return False
    pending = store._index.connection.execute(_EVIDENCE_LINEAGE + """
        SELECT 1 FROM lineage l JOIN entry_state s ON s.entry_id=l.id
        LEFT JOIN decision_editions v ON v.decision=l.id AND v.token=l.token
        WHERE l.id!=? AND COALESCE(v.pending, s.pending_review)=1 LIMIT 1
    """, (subject, None, subject)).fetchone()
    return not pending


def _sources(ctx, payload):
    store = ctx.store
    actor = payload["actor"]
    pins = dict(payload["sources"])
    records = payload["record_ids"]
    if (not pins or not isinstance(records, list) or not records
            or not set(records).issubset(pins) or not set(payload.get("trigger_ids", [])).issubset(pins)
            or not all(intact(store, key) for key in pins)):
        return False
    if payload["purpose"] == "review":
        subject = payload["subject"]
        if subject not in records or not _review_scope(store, actor, subject):
            return False
        if not current_sources(store, {subject: pins.pop(subject)}, actor):
            return False
    return current_sources(store, pins, actor, reviewed=True)


def _permitted(ctx, config, request_id, payload, now):
    try:
        with planning_time(now):
            return (_authority(ctx, current_config(ctx.store, config), request_id, payload, now)
                    and _sources(ctx, payload))
    except _UNAVAILABLE:
        return False


def deliver(ctx, config, *, request_id, payload, now, check):
    """Reconcile an exact request under the writer lease. A changed payload is a conflict."""
    store = ctx.store
    workspace = ctx.workspace_id
    if Path(ctx.root).resolve() != store.store_path.parent.resolve() or datetime.fromisoformat(now).tzinfo is None:
        raise ValueError("Invalid delivery workspace or time")
    with store.locked():
        store.recover_pending_append()
        intent = _receipt(store, workspace, request_id, "intent")
        if intent and digest(payload) != intent["payload_digest"]:
            raise ValueError("Conflicting delivery payload")
        if _committed(store, workspace, request_id, intent):
            return "replayed", "mycelium:" + request_id
        if not _permitted(ctx, config, request_id, payload, now):
            return "held", None
        if not intent:
            intent = dict(payload=payload, payload_digest=digest(payload), prepared_at=now,
                          pending=_pending_subject(store, payload))
            check()
            _publish(store, workspace, request_id, "intent", intent)
        if _pending_subject(store, payload) != intent["pending"]:
            return "held", None
        item = _addressed_item(store, workspace, request_id, intent)
        inbox = InboxStore(ctx.root, getattr(ctx, "sessions_dir", None))
        check()
        inserted = inbox.enqueue(item)
        check()
        _publish(store, workspace, request_id, "sent", digest(intent))
        return ("delivered" if inserted else "replayed"), item.delivery_id


def committed_intent(store, workspace_id, item):
    """Authenticate a row against the private receipts. This alone never authorizes display."""
    try:
        if not item.delivery_id.startswith("mycelium:"):
            return None
        request_id = item.delivery_id.removeprefix("mycelium:")
        intent = _receipt(store, workspace_id, request_id, "intent")
        if not _committed(store, workspace_id, request_id, intent):
            return None
        if item != _addressed_item(store, workspace_id, request_id, intent):
            return None
        return intent
    except _UNAVAILABLE:
        return None


def committed_review(store, workspace_id, reference):
    """Resolve a command's original review under the store lock without reading any user's inbox."""
    from opal.networking.planning_effects import request_id

    intent = json.loads(store.get_entry(reference).content)
    payload = intent["payload"]
    key = request_id(workspace_id, payload, payload.get("occurrence", "initial"))
    if payload["purpose"] != "review" or reference != intent_id(store, workspace_id, key):
        raise ValueError("Unrelated delivery proof")
    if _receipt(store, workspace_id, key, "intent") != intent or not _committed(store, workspace_id, key, intent):
        raise ValueError("Unconfirmed delivery")
    return payload, "mycelium:" + key


def current_item(store, inbox, workspace_id, config, viewer, item, *, now=None):
    """Return one still eligible addressed item within the caller's locked snapshot."""
    if (not workspace_id or item.recipient_user_id != viewer
            or inbox._root.resolve() != store.store_path.parent.resolve()):
        return None
    intent = committed_intent(store, workspace_id, item)
    if not intent:
        return None
    payload = intent["payload"]
    request_id = item.delivery_id.removeprefix("mycelium:")
    ctx = SimpleNamespace(store=store, workspace_id=workspace_id, root=inbox._root)
    if not _permitted(ctx, config, request_id, payload, now or as_of().isoformat()):
        return None
    if _pending_subject(store, payload) != intent["pending"]:
        return None
    return item
