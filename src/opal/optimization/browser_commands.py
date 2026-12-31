"""Apply explicit, viewer-authorized browser commands to a workspace's authoritative store.

Each editing command first publishes a requester-private receipt with the validated write plan.
The target rewrite carries its revision marker, while appended records use deterministic
publication IDs. A retry finishes any remaining writes and returns the original acknowledgement.
The existing investigation queue owns its own atomic task receipt. Start with apply_browser_command.
"""

from __future__ import annotations

import hashlib
import json

from opal.optimization.browser_command_records import apply_change, prepare_change, reference_ids, require_access
from opal.optimization.browser_command_validation import CommandError, digest, validate_command


def _queue_operation(ctx, viewer, request_id):
    # This is the operation identity of the queue's atomic task receipt.
    raw = json.dumps([ctx.workspace_id, viewer, request_id], separators=(",", ":"), allow_nan=False)
    return "browser-investigation:" + hashlib.sha256(raw.encode()).hexdigest()


def _accept(ctx, viewer, operation, payload, plan):
    body = dict(request_id=payload["request_id"], outcome="applied", record_id=plan["id"],
                record_token=plan["token"])
    meta = dict(action=payload["action"], actor=viewer, request_id=payload["request_id"],
                target_id=payload.get("target_id"), target_version=payload.get("record_token"),
                payload_digest=digest(payload), acknowledgement=body, plan=plan, outcome="prepared")
    if payload.get("delivery_id"):
        meta["delivery_binding"] = digest([operation, payload["delivery_id"]])
        if payload["delivery_id"].startswith("mycelium:"):
            from opal.networking.planning_delivery import intent_id
            key = payload["delivery_id"].removeprefix("mycelium:")
            meta["planning_delivery"] = intent_id(ctx.store, ctx.workspace_id, key)
    refs = reference_ids(payload)
    if payload["action"] == "decision.respond":
        history = plan["updates"]["browser_history"][-1]
        refs = list(dict.fromkeys([*refs, *(ref["id"] for ref in history.get("required_basis", []))]))
    output = dict(output_id="receipt", entry_type="relationship", content="Browser command",
                  share_scope="private", derived_from=refs, metadata=meta)
    receipt_id, = ctx.store.publish(operation, [output], source_user=viewer)
    return ctx.store.get_entry(receipt_id)


def _check_access(ctx, viewer, payload, receipt):
    for entry_id in reference_ids(payload):
        require_access(ctx.store, viewer, entry_id)
    if receipt is not None:
        require_access(ctx.store, viewer, receipt.entry_id)
        if receipt.metadata["payload_digest"] != digest(payload):
            raise CommandError(409, "request_id_reused")


def _first_write_exists(ctx, viewer, operation, payload, plan):
    if "updates" not in plan:
        return ctx.store.get_publication(operation, "record", source_user=plan.get("author", viewer)) is not None
    target = require_access(ctx.store, viewer, plan["id"])
    if "review" in plan:
        return ctx.store.has_change_action(target.entry_id, operation)
    return any(row["request_id"] == payload["request_id"] for row in target.metadata.get("browser_history", []))


def _editing_command(ctx, viewer, payload, operation, receipt, reader, ruling=None):
    recovering = receipt is not None
    if receipt is None:
        plan = prepare_change(ctx, viewer, payload, operation, reader, ruling=ruling)
        receipt = _accept(ctx, viewer, operation, payload, plan)
    state = receipt.metadata
    if state["outcome"] == "prepared":
        plan = state["plan"]
        # A crash may leave an accepted intent without its first domain write.
        # Validate the live inputs again in that case before completing the intent.
        if recovering and not _first_write_exists(ctx, viewer, operation, payload, plan):
            prepare_change(ctx, viewer, payload, operation, reader, ruling=ruling)
        apply_change(ctx, viewer, operation, plan, payload.get("record_token"), reader)
        ctx.store.update_entry_metadata_fields(receipt.entry_id, {"outcome": "applied", "plan": None})
    body = state["acknowledgement"]
    require_access(ctx.store, viewer, body["record_id"])
    return 200, body


def _record_rejection(ctx, viewer, payload, status, body):
    if status not in {403, 404, 409, 422}:
        return
    code = body["error"]["code"]
    identity = digest([ctx.workspace_id, viewer, digest(payload), code])
    metadata = dict(action=payload["action"], actor=viewer, request_id=payload["request_id"],
                    target_id=payload.get("target_id") if status != 404 else None,
                    target_version=payload.get("record_token") if status != 404 else None,
                    payload_digest=digest(payload), outcome="rejected", status=status, code=code)
    row = dict(output_id="rejection", entry_type="relationship", content="Browser command rejected",
               share_scope="private", metadata=metadata)
    ctx.store.publish("browser-rejection:" + identity, [row], source_user=viewer)


def _dispatch(ctx, viewer, payload, reader_factory, ruling=None):
    # An accepted receipt may still be a partial append after a process exit.
    # Finish it before deciding whether to mint a new timestamped write plan.
    ctx.store.recover_pending_append()
    operation = "browser-command:" + digest([ctx.workspace_id, viewer, payload["request_id"]])
    receipt = ctx.store.get_publication(operation, "receipt", source_user=viewer)
    _check_access(ctx, viewer, payload, receipt)
    if payload["action"] == "investigate":
        from opal.optimization.browser_queue import enqueue_browser_investigation
        return enqueue_browser_investigation(ctx, viewer, payload)
    queue_id = _queue_operation(ctx, viewer, payload["request_id"])
    if ctx.store.get_publication(queue_id, "task", source_user=viewer):
        raise CommandError(409, "request_id_reused")
    if reader_factory is None:
        from opal.optimization.browser_reader import BrowserReader
        reader_factory = BrowserReader
    return _editing_command(ctx, viewer, payload, operation, receipt, reader_factory(ctx, viewer), ruling)


def apply_browser_command(ctx, viewer, payload, *, reader_factory=None):
    """Return the HTTP status and JSON outcome for a server-authenticated member."""
    return _apply_command(ctx, viewer, payload, reader_factory=reader_factory)


def apply_session_decision(ctx, viewer, payload, ruling):
    """Apply a journal-validated conversational ruling through the same compare-and-write as a browser decision."""
    return _apply_command(ctx, viewer, payload, ruling=ruling)


def _apply_command(ctx, viewer, payload, *, reader_factory=None, ruling=None):
    try:
        if not isinstance(viewer, str) or viewer == "system" or viewer not in ctx.project_config.users:
            raise CommandError(404, "not_found")
        validate_command(payload)
        if payload['request_id'].startswith('session-ruling-') != (ruling is not None):
            raise CommandError(403, "reserved_request")
        with ctx.store.locked():
            try:
                status, body = _dispatch(ctx, viewer, payload, reader_factory, ruling)
            except CommandError as error:
                status, body = error.status, error.body
            except KeyError:
                error = CommandError(404, "not_found")
                status, body = error.status, error.body
            _record_rejection(ctx, viewer, payload, status, body)
            return status, body
    except CommandError as error:
        return error.status, error.body
    except KeyError:
        error = CommandError(404, "not_found")
        return error.status, error.body
