"""Prepare and persist attributed corrections and explicit conditional decisions.

Each accepted change has a deterministic publication identity or an atomic revision
marker on the owned record. The browser reader supplies the same version identity
used for command acknowledgements. Start with prepare_change and apply_change.
"""

from copy import deepcopy
from datetime import datetime, timezone

from opal.knowledge.authoritative_changes import effective_version, finding_beneficiary, generated_finding, replacement_authority
from opal.optimization.browser_command_publication import publish_qualification
from opal.optimization.browser_command_validation import CommandError, digest
from opal.knowledge.knowledge_store import Entry, VALID_SHARE_SCOPES


def require_access(store, viewer, entry_id):
    visible, _ = store._index.context_lineage(entry_id, viewer, "team", None)
    if not visible:
        raise CommandError(404, "not_found")
    return store.get_entry(entry_id)


def reference_ids(payload):
    ids = [item["id"] for item in payload.get("evidence", [])]
    ids.extend(payload[field]["id"] for field in ("discovery_ref", "estimate_ref") if field in payload)
    if "target_id" in payload:
        ids.insert(0, payload["target_id"])
    return list(dict.fromkeys(ids))


def _check_target(ctx, viewer, payload, reader):
    entry = require_access(ctx.store, viewer, payload["target_id"])
    current = reader.record(entry.entry_id)["record"]
    if entry.entry_type == "thread" and entry.metadata.get("thread_state", {}).get("thread_id"):
        latest = ctx.store._index.connection.execute(
            "SELECT entry_id FROM thread_latest WHERE thread_id=?",
            (entry.metadata["thread_state"]["thread_id"],),
        ).fetchone()
        if latest and latest["entry_id"] != entry.entry_id:
            try:
                newer = reader.record(latest["entry_id"])["record"]
            except KeyError:
                newer = None
            raise CommandError(409, "stale_version", newer)
    if current.get("id") != entry.entry_id or current.get("record_token") != payload["record_token"]:
        raise CommandError(409, "stale_version", current)
    if entry.entry_type == "decision" and current.get("record_token") != _token(ctx, entry):
        raise CommandError(409, "stale_version", current)
    if "target_version" in payload and effective_version(entry) != payload["target_version"]:
        raise CommandError(409, "stale_version", current)
    if entry.stale or payload["action"] not in current.get("permissions", []):
        raise CommandError(403, "forbidden")
    return entry, current


def _check_basis(ctx, viewer, payload, entry, current, reader):
    scope = payload.get("scope", entry.share_scope)
    supported = VALID_SHARE_SCOPES if payload["action"] == "finding.replace" else {"workspace", "private"}
    if scope not in supported:
        raise CommandError(403, "forbidden_scope")
    refs = []
    for item in payload.get("evidence", []):
        record = require_access(ctx.store, viewer, item["id"])
        projection = reader.record(record.entry_id)["record"]
        if payload["action"] == "decision.respond" and record.entry_type == "thread":
            latest = ctx.store._index.connection.execute(
                "SELECT entry_id FROM thread_latest WHERE thread_id=?", (record.metadata.get("thread_state", {}).get("thread_id"),)
            ).fetchone()
            if latest and latest["entry_id"] != record.entry_id:
                raise CommandError(409, "stale_evidence")
        if projection.get("record_token") != item["record_token"] or record.stale:
            raise CommandError(409, "stale_evidence", projection)
        refs.append({**item, "scope": record.share_scope})
    exposed = set(reference_ids(payload))
    for link in current.get("qualifications", []):
        exposed.update([link["id"], link["relationship_id"]])
    for reason in current.get("reasons", ()):
        for key in ("source_id", "correcting_record_id", "relationship_id"):
            if key in reason:
                exposed.add(reason[key])
    for source_id in exposed:
        if ctx.store._index.lineage_access(source_id, viewer)[1] and scope != "private":
            raise CommandError(403, "private_basis")
        if scope in {"org", "federation", "public"} and not ctx.store._index.lineage_permits_scope(source_id, scope):
            raise CommandError(403, "narrower_basis")
    if payload["action"] == "contribute":
        material = _material_basis(ctx, viewer, entry, current)
        if not material:
            raise CommandError(422, "material_basis_unavailable")
        # The target itself is already a version-checked citation. For an atomic
        # human-authored claim it is the primary material, beside the submitted evidence.
        if material.isdisjoint(reference_ids(payload)):
            raise CommandError(422, "material_evidence_required")
    return refs


def _material_basis(ctx, viewer, entry, current):
    from opal.optimization.browser_record_reader import RECORD_TYPES

    direct = set(entry.derived_from)
    direct.update(entry.metadata.get("thread_state", {}).get("material_evidence_ids", []))
    direct.update(item["id"] for item in current.get("evidence", []))
    if not direct and entry.entry_type in {"observation", "hypothesis", "open_question"}:
        return {entry.entry_id}
    material = set()
    pending = list(direct)
    visited = set()
    while pending:
        ref = pending.pop()
        if ref in visited:
            continue
        visited.add(ref)
        if len(visited) > 5000:
            raise CommandError(422, "material_basis_unavailable")
        source = require_access(ctx.store, viewer, ref)
        if source.stale:
            continue
        if source.entry_type in RECORD_TYPES:
            material.add(ref)
        else:
            pending.extend(source.derived_from)
    return material


def _decision_fields(payload):
    return {"effective_text": payload["text"], "condition": payload["condition"],
            "rationale": payload["rationale"], "audience": payload["audience"],
            "decision_state": "active"}


def prepare_change(ctx, viewer, payload, operation, reader, *, ruling=None):
    """Check exact target and evidence versions under the store lock and freeze the write."""
    action = payload["action"]
    clock = getattr(getattr(ctx, "session_mgr", None), "_now", None)
    now = (clock() if clock else datetime.now(timezone.utc)).isoformat()
    source = {"request_id": payload["request_id"], "actor": viewer, "action": action,
              "target_id": payload.get("target_id"), "target_token": payload.get("record_token"),
              "reason": payload.get("reason", payload.get("rationale")), "timestamp": now}
    common = {"browser_revision": operation, "browser_updated_at": now}
    if ruling:
        common.update(ruling)
        source.update(session_id=ruling['session_id'], review_operation=ruling['session_review_operation'])
    if action == "decision.create":
        metadata = {**common, **_decision_fields(payload), "decision_version": 1, "pending_review": payload["scope"] == "workspace",
                    "browser_history": [source]}
        return _new_record(ctx, viewer, operation, "decision", payload["text"], payload["scope"], [], metadata)
    entry, current = _check_target(ctx, viewer, payload, reader)
    if action in {"finding.review", "trial.review"}:
        clearance = {}
        if action == "trial.review":
            from opal.distributed.trial_edition import HELD, preview
            try:
                item, binding = preview(ctx, viewer, entry, payload["destination"])
            except HELD:
                raise CommandError(403, "edition_unavailable") from None
            if item["token"] != payload["edition_token"]:
                raise CommandError(409, "stale_edition")
            clearance["edition"] = binding
        updates = {}
        if entry.metadata.get("pending_review"):
            updates = dict(pending_review=False, reviewed_by=viewer, reviewed_at=now)
        reviewed = deepcopy(entry)
        reviewed.metadata.update(updates)
        return dict(id=entry.entry_id, updates=updates, token=_token(ctx, reviewed),
                    review=dict(kind="finding.review", actor=viewer, version=effective_version(entry), operation=operation, at=now, **clearance))
    source["scope"] = entry.share_scope
    source["evidence"] = _check_basis(ctx, viewer, payload, entry, current, reader)
    if action == "finding.replace":
        return _replacement(ctx, viewer, entry, operation, payload, source, common)
    if action == "contribute":
        metadata = {**common, "capture": "explicit", "browser_contribution": source,
                    "relation": payload["relation"], "pending_review": True}
        plan = _new_record(ctx, viewer, operation, "interpretation", payload["text"], payload["scope"],
                           reference_ids(payload), metadata)
        plan["edge"] = dict(output_id="qualification", entry_type="relationship", content=payload["reason"],
                            derived_from=[plan["id"], entry.entry_id], share_scope=payload["scope"],
                            metadata=dict(predicate=payload["relation"], source_id=plan["id"],
                                          target_id=entry.entry_id, target_token=payload["record_token"], pending_review=True))
        return plan
    if entry.source_user != viewer or current["authorship"]["producer"] != "member":
        raise CommandError(403, "forbidden")
    if entry.share_scope not in {"private", "workspace"}:
        raise CommandError(403, "forbidden_scope")
    changes = dict(common)
    if action == "revise":
        field = {"hypothesis": "statement", "open_question": "need"}.get(entry.entry_type)
        if not field:
            raise CommandError(403, "forbidden")
        changes.update({field: payload["text"], "pending_review": True})
    else:
        if entry.entry_type != "decision" or entry.metadata.get("decision_state") in ("resolved", "reversed"):
            raise CommandError(409, "decision_inactive")
        if action == "decision.respond":
            _record_response(ctx, viewer, entry, current, payload, source, changes)
        elif action == "decision.revise":
            if payload["scope"] != entry.share_scope:
                raise CommandError(403, "scope_change_forbidden")
            changes.update(_decision_fields(payload))
        else:
            changes.update(decision_state="resolved", rationale=payload["rationale"])
            if ruling:
                changes.update(decision_state="reversed", effective_text=ruling['source_excerpt'],
                               condition=entry.metadata.get('condition', ''),
                               limitations=entry.metadata.get('limitations', ''))
        if ruling:
            changes['replaces_version'] = effective_version(entry)
            changes['replaces_record_sha256'] = digest(entry.to_dict())
        changes.update(decision_version=int(entry.metadata.get("decision_version", 1)) + 1, pending_review=True)
    source["previous_text"] = current["text"]
    source["previous_decision"] = ({**current["decision"], "pending_review": current["pending_review"]}
                                   if current.get("decision") else None)
    source["previous_pending_review"] = current["pending_review"]
    if entry.entry_type == "decision":
        from opal.optimization.impact_decision_history import preserve_decision_basis
        preserve_decision_basis(entry, changes, source, workspace_id=ctx.workspace_id)
    changes["browser_history"] = [*entry.metadata.get("browser_history", []), source]
    updated = deepcopy(entry)
    updated.metadata.update(changes)
    plan = dict(id=entry.entry_id, updates=changes, token=_token(ctx, updated),
                change=dict(kind=action, actor=viewer, operation=operation, target_id=entry.entry_id,
                            target_version=effective_version(entry), target_token=payload["record_token"]))
    if action == "revise":
        # Already-processed hypotheses do not reenter Pollinate after a metadata rewrite.
        plan["correction"] = dict(output_id="correction", entry_type="interpretation", content=payload["text"],
                                  derived_from=reference_ids(payload), share_scope=entry.share_scope,
                                  metadata=dict(capture="explicit", browser_contribution=source, pending_review=True))
    return plan


def _record_response(ctx, viewer, entry, current, payload, source, changes):
    from opal.optimization.impact_responses import response_basis

    if payload["target_id"] in {item["id"] for item in payload["evidence"]}:
        raise CommandError(422, "independent_evidence_required")
    before = current["text"]
    after = payload["text"]
    keep = payload["disposition"] == "keep"
    if (keep and before != after) or (not keep and before.split() == after.split()):
        raise CommandError(422, "disposition_text_mismatch")
    source.update(response_basis(ctx, viewer, entry, payload))
    if source.get("selected_option"):
        changes["selected_option"] = source["selected_option"]
    prior = int(entry.metadata.get("decision_version", 1))
    source.update(disposition=payload["disposition"], resulting_text=after, prior_version=prior,
                  decision_version=prior + 1, operation=changes["browser_revision"])
    changes.update(effective_text=after, rationale=payload["rationale"])


def _replacement(ctx, viewer, entry, operation, payload, source, common):
    authority = replacement_authority(ctx.store, ctx.project_config, viewer, entry)
    if not authority:
        raise CommandError(403, "forbidden")
    replacement = dict(kind="finding.replace", actor=viewer, authority=authority,
                       operation=operation, target_id=entry.entry_id, target_version=effective_version(entry),
                       target_token=payload["record_token"])
    metadata = {**common, "pending_review": True, "replacement_intent": replacement,
                "replacement_basis": source}
    if generated_finding(entry):
        metadata.update(system_generated=True, producer=entry.metadata.get("producer", "agent"),
                        derived_from_user=finding_beneficiary(entry))
    plan = _new_record(ctx, entry.source_user, operation, "finding", payload["text"], entry.share_scope,
                       reference_ids(payload), metadata)
    plan["author"] = entry.source_user
    plan["replacement"] = {**replacement, "replacement_id": plan["id"],
                            "replacement_version": plan["version"]}
    plan["edge"] = dict(output_id="qualification", entry_type="relationship", content=payload["reason"],
                        share_scope=entry.share_scope, derived_from=[plan["id"], entry.entry_id],
                        metadata=dict(predicate="refines", source_id=plan["id"], target_id=entry.entry_id,
                                      target_token=payload["record_token"], pending_review=True))
    return plan


def _token(ctx, entry):
    from opal.optimization.browser_record_reader import record_token
    return record_token(ctx.workspace_id, entry)


def _new_record(ctx, viewer, operation, kind, content, scope, refs, metadata):
    entry_id = ctx.store.publication_entry_id(operation, "record", source_user=viewer)
    entry = Entry(kind, content, viewer, refs, entry_id, "", metadata,
                  share_scope=scope, source_hub=ctx.store.hub_id)
    output = dict(output_id="record", entry_type=kind, content=content, share_scope=scope,
                  derived_from=refs, metadata=metadata)
    return dict(id=entry_id, output=output, token=_token(ctx, entry), version=effective_version(entry))


def apply_change(ctx, viewer, operation, plan, target_token, reader):
    if "review" in plan:
        entry = require_access(ctx.store, viewer, plan["id"])
        if not ctx.store.has_change_action(entry.entry_id, operation):
            entry.metadata.update(plan["updates"])
            ctx.store._replace_entry(entry, change_context=plan["review"])
        return
    if "updates" in plan:
        entry = require_access(ctx.store, viewer, plan["id"])
        already_applied = any(row["request_id"] == plan["updates"]["browser_history"][-1]["request_id"]
                              for row in entry.metadata.get("browser_history", []))
        if not already_applied:
            current = reader.record(entry.entry_id)["record"]
            if current.get("record_token") != target_token:
                raise CommandError(409, "stale_version", current)
            ctx.store.update_entry_metadata_fields(entry.entry_id, plan["updates"], change_context=plan.get("change"))
        if "correction" in plan:
            ctx.store.publish(operation, [plan["correction"]], source_user=viewer)
        return
    if "edge" in plan:
        publish_qualification(ctx.store, operation, viewer, plan)
    else:
        ctx.store.publish(operation, [plan["output"]], source_user=viewer)
