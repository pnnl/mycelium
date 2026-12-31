"""Publish versioned planning estimates and documented outcomes for a workspace decision.

Each accepted command appends one immutable relationship under the browser request
identity. Its content freezes the decision, source versions and inputs, and its
ancestry enforces their inherited visibility. Use apply_action for writes,
validate_estimate_choice inside an owner response, and economics_for for reads.
"""
from datetime import datetime, timezone
import json

from opal.optimization.browser_command_records import require_access
from opal.optimization.browser_command_validation import CommandError, digest
from opal.optimization.browser_record_reader import record_token
from opal.optimization.impact_effort import MODEL, OPTIONS, actual_variance, forecast_change, measures, validate_inputs

_COMMON = {"action", "request_id", "target_id", "record_token"}
_FIELDS = {
    "economics.save": _COMMON | {"previous", "objective", "discoveries", "inputs", "sources"},
    "economics.observe": _COMMON | {"estimate", "response", "support", "observed_hours", "unit", "period"},
}


def _member(ctx, viewer):
    if not isinstance(viewer, str) or viewer == "system" or viewer not in ctx.project_config.users:
        raise CommandError(404, "not_found")


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 512


def _ref(ctx, entry):
    return {"id": entry.entry_id, "record_token": record_token(ctx.workspace_id, entry)}


def _checked_ref(ctx, viewer, ref, *, current=True):
    if not isinstance(ref, dict) or set(ref) != {"id", "record_token"} or not all(map(_text, ref.values())):
        raise CommandError(422, "invalid_references")
    entry = require_access(ctx.store, viewer, ref["id"])
    if current and (entry.stale or _ref(ctx, entry) != ref):
        raise CommandError(409, "stale_version")
    return entry


def _visible(ctx, viewer, entry_id):
    return ctx.store._index.context_lineage(entry_id, viewer, "team", None)[0]


def _fact(ctx, entry, kind):
    if entry.entry_type != "relationship" or entry.metadata.get("origin") != kind:
        return None
    operation = entry.metadata.get("publication_operation", "")
    if not operation.startswith("browser-command:") or entry.metadata.get("publication_output") != "receipt":
        return None
    if ctx.store.publication_entry_id(operation, "receipt", source_user=entry.source_user) != entry.entry_id:
        return None
    data = json.loads(entry.content)
    return data if data.get("model") == MODEL else None


def _latest(ctx, viewer, decision, kind):
    rows = ctx.store.read_entries(entry_type="relationship", related_to=decision.entry_id, viewer=viewer)
    for entry in reversed(rows):
        if not _visible(ctx, viewer, entry.entry_id):
            continue
        fact = _fact(ctx, entry, kind)
        if fact and fact["decision"]["id"] == decision.entry_id:
            return entry, fact
    return None, None


def _objective(ctx, viewer, decision, ref):
    if not decision.metadata.get("objective_id") and ref is None:
        return None
    from opal.knowledge.workspace_objectives import decision_objective
    current = decision_objective(ctx.store, ctx.workspace_id, viewer, decision)
    if ref is None:
        if current:
            raise CommandError(409, "current_objective_required")
        return None
    row = _checked_ref(ctx, viewer, ref)
    if not current or current["revision"] != row.entry_id:
        raise CommandError(409, "stale_objective")
    return {"id": current["id"], "revision": row.entry_id}


def _discoveries(ctx, viewer, rows, objective):
    if not isinstance(rows, list) or len(rows) > 32:
        raise CommandError(422, "invalid_discoveries")
    seen = {}
    for ref in rows:
        if not isinstance(ref, dict) or set(ref) != {"id", "record_token"} or not all(map(_text, ref.values())):
            raise CommandError(422, "invalid_references")
        require_access(ctx.store, viewer, ref["id"])
        from opal.optimization.impact_discovery import discovery_for
        discovery = discovery_for(ctx.store, ctx.workspace_id, viewer, ref["id"])
        if (not discovery or discovery["operator_mode"] not in ("live", "replay")
                or discovery["record_token"] != ref["record_token"]
                or discovery.get("objective_ref") != objective):
            raise CommandError(409, "stale_discovery")
        if discovery["id"] in seen:
            raise CommandError(422, "duplicate_reference")
        seen[discovery["id"]] = ref
    return list(seen)


def _sources(ctx, viewer, inputs, sources):
    if not isinstance(sources, dict) or set(sources) != set(inputs):
        raise CommandError(422, "input_provenance_required")
    references = []
    for field, source in sources.items():
        if source in ("human_estimate", "illustrative"):
            continue
        if source != "workspace_default":
            raise CommandError(422, "invalid_input_source")
        defaults = getattr(ctx.project_config, "raw", {}).get("planning_defaults") or {}
        ref = defaults.get("revision")
        entry = _checked_ref(ctx, viewer, ref)
        values = entry.metadata.get("planning_defaults") or {}
        if entry.source_user != "system" or field not in values or values[field] != inputs[field]:
            raise CommandError(409, "stale_planning_default")
        references.append(ref)
    return list({ref["id"]: ref for ref in references}.values())


def _estimate(ctx, viewer, decision, body):
    baseline = decision.metadata.get("selected_option")
    if baseline not in OPTIONS or decision.metadata.get("decision_state", "active") != "active":
        raise CommandError(409, "active_planning_option_required")
    validate_inputs(body["inputs"])
    previous, _ = _latest(ctx, viewer, decision, "impact_estimate")
    previous_ref = _ref(ctx, previous) if previous else None
    if previous_ref != body["previous"]:
        raise CommandError(409, "stale_estimate")
    objective = _objective(ctx, viewer, decision, body["objective"])
    stable_ids = _discoveries(ctx, viewer, body["discoveries"], objective)
    defaults = _sources(ctx, viewer, body["inputs"], body["sources"])
    data = dict(model=MODEL, decision=_ref(ctx, decision), baseline_option=baseline,
                baseline_decision_version=decision.metadata.get("decision_version", 1),
                previous=previous_ref, objective=body["objective"], discovery_ids=stable_ids,
                discoveries=body["discoveries"], inputs=body["inputs"], sources=body["sources"], defaults=defaults)
    references = [body["objective"], previous_ref, *body["discoveries"], *defaults]
    return "impact_estimate", data, [ref["id"] for ref in references if ref]


def validate_estimate_choice(ctx, viewer, decision, estimate_ref, selected_option, disposition):
    """Validate an owner's choice under the command lock and return fields for that response."""
    _member(ctx, viewer)
    if decision.source_user != viewer:
        raise CommandError(403, "forbidden")
    entry = _checked_ref(ctx, viewer, estimate_ref)
    latest, data = _latest(ctx, viewer, decision, "impact_estimate")
    if latest is None or entry.entry_id != latest.entry_id or data["decision"] != _ref(ctx, decision):
        raise CommandError(409, "stale_estimate")
    objective = _objective(ctx, viewer, decision, data["objective"])
    _discoveries(ctx, viewer, data["discoveries"], objective)
    if selected_option not in OPTIONS or not data["inputs"]["feasible"][selected_option]:
        raise CommandError(422, "infeasible_selection")
    keep = selected_option == data["baseline_option"]
    if disposition != ("keep" if keep else "change"):
        raise CommandError(422, "disposition_option_mismatch")
    return dict(estimate=estimate_ref, selected_option=selected_option,
                adoption="not_adopted" if keep else "adopted", discovery_refs=data["discoveries"])


def _responses(ctx, viewer, decision, history):
    for row in reversed(history):
        if row.get("actor") != decision.source_user or row.get("action") != "decision.respond":
            continue
        refs = [*row.get("required_basis", ()), *row.get("evidence", ()), *row.get("discovery_refs", ()),
                row.get("discovery_ref"), row.get("estimate")]
        if all(_visible(ctx, viewer, ref["id"]) for ref in refs if ref):
            yield row


def _period(value, response_time):
    if not isinstance(value, dict) or set(value) != {"start", "end"}:
        raise CommandError(422, "invalid_period")
    try:
        start, end, response = [datetime.fromisoformat(t) for t in (value["start"], value["end"], response_time)]
        if not response <= start <= end <= datetime.now(timezone.utc):
            raise ValueError
    except (ValueError, TypeError):
        raise CommandError(422, "invalid_period") from None
    return dict(start=start.astimezone(timezone.utc).isoformat(), end=end.astimezone(timezone.utc).isoformat())


def _outcome(ctx, viewer, decision, body):
    observers = getattr(ctx.project_config, "raw", {}).get("economics_observers", ())
    if viewer != decision.source_user and (not isinstance(observers, (tuple, list)) or viewer not in observers):
        raise CommandError(403, "forbidden")
    estimate = _checked_ref(ctx, viewer, body["estimate"])
    data = _fact(ctx, estimate, "impact_estimate")
    if not data or data["decision"]["id"] != decision.entry_id:
        raise CommandError(409, "estimate_for_decision_required")
    rows = _responses(ctx, viewer, decision, decision.metadata.get("browser_history", ()))
    response = next((r for r in rows if r.get("operation") == body["response"]), None)
    if not response or response.get("estimate") != body["estimate"] or response.get("selected_option") not in OPTIONS:
        raise CommandError(409, "owner_plan_response_required")
    support = _checked_ref(ctx, viewer, body["support"])
    if support.entry_type not in ("observation", "finding") or body["unit"] != "analyst_hours":
        raise CommandError(422, "documented_analyst_hours_required")
    for prior in ctx.store.read_entries(entry_type="relationship", related_to=estimate.entry_id, viewer=viewer):
        fact = _fact(ctx, prior, "impact_outcome")
        if fact and fact["response"] == body["response"] and _visible(ctx, viewer, prior.entry_id):
            raise CommandError(409, "outcome_already_recorded")
    actual = actual_variance(data["inputs"], response["selected_option"], body["observed_hours"])
    period = _period(body["period"], response["timestamp"])
    fact = dict(model=MODEL, decision=_ref(ctx, decision), estimate=body["estimate"], response=body["response"],
                support=body["support"], period=period, unit=body["unit"], **actual)
    refs = [estimate.entry_id, support.entry_id, *(r["id"] for r in response.get("evidence", ()))]
    refs.extend(r["id"] for r in response.get("required_basis", ()))
    refs.extend(r["id"] for r in response.get("discovery_refs", ()))
    return "impact_outcome", fact, refs


def _apply(ctx, viewer, body):
    _member(ctx, viewer)
    if not isinstance(body, dict) or not _text(body.get("action")) or set(body) != _FIELDS.get(body["action"]):
        raise CommandError(422, "invalid_command")
    if not all(_text(body[key]) for key in _COMMON):
        raise CommandError(422, "invalid_field")
    if body["request_id"].startswith("session-ruling-"):
        raise CommandError(403, "reserved_request")
    try:
        payload_digest = digest(body)
    except (ValueError, TypeError, OverflowError):
        raise CommandError(422, "invalid_field") from None
    operation = "browser-command:" + digest([ctx.workspace_id, viewer, body["request_id"]])
    entry = ctx.store.get_publication(operation, "receipt", source_user=viewer)
    if entry is not None:
        require_access(ctx.store, viewer, entry.entry_id)
        if entry.metadata.get("payload_digest") != payload_digest:
            raise CommandError(409, "request_id_reused")
    else:
        decision = _checked_ref(ctx, viewer, {"id": body["target_id"], "record_token": body["record_token"]})
        if decision.entry_type != "decision" or decision.share_scope not in ("workspace", "private"):
            raise CommandError(422, "decision_required")
        prepare = _estimate if body["action"] == "economics.save" else _outcome
        kind, data, references = prepare(ctx, viewer, decision, body)
        refs = list(dict.fromkeys([decision.entry_id, *references]))
        if decision.share_scope != "private" and any(ctx.store._index.lineage_access(i, viewer)[1] for i in refs):
            raise CommandError(403, "forbidden_scope")
        output = dict(output_id="receipt", entry_type="relationship", content=json.dumps(data, sort_keys=True),
                      share_scope=decision.share_scope, derived_from=refs,
                      metadata=dict(origin=kind, pollinate_eligible=False, payload_digest=payload_digest))
        entry_id, = ctx.store.publish(operation, [output], source_user=viewer)
        entry = ctx.store.get_entry(entry_id)
    return dict(request_id=body["request_id"], outcome="applied", record_id=entry.entry_id,
                record_token=record_token(ctx.workspace_id, entry))


def apply_action(ctx, viewer, body):
    """Apply economics.save or economics.observe with current membership and atomic retry identity."""
    try:
        with ctx.store.locked():
            ctx.store.recover_pending_append()
            return 200, _apply(ctx, viewer, body)
    except CommandError as error:
        return error.status, error.body


def current_estimate_ref(store, workspace_id, viewer, decision):
    """Find the visible immutable estimate usable by a step on this exact decision version."""
    from types import SimpleNamespace
    ctx = SimpleNamespace(store=store, workspace_id=workspace_id)
    with store.locked():
        entry, data = _latest(ctx, viewer, decision, "impact_estimate")
        if not entry or entry.stale or data["decision"] != _ref(ctx, decision):
            return None
        try:
            objective = _objective(ctx, viewer, decision, data["objective"])
            _discoveries(ctx, viewer, data["discoveries"], objective)
        except CommandError:
            return None
        return _ref(ctx, entry)


def _trust(ctx, viewer, decision, entry, data):
    changed = entry.stale or decision.stale
    _, lineage = ctx.store._index.context_lineage(entry.entry_id, viewer, "team", None)
    pending = lineage["pending_review"]
    changed |= any(ctx.store.get_entry(ref["id"]).stale for ref in data["defaults"])
    limitations = []
    if decision.metadata.get("objective_id") or data["objective"]:
        from opal.knowledge.workspace_objectives import decision_objective
        objective = decision_objective(ctx.store, ctx.workspace_id, viewer, decision)
        current = objective.get("revision") if objective else None
        changed |= current != (data["objective"] or {}).get("id")
    for ref in data["discoveries"]:
        from opal.optimization.impact_discovery import discovery_for
        candidate = discovery_for(ctx.store, ctx.workspace_id, viewer, ref["id"], current=False)
        if not candidate:
            return None
        changed |= bool(candidate.get("needs_reassessment") or candidate["record_token"] != ref["record_token"])
        pending |= any(bool(candidate[role].get("pending_review")) for role in ("expectation", "finding"))
        if candidate.get("limitation"):
            limitations.append(candidate["limitation"])
    headline = "Unverified"
    if data["discoveries"]:
        headline = "Linked provenance"
    if pending:
        headline = "Pending review"
    if changed:
        headline = "Basis changed"
    return dict(headline=headline, pending_review=pending, needs_reassessment=changed,
                limitation=" ".join(dict.fromkeys(limitations)) or None)


def _visible_outcome(ctx, viewer, decision, responses, estimate_ref):
    operations = {r["operation"] for r in responses if r.get("estimate") == estimate_ref}
    if not operations:
        return None
    rows = ctx.store.read_entries(entry_type="relationship", related_to=estimate_ref["id"], viewer=viewer)
    for entry in reversed(rows):
        if not _visible(ctx, viewer, entry.entry_id):
            continue
        data = _fact(ctx, entry, "impact_outcome")
        if not data or data["response"] not in operations or data["decision"]["id"] != decision.entry_id:
            continue
        support = ctx.store.get_entry(data["support"]["id"])
        _, lineage = ctx.store._index.context_lineage(entry.entry_id, viewer, "team", None)
        return dict(outcome_id=entry.entry_id, observer=entry.source_user, observed_at=entry.timestamp,
                    pending_review=lineage["pending_review"],
                    needs_reassessment=support.stale or _ref(ctx, support) != data["support"],
                    **{key: data[key] for key in ("option", "observed_hours", "own_forecast_hours", "variance_hours",
                                                   "unit", "period", "response", "support")})
    return None


def economics_for(ctx, viewer, decision, *, history=None):
    """Return a visible decision's saved measures, including the basis used by each comparison."""
    with ctx.store.locked():
        _member(ctx, viewer)
        if decision is None or not _visible(ctx, viewer, decision.entry_id):
            return None
        estimate, data = _latest(ctx, viewer, decision, "impact_estimate")
        if estimate is None:
            return None
        trust = _trust(ctx, viewer, decision, estimate, data)
        if trust is None:
            return None
        estimate_ref = _ref(ctx, estimate)
        rows = decision.metadata.get("browser_history", ()) if history is None else history
        responses = list(_responses(ctx, viewer, decision, rows))
        choice = next((r for r in responses if r.get("estimate") == estimate_ref), {})
        comparison = measures(data["inputs"], data["baseline_option"])
        comparison.update(id=estimate.entry_id, estimate=estimate.entry_id, saved_by=estimate.source_user,
                          saved_at=estimate.timestamp, adoption=choice.get("adoption", "proposed"),
                          shared=len(data["discovery_ids"]) > 1, discovery_ids=data["discovery_ids"])
        change = None
        if data["previous"]:
            previous = ctx.store.get_entry(data["previous"]["id"])
            prior = _fact(ctx, previous, "impact_estimate")
            if prior:
                change = forecast_change(prior["inputs"], data["inputs"], data["baseline_option"])
                change.update(from_estimate=previous.entry_id, to_estimate=estimate.entry_id)
        actual = _visible_outcome(ctx, viewer, decision, responses, estimate_ref)
        if actual and actual["pending_review"]:
            trust["pending_review"] = True
            if not trust["needs_reassessment"]:
                trust["headline"] = "Pending review"
        if actual and actual["needs_reassessment"]:
            trust.update(headline="Basis changed", needs_reassessment=True)
        return dict(decision_id=decision.entry_id, baseline_decision_version=data["baseline_decision_version"],
                    model=MODEL, estimate_ref=estimate_ref, objective=data["objective"],
                    discoveries=data["discoveries"], inputs=data["inputs"], sources=data["sources"],
                    default_revisions=data["defaults"], forecast_change=change, plan_comparison=comparison,
                    actual=actual, trust=trust)
