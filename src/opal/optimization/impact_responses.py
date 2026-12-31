"""Bind an explicit owner response to an eligible discovery and its exact sources.

A versioned Germinate journal or an adopted estimate establishes eligibility.
The owner chooses which discovery to cite. The shared history records its
scientific basis, while a private command binding permits recipient-only timing.
Start with response_basis under the browser command's workspace lock.
"""
import json
import re

from opal.optimization.browser_command_validation import CommandError
from opal.optimization.browser_record_reader import record_token
from opal.networking.germinate_history import JOURNAL_OPERATION
from opal.networking.inbox import InboxStore, step_delivery_id
from opal.knowledge.workspace_objectives import decision_objective


def _ref(ctx, entry):
    return {"id": entry.entry_id, "record_token": record_token(ctx.workspace_id, entry)}


def _generation_bound(step):
    return (isinstance(step.get("model"), str) and bool(step["model"].strip())
            and isinstance(step.get("generation_sha256"), str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", step["generation_sha256"])))


def planning_bindings_current(store, workspace_id, group, journal_id):
    """Verify referenced discovery and owner decision editions within this sealed group only."""
    from opal.networking.planning_journal import current_step_task
    from opal.optimization.impact_discovery import check_journal_step, discovery_for

    try:
        for step in group["steps"]:
            if not {"discovery_ref", "decision_id", "decision_ref"} & step.keys():
                continue
            thread = step["thread_entry_id"]
            sources = group["sources"]
            if (not _generation_bound(step) or thread not in sources or step["revision"] not in sources
                    or step["task_id"] not in group["tasks"] or not set(step["record_ids"]).issubset(sources)):
                return False
            task = current_step_task(store, workspace_id, step)
            if not task or task["held"]:
                return False
            candidate = discovery_for(store, workspace_id, step["actor"], thread)
            if (not candidate or candidate["id"] != step["thread_id"]
                    or step["discovery_ref"] != {"id": thread, "record_token": candidate["record_token"]}
                    or step["operator_mode"] != candidate["operator_mode"]):
                return False
            if "decision_id" not in step and "decision_ref" not in step:
                continue
            key = step["decision_id"]
            ref = step["decision_ref"]
            if (step["purpose"] != "review" or step["subject"] != key or ref["id"] != key
                    or key not in step["record_ids"] or not store._index.decision_binding(
                        journal_id, key, ref["record_token"])):
                return False
            if step.get("estimate_ref") and step["estimate_ref"]["id"] not in sources:
                return False
            check_journal_step(store, workspace_id, step)
        return True
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _offered_edition(ctx, journal, decision, ref):
    """A later response can cite the original offer. Prove its exact edition at publication time."""
    if not isinstance(ref, dict) or ref.get("id") != decision.entry_id:
        return False
    store = ctx.store
    token = ref.get("record_token")
    if not isinstance(token, str):
        return False
    if (decision.entry_id in journal.derived_from
            and not store._index.decision_binding(journal.entry_id, decision.entry_id, token)):
        return False
    # The first subsequent owner change names the edition it replaced. The
    # authoring journal precedes that change even after a cold index rebuild.
    row = store._index.connection.execute("""
        SELECT event FROM local_changes WHERE entry_id=? AND sequence >
            (SELECT MIN(sequence) FROM local_changes WHERE entry_id=?)
          AND json_extract(event, '$.action.target_token') IS NOT NULL
        ORDER BY sequence LIMIT 1
    """, (decision.entry_id, journal.entry_id)).fetchone()
    if row:
        change = json.loads(row["event"])["action"]
        return change["target_id"] == decision.entry_id and change["target_token"] == token
    return ref == _ref(ctx, store.get_entry(decision.entry_id))


def _legacy_steps(ctx, viewer, journal, decision, discovery):
    meta = journal.metadata
    operation = meta.get("publication_operation", "")
    store = ctx.store
    if (journal.entry_type != "relationship" or journal.source_user != "system" or journal.stale
            or journal.share_scope == "private" or meta.get("origin") != "germinate_decision"
            or meta.get("publication_output") != "decision" or not operation.startswith(JOURNAL_OPERATION)
            or store.publication_entry_id(operation, "decision") != journal.entry_id
            or not store._index.context_lineage(journal.entry_id, viewer, "team", None)[0]):
        return
    for step in json.loads(journal.content)["steps"]:
        if not isinstance(step, dict) or step.get("decision_id") != decision.entry_id:
            continue
        if (step.get("thread_entry_id") not in journal.derived_from
                or step.get("thread_id") != discovery["id"] or not isinstance(step.get("record_ids"), list)):
            continue
        sources = set(step["record_ids"]) - {decision.entry_id}
        pair = {discovery["expectation"]["id"], discovery["finding"]["id"]}
        # Early replay packages cited just the finding. Live reviews were
        # always required to identify both sides of the comparison.
        if not pair.issubset(sources) and not (
                discovery["operator_mode"] == "replay" and sources == {discovery["finding"]["id"]}):
            continue
        if step.get("operator_mode") == "live":
            if not _generation_bound(step) or decision.entry_id not in journal.derived_from:
                continue
        elif decision.entry_id not in journal.derived_from:
            # Old replay packages may only have a thread parent. Never let
            # that older shape bypass a restriction on the decision itself.
            if not store._index.context_lineage(decision.entry_id, viewer, "team", None,
                                                include_decision_basis=True)[0]:
                continue
        if not _offered_edition(ctx, journal, decision, step.get("decision_ref")):
            continue
        if all(isinstance(key, str) and store._index.context_lineage(
                key, viewer, "team", None, include_decision_basis=True)[0] for key in sources):
            yield step


def review_step(ctx, viewer, journal, decision, ref, discovery, *, proposals=False):
    """Resolve a review against the same owner and discovery for projection and response eligibility."""
    try:
        if journal.metadata.get("origin") == "planning_decision":
            if not proposals:
                return None
            from opal.networking.planning_journal import read_decision
            group = read_decision(ctx.store, ctx.workspace_id, viewer, journal.entry_id)
            if not group or group["status"] != "proposed":
                return None
            steps = (dict(step, reason=group["reason"], status="proposed") for step in group["steps"])
        else:
            steps = _legacy_steps(ctx, viewer, journal, decision, discovery)
        for step in steps:
            if (step.get("actor") == decision.source_user and step.get("decision_id") == decision.entry_id
                    and step.get("thread_entry_id") == ref["id"] and step.get("operator_mode") == discovery["operator_mode"]
                    and step.get("discovery_ref") == ref and isinstance(step.get("step"), str)
                    and isinstance(step.get("reason"), str)):
                return step
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return None


def _journal_step(ctx, viewer, decision, ref, discovery, item):
    if item and item.planned:
        from opal.networking.planning_delivery import committed_intent
        intent = committed_intent(ctx.store, ctx.workspace_id, item)
        if not intent:
            return None
        payload = intent["payload"]
        if (item.purpose != "review" or payload.get("decision_id") != decision.entry_id
                or viewer != decision.source_user or payload.get("discovery_ref") != ref
                or payload.get("decision_ref") != _ref(ctx, decision)):
            return None
        return ctx.store.get_visible_entry(payload["journal_id"], viewer)
    # A planning proposal alone never authorizes a link to an owner's response.
    delivery_id = item.delivery_id if item else None
    store = ctx.store
    rows = store._index.rows("type='relationship' AND operation LIKE ?", (JOURNAL_OPERATION + "%",), newest=True)
    for row in rows:
        if delivery_id and delivery_id != step_delivery_id(workspace_id=ctx.workspace_id, recipient_user_id=viewer,
                                                         journal_entry_id=row["id"]):
            continue
        journal = store.get_visible_entry(row["id"], viewer)
        if journal and review_step(ctx, viewer, journal, decision, ref, discovery):
            return journal
    return None


def _response_digest(history, delivery_id):
    from opal.optimization.browser_command_validation import digest

    evidence = [dict(id=ref["id"], record_token=ref["record_token"]) for ref in history["evidence"]]
    command = dict(action="decision.respond", request_id=history["request_id"], target_id=history["target_id"],
                   record_token=history["target_token"], text=history["resulting_text"], rationale=history["reason"],
                   disposition=history["disposition"], evidence=evidence, discovery_ref=history["discovery_ref"],
                   delivery_id=delivery_id)
    if history.get("estimate"):
        command.update(estimate_ref=history["estimate"], selected_option=history["selected_option"])
    return digest(command)


def _proved_response(ctx, decision, history, receipt):
    from opal.networking.planning_delivery import committed_review
    from opal.optimization.browser_command_validation import digest

    meta = receipt.metadata
    owner = decision.source_user
    if (receipt.stale or receipt.share_scope != "private" or receipt.source_user != owner
            or meta["target_version"] != history["target_token"] or meta["outcome"] != "applied"
            or meta["action"] != "decision.respond" or meta["actor"] != owner
            or meta["target_id"] != decision.entry_id or meta.get("revoked")):
        return None
    # Only private receipts link the command to a delivery. A contributor's
    # projection never opens the recipient's inbox or session logs.
    payload, delivery = committed_review(ctx.store, ctx.workspace_id, meta["planning_delivery"])
    if (digest([history["operation"], delivery]) != meta["delivery_binding"]
            or _response_digest(history, delivery) != meta["payload_digest"]
            or payload["actor"] != owner or payload["decision_id"] != decision.entry_id
            or payload["discovery_ref"] != history["discovery_ref"]
            or payload["decision_ref"]["record_token"] != history["target_token"]):
        return None
    return payload


def _reaches(store, key, target):
    from opal.knowledge.knowledge_index import _ACCESS_LINEAGE

    row = store._index.connection.execute(_ACCESS_LINEAGE + "SELECT 1 FROM lineage WHERE id=? LIMIT 1",
                                          (key, None, target)).fetchone()
    return row is not None


def _sources_as_offered(store, decision, sources, viewer):
    """Check delivered sources apart from the owner's own later changes to the decision under review.

    Each owner response advances the decision, reopens its review and adds that response's evidence.
    A pinned source that reaches the decision keeps its pinned edition, its planning history and the
    viewer's access, and its other parents take its place in the review check.
    """
    from opal.knowledge.planning import _current_decisions, current_sources, planning_version

    pins = dict(sources)
    pins.pop(decision.entry_id)
    waiting = list(pins)
    seen = set(waiting)
    while waiting:
        key = waiting.pop()
        if not _reaches(store, key, decision.entry_id):
            continue
        entry = store.get_entry(key)
        if (planning_version(entry) != pins.pop(key) or not _current_decisions(store, key)
                or not store._index.context_lineage(key, viewer, "network", None, include_decision_basis=True)[0]):
            return False
        for parent in entry.derived_from:
            if parent != decision.entry_id and parent not in seen:
                seen.add(parent)
                pins[parent] = planning_version(store.get_entry(parent))
                waiting.append(parent)
    return current_sources(store, pins, viewer, reviewed=True)


def planning_response(ctx, viewer, decision, history, receipt, journal):
    """Verify the delivered edition and actual owner command after that command advances the decision."""
    from opal.distributed.federation_readers import shared_cache_allowed
    from opal.networking.planning_delivery import current_config
    from opal.networking.planning_effects import _approved
    from opal.networking.planning_journal import _sealed

    owner = decision.source_user
    store = ctx.store
    try:
        config = current_config(store, ctx.project_config)
        options = config.raw["planning"]
        contacts = options["contacts"][owner]
        if (viewer not in config.users or owner not in config.users or owner != history["actor"]
                or options["mode"] != "active" or options.get("signal") is not True
                or not isinstance(contacts, list) or "review" not in contacts
                or history["eligibility"]["id"] != journal.entry_id
                or history["eligibility"]["record_token"] != record_token(ctx.workspace_id, journal)
                or not store._index.context_lineage(journal.entry_id, viewer, "team", None)[0]
                or not shared_cache_allowed(store, journal) or not _sealed(store, ctx.workspace_id, journal)):
            return False
        payload = _proved_response(ctx, decision, history, receipt)
        if (not payload or payload["journal_id"] != journal.entry_id
                or not _offered_edition(ctx, journal, decision, payload["decision_ref"])):
            return False
        if not all(_sources_as_offered(store, decision, payload["sources"], who) for who in (owner, viewer)):
            return False
        occurrence = payload.get("occurrence", "initial")
        group = json.loads(journal.content)
        for step in group["steps"]:
            expected = dict(step, journal_id=journal.entry_id, reason=group["reason"], sources=group["sources"],
                            occurrence=occurrence)
            if expected == dict(payload, occurrence=occurrence):
                return _approved(ctx, config, journal.entry_id, step, occurrence)
    except (AttributeError, KeyError, TypeError, ValueError, PermissionError):
        return False
    return False


def _choice(ctx, viewer, decision, payload):
    if "estimate_ref" not in payload:
        if "selected_option" in payload:
            raise CommandError(422, "estimate_required")
        return {}
    from opal.optimization.impact_economics import validate_estimate_choice
    return validate_estimate_choice(ctx, viewer, decision, payload["estimate_ref"], payload.get("selected_option"),
                                    payload["disposition"])


def response_basis(ctx, viewer, decision, payload):
    """Validate the owner's explicitly submitted links and freeze dependencies for all later readers."""
    choice = _choice(ctx, viewer, decision, payload)
    result = dict(choice)
    refs = list(payload["evidence"])
    if choice:
        refs.append(choice["estimate"])
    objective = decision_objective(ctx.store, ctx.workspace_id, viewer, decision)
    if objective:
        result["objective_revision"] = objective["revision"]
        result["objective_id"] = objective["id"]
        refs.append(_ref(ctx, ctx.store.get_entry(objective["revision"])))
    ref = payload.get("discovery_ref")
    if payload.get("delivery_id") and not ref:
        raise CommandError(422, "explicit_discovery_required")
    if ref:
        _add_credit(ctx, viewer, decision, payload, result, refs, objective)
    versions = {}
    for item in refs:
        versions[item["id"]] = {"id": item["id"], "record_token": item["record_token"]}
    result["required_basis"] = list(versions.values())
    return result


def _add_credit(ctx, viewer, decision, payload, result, refs, objective):
    from opal.optimization.impact_discovery import discovery_for
    from opal.optimization.impact_presentation import current_delivery

    ref = payload["discovery_ref"]
    candidate = discovery_for(ctx.store, ctx.workspace_id, viewer, ref["id"], current=False)
    if candidate is None:
        raise CommandError(404, "not_found")
    if (candidate["needs_reassessment"] or candidate["record_token"] != ref["record_token"] or not objective
            or candidate["objective_ref"] != {"id": objective["id"], "revision": objective["revision"]}):
        raise CommandError(409, "obsolete_discovery_basis")
    delivery_id = payload.get("delivery_id")
    item = None
    if delivery_id:
        inbox = InboxStore(ctx.root, ctx.sessions_dir)
        item = current_delivery(ctx.store, inbox, viewer, delivery_id,
                                workspace_id=ctx.workspace_id, config=ctx.project_config)
        if item.source_entry_id != ref["id"]:
            raise CommandError(409, "unrelated_delivery")
    journal = _journal_step(ctx, viewer, decision, ref, candidate, item)
    if journal:
        eligible = _ref(ctx, journal)
        kind = "step"
    elif delivery_id:
        raise CommandError(409, "unrelated_delivery")
    else:
        eligible = _adopted_basis(ctx, viewer, decision, ref, result)
        if not eligible:
            raise CommandError(409, "unlinked_discovery")
        kind = "estimate"
    result.update(discovery_ref=ref, discovery_id=candidate["id"], operator_mode=candidate["operator_mode"],
                  eligibility={"kind": kind, **eligible})
    refs.extend([ref, candidate["expectation"], candidate["finding"], eligible])


def _adopted_basis(ctx, viewer, decision, ref, result):
    if "estimate" in result:
        if result.get("adoption") == "adopted" and ref in result["discovery_refs"]:
            return result["estimate"]
        return None
    from opal.optimization.impact_economics import economics_for
    economics = economics_for(ctx, viewer, decision)
    if not economics or economics["trust"]["needs_reassessment"] or ref not in economics["discoveries"]:
        return None
    comparison = economics["plan_comparison"]
    if comparison["adoption"] == "adopted" and comparison["alternative"] == decision.metadata.get("selected_option"):
        return economics["estimate_ref"]
    return None
