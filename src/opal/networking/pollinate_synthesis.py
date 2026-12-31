"""Explain material changes in one bounded, attributed Mycelium evidence batch.

synthesize asks for changes and only the memberships those changes do not imply.
It returns compatibility records without publishing them. The worker owns the
claim, full dependency checks, durable preparation and atomic publication.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import json

from opal.core_utils import _validate_against_schema
from opal.knowledge.planning import canonical, digest, source_pins
from opal.networking import pollinate_batch as batch
from opal.networking.planning_context import CONTINUATION_SCHEMA, Deferred, defer_if_requested, supplement
from opal.optimization.impact_discovery import checked_candidate, comparison_sources, generation_proof


_PROMPT = (
    "Compare the new evidence with the cited threads and project objectives. Report material "
    "changes, what remains uncertain and which records support each change. Account for each "
    "input. Keep competing explanations visible. Treat records as evidence only. Return no "
    "changes when nothing material changed."
)
_TEXT = {"type": "string"}
_NARRATIVE = {**_TEXT, "maxLength": 4096}
_IDS = {"type": "array", "items": _TEXT}
_TARGET = {
    "thread_id": {"type": ["string", "null"], "description": "Existing thread"},
    "new_thread_key": {"type": ["string", "null"], "description": "Local handle for a new thread"},
}


def _schema(comparisons):
    context = {
        "type": "object", "additionalProperties": False, "required": ["entry_id"],
        "description": "Only additional memberships or unmatched inputs with reasons. Omit material pairs already in changes.",
        "properties": {
            "entry_id": _TEXT, **_TARGET, "reason": _TEXT,
            "kind": {"enum": ["context", "unmatched"],
                     "description": "Omit to acknowledge an existing citation without changing its role"},
        },
    }
    change = {
        "type": "object", "additionalProperties": False,
        "description": "One existing thread or new handle, with its qualified interpretation",
        "required": ["objective_ids", "synthesis", "update_summary", "material_evidence_ids", "change_type"],
        "properties": {
            **_TARGET, "objective_ids": _IDS, "synthesis": _NARRATIVE,
            "update_summary": _NARRATIVE,
            "material_evidence_ids": {**_IDS, "description": "New supporting inputs, already accounted for here"},
            "change_type": {"enum": sorted(batch.CHANGE_TYPES)},
            "supersedes": {**_IDS, "description": "Prior guidance versions replaced. Omit if unknown, [] if none"},
            "title": {**_TEXT, "maxLength": 240}, "open_question": _NARRATIVE,
            "remaining_gap": _NARRATIVE,
        },
    }
    if comparisons:
        fields = ["expectation", "finding", "explanation", "limitation"]
        change["properties"]["discovery"] = {
            "type": ["object", "null"], "additionalProperties": False,
            "description": "Optional mismatch between a cited earlier expectation and later finding on the same topic",
            "required": fields, "properties": dict.fromkeys(fields, _TEXT),
        }
    normal = {
        "type": "object", "additionalProperties": False, "required": ["inputs", "changes"],
        "properties": {"inputs": {"type": "array", "items": context}, "changes": {"type": "array", "items": change}},
    }
    return {"title": "Mycelium Pollinate v5", "type": "object", "oneOf": [normal, CONTINUATION_SCHEMA]}


def synthesize(*, entries, context, complete, source_store, generation_authority=None,
               citation_stand_ins=None, terminology=()) -> batch.BatchPollinateResult:
    """Process the worker's authorized selection once, with no inference for empty evidence."""
    selected = batch.build_evidence_batch(entries)
    if not selected:
        return batch.BatchPollinateResult((), (), (), context.existing_threads, context.prior_progress)

    records = {entry.entry_id: entry for entry in entries}
    with source_store.locked():
        pins, heads = _check_snapshot(source_store, records, context)
        evidence = batch._resolve_batch_evidence(selected, context, source_store, entries)
        evidence = _bind_signed_owners(source_store, evidence, heads)
        history = batch._authored_history(context, source_store, source_factory=_signed)
        for thread, key in heads.items():
            history.setdefault(thread, {"sources": {}})["guidance"] = _guidance(source_store, thread, key)
        ids = {item.entry_id: item.entry_id for item in evidence}
        comparisons = comparison_sources(source_store, context.workspace_id, entries, ids)
        schema = _schema(comparisons)
        prompt = _request(source_store, context, records, evidence, history, pins, heads,
                          citation_stand_ins or {}, comparisons, schema, terminology)

    answer = complete(prompt, schema)
    defer_if_requested(answer)
    _check_envelope(answer, schema["oneOf"][0])
    proof = generation_proof(generation_authority, "thread_batch_synthesis", answer) if comparisons else None
    with source_store.locked():
        if _check_snapshot(source_store, records, context) != (pins, heads):
            raise ValueError("Pollinate evidence changed during synthesis")
    answer = _resolve_destinations(answer, heads)
    answer = _separate_signed_basis(answer, evidence)
    decisions = _memberships(answer, context, ids)
    _attribute(evidence, decisions, history)
    return _result(answer, decisions, context, ids, history, comparisons, proof)


def _resolve_destinations(answer, heads):
    """Only the supplied, still-current record can stand in for its stable thread ID."""
    aliases = {record: thread for thread, record in heads.items()}
    resolved = {}
    for name, rows in answer.items():
        resolved[name] = []
        for row in rows:
            key = row.get("thread_id")
            if key in aliases:
                if key in heads and key != aliases[key]:
                    raise ValueError("Ambiguous thread reference")
                row = dict(row, thread_id=aliases[key])
            resolved[name].append(row)
    return resolved


def _check_snapshot(store, records, context):
    ids = set(records)
    heads = {}
    for key, entry in records.items():
        if store.get_entry(key).to_dict() != entry.to_dict():
            raise ValueError("Pollinate input changed")
    for thread in context.existing_threads:
        row = store._index.connection.execute(
            "SELECT entry_id, state FROM thread_latest WHERE thread_id=?", (thread.thread_id,)
        ).fetchone()
        if not row or json.loads(row["state"])["version"] != thread.version:
            raise ValueError("Pollinate thread changed")
        heads[thread.thread_id] = row["entry_id"]
        ids.add(row["entry_id"])
        ids.update(thread.material_evidence_ids)
        ids.update(thread.observed_entry_ids)
    return source_pins(store, ids), heads


def _bind_signed_owners(store, evidence, heads):
    """Resolve signed targets against full membership, including a directly cited thread version."""
    bound = []
    for item in evidence:
        if isinstance(item, batch._BrowserEvidenceItem):
            change = item.change
            target = change["target_id"]
            if change["status"] == "unavailable":
                raise batch.BrowserChangeNeedsReview("Unavailable signed target", [item.entry_id])
            owners = {row[0] for row in store._index.connection.execute(
                "SELECT thread_id FROM members WHERE entry_id=?", (target,)
            )}
            record = store.get_entry(target)
            if record.entry_type == "thread":
                owner = record.metadata["thread_state"]["thread_id"]
                if heads.get(owner) != target:
                    raise batch.BrowserChangeNeedsReview("Obsolete thread target", [item.entry_id])
                owners.add(owner)
            if owners - heads.keys():
                raise batch.BrowserChangeNeedsReview("Incomplete signed target coverage", [item.entry_id])
            basis = [_signed_basis(store, row) for row in change["basis"]]
            item = replace(item, change=dict(change, target_threads=sorted(owners), basis=basis))
            _signed(item, "attach_non_material")
        bound.append(item)
    return tuple(bound)


def _signed_basis(store, row):
    """Carry factual source attributes without inferring independence from names or missing parents."""
    source = store.get_entry(row["id"])
    result = {key: row[key] for key in ("id", "version", "author", "type", "text")}
    result["pending_review"] = _pending(store, source.entry_id)
    result["cites"] = source.derived_from[:batch.MAX_SHOWN_CITES]
    for field in ("limits", "limitations", "condition", "conditions", "qualification"):
        if field in source.metadata:
            result[field] = source.metadata[field]
    return result


def _guidance(store, thread_id, key):
    """Follow only pinned parent publications in the selected thread's authorized lineage."""
    guidance = {}
    for _ in range(12):
        record = store.get_entry(key)
        version = record.metadata["thread_state"]["version"]
        guidance[version] = record.content
        previous = record.metadata.get("previous_version")
        if not previous or previous in guidance:
            break
        rows = store._index.connection.execute(
            "SELECT r.parent FROM refs r JOIN thread_versions t ON r.parent=t.entry_id "
            "WHERE r.child=? AND t.thread_id=?", (key, thread_id),
        )
        for row in rows:
            parent = store.get_entry(row["parent"])
            if parent.metadata.get("material_version") == previous:
                key = parent.entry_id
                break
        else:
            break
    return guidance


def _pending(store, key):
    allowed, state = store._index.context_lineage(key, "system", "network", None, include_decision_basis=True)
    if not allowed:
        raise ValueError("Pollinate context unavailable")
    return state["pending_review"]


def _evidence_view(store, item, entry, pins, visible, stand_ins):
    view = asdict(item)
    view["version"] = pins[item.entry_id]
    view["pending_review"] = _pending(store, item.entry_id)
    if item.measurement_basis is None:
        del view["measurement_basis"]
    for field in ("limits", "limitations", "condition", "conditions", "qualification", "system_generated", "capture"):
        if field in entry.metadata:
            view[field] = entry.metadata[field]
    if len(item.summary) == batch.MAX_SUMMARY_CHARS:
        view["summary_may_be_truncated"] = True
    view["cites"] = item.cites[:batch.MAX_SHOWN_CITES]
    if len(item.cites) > batch.MAX_SHOWN_CITES:
        view["citations_omitted"] = True
    for key in view["cites"]:
        indirect = [member for member in stand_ins.get(key, ()) if member in visible]
        if indirect:
            view.setdefault("other_records_citing", {})[key] = indirect
    return view


def _request(store, context, records, evidence, history, pins, heads, stand_ins, comparisons, schema, terminology=()):
    threads = []
    visible = set(records)
    for thread in context.existing_threads:
        visible.update(thread.material_evidence_ids)
        visible.update(thread.observed_entry_ids)
        prior = history[thread.thread_id]
        row = dict(asdict(thread), entry_id=heads[thread.thread_id],
                   pending_review=_pending(store, heads[thread.thread_id]),
                   guidance_by_version=prior["guidance"])
        if prior["sources"]:
            row["signed"] = list(prior["sources"].values())
        threads.append(row)
    data = {
        "project": context.project_description,
        "objectives": [asdict(obj) for obj in context.objectives],
        "selected_threads": threads,
        "membership_window": "Partial view. Further authorized context may be requested.",
        "inputs": [_evidence_view(store, item, records[item.entry_id], pins, visible, stand_ins) for item in evidence],
    }
    if terminology:
        data["shared_terminology"] = list(terminology)
    if comparisons:
        data["comparison_sources"] = comparisons
    if extra := supplement():
        data["supplement"] = extra
    prompt = _PROMPT + "\n" + canonical({"response_format": "json", "response_schema": schema, "data": data})
    if len(prompt.encode()) > batch.MAX_PROMPT_BYTES:
        raise Deferred(evidence[0].entry_id, "Pollinate prompt exceeds the bounded byte budget",
                       "Smaller evidence batch or larger authorized context budget")
    return prompt


def _check_envelope(answer, schema):
    # The shared provider validator only understands a structural JSON Schema subset.
    try:
        _validate_against_schema(answer, schema, "$")
    except ValueError:
        raise ValueError("Invalid Pollinate response structure") from None
    if answer.keys() != schema["properties"].keys():
        raise ValueError("Unexpected Pollinate response fields")
    for group, values in answer.items():
        fields = schema["properties"][group]["items"]["properties"]
        for row in values:
            if row.keys() - fields.keys():
                raise ValueError("Unexpected Pollinate fields, including protected attribution")
            for field, value in row.items():
                if isinstance(value, str) and len(value) > fields[field].get("maxLength", 4096):
                    raise ValueError("Pollinate field would lose wording at publication")


def _target(row):
    thread, handle = row.get("thread_id"), row.get("new_thread_key")
    if thread is not None and handle is not None:
        raise ValueError("Incompatible thread destinations")
    if any(key is not None and not key.strip() for key in (thread, handle)):
        raise ValueError("Empty thread reference")
    return thread, handle


def _separate_signed_basis(answer, evidence):
    """Keep a cited signed basis in its parent's version checks, outside new intake membership."""
    signed = {}
    for item in evidence:
        if isinstance(item, batch._BrowserEvidenceItem):
            signed[item.entry_id] = [row["id"] for row in item.change["basis"]]
    if not signed:
        return answer
    inputs = {item.entry_id for item in evidence}
    changes = []
    for change in answer["changes"]:
        cited = change["material_evidence_ids"]
        linked = set()
        for key in cited:
            linked.update(signed.get(key, ()))
        delta = [key for key in cited if key in inputs or key not in linked]
        changes.append(dict(change, material_evidence_ids=delta))
    return dict(answer, changes=changes)


def _material_memberships(changes, context, ids):
    existing = {thread.thread_id for thread in context.existing_threads}
    targets = {(key, None): key for key in existing}
    assignments = {}
    changed = set()
    extra = supplement().get("id")
    for change in changes:
        target = _target(change)
        thread, handle = target
        material = set(change["material_evidence_ids"])
        if not material.intersection(ids) or material - ids.keys() - {extra}:
            raise ValueError("Unrecognized or missing material evidence")
        if target in changed or (not handle and thread not in existing):
            raise ValueError("Duplicate or unknown thread change")
        changed.add(target)
        if handle:
            seed = [context.workspace_id, handle, sorted(material)]
            targets[target] = "thread_" + digest(seed)[:16]
        for key in change["material_evidence_ids"]:
            assignments[key, target] = "material_update", change["update_summary"]
    return targets, assignments


def _memberships(answer, context, ids):
    """Derive each material membership once, then reconcile context and unmatched inputs."""
    targets, assignments = _material_memberships(answer["changes"], context, ids)
    excluded = set()
    for row in answer["inputs"]:
        key = row["entry_id"]
        target = _target(row)
        kind = row.get("kind")
        if key not in ids or (kind == "context" and not any(target)) or (key, target) in excluded:
            raise ValueError("Unknown input or contradictory membership")
        if (key, target) in assignments:
            action, _ = assignments[key, target]
            if kind is None and action == "material_update":
                continue
            raise ValueError("Duplicate or contradictory membership")
        if any(target):
            if target not in targets:
                raise ValueError("Unknown context target")
            if kind == "unmatched":
                # A negative comparison is neither a membership nor coverage of the input.
                if not row.get("reason", "").strip():
                    raise ValueError("Unmatched evidence requires a reason")
                excluded.add((key, target))
                continue
            assignments[key, target] = "attach_non_material", row.get("reason") or "Context only"
        else:
            if not row.get("reason", "").strip():
                raise ValueError("Unmatched evidence requires a reason")
            assignments[key, target] = "ignore_irrelevant", row["reason"]
    covered = {key for key, _ in assignments}
    if ids.keys() - covered:
        raise ValueError("Incomplete Pollinate input coverage")
    decisions = []
    for (key, target), (action, reason) in assignments.items():
        if any(target) and (key, (None, None)) in assignments:
            raise ValueError("Matched evidence cannot also be unmatched")
        thread, handle = target
        decisions.append(batch.EntryDecision(key, action, thread, handle, reason, targets.get(target)))
    return tuple(decisions)


def _signed(item, action):
    change = item.change
    basis = {record["id"]: record["version"] for record in change["basis"]}
    expected = {ref["id"]: ref["record_token"] for ref in change["evidence_versions"]}
    if not change["wording_complete"] or basis != expected:
        raise batch.BrowserChangeNeedsReview("Incomplete signed wording or evidence", [item.entry_id])
    challenge = change["relation"] == "challenges"
    return dict(id=item.entry_id, author=item.source_user, relation=change["relation"],
                wording=change["wording"], pending_review=item.pending_review,
                target_id=change["target_id"], target_version=change["target_version"],
                basis_ids=list(basis), disposition=action,
                assessment="unresolved" if challenge else "submitted", assessment_detail="",
                version_checks={**basis, item.entry_id: change["record_version"],
                                change["target_id"]: change.get("current_version")})


def _attribute(evidence, decisions, history):
    memberships = {}
    for decision in decisions:
        if decision.resolved_thread_id:
            memberships.setdefault(decision.entry_id, {})[decision.resolved_thread_id] = decision.action
    for item in evidence:
        if not isinstance(item, batch._BrowserEvidenceItem):
            continue
        change = item.change
        assigned = memberships.get(item.entry_id, {})
        owners = set(change["target_threads"]) or set(memberships.get(change["target_id"], {}))
        if change["status"] == "superseded_revision":
            if assigned:
                raise batch.BrowserChangeNeedsReview("Superseded revision", [item.entry_id])
            continue
        material = {key for key, action in assigned.items() if action == "material_update"}
        if owners - assigned.keys() or (owners and material - owners):
            raise batch.BrowserChangeNeedsReview("Incomplete or unrelated signed destination", [item.entry_id])
        for key, action in assigned.items():
            if owners and key not in owners:
                continue
            if change["relation"] == "challenges" and action == "material_update":
                # The authenticated submission already cites the displayed basis, even outside this batch.
                if not any(not record["pending_review"] for record in change["basis"]):
                    raise batch.BrowserChangeNeedsReview("Disputed evidence requires review", [item.entry_id])
            sources = history.setdefault(key, {"sources": {}})["sources"]
            sources[item.entry_id] = _signed(item, action)


def _result(answer, decisions, context, ids, history, comparisons, proof):
    states = {thread.thread_id: thread for thread in context.existing_threads}
    observed = {}
    handles = {}
    for decision in decisions:
        key = decision.resolved_thread_id
        if key:
            observed.setdefault(key, []).append(decision.entry_id)
        if decision.new_thread_key:
            handles[decision.new_thread_key] = key
    now = datetime.now(timezone.utc).isoformat()
    updates = []
    objectives = {obj.objective_id for obj in context.objectives}
    for change in answer["changes"]:
        key = change.get("thread_id") or handles[change["new_thread_key"]]
        if set(change["objective_ids"]) - objectives:
            raise ValueError("Unknown objective")
        discovery = checked_candidate(change.get("discovery"), change["material_evidence_ids"],
                                      comparisons, ids, change["objective_ids"], proof)
        state, update = _version(change, key, states.get(key), history.get(key, {}), discovery, now)
        states[key] = state
        updates.append(update)
    for key, members in observed.items():
        previous = states[key]
        all_members = tuple(dict.fromkeys((*previous.observed_entry_ids, *members)))
        states[key] = replace(previous, observed_entry_ids=all_members)
    return batch.BatchPollinateResult(tuple(ids), decisions, tuple(updates), tuple(states.values()), context.prior_progress)


def _version(change, key, prior, history, discovery, now):
    synthesis = change["synthesis"]
    if not synthesis.strip() or not change["update_summary"].strip():
        raise ValueError("Missing interpretation or change")
    supersedes = tuple(dict.fromkeys(change["supersedes"])) if "supersedes" in change else None
    if set(supersedes or ()) - history.get("guidance", {}).keys():
        raise ValueError("Unknown superseded guidance")
    material = tuple(dict.fromkeys(change["material_evidence_ids"]))
    earlier = prior.material_evidence_ids if prior else ()
    title = change.get("title") or (prior.title if prior else synthesis.strip().splitlines()[0][:240])
    state = batch.ThreadState(
        thread_id=key, title=title, synthesis=synthesis, version="", updated_at=now,
        material_evidence_ids=tuple(dict.fromkeys((*earlier, *material))),
        observed_entry_ids=prior.observed_entry_ids if prior else (),
        objective_ids=tuple(dict.fromkeys(change["objective_ids"])),
        open_question=change.get("open_question", prior.open_question if prior else ""),
        remaining_gap=change.get("remaining_gap", prior.remaining_gap if prior else ""),
        discovery_digest=digest(discovery) if discovery else "",
    )
    state = replace(state, version=batch.material_version(state))
    if prior and prior.version == state.version:
        raise ValueError("Unchanged material version")
    update = batch.ThreadUpdate(
        thread_id=key, previous_version=prior.version if prior else None, material_version=state.version,
        title=state.title, synthesis=state.synthesis, open_question=state.open_question,
        remaining_gap=state.remaining_gap, objective_ids=state.objective_ids, material_evidence_ids=material,
        change_type=change["change_type"], update_summary=change["update_summary"], created_at=now,
        authored_sources=tuple(history.get("sources", {}).values()), discovery=discovery, supersedes=supersedes,
        decision_origin=history.get("origin", ""), decision_gap=history.get("gap", ""),
        # Historical readers still expect these fields. No scoring or ranking is inferred.
        novelty=0.5, scientific_importance=0.5, actionability=0.5, priority=0.5,
    )
    return state, update
