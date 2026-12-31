"""Bind a candidate mismatch to the exact earlier expectation and later finding.

Pollinate proposes a pair from the material evidence of a thread. The writer
checks those sources, their objective, their publication order and the model's
generation before attaching the proposal to the immutable thread update.
Use discovery_for to resolve its visible historical or current basis.
"""
from __future__ import annotations

import json


def comparison_sources(store, workspace_id, entries, aliases):
    if store is None:
        return {}
    result = {}
    with store.locked():
        for entry in entries:
            if entry.entry_id not in aliases or not (entry.metadata or {}).get("discovery_topic"):
                continue
            basis = source_basis(store, workspace_id, entry)
            if basis:
                result[entry.entry_id] = basis
    return result


def comparison_prompt(sources, aliases):
    if not sources:
        return ""
    shown = {}
    for key, basis in sources.items():
        shown[aliases[key]] = dict(role=basis["role"], topic=basis["topic"], objective=basis["objective_ref"]["id"],
                                   version_sequence=basis["version_sequence"], release_sequence=basis["release_sequence"],
                                   exact_statement=basis["text"])
    return ("\nDiscovery comparison sources (committed workspace order): " + json.dumps(shown)
            + "\nOnly if a later finding materially conflicts with or qualifies a stated earlier expectation of the "
              "same topic, put a discovery object on its material thread update with expectation and finding "
              "aliases. Use exactly these four keys: "
              '{"expectation":"<earlier source alias>","finding":"<later source alias>",'
              '"explanation":"<specific mismatch>","limitation":"<what remains unresolved>"}. '
              "Ground both the explanation and limitation in what the cited records actually report. "
              "An unreported analysis leaves its result unknown. Claim that input data are unavailable "
              "only if the evidence explicitly documents their absence. Use both aliases as material "
              "evidence and the governing objective. An expectation's version_sequence must be less than "
              "the finding's release_sequence. Agreement, an unrelated topic, novelty or an untested "
              "mechanism alone cannot establish a mismatch. Otherwise omit discovery or use null. Attribute no human surprise.")


def comparison_schema(ordinary_schema, sources):
    if not sources:
        return ordinary_schema
    from copy import deepcopy
    schema = deepcopy(ordinary_schema)
    keys = ("expectation", "finding", "explanation", "limitation")
    schema["properties"]["thread_updates"]["items"]["properties"]["discovery"] = {
        "type": ["object", "null"], "required": list(keys), "properties": {key: {"type": "string"} for key in keys}}
    return schema


def source_basis(store, workspace_id, entry):
    """Identify explicitly scoped expectations and findings suitable for a comparison."""
    from opal.optimization.browser_record_reader import record_token, wording

    role = {"hypothesis": "expectation", "finding": "finding", "observation": "finding"}.get(entry.entry_type)
    topic = entry.metadata.get("discovery_topic")
    objective = entry.metadata.get("objective_ref")
    if len(wording(entry)) > 1200 or not role or not isinstance(topic, str) or not 0 < len(topic.strip()) <= 160:
        return None
    if role == "expectation" and entry.metadata.get("expectation_origin") == "retrospective":
        return None
    if not isinstance(objective, dict) or set(objective) != {"id", "revision"}:
        return None
    if not all(isinstance(s, str) and s for s in objective.values()):
        return None
    if not _shared(store, entry, "system") or entry.stale or _changed_premise(store, entry):
        return None
    revision = store.get_visible_entry(objective["revision"], "system")
    if (not revision or revision.metadata.get("origin") != "workspace_objective"
            or revision.metadata.get("objective_id") != objective["id"] or not _shared(store, revision, "system")):
        return None
    # The protected local journal orders changes and releases across records.
    # An imported creation timestamp cannot date a later revision of the claim.
    rows = store._index.connection.execute(
        "SELECT event FROM local_changes WHERE entry_id=? ORDER BY sequence", (entry.entry_id,))
    events = [json.loads(row[0]) for row in rows]
    if not events or "created" not in events[0]["effects"]:
        return None
    changed = [event for event in events if event["previous_version"] != event["effective_version"]]
    if not changed:
        return None
    return dict(workspace_id=workspace_id, role=role, topic=topic, objective_ref=objective,
                ref=dict(id=entry.entry_id, record_token=record_token(workspace_id, entry)), text=wording(entry),
                version_sequence=changed[-1]["sequence"], release_sequence=events[0]["sequence"])


def _shared(store, entry, viewer):
    if entry.share_scope != "workspace" or entry.metadata.get("revoked"):
        return False
    allowed, private = store._index.lineage_access(entry.entry_id, viewer)
    return allowed and not private and store._index.context_lineage(entry.entry_id, viewer, "team", None)[0]


def _changed_premise(store, entry):
    from opal.knowledge.scientific_premises import premise_state
    return bool(entry.derived_from) and premise_state(store).is_affected(entry.entry_id)


def _visible_successors(store, entry, viewer):
    visited = set()
    while successor := entry.metadata.get("replaced_by"):
        if successor in visited or len(visited) >= 100:
            return False
        visited.add(successor)
        entry = store.get_visible_entry(successor, viewer)
        if not entry or not _shared(store, entry, viewer):
            return False
    return True


def attested_completion(complete):
    """Observe the production worker's real call while preserving explicitly supplied test or replay callers."""
    from opal.networking.pollinate import complete_operator
    if complete is complete_operator:
        from opal.optimization.impact_live_calls import ImpactCalls
        return ImpactCalls()
    return complete


def generation_proof(complete, stage, response):
    # Limited to managed production calls; other callers may still run legacy
    # synthesis and generate ordinary threads and questions.
    if type(complete).__module__ != "opal.optimization.impact_live_calls":
        return None
    from opal.optimization.impact_live_calls import RELEASE_MODEL, generation_digest, verified_output
    if not verified_output(complete, stage, response):
        return None
    return dict(operator_mode="live", model=RELEASE_MODEL, generation_sha256=generation_digest(response))


def checked_candidate(raw, material_ids, sources, aliases, objective_ids, proof):
    """Validate a model's optional mismatch against its shown, version-pinned sources."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"expectation", "finding", "explanation", "limitation"}:
        raise ValueError("A candidate requires two source aliases, its mismatch and its limitation.")
    pair = []
    for role in ("expectation", "finding"):
        key = aliases.get(raw[role]) if isinstance(raw[role], str) else None
        basis = sources.get(key)
        if not basis or basis["role"] != role or key not in material_ids:
            raise ValueError("Candidate mismatch cites a nonmaterial or ineligible source.")
        pair.append(basis)
    earlier, later = pair
    if (earlier["topic"] != later["topic"] or earlier["objective_ref"] != later["objective_ref"]
            or earlier["objective_ref"]["id"] not in objective_ids):
        raise ValueError("Candidate sources must address the same topic and governing objective.")
    if earlier["version_sequence"] >= later["release_sequence"]:
        raise ValueError("The exact expectation must precede release of the finding.")
    for key in ("explanation", "limitation"):
        if not isinstance(raw[key], str) or not 0 < len(raw[key].strip()) <= 600:
            raise ValueError("Candidate explanation and limitation must be bounded, nonempty text.")
    if proof is None:
        return None
    return dict(status="candidate", workspace_id=earlier["workspace_id"], expectation={**earlier["ref"], "text": earlier["text"]},
                finding={**later["ref"], "text": later["text"]},
                objective_ref=earlier["objective_ref"], topic=earlier["topic"],
                explanation=raw["explanation"].strip(), limitation=raw["limitation"].strip(), **proof)


def require_current_sources(store, workspace_id, candidate):
    for role in ("expectation", "finding"):
        ref = candidate[role]
        basis = source_basis(store, workspace_id, store.get_entry(ref["id"]))
        if not basis or basis["ref"]["record_token"] != ref["record_token"] or basis["objective_ref"] != candidate["objective_ref"] or basis["topic"] != candidate["topic"]:
            raise ValueError("Discovery source changed before publication.")


def discovery_for(store, workspace_id, viewer, thread_entry_id, *, current=True):
    """Resolve an authorized candidate. Historical results retain their cited versions."""
    from opal.optimization.browser_record_reader import record_token, wording

    with store.locked():
        thread = store.get_visible_entry(thread_entry_id, viewer)
        if not thread or thread.entry_type != "thread" or thread.source_user != "system" or not _shared(store, thread, viewer):
            return None
        meta = thread.metadata
        operation = "thread-version:" + str(meta.get("material_version", ""))
        if meta.get("publication_operation") != operation or store.publication_entry_id(operation, "thread") != thread_entry_id:
            return None
        candidate = meta.get("discovery")
        if (not isinstance(candidate, dict) or candidate.get("workspace_id") != workspace_id
                or candidate.get("operator_mode") not in ("live", "replay")):
            return None
        revision = store.get_visible_entry(candidate["objective_ref"]["revision"], viewer)
        if not revision or not _shared(store, revision, viewer):
            return None
        out = dict(candidate, id=meta["thread_id"], revision=thread.entry_id, record_token=record_token(workspace_id, thread))
        latest = store._index.connection.execute("SELECT entry_id FROM thread_latest WHERE thread_id=?", (meta["thread_id"],)).fetchone()
        changed = thread.stale or not latest or latest[0] != thread.entry_id
        for role in ("expectation", "finding"):
            ref = candidate[role]
            source = store.get_visible_entry(ref["id"], viewer)
            if not source or not _shared(store, source, viewer) or not _visible_successors(store, source, viewer):
                return None
            exact = record_token(workspace_id, source) == ref["record_token"]
            changed = changed or source.stale or not exact or _changed_premise(store, source)
            # A revised source's current wording cannot stand in for the cited edition.
            out[role] = {**ref, "text": candidate[role].get("text", wording(source) if exact else ""),
                         "pending_review": bool(source.metadata.get("pending_review"))}
        if current and changed:
            return None
        return dict(out, needs_reassessment=bool(changed))


def decision_targets(store, workspace_id, thread_entry_id, roster):
    """Offer the eligible decisions governed by this candidate's named objective."""
    from opal.optimization.browser_record_reader import record_token, wording

    discovery = discovery_for(store, workspace_id, "system", thread_entry_id)
    if not discovery:
        return ()
    targets = []
    rows = store._index.rows("type='decision' AND scope='workspace' AND active=1")
    for row in rows:
        decision = store.get_entry(row["id"])
        if (decision.source_user not in roster or decision.metadata.get("objective_id") != discovery["objective_ref"]["id"]
                or decision.metadata.get("decision_state") != "active" or not _shared(store, decision, "system")):
            continue
        target = dict(id=decision.entry_id, record_token=record_token(workspace_id, decision),
                      owner=decision.source_user, wording=wording(decision)[:600])
        estimate = _shared_estimate(store, workspace_id, decision)
        if estimate:
            target["estimate_ref"] = estimate
            saved = store.get_entry(estimate["id"])
            inputs = json.loads(saved.content)["inputs"]
            target["planning_estimate"] = dict(saved_by=saved.source_user, inputs=inputs)
        targets.append(target)
    return tuple(targets[:12])


def _shared_estimate(store, workspace_id, decision):
    refs = store._index.rows("type='relationship' AND active=1 AND scope='workspace' AND "
                             "id IN (SELECT child FROM refs WHERE parent=?)", (decision.entry_id,))
    if not any(r.get("metadata", {}).get("origin") == "impact_estimate" for r in store._index.read(refs)):
        return None
    from opal.optimization.impact_economics import current_estimate_ref
    estimate = current_estimate_ref(store, workspace_id, decision.source_user, decision)
    if estimate and _shared(store, store.get_entry(estimate["id"]), "system"):
        return estimate
    return None


def check_journal_step(store, workspace_id, step):
    """Reject a decision step if its offered decision or discovery changed during generation."""
    from opal.optimization.browser_record_reader import record_token

    if not step.get("decision_ref"):
        return
    ref = step["decision_ref"]
    decision = store.get_visible_entry(ref["id"], step["actor"])
    candidate = discovery_for(store, workspace_id, step["actor"], step["thread_entry_id"])
    if (not candidate or not decision or not _shared(store, decision, step["actor"]) or decision.stale
            or decision.source_user != step["actor"] or decision.metadata.get("decision_state") != "active"
            or decision.metadata.get("objective_id") != candidate["objective_ref"]["id"]
            or record_token(workspace_id, decision) != ref["record_token"]):
        raise ValueError("The proposed decision step has an obsolete basis.")
    pair = {candidate["expectation"]["id"], candidate["finding"]["id"]}
    if not pair.issubset(step["record_ids"]):
        raise ValueError("A proposed review must cite both material sources of the candidate.")
    if step.get("estimate_ref") and _shared_estimate(store, workspace_id, decision) != step["estimate_ref"]:
        raise ValueError("The estimate used by the proposed step has changed.")


def current_step_source(store, workspace_id, viewer, thread_entry_id):
    """Decide whether a candidate-backed item still has an eligible source."""
    thread = store.get_visible_entry(thread_entry_id, viewer)
    if thread is None:
        return False
    if not thread.metadata.get("discovery"):
        return True
    return discovery_for(store, workspace_id, viewer, thread_entry_id) is not None
