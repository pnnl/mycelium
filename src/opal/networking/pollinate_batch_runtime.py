"""Publish one Pollinate batch: its saved synthesis, thread versions and memberships.

The runtime resolves a bounded set of locked source IDs and candidate threads,
then journals one validated synthesis payload before publishing semantic versions
and memberships, so a dispatch that runs again reuses the saved result without a
second call. It ends at publication and returns the saved result's entry ID.

Start with dispatch_batch_task. Queue ownership and scheduling belong to Pollinate
and the background worker, which also queues the result's routing; routing itself
belongs to pollinate_delivery_work."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
import hashlib
from pathlib import Path
from typing import Any, Callable

from opal.distributed.federation_readers import require_shared_cache, shared_basis, shared_work
from opal.networking.pollinate_batch import (
    BatchPollinateContext, BrowserChangeNeedsReview,
    BatchPollinateResult,
    ProjectObjective,
    ThreadUpdate, ThreadState, EntryDecision, ObjectiveProgress,
    load_batch_state,
    publish_thread_updates,
    run_batch_pollination,
    save_batch_state,
)


@shared_work
def dispatch_batch_task(
    *,
    store: Any,
    workspace_root: Path | str,
    workspace_id: str,
    project_description: str,
    objectives: list[Any],
    candidate_ids: list[str],
    scan_cursor: str | None,
    complete: Callable[[str, dict, str], dict],
    planning_claim: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Process all eligible candidates coherently and publish their threads; return counts and the saved result's
    entry ID, `organization_entry_id`."""
    if len(candidate_ids) > 80:
        raise ValueError("At most 80 locked candidates per organization batch")
    root = Path(workspace_root)
    if planning_claim is not None:
        from opal.networking.pollinate_publication import publish_batch

        prepared, result = publish_batch(
            store=store, root=root, workspace_id=workspace_id,
            project_description=project_description, objectives=_normalize_objectives(objectives),
            candidate_ids=candidate_ids, scan_cursor=scan_cursor, complete=complete, claim=planning_claim,
        )
        return _report(candidate_ids, prepared, result)
    with store.locked():
        if any(not store._index.federation_permits(key, "") for key in candidate_ids):
            raise ValueError("A locked Pollinate input is unavailable for shared synthesis")
        entries_by_id = {entry_id: store.get_entry(entry_id) for entry_id in candidate_ids}
        beyond_snapshot = [entry_id for entry_id, entry in entries_by_id.items()
                           if scan_cursor is not None and entry.timestamp > scan_cursor]
        if beyond_snapshot:
            raise ValueError('Locked Pollinate candidates exceed their scan cursor')
        from opal.knowledge.thread_memory import candidate_thread_states, citation_stand_ins, publish_memberships
        candidate_entries = [entry for entry in entries_by_id.values()
                             if store._index.lineage_access(entry.entry_id, 'system')[0]]
        captured = _browser_batch_versions(store, workspace_id, candidate_ids)
        candidate_threads = candidate_thread_states(store, candidate_entries)
        destinations = json.dumps([thread.thread_id for thread in candidate_threads])
        has_authored_history = store._index.connection.execute(
            "SELECT 1 FROM members m JOIN entries e ON e.id=m.entry_id WHERE m.thread_id IN "
            "(SELECT value FROM json_each(?)) AND e.operation LIKE 'browser-command:%' "
            "AND e.type='interpretation' LIMIT 1", (destinations,)).fetchone()
        namespace = 'pollinate-authored-v4:' if captured or has_authored_history else 'pollinate-prepared:'
        operation = namespace + hashlib.sha256(json.dumps(sorted(candidate_ids)).encode()).hexdigest()
    prepared = store.get_publication(operation, 'result')
    if prepared is not None:
        require_shared_cache(store, prepared)
    if prepared is None:
        if any((entry.metadata or {}).get("discovery_topic") for entry in candidate_entries):
            from opal.optimization.impact_discovery import attested_completion
            complete = attested_completion(complete)
        context = BatchPollinateContext(workspace_id=workspace_id, project_description=project_description,
                  objectives=_normalize_objectives(objectives),
                  existing_threads=candidate_threads, prior_progress=_bounded_prior_progress(store))
        from opal.distributed.federation_release_sources import synthesize_question
        capture = {}
        stand_ins = citation_stand_ins(store, candidate_entries)

        def synthesize(prompt, schema):
            shared_basis(store)
            return synthesize_question(store, root, context, candidate_entries, stand_ins, prompt, schema, complete, capture)

        result = run_batch_pollination(entries=candidate_entries, context=context, source_store=store,
                 complete=synthesize,
                 generation_authority=complete,
                 citation_stand_ins=stand_ins)
        output = dict(output_id='result', entry_type='relationship',
                      content=json.dumps(dict(result=asdict(result), objectives=[asdict(item) for item in context.objectives])),
                      metadata=dict(origin='pollinate_prepared', pollinate_eligible=False, browser_batch_versions=captured,
                                    **capture, **shared_basis(store)))
        with store.locked():
            output["derived_from"] = _discovery_publication_basis(store, workspace_id, result)
            prepared_id = store.publish(operation, [output], source_user='system')[0]
            prepared = store.get_entry(prepared_id)
    with store.locked():
        require_shared_cache(store, prepared)
        basis = prepared.metadata.get("browser_batch_versions", {})
        current = _browser_batch_versions(store, workspace_id, candidate_ids)
        if basis != current:
            raise BrowserChangeNeedsReview("The prepared browser synthesis has superseded sources.",
                                          [e.entry_id for e in candidate_entries if e.metadata.get("browser_contribution")]
                                          or list(candidate_ids))
        saved = json.loads(prepared.content)
        result = _result_from_payload(saved['result'])
        _check_targets(store, root, workspace_id, candidate_entries, result)
        published_entry_ids = publish_thread_updates(store, result.material_updates, result.thread_states,
                                                     result.objective_progress, audience_basis=(prepared.entry_id
                                                     if prepared.metadata.get("federation_reader_version") else None))
        from opal.distributed.federation_release_sources import bind_question_sources
        bind_question_sources(store, root, prepared, result.material_updates, published_entry_ids)
        result = replace(result, published_entry_ids=published_entry_ids)
        publish_memberships(store, result, processed_entry_ids=candidate_ids)
    # The sidecar is a disposable view; authoritative organization has completed.
    save_batch_state(root, result)
    return _report(candidate_ids, prepared, result)


def _report(candidate_ids, prepared, result):
    return {
        "candidates": len(candidate_ids),
        "processed_candidates": len(candidate_ids),
        "semantic_candidates": len(result.processed_entry_ids),
        "ignored_nonsemantic_candidates": len(candidate_ids) - len(result.processed_entry_ids),
        "events": len(result.material_updates),
        "material_thread_updates": len(result.material_updates),
        "organization_entry_id": prepared.entry_id,
        "thread_updates_persisted": len(result.published_entry_ids),
    }


def _check_targets(store, root, workspace_id, candidate_entries, result):
    for update in result.material_updates:
        if update.discovery:
            from opal.optimization.impact_discovery import require_current_sources
            require_current_sources(store, workspace_id, update.discovery)
        if not update.authored_sources:
            continue
        latest = store._index.connection.execute(
            "SELECT state FROM thread_latest WHERE thread_id=?", (update.thread_id,)).fetchone()
        version = json.loads(latest[0])["version"] if latest else None
        if version not in {update.previous_version, update.material_version}:
            raise BrowserChangeNeedsReview("The workstream changed during synthesis.",
                                          [s["id"] for s in update.authored_sources])
        from opal.optimization.browser_record_reader import record_token
        for source in update.authored_sources:
            for key, token in source.get("version_checks", {}).items():
                record = store.get_entry(key)
                if record.stale or record.metadata.get("revoked") or record_token(workspace_id, record) != token:
                    raise BrowserChangeNeedsReview("A carried scientific source changed during synthesis.", [source["id"]])
    # A fresh task or a prepared replay may omit the held source while still changing
    # its claim. Check the actual destinations before writing versions or memberships.
    from opal.networking.pollinate import _held_browser_targets, pollinate_circuit_status
    held = pollinate_circuit_status(root).get("browser_changes_needing_review", {})
    if held:
        target_ids, held_topics = _held_browser_targets(store, held)
        affected = {d.entry_id for d in result.decisions if d.resolved_thread_id in held_topics}
        for entry in candidate_entries:
            submitted = entry.metadata.get("browser_contribution") or {}
            if entry.entry_id in held or entry.entry_id in target_ids or submitted.get("target_id") in target_ids:
                affected.add(entry.entry_id)
        if affected:
            raise BrowserChangeNeedsReview("The target has an unresolved browser contribution.", affected)


def _discovery_publication_basis(store, workspace_id, result):
    from opal.optimization.impact_discovery import require_current_sources
    refs = []
    for update in result.material_updates:
        if update.discovery:
            require_current_sources(store, workspace_id, update.discovery)
            refs.extend([*update.material_evidence_ids, update.discovery["objective_ref"]["revision"]])
    return list(dict.fromkeys(refs))


def _browser_batch_versions(store, workspace_id, candidate_ids):
    """Bind prepared browser syntheses to eligible source bytes through final publication."""
    from opal.knowledge.context_visibility import ContextEligibility
    eligibility = ContextEligibility(store, "system", "network", None, 512)
    entries = [store.get_entry(key) for key in candidate_ids]
    authored = [e for e in entries if isinstance(e.metadata.get("browser_contribution"), dict)
                and str(e.metadata.get("publication_operation", "")).startswith("browser-command:")]
    if not authored:
        return {}
    references = dict.fromkeys(candidate_ids)
    for entry in authored:
        source = entry.metadata["browser_contribution"]
        references[source["target_id"]] = None
        references.update(dict.fromkeys(ref["id"] for ref in source["evidence"]))
    from opal.optimization.browser_record_reader import record_token
    for entry in authored:
        for ref in entry.metadata["browser_contribution"]["evidence"]:
            cited = eligibility.read(ref["id"])
            if cited is None or record_token(workspace_id, cited) != ref["record_token"]:
                raise BrowserChangeNeedsReview("Submitted evidence version needs reassessment.", [entry.entry_id])
    snapshot = {}
    for key in references:
        record = eligibility.read(key)
        if record is None or record.share_scope == "private" or not eligibility.accepts(record):
            raise BrowserChangeNeedsReview("A browser synthesis source is unavailable.", [e.entry_id for e in authored])
        payload = json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        snapshot[key] = hashlib.sha256(payload).hexdigest()
    return snapshot


def _context_access(store, entry_id, viewer):
    visible, private = store._index.lineage_access(entry_id, viewer or "system", honor_revocation=True)
    return visible and (bool(viewer) or not private)


def _latest_context_rows(store, where, params, limit, *, viewer=""):
    """Stop after the requested number of eligible rows so hidden history cannot crowd out shared work."""
    allowed, grants = store._index.federation_filter(viewer, "id")
    cursor = store._index.connection.execute(
        "SELECT * FROM entries WHERE active=1 AND scope!='private' "
        "AND (operation IS NULL OR operation NOT LIKE 'mycelium-plan:%') "
        f"AND {where} AND {allowed} ORDER BY position DESC", (*params, *grants))
    selected = []
    for row in cursor:
        if _context_access(store, row["id"], viewer):
            selected.append(row)
            if len(selected) == limit:
                break
    return selected


def _authored_target_entries(store, user_ids) -> dict[str, Any]:
    """Each person's 16 newest shared, current records of the kinds build_recipient_contexts reads as targets."""
    from opal.knowledge.knowledge_store import Entry
    entries = {}
    with store.locked():
        for user_id in user_ids:
            rows = _latest_context_rows(
                store, "user=? AND type IN ('open_question','hypothesis','task','recommendation')", (user_id,), 16)
            for record in store._index.read(rows):
                entries[record["entry_id"]] = Entry.from_dict(record)
    return entries


def _normalize_objectives(raw_objectives: list[Any]) -> tuple[ProjectObjective, ...]:
    objectives = []
    for index, raw in enumerate(raw_objectives):
        if isinstance(raw, str):
            outcome = raw.strip()
            objective_id = f"objective-{index + 1}"
            priority = "high"
            criteria = ()
        elif isinstance(raw, dict):
            objective_id = str(raw.get("id") or f"objective-{index + 1}").strip()
            outcome = str(raw.get("outcome") or "").strip()
            priority = str(raw.get("priority") or "medium")
            criteria = tuple(str(item) for item in (raw.get("success_criteria") or []))
        else:
            raise ValueError("Pollinate objectives must be strings or mappings")
        if not outcome:
            raise ValueError(f"Pollinate objective {objective_id} has no outcome")
        objectives.append(ProjectObjective(objective_id, outcome, priority, criteria))
    return tuple(objectives)


__all__ = ["dispatch_batch_task"]


def _result_from_payload(payload):
    from opal.networking.pollinate_batch import _tuple_fields
    states = tuple(ThreadState(**_tuple_fields(item, {'material_evidence_ids', 'objective_ids', 'observed_entry_ids'}))
                   for item in payload['thread_states'])
    updates = tuple(_thread_update(item) for item in payload["material_updates"])
    progress = tuple(ObjectiveProgress(**_tuple_fields(item, {'unresolved_gaps', 'evidence_entry_ids'}))
                     for item in payload['objective_progress'])
    return BatchPollinateResult(tuple(payload['processed_entry_ids']),
               tuple(EntryDecision(**item) for item in payload['decisions']), updates, states, progress,
               tuple(payload.get('published_entry_ids', [])))


def _thread_update(item):
    """An omitted or null supersession is unknown. An explicit empty list replaces nothing."""
    from opal.networking.pollinate_batch import _tuple_fields
    fields = _tuple_fields(item, {"material_evidence_ids", "objective_ids", "authored_sources"})
    if fields.get("supersedes") is not None:
        fields["supersedes"] = tuple(fields["supersedes"])
    return ThreadUpdate(**fields)


def _bounded_prior_progress(store, limit=16, *, viewer=""):
    """The newest recorded progress, each item bounded; `limit` objectives, or all of them when None."""
    from opal.networking.pollinate_batch import _tuple_fields
    with store.locked():
        rows = _latest_context_rows(store, "type='thread'", (), 1, viewer=viewer)
        records = store._index.read(rows)
        if not records:
            return ()
        progress = records[0].get('metadata', {}).get('objective_progress', [])
        progress = [item for item in progress if all(store._index.federation_permits(key, viewer)
                    and _context_access(store, key, viewer)
                    for key in item.get("evidence_entry_ids", ()))]
        return tuple(ObjectiveProgress(**_tuple_fields({**item,
            'summary': str(item.get('summary', ''))[:800],
            'evidence_entry_ids': item.get('evidence_entry_ids', [])[-8:],
            'unresolved_gaps': item.get('unresolved_gaps', [])[:4]},
            {'evidence_entry_ids', 'unresolved_gaps'})) for item in progress[:limit])
