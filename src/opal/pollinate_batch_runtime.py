"""Publish one prepared organization batch before independently retryable recipient delivery.

The runtime resolves a bounded set of locked source IDs and candidate threads,
then journals one validated synthesis payload before publishing semantic versions
and memberships. Delivery runs in roster chunks after organization is durable;
prepared messages survive failures without repeating the organization call.

Start with dispatch_batch_task. Queue ownership and scheduling belong to Pollinate
and the background worker; recipient claims belong to pollinate_delivery_work."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import hashlib
from pathlib import Path
from typing import Any, Callable

from opal.inbox import InboxItem, InboxStore
from opal.pollinate_batch import (
    BatchPollinateContext,
    BatchPollinateResult,
    ProjectObjective,
    ThreadUpdate, ThreadState, EntryDecision, ObjectiveProgress,
    load_batch_state,
    publish_thread_updates,
    run_batch_pollination,
    save_batch_state,
)
from opal.pollinate_delivery import build_recipient_contexts, select_recipient_messages


@dataclass(frozen=True)
class _DeliveryThread:
    """Minimal thread surface consumed by recipient selection."""

    thread_id: str
    named_question: str
    entry_ids: tuple[str, ...]
    material_version: str


def dispatch_batch_task(
    *,
    store: Any,
    workspace_root: Path | str,
    workspace_id: str,
    project_description: str,
    objectives: list[Any],
    candidate_ids: list[str],
    scan_cursor: str | None,
    recipient_profiles: dict[str, dict],
    inbox_store: InboxStore | None,
    complete: Callable[[str, dict, str], dict],
) -> dict[str, Any]:
    """Process all eligible candidates coherently and prepare recipient inbox items."""
    if len(candidate_ids) > 80:
        raise ValueError("At most 80 locked candidates per organization batch")
    root = Path(workspace_root)
    entries_by_id = {entry_id: store.get_entry(entry_id) for entry_id in candidate_ids}
    beyond_snapshot = [entry_id for entry_id, entry in entries_by_id.items()
                       if scan_cursor is not None and entry.timestamp > scan_cursor]
    if beyond_snapshot:
        raise ValueError('Locked Pollinate candidates exceed their scan cursor')
    from opal.thread_memory import candidate_thread_states, publish_memberships
    from opal.pollinate_delivery_work import queue_deliveries, deliver_one
    candidate_entries = [entry for entry in entries_by_id.values()
                         if store._index.lineage_access(entry.entry_id, 'system')[0]]
    operation = 'pollinate-prepared:' + hashlib.sha256(json.dumps(sorted(candidate_ids)).encode()).hexdigest()
    prepared = store.get_publication(operation, 'result')
    if prepared is None:
        context = BatchPollinateContext(workspace_id=workspace_id, project_description=project_description,
                  objectives=_normalize_objectives(objectives),
                  existing_threads=candidate_thread_states(store, candidate_entries), prior_progress=_bounded_prior_progress(store))
        result = run_batch_pollination(entries=candidate_entries, context=context,
                 complete=lambda prompt, schema: complete(prompt, schema, 'thread_batch_synthesis'))
        output = dict(output_id='result', entry_type='relationship',
                      content=json.dumps(dict(result=asdict(result), objectives=[asdict(item) for item in context.objectives])),
                      metadata=dict(origin='pollinate_prepared', pollinate_eligible=False))
        prepared_id = store.publish(operation, [output], source_user='system')[0]
        prepared = store.get_entry(prepared_id)
    saved = json.loads(prepared.content)
    result = _result_from_payload(saved['result'])
    published_entry_ids = publish_thread_updates(store, result.material_updates, result.thread_states,
                                                 result.objective_progress)
    result = replace(result, published_entry_ids=published_entry_ids)
    publish_memberships(store, result, processed_entry_ids=candidate_ids)
    # The sidecar is a disposable view; authoritative organization has completed.
    save_batch_state(root, result)
    routing = dict(delivery_status='skipped', recipient_messages_prepared=0, recipient_decisions_enqueued=0)
    if result.material_updates and recipient_profiles and inbox_store is not None:
        try:
            queued = queue_deliveries(store, prepared.entry_id, sorted(recipient_profiles))
            routing = deliver_one(store, store.get_entry(queued[0]), workspace_id=workspace_id,
                      recipient_profiles=recipient_profiles, inbox_store=inbox_store, complete=complete)
            routing['delivery_chunks_pending'] = max(0, len(queued) - 1)
        except Exception as error:
            routing = dict(delivery_status='failed', delivery_error=str(error)[:500],
                           recipient_messages_prepared=0, recipient_decisions_enqueued=0)
    return {
        "candidates": len(candidate_ids),
        "processed_candidates": len(candidate_ids),
        "semantic_candidates": len(result.processed_entry_ids),
        "ignored_nonsemantic_candidates": len(candidate_ids) - len(result.processed_entry_ids),
        "events": len(result.material_updates),
        "material_thread_updates": len(result.material_updates),
        "thread_updates_persisted": len(result.published_entry_ids),
        **routing,
    }


def _select_recipient_messages(
    *,
    store: Any,
    updates: tuple[ThreadUpdate, ...],
    thread_states: tuple[Any, ...],
    objectives: tuple[ProjectObjective, ...],
    recipient_profiles: dict[str, dict],
    inbox_store: InboxStore | None,
    complete: Callable[[str, dict, str], dict],
) -> tuple[Any, ...]:
    if not updates or not recipient_profiles or inbox_store is None:
        return ()
    states_by_thread = {state.thread_id: state for state in thread_states}
    delivery_threads = [
        _DeliveryThread(
            thread_id=update.thread_id,
            named_question=(
                f"{update.update_summary} Remaining question: {update.open_question}"
            ),
            entry_ids=states_by_thread[update.thread_id].material_evidence_ids,
            material_version=update.material_version,
        )
        for update in updates
    ]
    handled_versions = {
        user_id: inbox_store.prepared_material_versions(user_id)
        for user_id in recipient_profiles
    }
    awareness = {
        user_id: inbox_store.surfaced_evidence_entry_ids(user_id)
        for user_id in recipient_profiles
    }
    source_ids = set()
    for thread in delivery_threads:
        source_ids.update(thread.entry_ids)
    entries_by_id = {entry_id: store.get_entry(entry_id) for entry_id in source_ids}
    with store.locked():
        for user_id in recipient_profiles:
            rows = store._index.rows("user=? AND active=1 AND scope!='private' AND type IN ('open_question','hypothesis','task','recommendation')", (user_id,), 16, newest=True)
            from opal.knowledge_store import Entry
            for record in store._index.read(rows):
                entry = Entry.from_dict(record)
                entries_by_id[entry.entry_id] = entry
    all_entries = list(entries_by_id.values())
    contexts = build_recipient_contexts(
        all_entries, recipient_profiles, handled_versions, awareness,
    )
    return select_recipient_messages(
        threads=delivery_threads,
        entries_by_id=entries_by_id,
        recipient_contexts=contexts,
        project_objectives=[objective.outcome for objective in objectives],
        complete=lambda prompt, schema: complete(prompt, schema, "recipient_message_policy"),
    )


def _enqueue_messages(
    *,
    workspace_id: str,
    updates: tuple[ThreadUpdate, ...],
    published_entry_ids: tuple[str, ...],
    prepared_messages: tuple[Any, ...],
    inbox_store: InboxStore | None,
) -> dict[str, int]:
    if not prepared_messages or inbox_store is None:
        return {"recipient_messages_prepared": 0, "recipient_decisions_enqueued": 0}
    published_by_thread = {
        update.thread_id: entry_id
        for update, entry_id in zip(updates, published_entry_ids)
    }
    enqueued = 0
    for message in prepared_messages:
        source_entry_id = published_by_thread.get(message.thread_id)
        if source_entry_id is None:
            raise ValueError(f"Recipient decision references unpublished thread {message.thread_id}.")
        item = InboxItem.create(
            workspace_id=workspace_id,
            recipient_user_id=message.recipient_user_id,
            thread_id=message.thread_id,
            source_entry_id=source_entry_id,
            material_version=message.material_version,
            message=message.message,
            reason=message.reason,
            target_advanced=message.target_advanced,
            evidence_entry_ids=message.evidence_entry_ids,
            utility=message.utility,
            alternative_summary=message.alternative_summary,
        )
        if inbox_store.enqueue(item):
            enqueued += 1
    return {
        "recipient_messages_prepared": len(prepared_messages),
        "recipient_decisions_enqueued": enqueued,
    }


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
    from opal.pollinate_batch import _tuple_fields
    states = tuple(ThreadState(**_tuple_fields(item, {'material_evidence_ids', 'objective_ids', 'observed_entry_ids'}))
                   for item in payload['thread_states'])
    updates = tuple(ThreadUpdate(**_tuple_fields(item, {'material_evidence_ids', 'objective_ids'}))
                    for item in payload['material_updates'])
    progress = tuple(ObjectiveProgress(**_tuple_fields(item, {'unresolved_gaps', 'evidence_entry_ids'}))
                     for item in payload['objective_progress'])
    return BatchPollinateResult(tuple(payload['processed_entry_ids']),
               tuple(EntryDecision(**item) for item in payload['decisions']), updates, states, progress,
               tuple(payload.get('published_entry_ids', [])))


def _bounded_prior_progress(store):
    from opal.pollinate_batch import _tuple_fields
    with store.locked():
        rows = store._index.rows("type='thread' AND scope!='private' AND active=1", (), 1, newest=True)
        records = store._index.read(rows)
        if not records:
            return ()
        progress = records[0].get('metadata', {}).get('objective_progress', [])
        return tuple(ObjectiveProgress(**_tuple_fields({**item,
            'summary': str(item.get('summary', ''))[:800],
            'evidence_entry_ids': item.get('evidence_entry_ids', [])[-8:],
            'unresolved_gaps': item.get('unresolved_gaps', [])[:4]},
            {'evidence_entry_ids', 'unresolved_gaps'})) for item in progress[:16])
