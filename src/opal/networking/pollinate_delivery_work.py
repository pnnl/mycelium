"""Retry bounded recipient delivery independently of published organization.

Each roster chunk is a durable background task referencing the saved organization
result. Prepared messages are journaled before inbox writes. Failures retry at
most three times without reopening Pollinate's organization circuit.
Start with queue_deliveries, queue_unhandled_routing, which leaves alone a result
whose first chunk exists, and deliver_one; workers use drain_one_delivery.

Routing runs once per Pollinate result and skips a thread while any of its evidence
awaits review, and a review rewrites a flag without appending anything. So
released_thread_versions finds the thread versions a review has since cleared, and
the Pollinate-only worker queues routing again for those threads alone.
"""

import json
import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from opal.distributed.federation_readers import require_shared_cache, shared_basis, shared_cache_allowed, shared_work
from opal.networking.inbox import InboxItem, InboxStore
from opal.networking.pollinate_batch import ProjectObjective, ThreadUpdate
from opal.networking.pollinate_delivery import (
    MAX_ROUTING_USERS, PreparedRecipientMessage, _unsafe_evidence, build_recipient_contexts, select_recipient_messages,
)


log = logging.getLogger(__name__)
_PROCESS_ID = uuid.uuid4().hex
# Each Pollinate result is published under this operation and its candidates' digest, output "result".
POLLINATE_RESULT_OPERATION = 'pollinate-prepared:'
MAX_RESULTS_SCANNED = 32


def newest_pollinate_results(store) -> list[dict]:
    """The saved records of the 32 newest Pollinate results, oldest first, found through the index by operation."""
    with store.locked():
        rows = store._index.rows("type='relationship' AND output='result' AND operation LIKE ?",
                                 (POLLINATE_RESULT_OPERATION + '%',), MAX_RESULTS_SCANNED, newest=True)
        return list(reversed(store._index.read(rows)))


def readable_pollinate_results(store) -> list[tuple[dict, object]]:
    """Each of the 32 newest Pollinate results, oldest first, as its saved record and its parsed result.

    A result that cannot be read is logged as a warning and left out, so one bad record never stops a worker tick.
    """
    from opal.networking.pollinate_batch_runtime import _result_from_payload
    readable = []
    for record in newest_pollinate_results(store):
        try:
            if not shared_cache_allowed(store, store.get_entry(record["entry_id"])):
                continue
            readable.append((record, _result_from_payload(json.loads(record['content'])['result'])))
        except (ValueError, KeyError, TypeError) as error:
            log.warning('Pollinate result %s cannot be read, so it is skipped: %s', record['entry_id'], error)
    return readable


def released_thread_versions(store) -> list[tuple[str, str]]:
    """`(result_id, thread_entry_id)` for each thread version of the 32 newest Pollinate results a review released.

    A version is released when it is still its thread's latest version, at least one of the evidence routing
    reads for it carries `metadata.reviewed_at` later than the version's own timestamp, none of that evidence
    is unsafe by routing's test, and no routing has been queued for its release. Oldest result first. A result
    that cannot be read, or a version whose evidence is missing, is logged as a warning and not released, so one
    bad record never stops a worker tick.
    """
    released = []
    with store.locked():
        for record, result in readable_pollinate_results(store):
            states_by_thread = {state.thread_id: state for state in result.thread_states}
            for update in result.material_updates:
                version = store.get_publication('thread-version:' + update.material_version, 'thread')
                if version is None or _latest_version_id(store, update.thread_id) != version.entry_id:
                    continue
                try:
                    # The same evidence routing tests: the thread's accumulated material evidence.
                    evidence = [store.get_entry(entry_id)
                                for entry_id in states_by_thread[update.thread_id].material_evidence_ids]
                except KeyError as error:
                    log.warning('Thread version %s of Pollinate result %s is missing evidence, so it is not released: %s',
                                version.entry_id, record['entry_id'], error)
                    continue
                if not _reviewed_after(evidence, version.timestamp) or any(map(_unsafe_evidence, evidence)):
                    continue
                if store.get_publication('deliver-organization:' + record['entry_id'],
                                         'released:' + version.entry_id + ':0') is None:
                    released.append((record['entry_id'], version.entry_id))
    return released


def queue_deliveries(store, organization_id, users, thread_entry_ids=None):
    """Publish one routing task per roster chunk of `users` for this Pollinate result; return the new task IDs.

    With `thread_entry_ids`, which must name exactly one thread version, the tasks route that thread alone:
    their output IDs are `released:<thread_entry_id>:<start>` and they carry `thread_entry_ids`.
    """
    if len(users) > 4096:
        raise ValueError('Configured delivery supports at most 4096 users per workspace')
    if thread_entry_ids is not None and len(thread_entry_ids) != 1:
        raise ValueError('A released routing task names exactly one thread version')
    prefix = '' if thread_entry_ids is None else 'released:' + thread_entry_ids[0] + ':'
    queued = []
    for start in range(0, len(users), MAX_ROUTING_USERS):
        content = dict(pending_thread_delivery=True, organization_id=organization_id,
                       recipient_ids=users[start:start + MAX_ROUTING_USERS])
        if thread_entry_ids is not None:
            content['thread_entry_ids'] = list(thread_entry_ids)
        output = dict(output_id=prefix + str(start), entry_type='background_task', content=json.dumps(content),
                      metadata=dict(delivery_status='pending', delivery_attempts=0, pollinate_eligible=False))
        queued.extend(store.publish('deliver-organization:' + organization_id, [output], source_user='system'))
    return queued


def queue_unhandled_routing(store, organization_ids, users) -> int:
    """Queue routing to `users` for each result still unhandled; return the tasks queued.

    A result whose `deliver-organization:` chunk `0` exists is left alone, so a result already routed, under
    whatever roster, is never queued again.
    """
    queued = 0
    for organization_id in organization_ids:
        if store.get_publication('deliver-organization:' + organization_id, '0') is None:
            queued += len(queue_deliveries(store, organization_id, users))
    return queued


@shared_work
def deliver_one(store, task, *, workspace_id, recipient_profiles, inbox_store, complete):
    from opal.networking.pollinate_batch_runtime import _result_from_payload
    claimed = _claim_delivery(store, task.entry_id)
    if claimed is None:
        current = store.get_entry(task.entry_id)
        return dict(delivery_status=current.metadata.get('delivery_status', 'unavailable'),
                    recipient_messages_prepared=0, recipient_decisions_enqueued=0)
    task, attempts = claimed
    operation = 'delivery-messages:' + task.entry_id
    try:
        payload = json.loads(task.content)
        organization = store.get_entry(payload['organization_id'])
        require_shared_cache(store, organization)
        saved = json.loads(organization.content)
        result = _result_from_payload(saved['result'])
        updates, published_entry_ids = _routed_updates(store, result.material_updates, payload.get('thread_entry_ids'))
        profiles = {user: recipient_profiles[user] for user in payload['recipient_ids'] if user in recipient_profiles}
        prepared = store.get_publication(operation, 'messages')
        if prepared is None:
            # Stamped before routing reads the evidence, so a review during the model call counts as after routing.
            evidence_read_at = _now().isoformat()
            objectives = tuple(ProjectObjective(**item) for item in saved['objectives'])
            messages = _select_recipient_messages(store=store, updates=updates,
                        thread_states=result.thread_states, objectives=objectives,
                        recipient_profiles=profiles, inbox_store=inbox_store, complete=complete)
            output = dict(output_id='messages', entry_type='relationship',
                          content=json.dumps([asdict(message) for message in messages]),
                          metadata=dict(origin='prepared_thread_delivery', pollinate_eligible=False,
                                        evidence_read_at=evidence_read_at, **shared_basis(store)))
            prepared_id = store.publish(operation, [output], source_user='system')[0]
            prepared = store.get_entry(prepared_id)
        require_shared_cache(store, prepared)
        messages = tuple(PreparedRecipientMessage(**item) for item in json.loads(prepared.content))
        # Roster removal takes effect on retries even if a prior message was prepared.
        messages = tuple(message for message in messages if message.recipient_user_id in profiles)
        routing = _enqueue_messages(workspace_id=workspace_id, updates=updates,
                    published_entry_ids=published_entry_ids, prepared_messages=messages, inbox_store=inbox_store, authoring_id=(prepared.entry_id
                    if prepared.metadata.get("federation_reader_version") else None))
        store.update_entry_metadata_fields(task.entry_id, dict(delivery_status='completed',
                                           delivery_attempts=attempts, completed_at=_now().isoformat()))
        return dict(delivery_status='completed', **routing)
    except Exception as error:
        store.update_entry_metadata_fields(task.entry_id, dict(delivery_status='failed',
            delivery_attempts=attempts, delivery_error=f'{type(error).__name__}: {error}'[:500],
            delivery_retry_at=(_now() + timedelta(seconds=60 * 2 ** attempts)).isoformat()))
        return dict(delivery_status='failed', recipient_messages_prepared=0, recipient_decisions_enqueued=0,
                    delivery_error=f'{type(error).__name__}: {error}'[:500])


def drain_one_delivery(store, *, workspace_id, recipient_profiles, inbox_store, complete):
    for task in store.read_work_queue('delivery', ('pending', 'failed', 'executing')):
        metadata = task.metadata or {}
        if metadata.get('delivery_status') not in ('pending', 'failed', 'executing') or (metadata.get('delivery_attempts', 0) >= 3 and metadata.get('delivery_status') != 'executing'):
            continue
        retry = metadata.get('delivery_retry_at')
        if retry and _now() < datetime.fromisoformat(retry):
            continue
        return deliver_one(store, task, workspace_id=workspace_id, recipient_profiles=recipient_profiles,
                           inbox_store=inbox_store, complete=complete)
    return dict(delivery_status='idle')


@dataclass(frozen=True)
class _DeliveryThread:
    """Minimal thread surface consumed by recipient selection."""

    thread_id: str
    named_question: str
    entry_ids: tuple[str, ...]
    material_version: str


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
    from opal.networking.pollinate_batch_runtime import _authored_target_entries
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
        user_id: inbox_store.surfaced_evidence_entry_ids(user_id, store=store)
        for user_id in recipient_profiles
    }
    source_ids = set()
    for thread in delivery_threads:
        source_ids.update(thread.entry_ids)
    entries_by_id = {entry_id: store.get_entry(entry_id) for entry_id in source_ids}
    entries_by_id.update(_authored_target_entries(store, recipient_profiles))
    all_entries = list(entries_by_id.values())
    notes = {user_id: store.person_notes(user_id) for user_id in recipient_profiles}
    contexts = build_recipient_contexts(
        all_entries, recipient_profiles, handled_versions, awareness, notes=notes,
    )
    shared_basis(store)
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
    authoring_id: str | None = None,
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
            source_entry_id=source_entry_id, authoring_id=authoring_id,
            material_version=message.material_version,
            message=message.message,
            reason=message.reason,
            target_advanced=message.target_advanced,
            evidence_entry_ids=message.evidence_entry_ids,
            utility=message.utility,
            alternative_summary=message.alternative_summary,
            alternative_entry_ids=tuple(published_by_thread[key] for key in message.alternative_thread_ids),
        )
        if inbox_store.enqueue(item):
            enqueued += 1
    return {
        "recipient_messages_prepared": len(prepared_messages),
        "recipient_decisions_enqueued": enqueued,
    }


def _routed_updates(store, updates, thread_entry_ids):
    """The result's updates this task routes, with each one's published thread version entry ID.

    A task that names thread versions routes only those. Naming one the result did not publish raises ValueError,
    which `deliver_one` records as a failed attempt of that task alone, retried like any other.
    """
    published = tuple(store.get_publication('thread-version:' + update.material_version, 'thread').entry_id
                      for update in updates)
    if thread_entry_ids is None:
        return updates, published
    missing = set(thread_entry_ids) - set(published)
    if missing:
        raise ValueError(f'Routing task names thread versions its result did not publish: {sorted(missing)}')
    kept = [(update, entry_id) for update, entry_id in zip(updates, published) if entry_id in thread_entry_ids]
    return tuple(update for update, _ in kept), tuple(entry_id for _, entry_id in kept)


def _latest_version_id(store, thread_id):
    store._index.ensure()
    row = store._index.connection.execute(
        'SELECT entry_id FROM thread_latest WHERE thread_id=?', (thread_id,)).fetchone()
    return row[0] if row else None


def _reviewed_after(evidence, timestamp) -> bool:
    version_time = datetime.fromisoformat(timestamp)
    return any((entry.metadata or {}).get('reviewed_at')
               and datetime.fromisoformat(entry.metadata['reviewed_at']) > version_time for entry in evidence)


def _claim_delivery(store, entry_id):
    with store.locked():
        task = store.get_entry(entry_id)
        metadata = task.metadata or {}
        status = metadata.get('delivery_status')
        attempts = int(metadata.get('delivery_attempts', 0))
        if status not in ('pending', 'failed', 'executing'):
            return None
        if status == 'executing':
            if metadata.get('delivery_owner') == _PROCESS_ID:
                return None
            # A different process token means the owning process restarted.
            # Resume that attempt, including its already prepared messages.
        else:
            retry = metadata.get('delivery_retry_at')
            if attempts >= 3 or (retry and _now() < datetime.fromisoformat(retry)):
                return None
            attempts += 1
        store.update_entry_metadata_fields(entry_id, dict(delivery_status='executing',
            delivery_owner=_PROCESS_ID, delivery_attempts=attempts, delivery_started_at=_now().isoformat()))
        return task, attempts


def _now():
    return datetime.now(timezone.utc)
