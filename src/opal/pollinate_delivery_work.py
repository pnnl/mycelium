"""Retry bounded recipient delivery independently of published organization.

Each roster chunk is a durable background task referencing the saved organization
result. Prepared messages are journaled before inbox writes. Failures retry at
most three times without reopening Pollinate's organization circuit.
Start with queue_deliveries and deliver_one; workers use drain_one_delivery.
"""

import json
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone

from opal.pollinate_delivery import MAX_ROUTING_USERS, PreparedRecipientMessage


_PROCESS_ID = uuid.uuid4().hex


def queue_deliveries(store, organization_id, users):
    if len(users) > 4096:
        raise ValueError('Configured delivery supports at most 4096 users per workspace')
    queued = []
    for start in range(0, len(users), MAX_ROUTING_USERS):
        output = dict(output_id=str(start), entry_type='background_task',
                      content=json.dumps(dict(pending_thread_delivery=True, organization_id=organization_id,
                                              recipient_ids=users[start:start + MAX_ROUTING_USERS])),
                      metadata=dict(delivery_status='pending', delivery_attempts=0, pollinate_eligible=False))
        queued.extend(store.publish('deliver-organization:' + organization_id, [output], source_user='system'))
    return queued


def deliver_one(store, task, *, workspace_id, recipient_profiles, inbox_store, complete):
    from opal.pollinate_batch_runtime import _result_from_payload, _select_recipient_messages, _enqueue_messages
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
        saved = json.loads(organization.content)
        result = _result_from_payload(saved['result'])
        profiles = {user: recipient_profiles[user] for user in payload['recipient_ids'] if user in recipient_profiles}
        prepared = store.get_publication(operation, 'messages')
        if prepared is None:
            from opal.pollinate_batch import ProjectObjective
            objectives = tuple(ProjectObjective(**item) for item in saved['objectives'])
            messages = _select_recipient_messages(store=store, updates=result.material_updates,
                        thread_states=result.thread_states, objectives=objectives,
                        recipient_profiles=profiles, inbox_store=inbox_store, complete=complete)
            output = dict(output_id='messages', entry_type='relationship',
                          content=json.dumps([asdict(message) for message in messages]),
                          metadata=dict(origin='prepared_thread_delivery', pollinate_eligible=False))
            prepared_id = store.publish(operation, [output], source_user='system')[0]
            prepared = store.get_entry(prepared_id)
        messages = tuple(PreparedRecipientMessage(**item) for item in json.loads(prepared.content))
        # Roster removal takes effect on retries even if a prior message was prepared.
        messages = tuple(message for message in messages if message.recipient_user_id in profiles)
        routing = _enqueue_messages(workspace_id=workspace_id, updates=result.material_updates,
                    published_entry_ids=tuple(store.get_publication('thread-version:' + update.material_version,
                                                                  'thread').entry_id for update in result.material_updates),
                    prepared_messages=messages, inbox_store=inbox_store)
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
