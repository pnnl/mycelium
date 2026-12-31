"""Split a queued Pollinate batch when some of its scientific inputs have paused feeds.

A ready subset keeps the original queue entry and exact locked candidate IDs. The worker
publishes the remaining IDs as an idempotent waiting job and checks waiting jobs in rotation.
Independent local admissions continue while the receiver reconciles a missing prerequisite.
Use pollination_entry immediately before claiming a Pollinate job.
"""

import json

from opal.distributed.federation_access import installed
from opal.distributed.federation_dispatch import task_ready
from opal.distributed.federation_subscriptions import configuration, journal
from opal.networking.pollinate import POLLINATE_TASK_VERSION, _candidate_fingerprint, _task_payload
from opal.distributed.relay_protocol import canonical, digest


def _next_waiting(ctx):
    config = configuration(ctx)
    if config is None:
        return None
    with ctx.store.locked(), journal(ctx, config[0]) as (_, db):
        cursor = db.execute("SELECT last FROM schedule WHERE kind='waiting_pollination'").fetchone()
        after = cursor['last'] if cursor else ''
        index = ctx.store._index
        index.ensure()
        row = index.connection.execute("""
            SELECT entry_id FROM work_queue WHERE kind='pollination' AND status='awaiting_peer_changes'
            ORDER BY entry_id<=?,entry_id LIMIT 1""", (after,)).fetchone()
        if row is None:
            return None
        with db:
            db.execute("INSERT OR REPLACE INTO schedule VALUES('waiting_pollination',?)", (row[0],))
        return ctx.store.get_entry(row[0])


def _partition(ctx, locked):
    index = ctx.store._index
    index.ensure()
    done = {row[0] for row in index.connection.execute(
        'SELECT entry_id FROM processed WHERE entry_id IN (SELECT value FROM json_each(?))', (json.dumps(locked),))}
    ready, held, decisions = [], [], {}
    for key in locked:
        if key in done:
            continue
        candidate = ctx.store._stored_entry(key)
        if candidate and index.federation_permits(key, '') and task_ready(ctx, candidate, decisions=decisions):
            ready.append(key)
        else:
            held.append(key)
    return ready, held


def _save_waiting_inputs(store, pending, payload, held):
    waiting = dict(payload, candidate_entry_ids=held, candidate_fingerprint=_candidate_fingerprint(held))
    operation = 'pollinate-awaiting-feed:' + digest(canonical([pending.entry_id, held]))
    metadata = {key: waiting[key] for key in ('pollinate_task_version', 'task_type', 'candidate_fingerprint',
                                              'triggered_by', 'session_id') if key in waiting}
    metadata['pollination_status'] = 'awaiting_peer_changes'
    output = dict(output_id='task', entry_type='background_task', content=json.dumps(waiting), metadata=metadata)
    store.publish(operation, [output], source_user='system')


def pollination_entry(ctx, pending):
    """Return a ready batch and park its deferred peer inputs until another worker tick."""
    if not getattr(ctx, 'root', None) or not installed(ctx.root):
        return pending
    pending = pending or _next_waiting(ctx)
    if pending is None:
        return None
    try:
        payload = _task_payload(pending)
    except (TypeError, ValueError):
        return pending  # The worker quarantines malformed and unsupported jobs.
    locked = payload.get('candidate_entry_ids') or []
    if payload.get('pollinate_task_version') != POLLINATE_TASK_VERSION or not locked:
        return pending
    store = ctx.store
    with store.locked():
        ready, held = _partition(ctx, locked)
        if not ready:
            status = 'awaiting_peer_changes' if held else 'completed'
            if pending.metadata.get('pollination_status') != status:
                store.update_entry_metadata(pending.entry_id, 'pollination_status', status)
            return None
        if held:
            _save_waiting_inputs(store, pending, payload, held)
        if ready != locked or pending.metadata.get('pollination_status') == 'awaiting_peer_changes':
            store.update_entry_metadata_fields(pending.entry_id, dict(pollination_ready_ids=ready, pollination_status='pending'))
            return store.get_entry(pending.entry_id)
        return pending
