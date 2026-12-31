"""Persist thread membership separately from semantic thread versions.

Bounded membership changes are authoritative relationship entries. The knowledge
index rebuilds their overlapping memberships and latest thread descriptions from
JSONL, including legacy cumulative thread records. Membership is association, not
evidence derivation. Start with publish_memberships and read_thread_members.
"""

import hashlib
import json


def publish_memberships(store, result, *, processed_entry_ids=None):
    """Record all organization decisions once, including membership-only batches."""
    changes = []
    for decision in result.decisions:
        if decision.action not in ('material_update', 'attach_non_material'):
            continue
        thread_id = decision.resolved_thread_id or decision.thread_id
        if thread_id is None:
            raise ValueError('Membership target was not resolved during validation')
        changes.append(dict(thread_id=thread_id, entry_id=decision.entry_id,
                            kind='material' if decision.action == 'material_update' else 'observed'))
    processed = list(result.processed_entry_ids if processed_entry_ids is None else processed_entry_ids)
    identity = json.dumps([processed, changes], sort_keys=True)
    operation = 'organization:' + hashlib.sha256(identity.encode()).hexdigest()
    output = dict(output_id='membership', entry_type='relationship',
                  content='Completed bounded thread organization.', metadata=dict(
                      origin='thread_membership', schema_version=1, membership_changes=changes,
                      processed_entry_ids=processed, pollinate_eligible=False))
    return store.publish(operation, [output], source_user='system')[0]


def read_thread_members(store, thread_id: str, *, viewer: str, limit=50, cursor=0):
    """Read a bounded membership window; filtered empty pages can have a next cursor."""
    if not 1 <= limit <= 100:
        raise ValueError('Membership page limit must be 1..100')
    with store.locked():
        store._index.ensure()
        rows = store._index.connection.execute(
            "SELECT e.*, m.rowid AS membership_position FROM members m JOIN entries e ON e.id=m.entry_id "
            "WHERE m.thread_id=? AND m.rowid>? AND (e.scope!='private' OR e.user=?) ORDER BY m.rowid LIMIT ?",
            (thread_id, cursor, viewer, limit + 1)).fetchall()
        window = rows[:limit]
        selected = [row for row in window if store._index.lineage_access(row['id'], viewer)[0]]
        from opal.knowledge_store import Entry
        return dict(entries=[Entry.from_dict(record) for record in store._index.read(selected)],
                    next_cursor=window[-1]['membership_position'] if len(rows) > limit else None)


def indexed_thread_states(store, *, cumulative=False):
    """Rebuild latest descriptions; cumulative membership is for compatibility/offline callers."""
    from opal.pollinate_batch import ThreadState, _tuple_fields
    with store.locked():
        store._index.ensure()
        records = store._index.connection.execute('SELECT state FROM thread_latest ORDER BY thread_id').fetchall()
        states = []
        for record in records:
            state = json.loads(record['state'])
            if cumulative:
                members = store._index.connection.execute(
                    'SELECT entry_id, kind FROM members WHERE thread_id=? ORDER BY rowid', (state['thread_id'],)).fetchall()
                state['observed_entry_ids'] = [member['entry_id'] for member in members]
                state['material_evidence_ids'] = [member['entry_id'] for member in members if member['kind'] == 'material']
            states.append(ThreadState(**_tuple_fields(state, {'material_evidence_ids', 'objective_ids', 'observed_entry_ids'})))
        return tuple(states)


def candidate_thread_states(store, entries, *, limit=12):
    """Select bounded compact threads through indexed text matches across the new batch."""
    from dataclasses import replace
    from opal.pollinate_batch import ThreadState, _tuple_fields
    from opal.context_visibility import ContextEligibility
    from opal.knowledge_store import Entry
    eligibility = ContextEligibility(store, 'system', 'network', None, 256)
    candidates = {}
    with store.locked():
        for entry in entries[:80]:
            metadata = entry.metadata if isinstance(entry.metadata, dict) else {}
            query = str(metadata.get('summary_text') or entry.content)[:1200]
            rows = store._index.search(query, viewer='system', limit=3, threads_only=True)
            for row in rows:
                if row['id'] not in candidates:
                    candidates[row['id']] = row
        ranked = sorted(candidates.values(), key=lambda row: (row['rank'], -row['position']))[:limit]
        selected = []
        for record in store._index.read(ranked):
            metadata = record.get('metadata', {})
            state = ThreadState(**_tuple_fields(metadata['thread_state'],
                                {'material_evidence_ids', 'objective_ids', 'observed_entry_ids'}))
            references = tuple(state.material_evidence_ids[-12:])
            if not eligibility.accepts(Entry.from_dict(record)):
                continue
            selected.append(replace(state, material_evidence_ids=references,
                                    observed_entry_ids=state.observed_entry_ids[-20:]))
        return tuple(selected)
