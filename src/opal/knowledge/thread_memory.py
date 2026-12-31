"""Persist thread membership separately from semantic thread versions.

Bounded membership changes are authoritative relationship entries. The knowledge
index rebuilds their overlapping memberships and latest thread descriptions from
JSONL, including legacy cumulative thread records. Membership is association, not
evidence derivation. Start with publish_memberships and read_thread_members.
_cited_thread_ids and citation_stand_ins follow what a batch's records were
derived from to the threads that hold that evidence, one hop at most.
"""

import hashlib
import json
import logging

from opal.knowledge.planning_integrity import intact

log = logging.getLogger(__name__)

MAX_SHOWN_EVIDENCE = 12
MAX_SHOWN_OBSERVED = 20


def publish_memberships(store, result, *, processed_entry_ids=None, planning=None):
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
    if planning is not None:
        output["metadata"].update(planning_version=1, federation_reader_version=1,
                                  pollinate_result_id=planning.result_id,
                                  federation_input_ids=list(planning.exposures))
    return store.publish(operation, [output], source_user='system')[0]


def read_thread_members(store, thread_id: str, *, viewer: str, limit=50, cursor=0):
    """Read a bounded membership window; filtered empty pages can have a next cursor."""
    if not 1 <= limit <= 100:
        raise ValueError('Membership page limit must be 1..100')
    with store.locked():
        store._index.ensure()
        latest = store._index.connection.execute(
            "SELECT entry_id FROM thread_latest WHERE thread_id=?", (thread_id,)).fetchone()
        if latest and (not store._index.lineage_access(latest[0], viewer, honor_revocation=True)[0]
                       or not intact(store, latest[0])):
            return dict(entries=[], next_cursor=None)
        rows = store._index.connection.execute(
            "SELECT e.*, m.rowid AS membership_position, origin.id AS membership_origin "
            "FROM members m JOIN entries e ON e.id=m.entry_id JOIN entries origin ON origin.position=m.position "
            "WHERE m.thread_id=? AND m.rowid>? AND (e.scope!='private' OR e.user=?) ORDER BY m.rowid LIMIT ?",
            (thread_id, cursor, viewer, limit + 1)).fetchall()
        window = rows[:limit]
        selected = [row for row in window if store._index.lineage_access(row['id'], viewer, honor_revocation=True)[0]
                    and store._index.lineage_access(row["membership_origin"], viewer, honor_revocation=True)[0]
                    and intact(store, row["membership_origin"])]
        from opal.knowledge.knowledge_store import Entry
        return dict(entries=[Entry.from_dict(record) for record in store._index.read(selected)],
                    next_cursor=window[-1]['membership_position'] if len(rows) > limit else None)


def indexed_thread_states(store, *, cumulative=False):
    """Rebuild latest descriptions; cumulative membership is for compatibility/offline callers."""
    from opal.networking.pollinate_batch import ThreadState, _tuple_fields
    with store.locked():
        store._index.ensure()
        allowed, grants = store._index.federation_filter("", "e.id")
        records = store._index.connection.execute(
            'SELECT t.entry_id,t.state FROM thread_latest t JOIN entries e ON e.id=t.entry_id WHERE ' + allowed +
            ' ORDER BY t.thread_id', grants).fetchall()
        states = []
        for record in records:
            if not _shared(store, record["entry_id"]):
                continue
            state = json.loads(record['state'])
            if cumulative:
                members = store._index.connection.execute(
                    'SELECT m.entry_id, m.kind, origin.id AS membership_origin FROM members m '
                    'JOIN entries e ON e.id=m.entry_id JOIN entries origin ON origin.position=m.position '
                    'WHERE m.thread_id=? AND ' + allowed + ' ORDER BY m.rowid',
                    (state['thread_id'], *grants)).fetchall()
                members = [member for member in members if _shared(store, member["entry_id"])
                           and _shared(store, member["membership_origin"])]
                state['observed_entry_ids'] = [member['entry_id'] for member in members]
                state['material_evidence_ids'] = [member['entry_id'] for member in members if member['kind'] == 'material']
            states.append(ThreadState(**_tuple_fields(state, {'material_evidence_ids', 'objective_ids', 'observed_entry_ids'})))
        return tuple(states)


def _shared(store, key):
    visible, private = store._index.lineage_access(key, "system", honor_revocation=True, include_decision_basis=True)
    return visible and not private and intact(store, key)


def candidate_thread_states(store, entries, *, limit=12, priority_targets=()):
    """Select bounded compact threads for the batch: the threads it cites first, then indexed text matches.

    Cited threads come in _cited_thread_ids' order, current versions only, as text search finds; when more
    than `limit` are cited the first `limit` are kept and a warning says how many were left out. Text
    matches fill the remaining places. Every chosen thread must then pass the system viewer's eligibility
    check, and a place it loses is not refilled. A cited thread shows its anchors first, so the record
    that ties it to the batch is never cut: among the material IDs when its membership is material, even
    if it has left the stored window, and among the observed IDs otherwise, so an observed anchor is never
    presented, or carried forward, as material.
    """
    from dataclasses import replace
    from opal.networking.pollinate_batch import ThreadState, _tuple_fields
    from opal.knowledge.context_visibility import ContextEligibility
    from opal.knowledge.knowledge_store import Entry
    eligibility = ContextEligibility(store, 'system', 'network', None, 256)
    with store.locked():
        cited = _cited_thread_ids(store, entries)
        cited = _prioritize_targets(store, entries, priority_targets, cited)
        cited_rows = _latest_version_rows(store, list(cited))
        if len(cited_rows) > limit:
            log.warning('Pollinate thread selection kept %d cited threads and left out %d',
                        limit, len(cited_rows) - limit)
            cited_rows = cited_rows[:limit]
        cited_entry_ids = {row['id'] for row in cited_rows}
        text_rows = [row for row in _text_match_rows(store, entries) if row['id'] not in cited_entry_ids]
        chosen = cited_rows + text_rows[:limit - len(cited_rows)]
        selected = []
        for record in store._index.read(chosen):
            metadata = record.get('metadata', {})
            state = ThreadState(**_tuple_fields(metadata['thread_state'],
                                {'material_evidence_ids', 'objective_ids', 'observed_entry_ids'}))
            if not _shared(store, record["entry_id"]) or not eligibility.accepts(Entry.from_dict(record)):
                continue
            anchors = [key for key in cited.get(state.thread_id, ()) if _shared(store, key)]
            material_members = _material_members(store, state.thread_id, anchors)
            material_anchors = tuple(anchor for anchor in anchors if anchor in material_members)
            observed_anchors = tuple(anchor for anchor in anchors if anchor not in material_members)
            selected.append(replace(
                state,
                material_evidence_ids=_shown_evidence(state.material_evidence_ids, material_anchors,
                                                      MAX_SHOWN_EVIDENCE),
                observed_entry_ids=_shown_evidence(state.observed_entry_ids, observed_anchors,
                                                   MAX_SHOWN_OBSERVED)))
        return tuple(selected)


def _prioritize_targets(store, entries, priority_targets, cited):
    """Select explicit version citations and continuation targets ahead of generic member matches."""
    owners = {}
    citations = [key for entry in entries for key in entry.derived_from]
    for target in dict.fromkeys([*priority_targets, *citations]):
        current = store._index.connection.execute(
            "SELECT thread_id FROM thread_latest WHERE entry_id=?", (target,)).fetchone()
        if current:
            owners.setdefault(current[0], [])
    for target in priority_targets:
        rows = store._index.connection.execute(
            "SELECT thread_id FROM members WHERE entry_id=? ORDER BY thread_id", (target,))
        for row in rows:
            owners.setdefault(row[0], []).append(target)
    for topic, anchors in owners.items():
        owners[topic] = tuple(dict.fromkeys([*anchors, *cited.get(topic, ())]))
    for topic, ids in cited.items():
        owners.setdefault(topic, ids)
    return owners


def _text_match_rows(store, entries) -> list:
    """Latest thread versions matching the batch's wording: three per record, best rank first."""
    from opal.knowledge.knowledge_store import revised_text
    candidates = {}
    for entry in entries[:80]:
        metadata = entry.metadata if isinstance(entry.metadata, dict) else {}
        query = str(revised_text(entry.entry_type, metadata) or metadata.get('summary_text')
                    or entry.content)[:1200]
        for row in store._index.search(query, viewer='system', limit=3, threads_only=True):
            if row['id'] not in candidates:
                candidates[row['id']] = row
    return sorted(candidates.values(), key=lambda row: (row['rank'], -row['position']))


def _latest_version_rows(store, thread_ids: list[str]) -> list:
    """Index rows of each thread's current latest version, in the order the thread IDs are given.

    A thread whose latest version is stale or revoked is dropped, as text search drops it.
    """
    if not thread_ids:
        return []
    store._index.ensure()
    marks = ','.join('?' for _ in thread_ids)
    latest = dict(store._index.connection.execute(
        f'SELECT thread_id, entry_id FROM thread_latest WHERE thread_id IN ({marks})', thread_ids).fetchall())
    version_ids = tuple(latest[thread_id] for thread_id in thread_ids if thread_id in latest)
    if not version_ids:
        return []
    version_marks = ','.join('?' for _ in version_ids)
    rows = {row['id']: row for row in store._index.rows(f"id IN ({version_marks}) AND active=1", version_ids)}
    return [rows[latest[thread_id]] for thread_id in thread_ids if latest.get(thread_id) in rows]


def _material_members(store, thread_id: str, entry_ids) -> set[str]:
    """Which of these entries the thread holds as material, by its recorded membership."""
    if not entry_ids:
        return set()
    marks = ','.join('?' for _ in entry_ids)
    rows = store._index.connection.execute(
        f"SELECT entry_id FROM members WHERE thread_id=? AND kind='material' AND entry_id IN ({marks})",
        (thread_id, *entry_ids)).fetchall()
    return {row['entry_id'] for row in rows}


def _shown_evidence(entry_ids, anchors, limit: int) -> tuple[str, ...]:
    """Anchors first, then the most recent other IDs, `limit` in all.

    With no anchors this is the most recent `limit` IDs, which is what selection by wording shows.
    """
    anchors = tuple(anchors[:limit])
    others = [entry_id for entry_id in entry_ids if entry_id not in anchors]
    room = limit - len(anchors)
    return anchors + tuple(others[-room:] if room else ())


MAX_CITATION_STAND_INS = 2


def _cited_thread_ids(store, entries) -> dict[str, tuple[str, ...]]:
    """Map each thread the batch cites to its anchors: direct threads, then one-hop threads, newest first.

    A direct thread holds a record the batch cites; that record is an anchor. A one-hop thread holds a
    member derived from a cited record; that member is an anchor. A thread reached both ways ranks as
    direct and keeps both kinds of anchor, direct first, so a stand-in is always among its anchors.
    Anchors follow the batch's citation order. Material and observed memberships both count, and a
    batch record never anchors a thread.
    """
    batch_ids = {entry.entry_id for entry in entries}
    with store.locked():
        store._index.ensure()
        cited = _cited_record_ids(store, entries)
        if not cited:
            return {}
        connection = store._index.connection
        marks = ','.join('?' for _ in cited)
        direct = connection.execute(
            f"SELECT m.thread_id, m.entry_id AS cited, m.entry_id AS anchor, 0 AS anchor_position, t.position "
            f"FROM members m JOIN thread_latest t ON t.thread_id=m.thread_id "
            f"WHERE m.entry_id IN ({marks})", cited).fetchall()
        one_hop = connection.execute(
            f"SELECT m.thread_id, r.parent AS cited, m.entry_id AS anchor, e.position AS anchor_position, "
            f"t.position FROM refs r JOIN members m ON m.entry_id=r.child "
            f"JOIN thread_latest t ON t.thread_id=m.thread_id JOIN entries e ON e.id=m.entry_id "
            f"WHERE r.parent IN ({marks})", cited).fetchall()
    citation_order = {entry_id: index for index, entry_id in enumerate(cited)}
    one_hop = [row for row in one_hop if row['anchor'] not in batch_ids]
    direct_threads = _newest_first({row['thread_id']: row['position'] for row in direct})
    one_hop_threads = _newest_first({row['thread_id']: row['position'] for row in one_hop
                                     if row['thread_id'] not in direct_threads})
    return {thread_id: _anchors(thread_id, direct, one_hop, citation_order)
            for thread_id in [*direct_threads, *one_hop_threads]}


def citation_stand_ins(store, entries) -> dict[str, tuple[str, ...]]:
    """For each record the batch cites that belongs to no thread, the thread members derived from it.

    Newest first, two at most; a batch record is never one. A cited record with no such member has no
    key. The synthesis is shown these members in place of a cited record it cannot otherwise see.
    """
    batch_ids = {entry.entry_id for entry in entries}
    with store.locked():
        store._index.ensure()
        connection = store._index.connection
        stand_ins = {}
        for cited_id in _cited_record_ids(store, entries):
            if connection.execute('SELECT 1 FROM members WHERE entry_id=? LIMIT 1', (cited_id,)).fetchone():
                continue
            rows = connection.execute(
                "SELECT DISTINCT r.child FROM refs r JOIN members m ON m.entry_id=r.child "
                "JOIN entries e ON e.id=r.child WHERE r.parent=? ORDER BY e.position DESC",
                (cited_id,)).fetchall()
            members = [row['child'] for row in rows if row['child'] not in batch_ids and _shared(store, row["child"])]
            if members:
                stand_ins[cited_id] = tuple(members[:MAX_CITATION_STAND_INS])
        return stand_ins


def _cited_record_ids(store, entries) -> list[str]:
    """The batch's direct derived_from IDs, in order, kept only when the cited record is Pollinate evidence.

    A dataset parent is dropped, because most findings derive from one and following it would select
    every thread. The caller holds the store lock with the index ensured.
    """
    from opal.networking.pollinate_batch import ELIGIBLE_ENTRY_TYPES
    cited = list(dict.fromkeys(parent for entry in entries for parent in (entry.derived_from or [])))
    if not cited:
        return []
    marks = ','.join('?' for _ in cited)
    types = dict(store._index.connection.execute(
        f'SELECT id, type FROM entries WHERE id IN ({marks})', cited).fetchall())
    return [entry_id for entry_id in cited if types.get(entry_id) in ELIGIBLE_ENTRY_TYPES]


def _newest_first(positions: dict[str, int]) -> list[str]:
    """Thread IDs ordered by their latest version's position, newest first."""
    return sorted(positions, key=lambda thread_id: -positions[thread_id])


def _anchors(thread_id: str, direct, one_hop, citation_order: dict[str, int]) -> tuple[str, ...]:
    """A thread's direct anchors in citation order, then its one-hop anchors by cited record, newest first."""
    def ordered(rows):
        rows = [row for row in rows if row['thread_id'] == thread_id]
        return [row['anchor'] for row in sorted(rows, key=lambda row: (citation_order[row['cited']],
                                                                       -row['anchor_position']))]
    return tuple(dict.fromkeys([*ordered(direct), *ordered(one_hop)]))
