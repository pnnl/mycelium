"""Select a speaker's project direction and retain the exact displayed inputs.

direction fits the review prompt and its disclosure basis in one store snapshot.
direction_json renders that same block. in_flight_investigations also serves
planning and trial admission, which use only shared inputs.
"""

from dataclasses import dataclass
import json
from types import SimpleNamespace
from uuid import UUID

from opal.distributed.federation_science import adopted_objectives, directions
from opal.knowledge.knowledge_store import Entry, MAX_NOTES, MAX_NOTE_CHARS
from opal.knowledge.tag_taxonomy import TAG_ENTRY_TYPE
from opal.knowledge.planning_integrity import intact
from opal.knowledge.scientific_premises import premise_state
from opal.networking.pollinate_batch_runtime import _normalize_objectives

MAX_DIRECTION_THREADS = 8
MAX_DIRECTION_BYTES = 16 * 1024
MAX_IN_FLIGHT = 4
MAX_IN_FLIGHT_CHARS = 160
IN_FLIGHT_STATUSES = ("pending", "executing")


@dataclass(frozen=True)
class InFlightContext:
    """A pending or executing investigation and its result consumer."""

    entry_id: str
    for_user: str
    what: str


@dataclass(frozen=True)
class DirectionSources:
    """Exact records retained after fitting, plus the objective configuration used to resolve IDs."""

    records: dict[str, Entry | None]
    objectives: list
    datasets: dict[str, dict]


def direction(store, *, objectives, user_id, referenced_entry_ids, capture=None):
    """Build a bounded, read-only review block. Capture its sources under the same selection lock."""
    with store.locked():
        objectives = adopted_objectives(store, objectives, user_id)
        goals, progress = _goals(store, user_id, objectives)
        threads, work = _threads(store, user_id, referenced_entry_ids)
        notes = _notes(store, user_id)
        block = dict(objectives=goals, open_threads=threads,
                     notes=[note.content[:MAX_NOTE_CHARS] for note in notes])
        peers = directions(store, user_id)
        if peers:
            block["peer_directions"] = peers
        _fit(block)
        if capture is not None:
            records = {note.entry_id: note for note in notes}
            for goal in block["objectives"]:
                records.update(progress.get(goal["id"], {}))
            datasets = {}
            for thread in block["open_threads"]:
                entries, grants = work[thread["thread_id"]]
                records.update(entries)
                datasets.update(grants)
            for peer in block.get("peer_directions", ()):
                for key in [peer["id"], *peer["dependencies"]]:
                    records[key] = store.get_visible_entry(key, user_id)
            capture(block, DirectionSources(records, objectives, datasets))
        return block


def direction_json(block):
    """Render the exact UTF-8 text used to bound the session prompt."""
    return json.dumps(block, indent=2, ensure_ascii=False)


def _fit(block):
    # Six bounded notes always fit. Trim complete rows so no displayed job or
    # objective loses a field or receives a different citation.
    for part in ("peer_directions", "open_threads", "objectives"):
        while block.get(part) and len(direction_json(block).encode("utf-8")) > MAX_DIRECTION_BYTES:
            block[part].pop()


def _accessible(store, key, viewer):
    allowed, private = store._index.lineage_access(
        key, viewer or "", honor_revocation=True, include_decision_basis=True)
    return (allowed and (bool(viewer) or not private) and store._index.active_lineage(key)
            and intact(store, key))


def _warnings(store, viewer, records):
    """Qualify a displayed row from its own authorized inputs, including inherited holds."""
    warnings = {}
    premises = premise_state(store)
    for key, record in records.items():
        allowed, lineage = store._index.context_lineage(key, viewer, "team", None, include_decision_basis=True)
        # A private system job is visible only via its consumer grant. Its
        # required inputs have separate grants and are checked individually.
        if record.metadata.get("pending_review") or (allowed and lineage["pending_review"]):
            warnings["pending_review"] = True
        if record.metadata.get("basis_changed") or premises.visible_causes(key, viewer):
            warnings["basis_changed"] = True
    return warnings


def _progress_source(store, viewer):
    rows = store._index.rows("type='thread' AND active=1 AND scope!='private'", newest=True)
    for row in rows:
        if _accessible(store, row["id"], viewer):
            return store.get_entry(row["id"])
    return None


def _goals(store, viewer, objectives):
    ranking = {"high": 0, "medium": 1, "low": 2}
    normalized = _normalize_objectives(objectives)
    if any(goal.priority not in ranking for goal in normalized):
        raise ValueError("Invalid objective priority")
    goals = sorted(normalized, key=lambda item: ranking[item.priority])[:16]
    edition = _progress_source(store, viewer) if goals else None
    progress = {}
    if edition:
        progress = {row["objective_id"]: row for row in edition.metadata.get("objective_progress", ())}
    rows, sources = [], {}
    for goal in goals:
        key = goal.objective_id
        row = dict(id=key, outcome=goal.outcome, status=None, unresolved_gaps=[])
        rows.append(row)
        item = progress.get(key)
        if not item:
            continue
        evidence = item.get("evidence_entry_ids", ())
        if not all(_accessible(store, source, viewer) for source in evidence):
            continue
        row.update(status=item.get("status"), unresolved_gaps=item.get("unresolved_gaps", [])[:4])
        sources[key] = {edition.entry_id: edition}
        for source in evidence:
            sources[key][source] = store.get_visible_entry(source, viewer)
        row.update(_warnings(store, viewer, sources[key]))
    return rows, sources


def _notes(store, viewer):
    # Filter before limiting so a hidden note cannot displace an authorized one.
    rows = store._index.rows("user=? AND type=? AND active=1 AND scope!='private'",
                             (viewer, TAG_ENTRY_TYPE["note"]), newest=True)
    notes = []
    for row in rows:
        if not _accessible(store, row["id"], viewer):
            continue
        entry = store.get_entry(row["id"])
        if entry.metadata.get("tag") == "note" and entry.metadata.get("capture") == "explicit":
            notes.append(entry)
            if len(notes) == MAX_NOTES:
                break
    return notes


def _memberships(store, viewer, references):
    if not references:
        return {}
    store._index.ensure()
    rows = store._index.connection.execute("""
        SELECT thread_id, entry_id, origin FROM material_memberships
        WHERE entry_id IN (SELECT value FROM json_each(?))
    """, (json.dumps(sorted(set(references))),))
    matches = {}
    for thread, reference, origin in rows:
        if _accessible(store, reference, viewer) and _accessible(store, origin, viewer):
            matches.setdefault(thread, set()).update((reference, origin))
    return matches


def _threads(store, viewer, references):
    matches = _memberships(store, viewer, references)
    rows = store._index.rows("active=1 AND scope!='private' AND id IN (SELECT entry_id FROM thread_latest)")
    eligible = []
    for row in rows:
        if not _accessible(store, row["id"], viewer):
            continue
        entry = store.get_entry(row["id"])
        state = entry.metadata["thread_state"]
        if not (state.get("open_question", "").strip() or state.get("remaining_gap", "").strip()):
            continue
        key = state["thread_id"]
        # Preserve historical display order without requiring a scientific score.
        priority = entry.metadata.get("priority") or 0
        eligible.append((key not in matches, -float(priority), key, entry))
    selected = sorted(eligible, key=lambda item: item[:3])[:MAX_DIRECTION_THREADS]
    jobs = _pending_jobs(store, {item[2] for item in selected}, viewer)
    rows, sources = [], {}
    for _, _, key, entry in selected:
        state = entry.metadata["thread_state"]
        records = {entry.entry_id: entry}
        for source in sorted(matches.get(key, ())):
            records[source] = store.get_visible_entry(source, viewer)
        warnings = _warnings(store, viewer, records)
        items, grants = [], {}
        for job, inputs, datasets in jobs[key][-MAX_IN_FLIGHT:]:
            basis = {job.entry_id: store.get_entry(job.entry_id)}
            for source in inputs:
                basis[source] = store.get_visible_entry(source, viewer)
            items.append({"for": job.for_user, "what": job.what, **_warnings(store, viewer, basis)})
            records.update(basis)
            grants.update(datasets)
        rows.append(dict(thread_id=key, title=state["title"], open_question=state.get("open_question", ""),
                         remaining_gap=state.get("remaining_gap", ""), in_flight=items, **warnings))
        sources[key] = (records, grants)
    return rows, sources


def in_flight_investigations(store, thread_ids, *, viewer):
    """List eligible jobs in store order, including private work only for its actual consumer."""
    with store.locked():
        by_thread = _pending_jobs(store, thread_ids, viewer)
    return {thread: tuple(row[0] for row in jobs) for thread, jobs in by_thread.items()}


def _pending_jobs(store, thread_ids, viewer):
    in_flight = {thread: [] for thread in thread_ids}
    if not in_flight:
        return in_flight
    allowed, grants = store._index.federation_filter(viewer or "", "id")
    rows = store._index.rows("""
        active=1 AND id IN (SELECT entry_id FROM work_queue
                           WHERE kind='investigation' AND status IN (?, ?)) AND
    """ + allowed, (*IN_FLIGHT_STATUSES, *grants))
    datasets = _datasets(store)
    for record in store._index.read(rows):
        thread = record["metadata"].get("thread_id")
        if not isinstance(thread, str) or thread not in in_flight:
            continue
        inputs = _job_basis(store, record, viewer, datasets)
        if inputs is None:
            continue
        scope = json.loads(record["content"])["scope"]
        job = InFlightContext(record["entry_id"], scope["consumer"], scope["description"][:MAX_IN_FLIGHT_CHARS])
        in_flight[thread].append((job, *inputs))
    return in_flight


def _datasets(store):
    try:
        return getattr(store.current_browser_config(), "datasets", {})
    except LookupError:
        return {}


def _task_inputs(store, record, required):
    """Legacy review scopes mix file names with record IDs. A missing record is never a file grant."""
    meta = record["metadata"]
    inputs = [*record.get("derived_from", ()), *meta.get("federation_input_ids", ())]
    for reference in required:
        key = reference.removeprefix("ctx:")
        if meta.get("origin") == "germinate" or meta.get("germinate_trial") or store._index.rows("id=?", (key,)):
            inputs.append(key)
            continue
        try:
            UUID(key)
        except ValueError:
            continue
        inputs.append(key)
    return tuple(dict.fromkeys(inputs))


def _private_investigations(store):
    """Only a candidate list. Callers must check current authority for the individual consumer."""
    rows = store._index.rows("active=1 AND scope='private' AND user='system' AND type='background_task' "
                             "AND id IN (SELECT entry_id FROM work_queue WHERE kind='investigation')")
    return store._index.read(rows)


def _job_basis(store, record, viewer, datasets):
    """Check every input, including records and dataset names carried only in the legacy task scope."""
    from opal.networking.planning_delivery import current_config
    from opal.networking.planning_jobs import planned, visible

    # Internal duplicate detection must still see an admitted job after a pause.
    # A speaker's prompt and captured references require live beneficiary rights.
    entry = Entry.from_dict(record)
    if viewer is not None and planned(entry):
        config = current_config(store, None)
        if config is None:
            return None
        root = store.store_path.parent
        workspace_id = getattr(store, "workspace_id", None)
        if not workspace_id:
            if entry.metadata.get("germinate_trial"):
                return None
            workspace_id = config.raw.get("project", {}).get("workspace_id", root.name)
        ctx = SimpleNamespace(store=store, workspace_id=workspace_id, root=root, data_dir=getattr(store, "data_dir", None))
        if not visible(ctx, config, entry, viewer):
            return None
    scope = json.loads(record["content"]).get("scope")
    if (not isinstance(scope, dict) or not isinstance(scope.get("consumer"), str)
            or not isinstance(scope.get("description"), str) or not _task_access(store, record, scope, viewer)):
        return None
    required = scope.get("required_data", [])
    if not isinstance(required, list) or not all(isinstance(key, str) and key for key in required):
        return None
    inputs = _task_inputs(store, record, required)
    if not all(_accessible(store, key, viewer) for key in inputs):
        return None
    grants = {}
    for name, dataset in datasets.items():
        if name not in required and dataset.get("file") not in required:
            continue
        access = dataset.get("share_scope", "workspace")
        owner = dataset.get("source_user")
        if access != "workspace" and not (access == "private" and viewer and viewer == owner):
            return None
        grants[name] = dict(file=dataset.get("file"), source_user=owner, share_scope=access)
    return inputs, grants


def _task_visible(store, record, viewer):
    return _job_basis(store, record, viewer, _datasets(store)) is not None


def _task_access(store, record, scope, viewer):
    if record.get("stale") or record["metadata"].get("revoked"):
        return False
    if record.get("share_scope") != "private":
        return _accessible(store, record["entry_id"], viewer)
    # The store treats system as the private author. Only its consumer may
    # see the job. Shared trial admission can check for its own duplicate.
    if record["source_user"] != "system" or not store._index.federation_permits(record["entry_id"], viewer or ""):
        return False
    if viewer is not None:
        return viewer == scope["consumer"]
    meta = record["metadata"]
    return meta.get("germinate_trial") and meta.get("request_origin") == "imported_trial"
