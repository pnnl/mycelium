"""Select and run the Mycelium planner while preserving Pollinate-only workspaces.

Readers use settings to resolve the workspace switches. The worker calls
activate before any queue drain, drain_pollination for one fenced synthesis
or replay, and reconcile for outstanding work even on quiet ticks.
"""

from copy import deepcopy
from pathlib import Path

from opal.distributed.federation_registry import private_directory
from opal.knowledge.browser_basis import atomic_write
from opal.knowledge.planning import current_sources, source_pins
from opal.networking import pollinate
from opal.networking.planning_context import Claim, Deferred, LostClaim
from opal.networking.pollinate_batch import BrowserChangeNeedsReview


_ACTIVATION = "mycelium-plan:activation:v1"
_HELD = ("planning_deferred", "planning_retry")


def germinate_enabled(config):
    """Validate the workspace switch before claiming any work."""
    return (getattr(config, "germinate", None) or {}).get("enabled") is True


def settings(config, store):
    """Germinate alone permits observation. Removing an activated switch pauses the workspace."""
    enabled = germinate_enabled(config)
    raw = getattr(config, "raw", None)
    selected = raw.get("planning") if isinstance(raw, dict) else None
    if selected is None:
        first = store.get_publication(_ACTIVATION, "worker") if hasattr(store, "get_publication") else None
        if first is None:
            return {"mode": "observe"} if enabled else None
        if not enabled or first.metadata.get("implicit_observation") is not True:
            return {"mode": "paused"}
        if store.get_publication(_ACTIVATION, "explicit"):
            return {"mode": "paused"}
        return {"mode": "observe"}
    if not isinstance(selected, dict) or selected.get("mode") not in ("observe", "active", "paused"):
        raise ValueError("planning.mode must be observe, active or paused")
    efforts = selected.get("effort", {})
    if (not isinstance(efforts, dict) or set(efforts) - {"pollinate", "germinate", "signal"}
            or any(value not in {"low", "medium", "high", "xhigh"} for value in efforts.values())):
        raise ValueError("Invalid planning effort")
    if type(selected.get("signal", False)) is not bool or type(selected.get("context_epoch", 0)) is not int:
        raise ValueError("Expected boolean signal and integer context_epoch")
    return selected


def activate(ctx, config):
    """Keep the original activation ID visible to older binaries. An explicit upgrade gets its own receipt."""
    with ctx.store.locked():
        options = settings(config, ctx.store)
        if not options or options["mode"] == "paused":
            return options
        explicit = config.raw.get("planning") is not None
        first = ctx.store.get_publication(_ACTIVATION, "worker")
        metadata = dict(origin="planning_activation", pollinate_eligible=False)
        if first is None:
            if not explicit:
                metadata["implicit_observation"] = True
            output_id = "worker"
        elif explicit and first.metadata.get("implicit_observation") is True:
            output_id = "explicit"
            if ctx.store.get_publication(_ACTIVATION, output_id):
                return options
        else:
            return options
        output = dict(output_id=output_id, entry_type="relationship", content="Planning writer enabled.",
                      metadata=metadata)
        ctx.store.publish(_ACTIVATION, [output], source_user="system")
    return options


def _claim(worker, ctx, config, options, entry):
    snapshot = deepcopy(config.raw)

    def enabled():
        current = worker._current_project_config(ctx.workspace_id, ctx)
        return current.raw == snapshot and settings(current, ctx.store) == options

    claim = Claim(ctx, "pollinate", entry.entry_id, worker._now, seconds=worker._stale_threshold,
                  enabled=enabled, epoch=options.get("context_epoch", 0))
    with ctx.store.locked():
        ctx.store.recover_pending_append()
        task = ctx.store.get_entry(entry.entry_id)
        status = task.metadata.get("pollination_status") or "pending"
        if task.stale or status not in ("pending", *_HELD):
            return None
        committed = False
        if status in _HELD:
            from opal.networking.pollinate_publication import _operation
            ids = pollinate._task_payload(task)["candidate_entry_ids"]
            operation = _operation(ctx.workspace_id, [ctx.store.get_entry(key) for key in ids])
            committed = ctx.store.get_publication(operation, "result") is not None
        if not claim.acquire(committed=committed):
            return None
        ctx.store.update_entry_metadata_fields(entry.entry_id, dict(
            pollination_status="executing", started_at=worker._now_iso(), planning_claim=claim.token))
    return claim


def _checkpoint(store, task_id, claim):
    claim.check()
    task = store.get_entry(task_id)
    if task.stale or task.metadata.get("planning_claim") != claim.token or task.metadata.get("pollination_status") != "executing":
        raise LostClaim()


def _ready_subset(store, task):
    """Keep waiting inputs outside an unrelated ready synthesis and retain them for the backlog."""
    candidates = pollinate._task_payload(task)["candidate_entry_ids"]
    shared, reviewed = [], []
    for key in candidates:
        try:
            pins = source_pins(store, [key])
        except (KeyError, ValueError):
            continue
        shared.append(key)
        if current_sources(store, pins, "system", reviewed=True):
            reviewed.append(key)
    ready = reviewed or shared
    if ready and ready != candidates:
        store.update_entry_metadata_fields(task.entry_id, dict(pollination_ready_ids=ready,
                                           planning_held_ids=[key for key in candidates if key not in ready]))
        return store.get_entry(task.entry_id)
    return task


def _retries(ctx):
    """Rotate a bounded retry page so a long list of denied lookups cannot starve later work."""
    store = ctx.store
    with store.locked():
        store._index.ensure()
        cursor = private_directory(Path(ctx.root) / "planning-claims") / "retry-page"
        after = cursor.read_text() if cursor.exists() else ""
        rows = store._index.connection.execute("""
            SELECT entry_id FROM work_queue WHERE kind='pollination' AND status IN (?,?)
            ORDER BY entry_id<=?,entry_id LIMIT 80
        """, (*_HELD, after)).fetchall()
        if not rows:
            return []
        if len(rows) == 80:
            atomic_write(cursor, rows[-1][0].encode())
        return [store.get_entry(row[0]) for row in rows if store._index.federation_permits(row[0], "")]


def drain_pollination(worker, ctx, entry, config, options):
    """Prefer new intake and retry held work only when it has a valid claim."""
    from opal.distributed.federation_pollination import pollination_entry

    store = ctx.store
    with store.locked():
        store.recover_pending_append()
        entry = pollination_entry(ctx, entry)
        if entry and worker._is_unsupported_pollination_task(entry):
            worker._quarantine_unsupported_pollination_task(store, entry)
            return {"status": "quarantined", "task_entry_id": entry.entry_id}
    if entry is None:
        for prior in _retries(ctx):
            claim = _claim(worker, ctx, config, options, prior)
            if claim:
                entry = prior
                break
        else:
            return {"status": "no_pending_task", "task_entry_id": None}
    else:
        with store.locked():
            claim = _claim(worker, ctx, config, options, entry)
            if claim:
                entry = _ready_subset(store, store.get_entry(entry.entry_id))
        if not claim:
            return {"status": "claim_lost", "task_entry_id": entry.entry_id}
    try:
        return _execute(worker, ctx, entry, config, options, claim)
    except LostClaim:
        return {"status": "claim_lost", "task_entry_id": entry.entry_id}


def _execute(worker, ctx, entry, config, options, claim):
    store = ctx.store
    task_id = entry.entry_id

    def check():
        _checkpoint(store, task_id, claim)

    try:
        with claim.context():
            result = pollinate.dispatch_pollinate_task(
                store=store, workspace_root=ctx.root, workspace_id=ctx.workspace_id,
                project_description=config.project_description, project_objectives=config.project_objectives,
                task_entry=entry, planning_claim=check,
                max_llm_calls=0 if claim.recovery_only else 1,
                effort=options.get("effort", {}).get("pollinate", "high"))
    except LostClaim:
        raise
    except Exception as error:
        deferred = error if isinstance(error, Deferred) else None
        status = "planning_deferred" if deferred else "planning_retry"
        if isinstance(error, BrowserChangeNeedsReview):
            status = "failed"
        with store.locked():
            check()
            claim.finish(deferred=deferred, failed=True)
            store.update_entry_metadata_fields(task_id, dict(pollination_status=status,
                                                              pollination_error=type(error).__name__))
        return dict(status="deferred" if deferred else "failed", task_entry_id=task_id, error=type(error).__name__)

    with store.locked():
        check()
        store.update_entry_metadata_fields(task_id, dict(
            pollination_status="completed", completed_at=worker._now_iso(),
            pollination_llm_calls=result.get("llm_calls_used", 0), pollination_candidates=result["candidates"],
            pollination_events=result["events"], pollination_threads_persisted=result.get("thread_updates_persisted", 0),
            pollination_candidate_fingerprint=result["candidate_fingerprint"]))
        claim.finish()
    return dict(status="completed", task_entry_id=task_id, result=result)


def release_inherited_reviews(store):
    """Release only automatic thread holds whose direct and indirect sources have all cleared review."""
    with store.locked():
        store.recover_pending_append()
        rows = store._index.rows(
            "type='thread' AND active=1 AND user='system' AND operation LIKE 'thread-version:%' "
            "AND id IN (SELECT entry_id FROM entry_state WHERE pending_review=1) "
            "AND (SELECT count(*) FROM local_changes WHERE entry_id=entries.id)=1", ())
        for record in store._index.read(rows):
            meta = record["metadata"]
            if meta.get("planning_version") != 1 or not meta.get("inherited_pending_ids"):
                continue
            if _original_basis_reviewed(store, record):
                store.update_entry_metadata_fields(record["entry_id"], dict(pending_review=False, inherited_pending_ids=[]),
                                                   change_context={"kind": "planning.inherited_release"})


def _original_basis_reviewed(store, record):
    from opal.knowledge.planning_integrity import intact

    meta = record["metadata"]
    key = meta.get("pollinate_result_id")
    if not key or not intact(store, record):
        return False
    manifest = store.get_visible_entry(key, "system")
    if not manifest or manifest.stale or manifest.source_user != "system":
        return False
    result = manifest.metadata
    op = result.get("publication_operation", "")
    if (result.get("planning_version") != 1 or result.get("origin") != "pollinate_prepared"
            or not op.startswith(("pollinate-prepared:", "pollinate-authored-v4:"))
            or store.publication_entry_id(op, "result") != key
            or record["entry_id"] not in result.get("published_thread_ids", ())):
        return False
    pins = result.get("source_versions", {})
    parents = store._publication_references(record["derived_from"], meta)
    return (set(meta["inherited_pending_ids"]).issubset(parents) and set(parents).issubset(pins)
            and current_sources(store, pins, "system", reviewed=True))


def reconcile(worker, ctx, options, config):
    """Check prior releases and timed work even on ticks with no new synthesis."""
    from opal.networking.planning_journal import reconsider
    from opal.networking import planning_effects, planning_signal

    release_inherited_reviews(ctx.store)
    result = {}
    if worker._germinate_enabled(config):
        result["germinate"] = reconsider(worker, ctx, config, options)
    if options["mode"] == "active" and options.get("signal") is True:
        result["mandatory"] = planning_effects.carry(worker, ctx, config, options)
        result["signal"] = planning_signal.route(worker, ctx, config, options)
    return result
