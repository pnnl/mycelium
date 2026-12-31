"""Journal a bounded Germinate decision before any contact or execution.

reconsider claims one eligible wake, saves a private answer and commits the
independent changes with their receipts. read_decision accepts only a complete
journal whose immutable bytes and source versions still match its authority.
"""

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

from opal.core_utils import llm_usage_context
from opal.distributed.federation_readers import shared_basis, shared_cache_allowed, shared_work
from opal.distributed.federation_registry import private_directory
from opal.knowledge.browser_basis import atomic_write
from opal.knowledge.planning import (
    PREFIX, Plan, _FINAL, _usable, canonical, current_sources, digest, live_people, source_pins,
)
from opal.knowledge.planning_integrity import intact
from opal.networking import pollinate
from opal.networking.planning_context import Claim, Deferred, LostClaim, supplement, track_preparation
from opal.networking.planning_wake import acknowledge, acknowledge_expired_change, pending, remaining_batch


JOURNAL = PREFIX + "journal:"
_MANIFEST = PREFIX + "manifest:"


def read_decision(store, workspace_id, viewer, entry_id, *, completed=False):
    """Return one current authorized proposal. Private holds never become action requests."""
    from opal.optimization.impact_responses import planning_bindings_current

    with store.locked():
        try:
            people = live_people(store, workspace_id=workspace_id)
            if viewer != "system" and people is not None and viewer not in people:
                return None
            entry = store.get_visible_entry(entry_id, viewer)
            if not entry or entry.stale or entry.share_scope == "private" or not shared_cache_allowed(store, entry):
                return None
            if not _usable(store, entry_id, "system"):
                return None
            meta = entry.metadata
            operation = meta["publication_operation"]
            if (entry.entry_type != "relationship" or entry.source_user != "system"
                    or meta["origin"] != "planning_decision" or meta["planning_version"] != 1
                    or meta["workspace_id"] != workspace_id or not operation.startswith(JOURNAL)
                    or meta["publication_output"] != "decision"
                    or store.publication_entry_id(operation, "decision") != entry_id
                    or not _sealed(store, workspace_id, entry)):
                return None
            group = json.loads(entry.content)
            if (group["status"] not in ("proposed", "waiting") or not group["sources"]
                    or sorted(group["sources"]) != entry.derived_from
                    or meta.get("basis") != _basis(store, group["sources"])
                    or not current_sources(store, group["sources"], viewer)
                    or not current_sources(store, group["sources"], "system")
                    or not all(intact(store, key) for key in entry.derived_from)
                    or not planning_bindings_current(store, workspace_id, group, entry_id)):
                return None
            if not group["steps"]:
                return group
            view = Plan(store, workspace_id, [viewer]).view(viewer)
            tasks = view["tasks"]
            steps = [step for step in group["steps"]
                     if step["task_id"] in group["tasks"] and step["revision"] in group["sources"]
                     and current_step_task(store, workspace_id, step, viewer, tasks=tasks, completed=completed)]
            if steps:
                return dict(group, steps=steps)
            # An instruction revision can retire the job while preserving its
            # independent wait. Keep only the still-current reconsideration.
            waits = [row for row in group["proposals"]
                     if row["action"] == "wait" and active_wait(row, group, view)]
            if not waits:
                return None
            return dict(group, steps=[], proposals=waits, status="waiting",
                        reason=" ".join(row["reason"] for row in waits))
        except (ValueError, TypeError, KeyError, AttributeError, PermissionError):
            return None


def current_step_task(store, workspace_id, step, viewer="system", *, tasks=None, completed=False):
    """Resolve the current task revision of a request, without conferring permission to carry it."""
    if tasks is None:
        tasks = Plan(store, workspace_id, [viewer]).view(viewer)["tasks"]
    key = step["task_id"]
    task = tasks.get(key)
    if not task or task["revision"] != step["revision"]:
        return None
    if task["state"] in _FINAL and not (completed and step["purpose"] == "job" and task["state"] == "completed"):
        return None
    if step["purpose"] == "job":
        if task["owner"] == step["actor"] == "agent" and task["beneficiary"] == step["beneficiary"]:
            return task
        return None
    if step["purpose"] == "invite":
        return task if task["owner"] == step["actor"] else None
    return task if step["purpose"] in ("review", "escalate") else None


def _sealed(store, workspace_id, entry):
    op = _MANIFEST + entry.metadata["request_id"]
    seal = store.get_publication(op, "complete")
    if (not seal or seal.stale or seal.share_scope != "private" or seal.source_user != "system"
            or seal.entry_type != "relationship" or seal.metadata.get("origin") != "planning_manifest"
            or seal.metadata.get("publication_operation") != op or seal.metadata.get("publication_output") != "complete"
            or seal.metadata.get("workspace_id") != workspace_id or seal.metadata.get("planning_version") != 1):
        return False
    # Manifests have no mutable fields. Revisions require a new request.
    rows = store._index.connection.execute(
        "SELECT event FROM local_changes WHERE entry_id=?", (seal.entry_id,)).fetchall()
    if len(rows) != 1 or json.loads(rows[0][0])["after_state"] != digest(seal.to_dict()):
        return False
    return json.loads(seal.content)["journals"].get(entry.entry_id) == digest(entry.to_dict())


def active_wait(proposal, group, view):
    """A wait ends with the relevant owner decision or a replacement wait on the same task."""
    key = proposal["ref"]
    question = view["questions"].get(key)
    if question:
        return question["state"] == "open" and question["head"] == proposal.get("head", key)
    task = view["tasks"].get(key)
    if not task or not task["wait"]:
        return False
    latest = next(event for event in reversed(task["history"]) if event["action"] == "wait")
    return latest["id"] in group["sources"]


def wait_timers(group, view=None, seen=None):
    """Select current deadlines without duplicating a date carried on the task's own wait event."""
    for row in group["proposals"]:
        if row["action"] != "wait" or (view is not None and not active_wait(row, group, view)):
            continue
        if seen is not None:
            if row["ref"] in seen:
                continue
            seen.add(row["ref"])
        task = row["ref"] in group["tasks"]
        at = row.get("wait_until")
        if at and (not task or row.get("wake", at) != at):
            yield at
        if not task and not at and row.get("wake"):
            try:
                when = datetime.fromisoformat(row["wake"])
            except ValueError:
                continue
            if when.tzinfo:
                yield row["wake"]


def _basis(store, pins):
    """Pin indirect scientific caveats. Access to uncited context is checked separately on every read."""
    from opal.knowledge.knowledge_index import _EVIDENCE_LINEAGE
    from opal.networking.pollinate_publication import _pins

    store._index.ensure()
    return digest(_pins(store, pins, lineage=_EVIDENCE_LINEAGE))


def _save_group(store, workspace, request, number, group, audience):
    held = group["status"] == "held"
    if not held and not group["sources"]:
        raise ValueError("A public planning proposal requires evidence")
    op = JOURNAL + digest([request, number])
    meta = dict(origin="planning_decision", planning_version=1, workspace_id=workspace,
                pollinate_eligible=False, request_id=request, **audience)
    if not held:
        meta["basis"] = _basis(store, group["sources"])
    timers = list(dict.fromkeys(wait_timers(group)))
    if timers:
        meta["wait_until"] = timers
    output = dict(output_id="decision", entry_type="relationship", content=canonical(group),
                  derived_from=sorted(group["sources"]), metadata=meta)
    if held:
        output["share_scope"] = "private"
    return store.publish(op, [output], source_user="system")[0]


def _save_manifest(store, workspace, request, wake, receipt, keys):
    journals = {key: digest(store.get_entry(key).to_dict()) for key in keys}
    payload = dict(wake=wake.key, receipt=receipt, journals=journals)
    output = dict(output_id="complete", entry_type="relationship", content=canonical(payload),
                  metadata=dict(origin="planning_manifest", planning_version=1,
                                workspace_id=workspace, pollinate_eligible=False))
    store.publish(_MANIFEST + request, [output], source_user="system", share_scope="private")


def _outcome(groups):
    if not groups:
        return "no_change"
    statuses = {group["status"] for group in groups}
    return next(iter(statuses)) if len(statuses) == 1 else "mixed"


def _check_exposure(store, snapshot):
    # Access loss invalidates the model context itself. A revised but still
    # shared premise only invalidates changes which rely on its old version.
    pins = snapshot["pins"]
    source_pins(store, pins)
    if not all(intact(store, key) for key in pins):
        raise PermissionError("A planning source is unavailable")


def _save_exposure(store, workspace, request, snapshot):
    """Share one access dependency across all outputs of the fitted request, including independent groups."""
    meta = dict(origin="planning_exposure", planning_version=1, workspace_id=workspace,
                pollinate_eligible=False, planning_exposure_ids=sorted(snapshot["pins"]))
    output = dict(output_id="inputs", entry_type="relationship", metadata=meta,
                  content="Records disclosed to the planner.")
    return store.publish(PREFIX + "exposure:" + request, [output], source_user="system")


def _commit(ctx, wake, claim, prepared):
    from opal.networking.planning_inputs import inputs_identity, shared_inputs
    from opal.networking.planning_changes import apply_groups

    store = ctx.store
    request = prepared["request"]
    snapshot = prepared["snapshot"]
    with store.atomic_publication() as staged:
        claim.check()
        _check_exposure(store, snapshot)
        audience = shared_basis(store)
        live = dict(snapshot, commit_time=claim.clock().isoformat())
        current = shared_inputs(ctx, live["people"], live["commit_time"], wake.sources)
        if inputs_identity(current) != inputs_identity(snapshot["data"]):
            raise ValueError("Decision assumptions changed during planning")
        if any(prepared["answer"].values()):
            live["disclosure"] = _save_exposure(staged, ctx.workspace_id, request, snapshot)
            audience["planning_exposure_ids"] = live["disclosure"]
        groups = apply_groups(ctx, staged, request, live, prepared["answer"], prepared["proof"])
        keys = [_save_group(staged, ctx.workspace_id, request, i, group, audience)
                for i, group in enumerate(groups)]
        status = _outcome(groups)
        receipt = acknowledge(staged, "germinate", remaining_batch(staged, wake), outcome=status)
        acknowledge_expired_change(staged, wake)
        _save_manifest(staged, ctx.workspace_id, request, wake, receipt, keys)
        claim.check()
    return status, keys


def _proposal(ctx, config, wake, claim, now, options, complete):
    from opal.networking.planning_inputs import inputs_identity, shared_inputs
    from opal.networking.germinate_planner import _roster, build_snapshot, propose
    from opal.networking.planning_changes import validate_envelope

    folder = private_directory(Path(ctx.root).resolve() / "planning-answers")
    with ctx.store.locked():
        claim.check()
        owner_data = shared_inputs(ctx, _roster(config), now, wake.sources)
        request = digest([ctx.workspace_id, asdict(wake), config.raw, supplement(), inputs_identity(owner_data)])
        path = folder / (request + ".json")
        track_preparation(path)
        if path.is_symlink():
            raise ValueError("Invalid planning preparation")
        if path.exists():
            saved = json.loads(path.read_bytes())
            prepared = saved["prepared"]
            if prepared["request"] != request or digest(prepared) != saved["digest"]:
                raise ValueError("Mismatched planning preparation")
            return prepared
        snapshot = build_snapshot(ctx, config, [wake], now, owner_data=owner_data)
        _check_exposure(ctx.store, snapshot)
        claim.check()

    effort = options.get("effort", {}).get("germinate", "xhigh")
    with llm_usage_context(component="germinate", workspace_id=ctx.workspace_id, task_id=request):
        with pollinate._pollinate_call_budget(0 if claim.recovery_only else 1, effort=effort):
            answer, proof = propose(snapshot, pollinate.complete_operator if complete is None else complete)
    validate_envelope(answer)
    prepared = dict(request=request, snapshot=snapshot, answer=answer, proof=proof)
    data = canonical(dict(prepared=prepared, digest=digest(prepared))).encode()
    with ctx.store.locked():
        claim.check()
        if path.exists():
            raise ValueError("Concurrent preparation for the same planner invocation")
        atomic_write(path, data)
    return prepared


def _claim_one(worker, ctx, config, options, now, result_id):
    settings = deepcopy(config.raw)

    def enabled():
        current = worker._current_project_config(ctx.workspace_id, ctx)
        return current.raw == settings and worker._germinate_enabled(current)

    skipped = set()
    with ctx.store.locked():
        ctx.store.recover_pending_append()
        while page := pending(ctx.store, "germinate", now, skip=skipped):
            for wake in page:
                if result_id is not None and wake.details.get("result_id") != result_id:
                    skipped.add(wake.key)
                    continue
                claim = Claim(ctx, "germinate", wake.key, worker._now, enabled=enabled,
                              seconds=worker._stale_threshold, epoch=options.get("context_epoch", 0))
                if claim.acquire():
                    return wake, claim
                skipped.add(wake.key)
    return None, None


@shared_work
def reconsider(worker, ctx, config, options, *, result_id=None, complete=None):
    """Handle one input without carrying effects. A named batch leaves other wakes untouched
    and returns its journal IDs to the caller recording the generation.
    """
    now = worker._now_iso()
    wake, claim = _claim_one(worker, ctx, config, options, now, result_id)
    if not claim:
        return {"status": "idle"}
    try:
        with claim.context():
            if wake.kind == "quiet":
                with ctx.store.locked():
                    claim.check()
                    acknowledge(ctx.store, "germinate", wake, outcome="quiet")
                    status, journals = "quiet", []
            else:
                prepared = _proposal(ctx, config, wake, claim, now, options, complete)
                status, journals = _commit(ctx, wake, claim, prepared)
        claim.finish()
        if result_id is not None:
            return {"status": status, "journals": journals}
        return {"status": status}
    except LostClaim:
        return {"status": "claim_lost"}
    except Exception as error:
        deferred = error if isinstance(error, Deferred) else None
        try:
            claim.finish(deferred=deferred, failed=True)
        except LostClaim:
            return {"status": "claim_lost"}
        return {"status": "deferred" if deferred else "failed", "error": type(error).__name__}
