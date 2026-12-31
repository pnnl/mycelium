"""Admit and execute a single beneficiary's authorized background request.

admit binds the immutable queue body to the reviewed task revision. ready and
execute recheck that binding, the grant and the live premises. An interrupted
execution stays on hold unless there is durable evidence of a completed result.
visible verifies the same grant before any prepared result is shown.
"""

from dataclasses import asdict
from datetime import datetime, timedelta
import json

from opal.agentic_analysis.background_investigator import TaskScope
from opal.knowledge.planning import (
    PREFIX, Plan, _authorize_event, _commitment_head, as_of, canonical, digest, planning_time, source_pins,
)
from opal.knowledge.planning_integrity import recorded_state
from opal.knowledge.planning_report import reporting
from opal.networking.planning_effects import authorized, request_id
from opal.networking.planning_journal import current_step_task, read_decision
from opal.session_updates import INVESTIGATION_RESULT, delivery_metadata


_JOB = PREFIX + "job:"
_TRIAL = "imported-trial:" + PREFIX
_RECEIPT = PREFIX + "admission:"
_RESULT = PREFIX + "job-result:"
_INVALID = (ValueError, KeyError, TypeError, AttributeError, PermissionError, OSError, RuntimeError)


def planned(entry):
    """Keep a planned job on its guarded execution path even if a routing marker is removed."""
    meta = entry.metadata
    return entry.entry_type == "background_task" and (
            "planning_request" in meta or "planning_journal" in meta or meta.get("origin") == "planning_job"
            or str(meta.get("publication_operation")).startswith((_JOB, _TRIAL)))


def _event(ctx, config, task, key, action, *, finding=None):
    plan = Plan(ctx.store, ctx.workspace_id, config.users)
    sources = source_pins(ctx.store, [finding]) if finding else {}
    payload = dict(action=action, task_id=task["id"], head=task["head"], sources=sources,
                   reason="Authorized background request", wake=None)
    if action == "wait":
        payload.update(interrupted=True, reason="Reconcile the interrupted investigation before proceeding.",
                       wake="The responsible person confirms the outcome of the original attempt.")
    _authorize_event(task, "agent", payload)
    operation, previous = plan._request("system", digest([key, action]), payload)
    parents = [_commitment_head(task)]
    if action == "start":
        if task["held"] or task["missing"]:
            raise PermissionError("Required input unavailable")
        parents.extend(task["satisfied_by"])
    if not previous:
        plan._write("system", operation, payload, parents)


def _queue(ctx, task, step, journal, key):
    from opal.distributed.federation_readers import require_shared_cache

    store = ctx.store
    scope = TaskScope(step["step"], step["beneficiary"], task["reason"], list(step["record_ids"]),
                      "unknown", task["origin"], requested_by=task.get("requester"))
    payload = dict(pending_investigation=True, scope=asdict(scope))
    meta = dict(origin="planning_job", planning_request=key, planning_journal=journal, pollinate_eligible=False)
    if step.get("thread_id"):
        meta["thread_id"] = step["thread_id"]
    if store._index.has_federation_editions():
        require_shared_cache(store, store.get_entry(journal))
        meta.update(federation_reader_version=1, federation_input_ids=[journal])
    output = dict(output_id="task", entry_type="background_task", content=canonical(payload),
                  metadata=meta, derived_from=[journal])
    return store.publish(_JOB + key, [output], source_user="system")[0]


def _binding(ctx, entry, step):
    meta = entry.metadata
    key = request_id(ctx.workspace_id, step)
    operation = (_TRIAL if step.get("imported_trial") else _JOB) + key
    if (entry.stale or entry.source_user != "system" or entry.entry_type != "background_task"
            or meta.get("revoked") or meta.get("pending_review")
            or meta["planning_request"] != key or meta["publication_operation"] != operation
            or entry.entry_id != ctx.store.publication_entry_id(operation, "task")):
        raise ValueError("Invalid queue identity")
    grant = meta["imported_admission_sha256"] if step.get("imported_trial") else None
    if not grant and (meta.get("origin") != "planning_job" or "request_origin" in meta or "requested_by" in meta):
        raise ValueError("Queue attribution changed")
    return dict(workspace=ctx.workspace_id, journal=meta["planning_journal"], step=digest(step), grant=grant,
                task=entry.entry_id, content=digest(entry.content), parents=entry.derived_from)


def admit(ctx, config, step, journal, key, now, check):
    """Commit one authorized admission. A task without its matching receipt cannot be claimed."""
    store = ctx.store
    status = "admitted"
    task_id = None
    if step.get("imported_trial"):
        from opal.distributed.trial_selection import carry_planned_trial
        status, task_id = carry_planned_trial(ctx, step, journal, key, now, check=check)
        if not task_id:
            return status, None
    with store.locked():
        check()
        if key != request_id(ctx.workspace_id, step) or not authorized(ctx, config, journal, step, now=now):
            raise PermissionError("Invalid request")
        task = current_step_task(store, ctx.workspace_id, step)
        if task["state"] == "possible":
            _event(ctx, config, task, key, "accept")
        check()
        if not task_id:
            task_id = _queue(ctx, task, step, journal, key)
        entry = store.get_entry(task_id)
        binding = _binding(ctx, entry, step)
        if binding["journal"] != journal:
            raise ValueError("Conflicting journal")
        if not store.get_publication(_RECEIPT + key, "job") and not recorded_state(store, entry):
            raise ValueError("Queue changed before admission")
        output = dict(output_id="job", entry_type="relationship", content=canonical(binding),
                      metadata=dict(origin="planning_admission", pollinate_eligible=False))
        check()
        store.publish(_RECEIPT + key, [output], source_user="system", share_scope="private")
        return status, task_id


def _resolve(ctx, config, entry, *, now=None, recorded_result=False):
    meta = entry.metadata
    journal, key = meta["planning_journal"], meta["planning_request"]
    completed = recorded_result or meta.get("investigation_status") == "completed"
    group = read_decision(ctx.store, ctx.workspace_id, "system", journal, completed=completed)
    step, = [item for item in group["steps"] if item["purpose"] == "job"
             and request_id(ctx.workspace_id, item) == key]
    receipt = ctx.store.get_publication(_RECEIPT + key, "job")
    if (not receipt or receipt.stale or receipt.share_scope != "private" or not recorded_state(ctx.store, receipt)
            or receipt.content != canonical(_binding(ctx, entry, step))
            or not ctx.store._index.federation_permits(entry.entry_id, "")
            or not authorized(ctx, config, journal, step, now=now, completed=completed)):
        raise PermissionError("Unverified job")
    if step.get("imported_trial"):
        from opal.distributed.trial_selection import verify_planned_trial
        verify_planned_trial(ctx, entry, now=now, materialize=False)
    return step, current_step_task(ctx.store, ctx.workspace_id, step, completed=completed)


def visible(ctx, config, entry, viewer):
    """Allow only the bound beneficiary to see a planning job or receive its exact submitted report."""
    with ctx.store.locked():
        try:
            current = ctx.store.get_entry(entry.entry_id)
            if current.to_dict() != entry.to_dict():
                return False
            step, task = _resolve(ctx, config, entry)
            if viewer != step["beneficiary"]:
                return False
            meta = entry.metadata
            if meta.get("investigation_status") != "completed":
                return True
            key = meta["investigation_finding_id"]
            finding = ctx.store.get_visible_entry(key, viewer)
            if not finding or finding.stale or task.get("submission") != source_pins(ctx.store, [key], viewer):
                return False
            delivery = finding.metadata["delivery"]
            expected = delivery_metadata(kind=INVESTIGATION_RESULT, recipient_user_ids=[viewer],
                                         available_at=meta["planning_available_at"], source_task_id=entry.entry_id)
            return meta.get("planning_reconciled") is True and delivery == expected
        except _INVALID:
            return False


def ready(ctx, config, entry, now):
    """Skip denied and previously launched jobs without blocking later unrelated work."""
    if not planned(entry):
        return True
    with ctx.store.locked(), planning_time(now):
        try:
            step, task = _resolve(ctx, config, entry, now=now)
            if task["state"] != "accepted" or entry.metadata.get("started_at") or entry.metadata.get("planning_claim"):
                return False
            return True
        except _INVALID:
            return False


def _check(worker, ctx, config, entry, claim):
    live = worker._current_project_config(ctx.workspace_id, ctx)
    current = ctx.store.get_entry(entry.entry_id)
    meta = current.metadata
    expires = datetime.fromisoformat(meta["started_at"]) + timedelta(seconds=worker._stale_threshold)
    if (live.raw != config.raw or meta["planning_claim"] != claim or worker._now() >= expires
            or meta["investigation_status"] != "executing"):
        raise PermissionError("Execution claim lost")
    return _resolve(ctx, live, current, now=worker._now_iso())


def _submit(ctx, config, entry, step, task, key, finding_id, available_at, *, recovery=False):
    store = ctx.store
    finding = store.get_visible_entry(finding_id, step["beneficiary"])
    if not finding or finding.stale or finding.entry_type != "finding" or not finding.content.strip():
        raise ValueError("Investigation has no available report")
    delivery = delivery_metadata(kind=INVESTIGATION_RESULT, recipient_user_ids=[step["beneficiary"]],
                                 available_at=available_at, source_task_id=entry.entry_id)
    if "delivery" in finding.metadata:
        earlier = finding.metadata["delivery"]
        if not recovery or not isinstance(earlier, dict) or dict(earlier, available_at=available_at) != delivery:
            raise ValueError("Conflicting delivery")
    if finding.metadata.get("delivery") != delivery:
        store.update_entry_metadata(finding_id, "delivery", delivery)
    if task["state"] == "started":
        _event(ctx, config, task, key, "submit", finding=finding_id)
    elif task.get("submission") != source_pins(store, [finding_id]):
        raise ValueError("Conflicting submission")


def _result(entry, pins, completed):
    meta = entry.metadata
    return dict(job=entry.entry_id, claim=meta["planning_claim"], started=meta["started_at"],
                finding=pins, completed=completed)


def _record_result(store, entry, finding_id, completed):
    result = _result(entry, source_pins(store, [finding_id]), completed)
    output = dict(output_id="result", entry_type="relationship", content=canonical(result),
                  metadata=dict(origin="planning_result", pollinate_eligible=False))
    store.publish(_RESULT + entry.metadata["planning_request"], [output], source_user="system", share_scope="private")


def _read_result(store, entry):
    receipt = store.get_publication(_RESULT + entry.metadata["planning_request"], "result")
    if not receipt:
        return None
    result = json.loads(receipt.content)
    finding, = result["finding"]
    completed = result["completed"]
    if (receipt.stale or receipt.share_scope != "private" or receipt.source_user != "system"
            or not recorded_state(store, receipt)
            or result != _result(entry, source_pins(store, [finding]), completed)):
        raise ValueError("Unverified result")
    return finding, completed


def _finish(store, entry, finding_id, completed, available_at):
    store.update_entry_metadata_fields(entry.entry_id, dict(
        investigation_status="completed", investigation_finding_id=finding_id, completed_at=completed,
        planning_reconciled=True, planning_available_at=available_at, issue_code=None))


def _run(worker, ctx, config, entry):
    store = ctx.store
    key = entry.metadata["planning_request"]
    token = entry.metadata["planning_claim"]
    scope = TaskScope(**json.loads(entry.content)["scope"])
    if scope.imported_trial:
        from opal.distributed.imported_trial_queue import execute_imported_task
        result = execute_imported_task(ctx, entry, worker._build_investigator, worker._now_iso,
                                       check=lambda: _check(worker, ctx, config, entry, token))
        if result:
            with store.locked():
                _recover_one(ctx, config, store.get_entry(entry.entry_id))
        return result

    def check():
        with store.locked():
            return _check(worker, ctx, config, entry, token)

    investigator = worker._build_investigator(ctx)
    step, _ = check()
    if step.get("capability") or hasattr(investigator, "for_planning"):
        investigator = investigator.for_planning(step.get("capability"), check)
    with reporting(store, check, entry, scope) as created:
        finding_id = investigator.investigate(scope)
    with store.locked():
        step, task = check()
        if finding_id not in created:
            raise ValueError("Missing fresh report")
        completed = worker._now_iso()
        _record_result(store, entry, finding_id, completed)
        _submit(ctx, config, entry, step, task, key, finding_id, completed)
        worker._record_investigation_execution(store, entry.entry_id, investigator, finding_id)
        _finish(store, entry, finding_id, completed, completed)
    return True


def _recover_one(ctx, config, entry):
    store, meta = ctx.store, entry.metadata
    if meta.get("planning_reconciled"):
        return
    key = meta["planning_request"]
    # Approval or a deadline can pass after a timely result was committed.
    # Only that exact result can use display authority in place of launch eligibility.
    result = _read_result(store, entry)
    step, task = _resolve(ctx, config, entry, recorded_result=result is not None)
    # The user's cursor may have advanced while the worker was unavailable.
    # Preserve the original execution time separately from first availability.
    available = as_of().isoformat()
    if step.get("imported_trial") and meta["investigation_status"] == "completed":
        if not meta.get("investigation_finding_id"):
            return
        _submit(ctx, config, entry, step, task, key, meta["investigation_finding_id"], available, recovery=True)
        store.update_entry_metadata_fields(entry.entry_id, dict(planning_reconciled=True, planning_available_at=available))
    elif result and not step.get("imported_trial"):
        finding, completed = result
        _submit(ctx, config, entry, step, task, key, finding, available, recovery=True)
        _finish(store, entry, finding, completed, available)
    elif task["state"] in ("started", "accepted") and not task["wait"]:
        _event(ctx, config, task, key, "wait")


def recover_submissions(ctx, config, now=None):
    """Reconcile interrupted work across the whole planning queue, including older confined trials."""
    store = ctx.store
    with store.locked(), planning_time(now):
        rows = store._index.rows("""
            type='background_task' AND (operation LIKE ? OR operation LIKE ?)
            AND id IN (SELECT entry_id FROM work_queue WHERE kind='investigation'
                       AND status IN ('held','blocked','completed'))
        """, (_JOB + "%", _TRIAL + "%"))
        for row in rows:
            try:
                _recover_one(ctx, config, store.get_entry(row["id"]))
            except _INVALID:
                continue


def execute(worker, ctx, config, entry):
    """Claim and run at most once. Hold ambiguous executions for reconciliation instead of relaunching."""
    store = ctx.store
    with planning_time(worker._now):
        with store.locked():
            store.recover_pending_append()
            current = store.get_entry(entry.entry_id)
            if (current.metadata.get("investigation_status", "pending") != "pending"
                    or worker._current_project_config(ctx.workspace_id, ctx).raw != config.raw
                    or not ready(ctx, config, current, worker._now_iso())):
                return False
            step, task = _resolve(ctx, config, current)
            key = current.metadata["planning_request"]
            token = 1
            store.update_entry_metadata_fields(entry.entry_id, dict(
                investigation_status="executing", started_at=worker._now_iso(), planning_claim=token))
            claimed = store.get_entry(entry.entry_id)
        try:
            with store.locked():
                _check(worker, ctx, config, claimed, token)
                _event(ctx, config, task, key, "start")
            return _run(worker, ctx, config, claimed)
        except Exception:
            store.compare_and_update_entry_metadata(
                entry.entry_id, {"investigation_status": ("executing",), "planning_claim": (token,)},
                {"investigation_status": "held", "issue_code": "reconcile_execution"})
            with store.locked():
                try:
                    _recover_one(ctx, worker._current_project_config(ctx.workspace_id, ctx),
                                 store.get_entry(entry.entry_id))
                except _INVALID:
                    pass
            return False
