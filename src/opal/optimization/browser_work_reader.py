"""Read persisted investigation transitions and Germinate proposals for a browser snapshot.

Tasks refer to an actual finding or thread by identity. Proposed steps retain the version
on which they were decided. Start with work_items.
"""
import json

from opal.optimization.browser_record_reader import checked_inputs
from opal.networking.germinate_history import AGENT_TASK_OPERATION, person_step_open, unfinished_historical_job
from opal.networking.session_direction import _task_visible
from opal.networking.session_direction import _private_investigations
from opal.knowledge.knowledge_store import Entry


def private_system_tasks(store, viewer, authorized):
    """A system-authored private investigation belongs to its consumer under Germinate's task rule."""
    tasks = {}
    for raw in _private_investigations(store):
        if raw["metadata"].get("revoked") or any(i not in authorized for i in raw.get("derived_from", [])):
            continue
        if _task_visible(store, raw, viewer):
            tasks[raw["entry_id"]] = Entry.from_dict(raw)
    return tasks


def _task(snapshot, entry):
    from opal.networking.planning_delivery import current_config
    from opal.networking.planning_jobs import planned, visible

    m = entry.metadata
    if unfinished_historical_job(m):
        return None
    raw = json.loads(entry.content)
    if not isinstance(raw, dict) or not raw.get("pending_investigation"):
        return None
    if planned(entry):
        config = current_config(snapshot.ctx.store, snapshot.ctx.project_config)
        if not config or not visible(snapshot.ctx, config, entry, snapshot.viewer):
            return None
    scope = raw.get("scope") or {}
    state = m.get("investigation_status") or "pending"
    if state not in {"pending", "executing", "completed", "failed", "blocked"}:
        return None
    question = m.get("question_id") or m.get("target_id")
    if question and question not in snapshot.records and question not in snapshot.threads:
        return None
    requested = m.get("requested_by") or scope.get("requested_by")
    if requested is None and scope.get("source") == "explicit" and not planned(entry):
        requested = scope.get("consumer")
    finding = m.get("investigation_finding_id")
    if finding not in snapshot.records or state != "completed":
        finding = None
    code = m.get("issue_code")
    if code not in {"input_missing", "input_changed", "permission_changed", "execution_failed", "output_restricted",
                    "execution_interrupted", "target_changed"}:
        code = "execution_failed" if state == "failed" else None
    selected = m.get("inputs", []) if entry.source_user == snapshot.viewer else []
    inputs = [dict(id=i["id"], sha256=i["sha256"]) for i in selected if i.get("id") and i.get("sha256")]
    checked = checked_inputs(snapshot, snapshot.records[finding]) if finding else []
    return dict(id=entry.entry_id, kind="investigation", state=state, question_id=question,
                inputs=inputs, checked_inputs=checked, consumer=scope.get("consumer"),
                **snapshot.premises.qualification(entry.entry_id, snapshot.viewer),
                basis_record_ids=[i for i in entry.derived_from if i in snapshot.records],
                requested_by=requested, updated_at=m.get("completed_at") or m.get("started_at") or entry.timestamp,
                result_record_id=finding, issue_code=code if requested == snapshot.viewer else None,
                retry_scheduled=state == "pending" and bool(m.get("investigation_attempts")))


def _steps(snapshot, entry):
    data = json.loads(entry.content)
    if not isinstance(data, dict):
        return
    for index, step in enumerate(data.get("steps", [])):
        if not isinstance(step, dict) or not isinstance(step.get("record_ids"), list):
            continue
        if not isinstance(step.get("step"), str) or not isinstance(step.get("actor"), str):
            continue
        tid = step.get("thread_id")
        version = step.get("thread_entry_id")
        if tid not in snapshot.threads or version not in snapshot.records:
            continue
        if any(i not in snapshot.records for i in step.get("record_ids", [])):
            continue
        latest = snapshot.threads[tid]
        carried = None
        if step["actor"] == "agent":
            task_id = snapshot.ctx.store.publication_entry_id(AGENT_TASK_OPERATION + entry.entry_id, "task")
            carried = snapshot.all.get(task_id)
            if not carried or unfinished_historical_job(carried.metadata):
                continue
            open_step = False
        else:
            open_step = person_step_open(snapshot.ctx.store, entry.to_dict(), step, latest)
        changed = any(snapshot.premises.qualification(i, snapshot.viewer) for i in [version, *step["record_ids"]])
        yield dict(**({"basis_changed": True} if changed else {}), id=f"{entry.entry_id}/{index}", kind="germinate_step", state="proposed",
                   task_id=carried.entry_id if carried else None,
                   question_id=tid, thread_entry_id=version, earlier_version=version != latest,
                   actor=step["actor"], text=step["step"], updated_at=entry.timestamp,
                   open=open_step,
                   requested_by=None, result_record_id=None, issue_code=None)


def _planning_steps(snapshot, journal, admitted):
    """Join current proposals by instruction identity without reading anyone's private inbox."""
    from opal.knowledge.planning import current_sources, digest
    from opal.networking.planning_effects import request_id
    from opal.networking.planning_journal import read_decision

    store = snapshot.ctx.store
    group = read_decision(store, snapshot.workspace_id, snapshot.viewer, journal.entry_id)
    # A pending review is addressed through Signal's narrower recipient path.
    if not group or not current_sources(store, group["sources"], snapshot.viewer, reviewed=True):
        return
    for step in group["steps"]:
        key = request_id(snapshot.workspace_id, step)
        task = admitted.get((journal.entry_id, key))
        if step.get("imported_trial") and not task:
            from opal.distributed.trial_selection import visible_trial_proposal

            if not visible_trial_proposal(snapshot.ctx, snapshot.viewer, journal.entry_id, key, step):
                continue
        thread = step.get("thread_id")
        version = step.get("thread_entry_id")
        if thread and snapshot.threads.get(thread) != version:
            continue
        basis = [i for i in step["record_ids"] if i in snapshot.records]
        question = thread or next((i for i in basis if snapshot.records[i].entry_type == "open_question"), None)
        yield dict(id=journal.entry_id + "/" + digest(step), kind="germinate_step", state="proposed",
                   task_id=task["id"] if task else None, planning_task_id=step["task_id"],
                   revision=step["revision"], purpose=step["purpose"], question_id=question,
                   thread_entry_id=version, earlier_version=False, basis_record_ids=basis,
                   actor=step["actor"], text=step["step"], updated_at=journal.timestamp,
                   open=not task or task["state"] in {"pending", "executing"},
                   requested_by=task["requested_by"] if task else None, result_record_id=None, issue_code=None)


def work_items(snapshot):
    items = {}
    journals = []
    admitted = {}
    for entry in snapshot.all.values():
        if entry.entry_type == "background_task":
            try:
                item = _task(snapshot, entry)
            except (ValueError, TypeError):
                continue
            if item:
                items[item["id"]] = item
                if "planning_request" in entry.metadata:
                    admitted[entry.metadata["planning_journal"], entry.metadata["planning_request"]] = item
        elif entry.entry_type == "relationship" and entry.metadata.get("origin") == "germinate_decision":
            for item in _steps(snapshot, entry):
                items[item["id"]] = item
        elif entry.entry_type == "relationship" and entry.metadata.get("origin") == "planning_decision":
            journals.append(entry)
    for journal in journals:
        for item in _planning_steps(snapshot, journal, admitted):
            items[item["id"]] = item
    return items
