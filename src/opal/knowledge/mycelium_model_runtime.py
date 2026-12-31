"""Select changed Pollinate threads and run scientific-model work inside the worker.

A thread is eligible when its material version changes or a new planning input
calls for reconsideration. Each batch takes eligible threads oldest-first within the
configured thread-count and prompt-byte bounds, records a `started` receipt, makes one
reconciliation call and applies the validated proposal. Approval and retry arrive as
request files written by `scripts/mycelium_model.py`; only this process, holding the
model lock and the workspace writer lease, applies them.

Start with run_model_step, which the background worker calls after a completed
Pollinate drain and on every tick. write_request is the CLI's only write.
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Callable

from opal.distributed.federation_readers import shared_work, shared_basis
from opal.knowledge.knowledge_store import revised_text
from opal.knowledge.mycelium_model import (
    SYSTEM_WRITER,
    ModelBusy,
    ModelError,
    RunReceipt,
    apply_changes,
    approve_run,
    build_model_view,
    load_receipts,
    model_lock,
    reconcile,
    render_reconciliation_prompt,
    resume_saved_runs,
    runs_dir,
    write_json_atomic,
    _model_record,
    _now_iso,
    _record_summary,
)

log = logging.getLogger(__name__)

REQUEST_ACTIONS = ("approve", "retry")
# Claims and proposed work that edges may target even when no changed thread cites them.
CLAIM_AND_WORK_TYPES = ("hypothesis", "interpretation", "decision", "recommendation", "experiment_proposal", "task")


def run_model_step(store, workspace_root: Path, project_config, workspace_id: str, *, attempt_batch: bool,
                   complete: Callable[[str, dict], dict] | None = None) -> dict:
    """Recover saved runs, handle requests, and optionally reconcile one bounded batch.

    Returns {"status": "disabled" | "busy" | "ran", ...}. Reconciliation failures are
    recorded in their receipt and re-raised for the caller to log.
    """
    if not project_config.mycelium_model["enabled"]:
        return dict(status="disabled")
    try:
        with model_lock(workspace_root):
            resumed = resume_saved_runs(store, workspace_root)
            requests = process_requests(store, workspace_root, project_config, workspace_id, complete=complete)
            batch = (run_model_batch(store, workspace_root, project_config, workspace_id, complete=complete)
                     if attempt_batch else dict(status="not_attempted"))
    except ModelBusy:
        return dict(status="busy")
    return dict(status="ran", resumed=resumed, requests=requests, batch=batch)


@shared_work
def run_model_batch(store, workspace_root: Path, project_config, workspace_id: str, *,
                    complete: Callable[[str, dict], dict] | None = None,
                    force_thread_ids: tuple[str, ...] = (), retry_of: str | None = None) -> dict:
    """Reconcile one bounded batch of changed threads. The caller holds the model lock."""
    from opal.core_utils import llm_usage_context
    settings = project_config.mycelium_model
    with store.locked():
        reconsider, planning_inputs = _planning_changes(store, workspace_root, project_config)
        view = build_model_view(store, project_config, SYSTEM_WRITER)
        selection = select_changed_threads(store, workspace_root, view, settings, force_thread_ids=force_thread_ids,
                                           reconsider=reconsider)
        for item in selection["consumed"].values():
            if item["entry_id"] in planning_inputs:
                item["planning_inputs"] = planning_inputs[item["entry_id"]]
    if selection["inventory_over_limit"]:
        log.warning("Scientific-model inventory alone needs %s prompt bytes, above max_prompt_bytes=%s; "
                    "%s eligible threads wait unchanged: ws=%s", selection["prompt_bytes"],
                    settings["max_prompt_bytes"], len(selection["deferred"]), workspace_id)
        return dict(status="inventory_over_limit", prompt_bytes=selection["prompt_bytes"],
                    deferred=len(selection["deferred"]))
    if not selection["changes"] and not selection["over_limit"]:
        return dict(status="no_input", deferred=len(selection["deferred"]))
    receipt = RunReceipt.create(
        workspace_root, "reconcile", "started", retry_of=retry_of, consumed=selection["consumed"],
        **shared_basis(store),
        context=dict(prompt_bytes=selection["prompt_bytes"], thread_ids=[c["thread_id"] for c in selection["changes"]],
                     source_record_ids=sorted(selection["source_records"]),
                     concept_ids=[item["entry_id"] for item in view.concepts],
                     question_ids=[item["entry_id"] for item in view.questions],
                     deferred_thread_ids=selection["deferred"]),
    )
    if not selection["changes"]:
        receipt.data["status"] = "over_limit"
        receipt.save()
        return dict(status="over_limit", run_id=receipt.run_id, over_limit=len(selection["over_limit"]))
    try:
        with llm_usage_context(component="mycelium_model", workspace_id=workspace_id, run_id=receipt.run_id):
            proposal = reconcile(view, selection["changes"], selection["source_records"], complete=complete)
        apply_changes(store, SYSTEM_WRITER, proposal, receipt)
        if planning_inputs:
            with store.locked():
                _planning_changes(store, workspace_root, project_config)
    except Exception as error:
        if receipt.data["status"] == "started":
            receipt.data.update(status="failed", error=f"{type(error).__name__}: {error}"[:2000])
            receipt.save()
        raise
    return dict(status=receipt.data["status"], run_id=receipt.run_id,
                operations=len(proposal["operations"]), deferred=len(selection["deferred"]))


def _planning_changes(store, workspace_root, config):
    """Under the store lock, release inherited holds before inspecting wakes or building the model.

    A failed attempt waits for explicit retry or new input. Any admitted thread,
    including a forced retry, must record all its still outstanding wake keys.
    """
    from opal.networking.planning_runtime import release_inherited_reviews, settings
    from opal.networking.planning_wake import acknowledge

    options = settings(config, store)
    if not options or options["mode"] == "paused":
        return set(), {}
    release_inherited_reviews(store)
    handled, reconciled = _model_wake_outcomes(load_receipts(workspace_root))
    reconsider = set()
    outstanding = {}
    for wake in _pending_model_wakes(store):
        ids = wake.details.get("thread_entry_ids", ())
        if not ids or all((entry_id, wake.key) in reconciled for entry_id in ids):
            acknowledge(store, "model", wake, outcome="reconciled" if ids else "no_ready_thread")
            continue
        for entry_id in ids:
            if (entry_id, wake.key) not in reconciled:
                outstanding.setdefault(entry_id, []).append(wake.key)
            if (entry_id, wake.key) not in handled:
                reconsider.add(entry_id)
    return reconsider, outstanding


def _pending_model_wakes(store):
    """A wake page is independent of model admission. Failed inputs can occupy an entire page."""
    from opal.networking.planning_wake import pending

    visited = set()
    now = _now_iso()
    page_size = 16
    while True:
        page = pending(store, "model", now, limit=page_size, skip=visited)
        yield from page
        if len(page) < page_size:
            return
        visited.update(wake.key for wake in page)


def _model_wake_outcomes(receipts):
    """Recover completed work from model receipts even after a crash before acknowledgement."""
    handled = set()
    reconciled = set()
    for receipt in receipts:
        if receipt.data.get("kind") != "reconcile":
            continue
        for item in receipt.data.get("consumed", {}).values():
            for key in item.get("planning_inputs", ()):
                handled.add((item["entry_id"], key))
                if item["outcome"] == "processed" and receipt.data["status"] in {"applied", "awaiting_approval"}:
                    reconciled.add((item["entry_id"], key))
    return handled, reconciled


def select_changed_threads(store, workspace_root: Path, model_view, settings: dict, *,
                           force_thread_ids: tuple[str, ...] = (), reconsider=()) -> dict:
    """Choose eligible threads oldest-first within the configured bounds, without truncating context.

    A thread that cannot fit alone is recorded as over_limit and skipped; threads left
    because the batch is full stay eligible. The caller holds the store lock.
    """
    consumed = consumed_versions(load_receipts(workspace_root))
    if force_thread_ids:
        eligible = [thread for thread in model_view.threads if thread["thread_id"] in force_thread_ids]
    else:
        eligible = [thread for thread in model_view.threads
                    if thread["entry_id"] in reconsider or consumed.get(thread["thread_id"]) != thread["material_version"]]
    changes, over_limit, deferred = [], [], []
    base_records = _context_records(store, model_view)
    records = dict(base_records)
    prompt_bytes = 0
    inventory_bytes = _prompt_bytes(model_view, [], base_records)
    if eligible and inventory_bytes > settings["max_prompt_bytes"]:
        return dict(changes=[], source_records={}, over_limit=[], deferred=[thread["thread_id"] for thread in eligible],
                    consumed={}, prompt_bytes=inventory_bytes, inventory_over_limit=True)
    for thread in eligible:
        if len(changes) >= settings["max_threads_per_run"]:
            deferred.append(thread["thread_id"])
            continue
        change, change_records = _thread_change(store, model_view, thread)
        candidate_bytes = _prompt_bytes(model_view, [*changes, change], {**records, **change_records})
        if candidate_bytes <= settings["max_prompt_bytes"]:
            changes.append(change)
            records.update(change_records)
            prompt_bytes = candidate_bytes
        elif _prompt_bytes(model_view, [change], {**base_records, **change_records}) > settings["max_prompt_bytes"]:
            over_limit.append(dict(thread_id=thread["thread_id"], entry_id=thread["entry_id"],
                                   material_version=thread["material_version"],
                                   reason=f"required context exceeds max_prompt_bytes={settings['max_prompt_bytes']}"))
        else:
            deferred.append(thread["thread_id"])
    consumed_input = {change["thread_id"]: dict(entry_id=change["entry_id"], material_version=change["material_version"],
                                                outcome="processed") for change in changes}
    consumed_input.update({item["thread_id"]: dict(entry_id=item["entry_id"], material_version=item["material_version"],
                                                   outcome="over_limit", reason=item["reason"]) for item in over_limit})
    return dict(changes=changes, source_records=records, over_limit=over_limit, deferred=deferred,
                consumed=consumed_input, prompt_bytes=prompt_bytes, inventory_over_limit=False)


def consumed_versions(receipts: list[RunReceipt]) -> dict[str, str]:
    """Each thread's last consumed material version; failed and over-limit input counts until retry."""
    consumed = {}
    for receipt in receipts:
        if receipt.data.get("kind") != "reconcile":
            continue
        for thread_id, item in (receipt.data.get("consumed") or {}).items():
            consumed[thread_id] = item["material_version"]
    return consumed


def _prompt_bytes(model_view, changes: list[dict], records: dict[str, dict]) -> int:
    return len(render_reconciliation_prompt(model_view, changes, records).encode("utf-8"))


def _context_records(store, model_view) -> dict[str, dict]:
    """Current shared claims and proposed work, plus records already linked in the model, read in full."""
    store._index.ensure()
    placeholders = ",".join("?" for _ in CLAIM_AND_WORK_TYPES)
    rows = store._index.rows(
        f"type IN ({placeholders}) AND active=1 AND scope!='private' "
        "AND (operation IS NULL OR operation NOT LIKE 'mycelium-plan:%')", CLAIM_AND_WORK_TYPES)
    records = {}
    for entry_id in [*(row["id"] for row in rows), *sorted(model_view.records)]:
        record = _full_record(store, entry_id, "claim_or_work" if entry_id not in model_view.records else "linked",
                              summary_only=True)
        if record is not None:
            records[entry_id] = record
    return records


def _thread_change(store, model_view, thread: dict) -> tuple[dict, dict[str, dict]]:
    """Describe one changed thread with its cumulative material evidence, read in full."""
    records = _material_records(store, thread["thread_id"])
    existing_edges = [edge["entry_id"] for edge in model_view.edges
                      if thread["thread_id"] in (edge["source_thread_id"], edge["target_thread_id"])]
    change = dict(thread_id=thread["thread_id"], entry_id=thread["entry_id"],
                  material_version=thread["material_version"], title=thread["title"],
                  open_question=thread["open_question"], synthesis=thread["synthesis"],
                  remaining_gap=thread["remaining_gap"], material_evidence_ids=sorted(records),
                  existing_edge_ids=existing_edges)
    return change, records


def _material_records(store, thread_id: str) -> dict[str, dict]:
    """Include stale material with its warning and omit unauthorized IDs as well as their contents."""
    store._index.ensure()
    rows = store._index.connection.execute(
        "SELECT m.entry_id FROM members m JOIN entries e ON e.id=m.entry_id "
        "WHERE m.thread_id=? AND m.kind='material' "
        "AND (e.operation IS NULL OR e.operation NOT LIKE 'mycelium-plan:%') ORDER BY m.position",
        (thread_id,)).fetchall()
    records = {}
    for row in rows:
        entry_id = row["entry_id"]
        if not store._index.federation_permits(entry_id, ""):
            continue
        record = _full_record(store, entry_id, "thread_material")
        if record is not None:
            records[entry_id] = record
    return records


def _full_record(store, entry_id: str, role: str, *, summary_only: bool = False) -> dict | None:
    """One original record for the prompt. Thread material is sent in full; claims, work and linked records
    are sent as the same bounded summary the model view shows, so the inventory stays small. A record its
    author revised is sent in the revised wording, and truncated is measured against that wording, because
    the original is never shown."""
    entry = _model_record(store, entry_id, SYSTEM_WRITER)
    if entry is None:
        return None
    full_text = revised_text(entry.entry_type, entry.metadata) or entry.content
    text = _record_summary(entry)["summary"] if summary_only else full_text
    record = dict(entry_id=entry_id, role=role, entry_type=entry.entry_type, source_user=entry.source_user,
                  timestamp=entry.timestamp, content=text, status="stale" if entry.stale else "current",
                  pending_review=store._index.context_lineage(entry_id, SYSTEM_WRITER, "network", None)[1]["pending_review"])
    if len(text) < len(full_text.strip()):
        record["truncated"] = True
    return record


# ---------------------------------------------------------------------------
# Approval and retry requests
# ---------------------------------------------------------------------------


def write_request(workspace_root: Path, run_id: str, action: str, user_id: str) -> Path:
    """Write one approval or retry request beside a run's receipt; never touches the store or receipt."""
    if action not in REQUEST_ACTIONS:
        raise ModelError(f"Unknown request action {action!r}; expected one of {list(REQUEST_ACTIONS)}.")
    RunReceipt.load(workspace_root, run_id)
    path = runs_dir(workspace_root) / f"{run_id}.request.json"
    write_json_atomic(path, dict(request_id=uuid.uuid4().hex, run_id=run_id, action=action, user=user_id,
                                 requested_at=_now_iso()))
    return path


def process_requests(store, workspace_root: Path, project_config, workspace_id: str, *,
                     complete: Callable[[str, dict], dict] | None = None) -> list[dict]:
    """Consume each request once: acknowledge it in the receipt, act on it, record the result, remove the file.

    A request whose acknowledgement was saved but whose result was not is acted on again; approval and
    retry are both safe to resume. A malformed request is set aside so it cannot block later work.
    """
    results = []
    directory = runs_dir(workspace_root)
    for path in sorted(directory.glob("*.request.json")) if directory.exists() else []:
        try:
            outcome = _process_one_request(store, workspace_root, project_config, workspace_id, path, complete)
        except (ValueError, KeyError):
            log.exception("Setting aside unreadable scientific-model request %s", path.name)
            path.rename(path.with_name(path.name.replace(".request.json", ".rejected-request")))
            continue
        if outcome is not None:
            results.append(outcome)
    return results


def _process_one_request(store, workspace_root, project_config, workspace_id, path: Path, complete) -> dict | None:
    request = json.loads(path.read_text())
    receipt = RunReceipt.load(workspace_root, request["run_id"])
    acknowledged = receipt.data.setdefault("requests", [])
    prior = next((item for item in acknowledged if item["request_id"] == request["request_id"]), None)
    if prior is not None and prior["result"] != "accepted":
        path.unlink(missing_ok=True)
        return None
    acknowledgement = prior or dict(request, acknowledged_at=_now_iso(), result="accepted")
    if prior is None:
        acknowledged.append(acknowledgement)
        receipt.save()
    acknowledgement["result"] = (_retry_already_started(workspace_root, receipt.run_id, acknowledgement)
                                 or _act_on_request(store, workspace_root, project_config, workspace_id,
                                                    receipt, request, complete))
    latest = RunReceipt.load(workspace_root, receipt.run_id)
    latest.data["requests"] = [acknowledgement if item["request_id"] == request["request_id"] else item
                               for item in latest.data.get("requests", [])]
    latest.save()
    path.unlink(missing_ok=True)
    return acknowledgement


def _retry_already_started(workspace_root, run_id: str, acknowledgement: dict) -> str | None:
    """After a crash between acknowledgement and result, find the retry run that was already created."""
    if acknowledgement["action"] != "retry":
        return None
    for receipt in load_receipts(workspace_root):
        if receipt.data.get("retry_of") == run_id and receipt.data["created_at"] >= acknowledgement["acknowledged_at"]:
            return f"retry {receipt.data['status']} {receipt.run_id}"
    return None


def _act_on_request(store, workspace_root, project_config, workspace_id, receipt, request, complete) -> str:
    """Return the request's outcome text; a failed retry is already recorded in its own run receipt."""
    try:
        if request["action"] == "approve":
            approved = approve_run(store, workspace_root, receipt.run_id, request["user"])
            return f"approval {approved.data['approval']['status']}"
        if receipt.data.get("kind") != "reconcile":
            return "error: only reconciliation runs can be retried; reapply the seed instead"
        thread_ids = tuple(sorted((receipt.data.get("consumed") or {}).keys()))
        outcome = run_model_batch(store, workspace_root, project_config, workspace_id, complete=complete,
                                  force_thread_ids=thread_ids, retry_of=receipt.run_id)
        result = f"retry {outcome['status']} {outcome.get('run_id', '')}".strip()
        if outcome.get("deferred"):
            result += f"; {outcome['deferred']} thread(s) did not fit and need another retry"
        return result
    except Exception as error:
        return f"error: {type(error).__name__}: {error}"[:2000]
