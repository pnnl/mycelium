"""Test contract: the background worker runs scientific-model work after Pollinate without affecting it.

How: drive a real BackgroundWorker over a real store, real project.yaml and real Pollinate
queue, task records and drain bookkeeping. Pollinate's semantic organization is replaced at
its dispatch_batch_task boundary by a deterministic publisher of real thread versions, and
the reconciliation model call is replaced through core_utils.complete_structured. These
tests therefore prove scheduling, isolation and concurrency mechanics, not either model's
judgment.
Out of scope: reconciliation validation and recovery, covered in context_graph_evolution.
"""

from __future__ import annotations

import json
import threading

import pytest

from opal import core_utils
from opal.knowledge import mycelium_model as model
from opal.knowledge import mycelium_model_runtime as runtime
from opal.networking import pollinate
from opal.background_worker import BackgroundWorker
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import (
    ScriptedReconciler, make_project_config, make_workspace, operation, publish_thread,
)

pytestmark = pytest.mark.gate


class _Context:
    def __init__(self, root, store):
        self.workspace_id, self.root, self.store = "pilot", root, store
        self.sessions_dir = root / "sessions"


class _Registry:
    def __init__(self, context, config):
        self.context, self.config = context, config

    def get(self, workspace_id):
        return self.context

    def iter_contexts(self):
        yield "pilot", self.context

    def reload_project_config(self, workspace_id):
        return self.config.reload()

    def reload_root_project_config(self):
        return self.config.reload()


def _setup(tmp_path, monkeypatch, *, enabled=True, max_threads=8, reconciler=None):
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path, enabled=enabled, max_threads=max_threads,
                                 pollinate={"enabled": True})
    worker = BackgroundWorker(_Registry(_Context(root, store), config), build_investigator=lambda ctx: None,
                              config={"pollinate_enabled": True})
    reconciler = reconciler or ScriptedReconciler()
    monkeypatch.setattr(core_utils, "complete_structured", lambda prompt, schema, **_: reconciler(prompt, schema))
    monkeypatch.setattr(pollinate, "dispatch_batch_task", _organize_into_one_thread)
    return root, store, worker, reconciler


def _organize_into_one_thread(*, store, workspace_root, candidate_ids, **_):
    """Stand-in for Pollinate's semantic pass: publish the locked candidates as one real thread version. It saves
    no Pollinate result, so it reports no material update for the worker to queue routing for."""
    publish_thread(store, workspace_root, evidence_ids=list(candidate_ids), question="Why does yield drop?",
                   key=f"batch-{len(model.load_receipts(workspace_root))}-{candidate_ids[0][:8]}")
    return dict(candidates=len(candidate_ids), events=1, material_thread_updates=0, thread_updates_persisted=1)


def _queue_pollinate(store, root, text="Yield fell at high feed."):
    store.write_entry("finding", text, "alice")
    return pollinate.run_pollinate_impl(store, root, "test")["task_entry_id"]


def _reconciled(root):
    """Each recorded model run's status and the threads it consumed, sorted because run order is not the contract."""
    return sorted((receipt.data["status"], list(receipt.data["consumed"])) for receipt in model.load_receipts(root))


def _requests_showing(prompts, evidence):
    """How many reconciliation requests quote this evidence, which only the thread it belongs to brings along."""
    return sum(evidence in prompt for prompt in prompts)


def test_disabled_model_leaves_no_trace_after_pollinate(tmp_path, monkeypatch):
    """With the model disabled, a completed Pollinate drain makes no model call and writes no receipts."""
    root, store, worker, reconciler = _setup(tmp_path, monkeypatch, enabled=False)
    _queue_pollinate(store, root)

    outcome = worker.run_pollination_once("pilot")

    assert outcome["status"] == "completed"
    assert reconciler.prompts == []
    assert model.load_receipts(root) == []


def test_one_tick_runs_one_batch_through_the_completion_hook(tmp_path, monkeypatch):
    """A tick whose Pollinate drain completes reconciles one batch through the hook and does not start a second;
    with a one-thread limit, the remaining eligible thread waits for the next tick. Each of the two threads is
    shown to the model in one request and applied by one run."""
    root, store, worker, reconciler = _setup(tmp_path, monkeypatch, max_threads=1)
    publish_thread(store, root, evidence_ids=[store.write_entry("finding", "Earlier.", "bob")],
                   question="Earlier question?", key="earlier")
    _queue_pollinate(store, root)

    worker.tick()
    after_first_tick = len(reconciler.prompts)
    worker.tick()

    published = {entry.metadata["thread_id"] for entry in store.read_entries(entry_type="thread")}
    assert after_first_tick == 1
    assert len(reconciler.prompts) == len(published) == 2
    assert _requests_showing(reconciler.prompts, "Earlier.") == 1
    assert _requests_showing(reconciler.prompts, "Yield fell at high feed.") == 1
    assert _reconciled(root) == sorted(("applied", [thread_id]) for thread_id in published)


def test_manual_drain_shares_the_completion_hook(tmp_path, monkeypatch):
    """The operator path run_pollination_once triggers the same model batch as a scheduled tick."""
    root, store, worker, reconciler = _setup(tmp_path, monkeypatch)
    _queue_pollinate(store, root)

    worker.run_pollination_once("pilot")

    assert len(reconciler.prompts) == 1
    assert model.load_receipts(root)[0].data["status"] == "applied"


def test_model_failure_cannot_change_a_completed_pollinate_result(tmp_path, monkeypatch):
    """A reconciliation call that raises leaves Pollinate's returned status, task metadata, scan cursor and
    circuit exactly as a successful drain sets them, and records the failure in the model receipt."""
    root, store, worker, _ = _setup(tmp_path, monkeypatch,
                                    reconciler=ScriptedReconciler(RuntimeError("model unavailable")))
    task_id = _queue_pollinate(store, root)
    scan_cursor = json.loads(store.get_entry(task_id).content)["scan_cursor"]

    outcome = worker.run_pollination_once("pilot")

    task = store.get_entry(task_id).metadata
    state = pollinate._load_pollinate_state(root)
    assert outcome["status"] == "completed" and outcome["result"]["thread_updates_persisted"] == 1
    assert task["pollination_status"] == "completed" and "pollination_error" not in task
    assert pollinate.pollinate_circuit_status(root).get("open") is not True
    assert state["completed_cursor"] == scan_cursor
    assert model.load_receipts(root)[0].data["status"] == "failed"


def test_skipped_pollinate_drain_does_not_trigger_a_batch(tmp_path, monkeypatch):
    """A drain whose result is skipped is not new Pollinate output, so the hook does not reconcile."""
    root, store, worker, reconciler = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(pollinate, "dispatch_pollinate_task", lambda **_: dict(skipped=True, reason="no candidates"))
    publish_thread(store, root, evidence_ids=[store.write_entry("finding", "Existing.", "bob")],
                   question="Existing question?", key="existing")
    _queue_pollinate(store, root)

    worker.run_pollination_once("pilot")

    assert reconciler.prompts == []


def test_first_enablement_drains_existing_threads_without_new_pollinate_work(tmp_path, monkeypatch):
    """Three threads published before the model was enabled are reconciled by plain ticks, one bounded batch each,
    with no Pollinate task queued or run. Every thread is requested and applied once, and the fourth tick is idle."""
    root, store, worker, reconciler = _setup(tmp_path, monkeypatch, max_threads=1)
    threads = [publish_thread(store, root, evidence_ids=[store.write_entry("finding", f"Result {index}.", "bob")],
                              question=f"Question {index}?", key=f"q{index}") for index in range(3)]

    requests_after_tick = []
    for _ in range(4):
        worker.tick()
        requests_after_tick.append(len(reconciler.prompts))

    assert requests_after_tick == [1, 2, 3, 3]
    assert [_requests_showing(reconciler.prompts, f"Result {index}.") for index in range(3)] == [1, 1, 1]
    assert _reconciled(root) == sorted(("applied", [thread.thread_id]) for thread in threads)
    assert store.read_work_queue("pollination", ("pending", "executing", "completed")) == []


def test_retry_request_applies_on_a_tick_with_pollinate_disabled(tmp_path, monkeypatch):
    """With Pollinate switched off for the workspace, a tick still applies a retry request written by the CLI."""
    root, store, worker, _ = _setup(tmp_path, monkeypatch, reconciler=ScriptedReconciler(
        RuntimeError("first attempt fails"), {"operations": []}))
    worker._registry.config = make_project_config(tmp_path, pollinate={"enabled": False})
    publish_thread(store, root, evidence_ids=[store.write_entry("finding", "Result.", "bob")],
                   question="Question?", key="q")
    worker.tick()
    failed = model.load_receipts(root)[0]

    runtime.write_request(root, failed.run_id, "retry", "alice")
    worker.tick()

    receipts = model.load_receipts(root)
    assert failed.data["status"] == "failed"
    assert receipts[-1].data["retry_of"] == failed.run_id and receipts[-1].data["status"] == "applied"
    assert model.RunReceipt.load(root, failed.run_id).data["requests"][0]["result"].startswith("retry applied")


def test_overlapping_model_steps_cannot_duplicate_work(tmp_path, monkeypatch):
    """While one model step is inside its reconciliation call, a concurrent step returns busy instead of
    reading the same input, so exactly one run consumes the thread and it still finishes as applied."""
    root, store, worker, _ = _setup(tmp_path, monkeypatch)
    thread = publish_thread(store, root, evidence_ids=[store.write_entry("finding", "Result.", "bob")],
                            question="Question?", key="q")
    inside, release = threading.Event(), threading.Event()

    def slow_reconciler(prompt, schema):
        inside.set()
        release.wait(5)
        return {"operations": []}

    config = worker._registry.config
    first = threading.Thread(target=runtime.run_model_step, args=(store, root, config, "pilot"),
                             kwargs=dict(attempt_batch=True, complete=slow_reconciler))
    first.start()
    assert inside.wait(5)
    concurrent = runtime.run_model_step(store, root, config, "pilot", attempt_batch=True,
                                        complete=lambda *_: pytest.fail("a second step must not reconcile"))
    release.set()
    first.join(5)

    assert concurrent == dict(status="busy")
    assert _reconciled(root) == [("applied", [thread.thread_id])]


def test_approval_request_applies_on_a_tick_with_pollinate_disabled(tmp_path, monkeypatch):
    """With Pollinate switched off for the workspace, a tick applies a CLI approval request: the held rename
    replaces the concept even though no Pollinate task runs."""
    root, store, worker, _ = _setup(tmp_path, monkeypatch)
    worker._registry.config = make_project_config(tmp_path, pollinate={"enabled": False})
    finding = store.write_entry("finding", "Result.", "bob")
    thread = publish_thread(store, root, evidence_ids=[finding], question="Question?", key="q")
    config = worker._registry.config
    runtime.run_model_batch(store, root, config, "pilot", complete=ScriptedReconciler({"operations": [operation(
        "add_concept", ref="c", content="Concept\nFirst definition.", provenance_ids=[finding])]}))
    concept = model.build_model_view(store, None, "system").concepts[0]["entry_id"]
    publish_thread(store, root, evidence_ids=[store.write_entry("finding", "More.", "bob")],
                   question="Question?", previous=thread)
    held = runtime.run_model_batch(store, root, config, "pilot", complete=ScriptedReconciler({"operations": [
        operation("rename_concept", target_id=concept, content="Concept\nRevised definition.",
                  provenance_ids=[finding], edge_dispositions=[])]}))

    runtime.write_request(root, held["run_id"], "approve", "alice")
    worker.tick()

    assert [item["definition"] for item in model.build_model_view(store, None, "system").concepts] == [
        "Revised definition."]
    assert store.read_work_queue("pollination", ("pending", "executing", "completed")) == []
