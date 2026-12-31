"""Test contract: scientific-model receipts account for each committed planning input once.

How: publish threads, rebuild the store index and inspect model calls, retries and wake receipts.
Out of scope: model judgment and live provider behavior.
"""

import json

import pytest

from opal.knowledge import mycelium_model_runtime as runtime
from opal.knowledge.mycelium_model import load_receipts
from opal.networking.planning_wake import pending
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import (
    ScriptedReconciler, make_project_config, make_workspace,
)
from tests.components.networking.pollination.test_planning_wake import AFTER, _commit, _material, _restart


pytestmark = pytest.mark.gate


def _workspace(tmp_path, *, max_threads=30):
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path, max_threads=max_threads, max_bytes=300_000)
    config.raw["planning"] = {"mode": "observe"}
    return root, store, config


def _publish(store, *, held=False):
    source = store.write_entry("finding", "A comparison.", "sam", metadata={"pending_review": held})
    _commit(store, _material(source), [source])
    return source


def _batch(store, root, config, reconciler):
    return runtime.run_model_batch(store, root, config, "lab", complete=reconciler)["status"]


def _inputs(receipt):
    return {item["entry_id"]: item.get("planning_inputs", []) for item in receipt.data["consumed"].values()}


def _expected(wakes):
    return {wake.details["thread_entry_ids"][0]: [wake.key] for wake in wakes}


def test_larger_model_batch_records_wakes_beyond_one_page(tmp_path):
    """Seventeen publications exceed a sixteen-wake page but fit the model budget.
    One run must pin all seventeen wakes to their threads and leave two quiet ticks.
    """
    root, store, config = _workspace(tmp_path)
    for _ in range(17):
        _publish(store)
    wakes = pending(store, "model", AFTER, limit=17)
    reconciler = ScriptedReconciler()

    first = _batch(store, root, config, reconciler)
    store = _restart(store)
    following = [_batch(store, root, config, reconciler) for _ in range(2)]

    assert len(wakes) == 17 and first == "applied"
    assert following == ["no_input", "no_input"] and len(reconciler.prompts) == 1
    receipt, = load_receipts(root)
    assert _inputs(receipt) == _expected(wakes)
    assert pending(store, "model", AFTER) == []


def test_failed_first_page_does_not_block_independent_work(tmp_path):
    """Fail all sixteen threads on the first page. The seventeenth must reconcile
    once across restart, leaving only the original failed inputs for explicit retry.
    """
    root, store, config = _workspace(tmp_path, max_threads=16)
    for _ in range(17):
        _publish(store)
    wakes = pending(store, "model", AFTER, limit=17)
    reconciler = ScriptedReconciler(ValueError("Injected"))
    with pytest.raises(ValueError, match="Injected"):
        _batch(store, root, config, reconciler)

    store = _restart(store)
    following = [_batch(store, root, config, reconciler) for _ in range(2)]

    assert len(wakes) == 17 and following == ["applied", "no_input"]
    failed, independent = load_receipts(root)
    assert _inputs(failed) == _expected(wakes[:16])
    assert _inputs(independent) == _expected(wakes[16:])
    assert pending(store, "model", AFTER, limit=17) == wakes[:16]


def test_explicit_retry_completes_the_failed_wake(tmp_path):
    """A failed attempt waits for an explicit request. Its successful retry records
    the same input and clears the model wake without consuming another worker's input.
    """
    root, store, config = _workspace(tmp_path)
    _publish(store)
    wake, = pending(store, "model", AFTER)
    reconciler = ScriptedReconciler(ValueError("Injected"))
    with pytest.raises(ValueError, match="Injected"):
        _batch(store, root, config, reconciler)
    failed, = load_receipts(root)
    store = _restart(store)
    assert _batch(store, root, config, reconciler) == "no_input"
    assert pending(store, "model", AFTER) == [wake]

    runtime.write_request(root, failed.run_id, "retry", "sam")
    request, = runtime.process_requests(store, root, config, "lab", complete=reconciler)
    store = _restart(store)
    following = [_batch(store, root, config, reconciler) for _ in range(2)]

    _, retry = load_receipts(root)
    assert request["result"] == f"retry applied {retry.run_id}"
    assert retry.data["retry_of"] == failed.run_id
    assert _inputs(retry) == _inputs(failed) == _expected([wake])
    assert following == ["no_input", "no_input"] and len(reconciler.prompts) == 2
    assert pending(store, "model", AFTER) == []
    assert pending(store, "signal", AFTER) == [wake]


@pytest.mark.parametrize("during_call", [False, True])
def test_source_review_reaches_model_before_wake_acknowledgement(tmp_path, monkeypatch, during_call):
    """A review between ticks or during an independent reconciliation must clear
    the inherited hold before the snapshot and wake reads. Only the reviewed thread repeats.
    """
    root, store, config = _workspace(tmp_path)
    source = _publish(store, held=True)
    _publish(store)
    held, _ = pending(store, "model", AFTER)
    thread, = set(held.sources) - {source}

    def review(_prompt):
        store.update_entry_metadata_fields(source, dict(pending_review=False, reviewed_by="jay"))
        return {"operations": []}

    reconciler = ScriptedReconciler(review) if during_call else ScriptedReconciler()
    assert _batch(store, root, config, reconciler) == "applied"
    if not during_call:
        review(None)
    store = _restart(store)
    held_at_snapshot = []
    original_view = runtime.build_model_view

    def snapshot(store, config, viewer):
        held_at_snapshot.append(store.get_entry(thread).metadata["pending_review"])
        return original_view(store, config, viewer)

    monkeypatch.setattr(runtime, "build_model_view", snapshot)
    following = [_batch(store, root, config, reconciler) for _ in range(2)]

    assert following == ["applied", "no_input"] and len(reconciler.prompts) == 2
    assert held_at_snapshot and not any(held_at_snapshot)
    context, _ = json.JSONDecoder().raw_decode(reconciler.prompts[-1].split("Context (JSON):\n")[1])
    assert [change["entry_id"] for change in context["changed_threads"]] == [thread]
    assert [(row["entry_id"], row["pending_review"]) for row in context["source_records"]] == [(source, False)]
    release, _ = pending(store, "signal", AFTER, limit=2)
    assert release.kind == "change" and release.details["entry_id"] == source
    assert _inputs(load_receipts(root)[-1]) == {thread: [release.key]}
    assert pending(store, "model", AFTER) == []
