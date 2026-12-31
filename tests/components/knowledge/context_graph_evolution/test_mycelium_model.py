"""Test contract: reconciliation selects changed threads, applies only validated proposals, and recovers.

How: publish real Pollinate thread versions into real stores, drive run_model_batch with a
scripted reconciliation response, and inspect records and receipts. The scripted response
replaces only the model call; these tests prove selection, validation, approval, staleness
and recovery mechanics, not reconciliation judgment (see test_mycelium_model_reasoning).
Out of scope: the worker hook and Pollinate isolation, covered under tests/components/networking/pollination.
"""

from __future__ import annotations

import pytest

from opal.knowledge import mycelium_model as model
from opal.knowledge import mycelium_model_runtime as runtime
from opal.knowledge.mycelium_model import ModelError, build_model_view
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import (
    ScriptedReconciler, attach_observed, make_project_config, make_workspace, operation, publish_thread,
    thread_version_id,
)

pytestmark = pytest.mark.gate


def _thread(store, root, key="acetate", question="Does acetate rise with feed rate?"):
    finding = store.write_entry("finding", f"Measured: {question}", "alice")
    return publish_thread(store, root, evidence_ids=[finding], question=question, key=key), finding


def _batch(store, root, config, reconciler, **kwargs):
    return runtime.run_model_batch(store, root, config, "pilot", complete=reconciler, **kwargs)


def _add_concept(provenance):
    return operation("add_concept", ref="overflow", content="Overflow metabolism\nAcetate secretion when uptake "
                     "exceeds respiratory capacity.", provenance_ids=[provenance])


def _stored_rows(store, entry_type):
    """Content and staleness of every stored row of one type, including rows the model view hides."""
    return [(entry.content, entry.stale) for entry in store.read_entries(entry_type=entry_type)]


def test_unchanged_thread_versions_cause_no_second_call(tmp_path):
    """After a thread version is consumed, another batch with no new material version makes no model call."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    _thread(store, root)
    reconciler = ScriptedReconciler({"operations": []})

    first = _batch(store, root, config, reconciler)
    second = _batch(store, root, config, reconciler)

    assert first["status"] == "applied"
    assert second["status"] == "no_input"
    assert len(reconciler.prompts) == 1


def test_only_a_new_material_version_makes_a_thread_eligible_again(tmp_path):
    """Attaching observed-only evidence publishes no new version and stays quiet; a material update does
    produce a new version, which the next batch reconciles."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, finding = _thread(store, root)
    reconciler = ScriptedReconciler()
    _batch(store, root, config, reconciler)

    attach_observed(store, root, thread, store.write_entry("observation", "Related note.", "bob"))
    quiet = _batch(store, root, config, reconciler)
    publish_thread(store, root, evidence_ids=[store.write_entry("finding", "Acetate doubled.", "bob")],
                   question=thread.open_question, previous=thread)
    changed = _batch(store, root, config, reconciler)

    assert quiet["status"] == "no_input"
    assert changed["status"] == "applied"
    assert len(reconciler.prompts) == 2


def test_batches_take_threads_oldest_first_and_defer_the_rest(tmp_path):
    """With a two-thread limit, three eligible threads are reconciled two then one, oldest first."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path, max_threads=2)
    threads = [_thread(store, root, key=f"t{index}", question=f"Question {index}?")[0] for index in range(3)]
    reconciler = ScriptedReconciler()

    first = _batch(store, root, config, reconciler)
    second = _batch(store, root, config, reconciler)

    receipts = model.load_receipts(root)
    assert first["deferred"] == 1 and second["deferred"] == 0
    assert list(receipts[0].data["consumed"]) == [threads[0].thread_id, threads[1].thread_id]
    assert list(receipts[1].data["consumed"]) == [threads[2].thread_id]


def test_a_thread_too_large_alone_is_recorded_over_limit_and_does_not_block_others(tmp_path):
    """A thread whose required context exceeds the prompt bound is recorded over_limit with its version and
    skipped, while a later small thread is still reconciled in the same batch."""
    root, store = make_workspace(tmp_path)
    huge = store.write_entry("finding", "x" * 12_000, "alice")
    big = publish_thread(store, root, evidence_ids=[huge], question="Huge question?", key="huge")
    small, _ = _thread(store, root, key="small", question="Small question?")
    base_bytes = len(model.render_reconciliation_prompt(build_model_view(store, None, "system"), [], {}).encode())
    config = make_project_config(tmp_path, max_bytes=base_bytes + 6_000)
    reconciler = ScriptedReconciler()

    result = _batch(store, root, config, reconciler)

    consumed = model.load_receipts(root)[0].data["consumed"]
    assert result["status"] == "applied"
    assert consumed[big.thread_id]["outcome"] == "over_limit"
    assert consumed[small.thread_id]["outcome"] == "processed"
    assert _batch(store, root, config, reconciler)["status"] == "no_input"


def test_validation_rejects_unknown_ids_and_earlier_thread_versions(tmp_path):
    """A proposal citing an unknown entry or an earlier thread version is rejected as a whole."""
    root, store = make_workspace(tmp_path)
    thread, finding = _thread(store, root)
    old_version = thread_version_id(store, thread)
    publish_thread(store, root, evidence_ids=[store.write_entry("finding", "More.", "bob")],
                   question=thread.open_question, previous=thread)
    view = build_model_view(store, None, "system")
    concept = operation("add_concept", ref="c", content="C\nDefinition.", provenance_ids=[finding])

    with pytest.raises(ModelError, match="earlier|latest"):
        model.validate_operations([concept, operation("add_relationship", source=old_version, target="c",
                                   predicate="concerns", content="r", provenance_ids=[finding])], view, [], {})
    with pytest.raises(ModelError, match="unknown provenance"):
        model.validate_operations([operation("add_concept", ref="c", content="C\nDefinition.",
                                             provenance_ids=["no-such-id"])], view, [], {})


def test_a_connection_already_made_through_an_earlier_thread_version_is_not_duplicated(tmp_path):
    """An edge to the latest version of a thread that already has the same edge through an earlier version is
    skipped as a duplicate, so connections do not multiply as threads evolve."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, finding = _thread(store, root)
    first_version = thread_version_id(store, thread)
    _batch(store, root, config, ScriptedReconciler({"operations": [
        _add_concept(finding),
        operation("add_relationship", source=first_version, target="overflow", predicate="concerns",
                  content="The thread is about overflow.", provenance_ids=[finding])]}))
    newer = publish_thread(store, root, evidence_ids=[store.write_entry("finding", "Acetate doubled.", "bob")],
                           question=thread.open_question, previous=thread)
    concept_id = build_model_view(store, None, "system").concepts[0]["entry_id"]

    result = _batch(store, root, config, ScriptedReconciler({"operations": [operation(
        "add_relationship", source=thread_version_id(store, newer), target=concept_id, predicate="concerns",
        content="Still about overflow.", provenance_ids=[finding])]}))

    assert result["operations"] == 0
    assert model.load_receipts(root)[-1].data["skipped"] == [dict(operation=0, reason="duplicates an existing connection")]


def test_additions_are_provisional_while_renames_and_drops_wait_for_approval(tmp_path):
    """New concepts and edges appear immediately with pending_review; a rename and a drop change nothing until
    an approve request is processed, which then replaces the concept and stales the dropped edge."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, finding = _thread(store, root)
    version = thread_version_id(store, thread)
    _batch(store, root, config, ScriptedReconciler({"operations": [_add_concept(finding), operation(
        "add_relationship", source=version, target="overflow", predicate="concerns", content="About overflow.",
        provenance_ids=[finding])]}))
    view = build_model_view(store, None, "system")
    concept, edge = view.concepts[0], view.edges[0]
    publish_thread(store, root, evidence_ids=[store.write_entry("finding", "Acetate doubled.", "bob")],
                   question=thread.open_question, previous=thread)

    held = _batch(store, root, config, ScriptedReconciler({"operations": [
        operation("rename_concept", target_id=concept["entry_id"], provenance_ids=[finding],
                  content="Overflow metabolism\nAcetate secretion above a critical glucose uptake rate.",
                  edge_dispositions=[dict(edge_id=edge["entry_id"], disposition="cease")]),
        operation("drop_relationship", target_id=edge["entry_id"])]}))
    unchanged = build_model_view(store, None, "system")
    runtime.write_request(root, held["run_id"], "approve", "alice")
    runtime.process_requests(store, root, config, "pilot")

    after = build_model_view(store, None, "system")
    assert concept["pending_review"] and edge["pending_review"]
    assert held["status"] == "awaiting_approval"
    assert unchanged.concepts == view.concepts and len(unchanged.edges) == 1
    assert [item["definition"] for item in after.concepts] == ["Acetate secretion above a critical glucose uptake rate."]
    assert after.edges == () and store.get_entry(edge["entry_id"]).stale


def test_rename_must_dispose_of_every_current_edge(tmp_path):
    """A rename that omits one of the concept's current edges is rejected, so an edge whose meaning may not
    survive the new definition is never transferred silently."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, finding = _thread(store, root)
    _batch(store, root, config, ScriptedReconciler({"operations": [_add_concept(finding), operation(
        "add_relationship", source=thread_version_id(store, thread), target="overflow", predicate="concerns",
        content="About overflow.", provenance_ids=[finding])]}))
    view = build_model_view(store, None, "system")

    with pytest.raises(ModelError, match="exactly its current edges"):
        model.validate_operations([operation("rename_concept", target_id=view.concepts[0]["entry_id"],
                                             content="New\nDefinition.", provenance_ids=[finding],
                                             edge_dispositions=[])], view, [], {})


def test_proposal_is_held_as_stale_input_when_its_thread_moves_on_before_apply(tmp_path):
    """If Pollinate publishes a newer version while the model call is in flight, the proposal is not applied
    and the run is marked stale_input; the newer version stays eligible."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, finding = _thread(store, root)

    def publish_newer_then_answer(prompt):
        publish_thread(store, root, evidence_ids=[store.write_entry("finding", "Late result.", "bob")],
                       question=thread.open_question, previous=thread)
        return {"operations": [_add_concept(finding)]}

    result = _batch(store, root, config, ScriptedReconciler(publish_newer_then_answer))

    assert result["status"] == "stale_input"
    assert build_model_view(store, None, "system").concepts == ()
    assert _batch(store, root, config, ScriptedReconciler())["status"] == "applied"


def test_crash_before_a_proposal_marks_the_run_failed_until_explicit_retry(tmp_path):
    """A run interrupted after its started receipt is marked failed on recovery without calling the model
    again; only a retry request reconciles that input."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    _thread(store, root)
    crashed = ScriptedReconciler(KeyboardInterrupt("process killed"))
    with pytest.raises(KeyboardInterrupt):
        _batch(store, root, config, crashed)

    model.resume_saved_runs(store, root)
    quiet = _batch(store, root, config, ScriptedReconciler())
    run_id = model.load_receipts(root)[0].run_id
    runtime.write_request(root, run_id, "retry", "alice")
    retry = ScriptedReconciler()
    runtime.process_requests(store, root, config, "pilot", complete=retry)

    assert model.load_receipts(root)[0].data["status"] == "failed"
    assert quiet["status"] == "no_input"
    assert len(retry.prompts) == 1 and model.load_receipts(root)[-1].data["retry_of"] == run_id


def test_crash_during_publication_resumes_without_duplicates_or_a_second_call(tmp_path, monkeypatch):
    """With publication split into single-output chunks, a crash after the first chunk is finished by
    recovery from the saved payloads: every planned row exists exactly once and the model is not called."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, finding = _thread(store, root)
    before = store.count()
    monkeypatch.setattr(model, "MAX_PUBLISH_OUTPUTS", 1)
    real_publish, calls = store.publish, []

    def publish_then_crash(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt("process killed")
        return real_publish(*args, **kwargs)

    monkeypatch.setattr(store, "publish", publish_then_crash)
    reconciler = ScriptedReconciler({"operations": [_add_concept(finding), operation(
        "add_relationship", source=thread_version_id(store, thread), target="overflow", predicate="concerns",
        content="About overflow.", provenance_ids=[finding])]})
    with pytest.raises(KeyboardInterrupt):
        _batch(store, root, config, reconciler)
    monkeypatch.setattr(store, "publish", real_publish)

    model.resume_saved_runs(store, root)
    model.resume_saved_runs(store, root)

    view = build_model_view(store, None, "system")
    assert len(view.concepts) == 1 and len(view.edges) == 1
    assert store.count() == before + 2
    assert _stored_rows(store, "concept") == [(_add_concept(finding)["content"], False)]
    assert view.edges[0]["rationale"] == "About overflow."
    assert model.load_receipts(root)[0].data["status"] == "applied"
    assert len(reconciler.prompts) == 1


def test_crash_before_the_final_receipt_replays_even_after_review(tmp_path, monkeypatch):
    """If every row was appended but the final receipt write was lost, recovery replays the saved payloads
    without duplicating rows or changing a record that a researcher has already reviewed."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    _, finding = _thread(store, root)
    real_save, saves = model.RunReceipt.save, []

    def lose_final_save(receipt):
        saves.append(receipt.data["status"])
        if receipt.data["status"] == "applied":
            raise KeyboardInterrupt("process killed")
        return real_save(receipt)

    monkeypatch.setattr(model.RunReceipt, "save", lose_final_save)
    with pytest.raises(KeyboardInterrupt):
        _batch(store, root, config, ScriptedReconciler({"operations": [_add_concept(finding)]}))
    monkeypatch.setattr(model.RunReceipt, "save", real_save)
    concept_id = build_model_view(store, None, "system").concepts[0]["entry_id"]
    store.update_entry_metadata_fields(concept_id, dict(pending_review=False, reviewed_by="alice"))
    reviewed = store.get_entry(concept_id).to_dict()
    before = store.count()

    model.resume_saved_runs(store, root)

    assert store.count() == before
    assert model.load_receipts(root)[0].data["status"] == "applied"
    assert reviewed["metadata"]["reviewed_by"] == "alice" and reviewed["metadata"]["pending_review"] is False
    assert store.get_entry(concept_id).to_dict() == reviewed


def test_a_request_is_consumed_once(tmp_path):
    """Processing the same approval request twice replaces the concept once and records one acknowledgement;
    the second pass leaves the model as the first left it."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, finding = _thread(store, root)
    _batch(store, root, config, ScriptedReconciler({"operations": [_add_concept(finding)]}))
    concept = build_model_view(store, None, "system").concepts[0]["entry_id"]
    publish_thread(store, root, evidence_ids=[store.write_entry("finding", "x", "bob")],
                   question=thread.open_question, previous=thread)
    held = _batch(store, root, config, ScriptedReconciler({"operations": [operation(
        "rename_concept", target_id=concept, content="Overflow\nRevised.", provenance_ids=[finding],
        edge_dispositions=[])]}))
    request = runtime.write_request(root, held["run_id"], "approve", "alice")
    copy = request.read_text()

    runtime.process_requests(store, root, config, "pilot")
    first_pass = build_model_view(store, None, "system").concepts
    request.write_text(copy)
    runtime.process_requests(store, root, config, "pilot")

    receipt = model.RunReceipt.load(root, held["run_id"])
    assert len(receipt.data["requests"]) == 1
    assert receipt.data["requests"][0]["result"] == "approval approved"
    assert [item["definition"] for item in first_pass] == ["Revised."]
    assert build_model_view(store, None, "system").concepts == first_pass
    assert _stored_rows(store, "concept") == [(_add_concept(finding)["content"], True), ("Overflow\nRevised.", False)]


def test_claims_outside_thread_evidence_are_addressable_edge_targets(tmp_path):
    """A shared hypothesis that no changed thread cites is still shown to reconciliation and can be the target
    of a challenges edge from the thread's material evidence."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    claim = store.write_entry("hypothesis", "The knockout raises accumulation in every medium.", "alice")
    contrary = store.write_entry("finding", "No accumulation change in minimal medium.", "bob")
    publish_thread(store, root, evidence_ids=[contrary], question="Is the effect medium dependent?", key="medium")
    reconciler = ScriptedReconciler({"operations": [operation(
        "add_relationship", source=contrary, target=claim, predicate="challenges",
        content="Contradicts the claim in minimal medium only.", provenance_ids=[contrary])]})

    result = _batch(store, root, config, reconciler)

    edge = build_model_view(store, None, "system").edges[0]
    assert result["status"] == "applied"
    assert claim in reconciler.prompts[0]
    assert (edge["source_id"], edge["predicate"], edge["target_id"]) == (contrary, "challenges", claim)


def test_an_edge_can_be_replaced_through_an_approved_add_drop_pair(tmp_path):
    """Dropping an edge cited through an earlier thread version and re-adding the same connection to the latest
    version are held together; approval leaves exactly one current edge, on the latest version."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, finding = _thread(store, root)
    _batch(store, root, config, ScriptedReconciler({"operations": [_add_concept(finding), operation(
        "add_relationship", source=thread_version_id(store, thread), target="overflow", predicate="concerns",
        content="About overflow.", provenance_ids=[finding])]}))
    old_edge = build_model_view(store, None, "system").edges[0]
    newer = publish_thread(store, root, evidence_ids=[store.write_entry("finding", "Acetate doubled.", "bob")],
                           question=thread.open_question, previous=thread)
    latest = thread_version_id(store, newer)

    held = _batch(store, root, config, ScriptedReconciler({"operations": [
        operation("drop_relationship", target_id=old_edge["entry_id"], reason="Revalidated against the latest version."),
        operation("add_relationship", source=latest, target=old_edge["target_id"], predicate="concerns",
                  content="Still about overflow at the latest version.", provenance_ids=[finding])]}))
    during = build_model_view(store, None, "system").edges
    model.approve_run(store, root, held["run_id"], "alice")

    after = build_model_view(store, None, "system").edges
    assert held["status"] == "awaiting_approval" and [edge["entry_id"] for edge in during] == [old_edge["entry_id"]]
    assert len(after) == 1 and after[0]["source_id"] == latest and after[0]["needs_reassessment"] == []


def test_a_rename_with_transfer_moves_the_edge_and_survives_a_crash_during_approval(tmp_path, monkeypatch):
    """Approving a rename that transfers an edge publishes the replacement concept and edge; a crash before the
    staleness effects are applied is finished by recovery with no duplicate rows."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, finding = _thread(store, root)
    _batch(store, root, config, ScriptedReconciler({"operations": [_add_concept(finding), operation(
        "add_relationship", source=thread_version_id(store, thread), target="overflow", predicate="concerns",
        content="About overflow.", provenance_ids=[finding])]}))
    view = build_model_view(store, None, "system")
    concept, edge = view.concepts[0], view.edges[0]
    publish_thread(store, root, evidence_ids=[store.write_entry("finding", "x", "bob")],
                   question=thread.open_question, previous=thread)
    held = _batch(store, root, config, ScriptedReconciler({"operations": [operation(
        "rename_concept", target_id=concept["entry_id"], content="Overflow metabolism\nRevised definition.",
        provenance_ids=[finding], edge_dispositions=[dict(edge_id=edge["entry_id"], disposition="transfer")])]}))
    monkeypatch.setattr(store, "flag_stale", lambda *args: (_ for _ in ()).throw(KeyboardInterrupt("killed")))
    with pytest.raises(KeyboardInterrupt):
        model.approve_run(store, root, held["run_id"], "alice")
    monkeypatch.undo()
    count_after_crash = store.count()

    model.resume_saved_runs(store, root)

    after = build_model_view(store, None, "system")
    assert store.count() == count_after_crash
    assert [item["definition"] for item in after.concepts] == ["Revised definition."]
    assert len(after.edges) == 1 and after.edges[0]["target_id"] == after.concepts[0]["entry_id"]
    assert not any("provenance" in reason for reason in after.edges[0]["needs_reassessment"])
    assert dict(old=edge["entry_id"], new=after.edges[0]["entry_id"]) in model.RunReceipt.load(
        root, held["run_id"]).data["replacements"]


def test_retry_reconciles_its_own_threads_even_with_a_backlog(tmp_path):
    """With a one-thread limit and other threads waiting, a retry request reconciles the failed run's thread."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path, max_threads=1)
    failed_thread, _ = _thread(store, root, key="first", question="First?")
    with pytest.raises(RuntimeError):
        _batch(store, root, config, ScriptedReconciler(RuntimeError("model unavailable")))
    for index in range(2):
        _thread(store, root, key=f"backlog-{index}", question=f"Backlog {index}?")
    failed = model.load_receipts(root)[0]

    runtime.write_request(root, failed.run_id, "retry", "alice")
    runtime.process_requests(store, root, config, "pilot", complete=ScriptedReconciler())

    retry = model.load_receipts(root)[-1]
    assert retry.data["retry_of"] == failed.run_id
    assert list(retry.data["consumed"]) == [failed_thread.thread_id]


def test_a_request_interrupted_after_acknowledgement_is_still_applied(tmp_path, monkeypatch):
    """If the process dies after acknowledging an approval but before acting, the next pass applies it: the
    held definition replaces the original concept, which becomes stale."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, finding = _thread(store, root)
    _batch(store, root, config, ScriptedReconciler({"operations": [_add_concept(finding)]}))
    concept = build_model_view(store, None, "system").concepts[0]["entry_id"]
    publish_thread(store, root, evidence_ids=[store.write_entry("finding", "x", "bob")],
                   question=thread.open_question, previous=thread)
    held = _batch(store, root, config, ScriptedReconciler({"operations": [operation(
        "rename_concept", target_id=concept, content="Overflow\nRevised.", provenance_ids=[finding],
        edge_dispositions=[])]}))
    runtime.write_request(root, held["run_id"], "approve", "alice")
    monkeypatch.setattr(runtime, "approve_run", lambda *args: (_ for _ in ()).throw(KeyboardInterrupt("killed")))
    with pytest.raises(KeyboardInterrupt):
        runtime.process_requests(store, root, config, "pilot")
    monkeypatch.undo()

    runtime.process_requests(store, root, config, "pilot")

    receipt = model.RunReceipt.load(root, held["run_id"])
    assert receipt.data["approval"]["status"] == "approved"
    assert [item["result"] for item in receipt.data["requests"]] == ["approval approved"]
    assert [item["definition"] for item in build_model_view(store, None, "system").concepts] == ["Revised."]
    assert _stored_rows(store, "concept") == [(_add_concept(finding)["content"], True), ("Overflow\nRevised.", False)]


def test_an_unreadable_request_is_set_aside_without_blocking_others(tmp_path):
    """A corrupt request file is renamed aside with its contents kept, and a valid retry in the same pass
    reconciles the failed run's thread; no request file is left waiting."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)
    thread, _ = _thread(store, root)
    with pytest.raises(RuntimeError):
        _batch(store, root, config, ScriptedReconciler(RuntimeError("model unavailable")))
    failed = model.load_receipts(root)[0]
    (model.runs_dir(root) / "00000000T000000000000Z-deadbeef.request.json").write_text("{not json")
    runtime.write_request(root, failed.run_id, "retry", "alice")

    results = runtime.process_requests(store, root, config, "pilot", complete=ScriptedReconciler())

    retry = model.load_receipts(root)[-1]
    assert [item["action"] for item in results] == ["retry"] and not results[0]["result"].startswith("error")
    assert retry.data["retry_of"] == failed.run_id and retry.data["status"] == "applied"
    assert list(retry.data["consumed"]) == [thread.thread_id]
    assert [path.read_text() for path in model.runs_dir(root).glob("*.rejected-request")] == ["{not json"]
    assert not list(model.runs_dir(root).glob("*.request.json"))


def test_the_reconciliation_view_excludes_private_system_rows(tmp_path):
    """Reconciliation reads as the system viewer, which sees shared sources only, so a private row written by
    the system account never reaches a prompt or a model edge."""
    root, store = make_workspace(tmp_path)
    store.write_entry("open_question", "Private operator question?", "system", share_scope="private")
    store.write_entry("open_question", "Shared question?", "alice")

    view = build_model_view(store, None, "system")

    assert [item["text"] for item in view.questions] == ["Shared question?"]


def test_an_inventory_too_large_for_the_bound_is_reported_without_marking_threads(tmp_path):
    """When the concept, question, claim and work inventory alone exceeds the prompt bound, the batch reports it
    and leaves every eligible thread unconsumed, so raising the bound later needs no manual retries."""
    root, store = make_workspace(tmp_path)
    for index in range(40):
        store.write_entry("hypothesis", f"Hypothesis {index}: " + "detail " * 200, "alice")
    _thread(store, root)
    tight = make_project_config(tmp_path, max_bytes=8_000)

    result = _batch(store, root, tight, ScriptedReconciler())
    relaxed = _batch(store, root, make_project_config(tmp_path), ScriptedReconciler())

    assert result["status"] == "inventory_over_limit" and result["deferred"] == 1
    assert relaxed["status"] == "applied"
