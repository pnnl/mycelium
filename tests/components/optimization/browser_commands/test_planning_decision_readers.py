"""Test contract: discovery readers preserve the exact decision edition and the journal's authority.

How: publish legacy and sealed proposals over a synthetic replay, rebuild from JSONL,
and compare owner commands, viewer projections and decision bindings after single faults.
Out of scope: live generation, Signal delivery and scientific merit of this replay.
"""

from copy import copy
import json
import shutil
from types import SimpleNamespace

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.mycelium_model import build_model_view
from opal.knowledge.planning import Plan, digest, source_pins
from opal.networking.germinate_history import JOURNAL_OPERATION
from opal.networking.planning_journal import _save_group, _save_manifest, read_decision
from opal.optimization.browser_commands import apply_browser_command
from opal.optimization.impact_projection import main_view
from opal.optimization.impact_responses import planning_bindings_current
from tests.components.optimization.browser_commands.test_discovery_responses import example, _reference, _response

pytestmark = pytest.mark.gate


def _cold(ctx):
    rebuilt = copy(ctx)
    path = ctx.root / "cold.jsonl"
    shutil.copyfile(ctx.store.store_path, path)
    rebuilt.store = KnowledgeStore(path)
    return rebuilt


def _step(ctx, decision, thread, finding):
    candidate = ctx.store.get_entry(thread).metadata["discovery"]
    return dict(actor="alice", thread_id="test-thread", thread_entry_id=thread,
                discovery_ref=_reference(ctx, thread), decision_id=decision, decision_ref=_reference(ctx, decision),
                operator_mode="replay", record_ids=[candidate["expectation"]["id"], finding, decision],
                step="Review the published comparison.", reason="The readings differ.")


def _legacy(ctx, step, *, origin="germinate_decision"):
    output = dict(output_id="decision", entry_type="relationship", content=json.dumps(dict(steps=[step])),
                  derived_from=[step["thread_entry_id"], step["decision_id"]], metadata=dict(origin=origin))
    key, = ctx.store.publish(JOURNAL_OPERATION + "review", [output], source_user="system")
    return key


def _proposal(ctx, step, *, fault=None):
    store = ctx.store
    question = store.write_entry("open_question", "Do the comparisons agree?", "alice")
    instruction = dict(owner="alice", questions=[question], inputs=[], output="Review", check="Signed answer",
                       reason="Compare the records.")
    plan = Plan(store, ctx.workspace_id, ctx.project_config.users)
    task = plan.propose("system", "review-proposal", instruction, source_pins(store, [question]))
    step = dict(step, task_id=task, revision=task, purpose="review", subject=step["decision_id"],
                model="synthetic-replay", generation_sha256=digest("test-only review"))
    reason = step.pop("reason")
    pins = source_pins(store, [task, step["thread_entry_id"], *step["record_ids"]])
    if fault:
        fault(step)
    group = dict(steps=[step], proposals=[], status="proposed", reason=reason, sources=pins,
                 questions=[question], tasks=[task])
    request = digest(["review", question])
    key = _save_group(store, ctx.workspace_id, request, 0, group, {})
    _save_manifest(store, ctx.workspace_id, request, SimpleNamespace(key="comparison"), "ack", [key])
    return key


def _bindings(store):
    with store.locked():
        store._index.ensure()
        rows = store._index.connection.execute("SELECT child, decision, token FROM decision_bindings")
        return {tuple(row) for row in rows}


def _submit(ctx, decision, thread, finding):
    request = _response(ctx, decision, finding, discovery_ref=_reference(ctx, thread))
    return apply_browser_command(ctx, "alice", request)[0]


def test_mixed_generations_rebuild_the_same_exact_bindings_without_crediting_a_proposal(example):
    """Both journal generations pin the same edition. Only a verified owner action can earn impact credit."""
    ctx, decision, thread, finding = example
    step = _step(*example)
    legacy = _legacy(ctx, step)
    proposal = _proposal(ctx, step)
    expected = {(key, decision, step["decision_ref"]["record_token"]) for key in [legacy, proposal]}
    before = ctx.store.store_path.read_bytes()

    for reader in (ctx, _cold(ctx)):
        assert _bindings(reader.store) == expected
        for viewer in ("alice", "bob"):
            group = read_decision(reader.store, reader.workspace_id, viewer, proposal)
            assert group["steps"][0]["decision_ref"] == step["decision_ref"]
            shown = main_view(reader, viewer, decision_id=decision)
            assert shown["step"]["journal_id"] == proposal and shown["step"]["reason"] == group["reason"]
            assert shown["step"]["status"] == "proposed" and shown["delivery"] is None
            assert shown["impact"]["reviewed"] == 0
            model = build_model_view(reader.store, reader.project_config, viewer)
            assert not {legacy, proposal}.intersection(row["entry_id"] for row in model.edges)
        assert reader.store.store_path.read_bytes() == before

    ctx.store.update_entry_metadata(legacy, "revoked", True)
    assert _submit(ctx, decision, thread, finding) == 409
    assert "browser_history" not in ctx.store.get_entry(decision).metadata


def _wrong_id(step):
    step["decision_ref"]["id"] = step["thread_entry_id"]


def _wrong_token(step):
    step["decision_ref"]["record_token"] = step["discovery_ref"]["record_token"]


def _different_discovery(step):
    step["discovery_ref"]["record_token"] = step["decision_ref"]["record_token"]


def _no_generation(step):
    step.pop("generation_sha256")


def _wrong_subject(step):
    step["subject"] = step["thread_entry_id"]


@pytest.mark.parametrize("fault", [_wrong_id, _wrong_token, _different_discovery, _no_generation, _wrong_subject])
def test_seal_cannot_legitimize_a_misdirected_or_unattested_review(example, fault):
    """A sealed proposal must still resolve both version tokens, the owner subject and generation proof."""
    ctx, decision, thread, finding = example
    step = _step(*example)
    legacy = _legacy(ctx, step)
    bad = _proposal(ctx, step, fault=fault)

    for reader in (ctx, _cold(ctx)):
        assert read_decision(reader.store, reader.workspace_id, "alice", bad) is None
        assert main_view(reader, "alice", decision_id=decision)["step"]["journal_id"] == legacy
    assert _submit(ctx, decision, thread, finding) == 200
    assert main_view(ctx, "bob", decision_id=decision)["responses"][0]["eligibility"]["id"] == legacy


@pytest.mark.parametrize("fault", [_wrong_id, _wrong_token])
def test_unrelated_legacy_decision_reference_cannot_support_a_response(example, fault):
    """The owner cannot claim a step whose decision reference names a different ID or valid-looking token."""
    ctx, decision, thread, finding = example
    step = _step(*example)
    fault(step)
    _legacy(ctx, step)

    assert main_view(_cold(ctx), "bob", decision_id=decision)["step"] is None
    assert _submit(ctx, decision, thread, finding) == 409


@pytest.mark.parametrize("field", ["origin", "publication_operation"])
def test_historical_credit_requires_the_same_journal_producer_after_rebuild(example, field):
    """Changing the journal origin or replacing its operation breaks the original eligibility proof."""
    ctx, decision, thread, finding = example
    journal = _legacy(ctx, _step(*example))
    assert _submit(ctx, decision, thread, finding) == 200
    assert main_view(ctx, "bob", decision_id=decision)["impact"]["reviewed"] == 1

    ctx.store.update_entry_metadata(journal, field, JOURNAL_OPERATION + "other")
    cold = _cold(ctx)
    view = main_view(cold, "bob", decision_id=decision)
    assert view["step"] is None and view["responses"] == [] and view["impact"]["reviewed"] == 0
    assert not _bindings(cold.store)


def test_review_only_decision_version_change_rejects_an_older_binding(example):
    """A review-state change alters the display token even when the scientific version stays the same."""
    ctx, decision, _, _ = example
    journal = _proposal(ctx, _step(*example))
    before = source_pins(ctx.store, [decision])
    assert read_decision(ctx.store, ctx.workspace_id, "alice", journal)

    ctx.store.update_entry_metadata(decision, "pending_review", True)
    assert source_pins(ctx.store, [decision]) == before
    cold = _cold(ctx)
    assert read_decision(cold.store, cold.workspace_id, "alice", journal) is None
    assert main_view(cold, "bob", decision_id=decision)["step"] is None


@pytest.mark.parametrize("change", ["cancel", "revise", "wrong_revision", "pending_question"])
def test_discovery_request_requires_the_live_unheld_task_revision(example, change):
    """Cancellation, replacement, a non-task pin or a separate review hold invalidates the offer."""
    ctx, decision, _, finding = example
    fault = (lambda step: step.update(revision=finding)) if change == "wrong_revision" else None
    journal = _proposal(ctx, _step(*example), fault=fault)
    group = json.loads(ctx.store.get_entry(journal).content)
    task, = group["tasks"]
    plan = Plan(ctx.store, ctx.workspace_id, ctx.project_config.users)
    if change == "cancel":
        plan.event("alice", "cancel", task, task, "cancel", reason="No more work.")
    elif change == "revise":
        old = plan.view("alice")["tasks"][task]
        revised = dict(old["history"][0]["task"], output="New comparison")
        plan.revise("alice", "revise", task, task, revised, old["sources"])
    elif change == "pending_question":
        ctx.store.update_entry_metadata(group["questions"][0], "pending_review", True)

    for reader in (ctx, _cold(ctx)):
        with reader.store.locked():
            assert not planning_bindings_current(reader.store, reader.workspace_id, group, journal)
        assert read_decision(reader.store, reader.workspace_id, "alice", journal) is None
        shown = main_view(reader, "bob", decision_id=decision)
        assert shown["step"] is None and shown["impact"]["reviewed"] == 0


@pytest.mark.parametrize("change", ["wrong_thread", "unrelated_finding"])
def test_legacy_offer_requires_matching_thread_and_material_citation(example, change):
    """An unrelated thread or finding cannot confer review eligibility even with valid edition tokens."""
    ctx, decision, thread, finding = example
    step = _step(*example)
    if change == "wrong_thread":
        step["thread_id"] = "unrelated"
    else:
        step["record_ids"] = [ctx.store.write_entry("finding", "Unrelated.", "alice")]
    _legacy(ctx, step)
    before = main_view(_cold(ctx), "bob", decision_id=decision)
    status = _submit(ctx, decision, thread, finding)
    after = main_view(ctx, "bob", decision_id=decision)
    assert (before["step"], status, after["impact"]["reviewed"]) == (None, 409, 0)
