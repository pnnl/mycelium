"""Verify explicit owner credit and recipient-only timing after an operator journal is published.

Deterministic post-generation fixtures construct a replay-labelled thread, journal and
Signal item. These tests exercise the owner command and do not establish live generation.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

from opal.optimization.browser_commands import apply_browser_command
from opal.optimization.browser_reader import BrowserReader
from opal.optimization.browser_record_reader import record_token
from opal.networking.germinate_history import JOURNAL_OPERATION
from opal.optimization.impact_presentation import apply_action, presentation_for_response
from opal.networking.inbox import InboxStore
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager
from opal.networking.signal_stage import _step_row
from opal.knowledge.workspace_objectives import current_objectives, publish_configured_objectives
from tests.components.greeter.thread_version_support import publish_thread_version

pytestmark = pytest.mark.gate


def _reference(ctx, key):
    return {"id": key, "record_token": record_token(ctx.workspace_id, ctx.store.get_entry(key))}


@pytest.fixture
def example(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl")
    spec = dict(id="redox", outcome="Assess the measurement.", priority="high", success_criteria=[])
    config = SimpleNamespace(users={"alice": {}, "bob": {}}, project_objectives=[spec],
                             raw={"project": {"workspace_id": "team", "objectives": [spec]}})
    manager = SessionManager(store, {}, [], tmp_path / "sessions", workspace_root=tmp_path, workspace_id="team")
    ctx = SimpleNamespace(store=store, root=tmp_path, sessions_dir=tmp_path / "sessions", workspace_id="team",
                          session_mgr=manager, project_config=config)
    publish_configured_objectives(store, "team", config)
    objective, = current_objectives(store, "team", "alice")
    decision = store.write_entry("decision", "Use the reference.", "alice", share_scope="workspace",
                                 metadata=dict(decision_version=1, decision_state="active", objective_id="redox"))
    thread, _ = publish_thread_version(store, "test-thread")
    finding = store.get_entry(thread).derived_from[0]
    expectation = store.write_entry("hypothesis", "The readings will agree.", "bob", share_scope="workspace")
    candidate = dict(status="candidate", workspace_id="team", operator_mode="replay",
                     expectation=_reference(ctx, expectation), finding=_reference(ctx, finding),
                     objective_ref=dict(id="redox", revision=objective["revision"]))
    store.update_entry_metadata(thread, "discovery", candidate)
    return ctx, decision, thread, finding


def _offer(ctx, decision, thread, finding):
    step = dict(actor="alice", thread_id="test-thread", thread_entry_id=thread, discovery_ref=_reference(ctx, thread),
                decision_id=decision, decision_ref=_reference(ctx, decision), operator_mode="replay",
                record_ids=[finding], result_for=None, step="Check the decision.", reason="The reading differs.")
    result = dict(output_id="decision", entry_type="relationship", content=json.dumps({"steps": [step]}),
                  derived_from=[thread, decision], share_scope="workspace",
                  metadata={"origin": "germinate_decision", "pollinate_eligible": False})
    journal, = ctx.store.publish(JOURNAL_OPERATION + "fixture", [result], source_user="system")
    inbox = InboxStore(ctx.root)
    inbox.enqueue(_step_row(ctx.store, step, journal_entry_id=journal, workspace_id=ctx.workspace_id))
    item, = inbox.prepared_items("alice")
    return item


def _response(ctx, decision, finding, **fields):
    displayed = BrowserReader(ctx, "alice").record(decision)["record"]
    return dict(action="decision.respond", request_id="owner-review", target_id=decision,
                record_token=displayed["record_token"], text=displayed["text"], rationale="Check the reference.",
                disposition="keep", evidence=[_reference(ctx, finding)], **fields)


def test_direct_or_unlinked_response_earns_no_credit(example):
    """Accept a direct owner response, and reject a discovery link to a decision lacking a matching step or adopted estimate."""
    ctx, decision, thread, finding = example
    direct = _response(ctx, decision, finding)
    rejected = apply_browser_command(ctx, "alice", {**direct, "discovery_ref": _reference(ctx, thread)})
    assert rejected[0] == 409 and not ctx.store.get_entry(decision).metadata.get("browser_history")
    assert apply_browser_command(ctx, "alice", direct)[0] == 200
    target = ctx.store.get_entry(decision)
    row, = target.metadata["browser_history"]
    assert "discovery_ref" not in row and presentation_for_response(ctx, "alice", target, row) is None


def test_linked_response_is_atomic_and_private(example, monkeypatch):
    """Only one racing owner response earns credit, repeats preserve its version, and only the owner can join presentation."""
    ctx, decision, thread, finding = example
    start = datetime(2026, 5, 1, 10, tzinfo=timezone.utc)
    class PreparationClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return start

    monkeypatch.setattr("opal.networking.inbox.datetime", PreparationClock)
    item = _offer(ctx, decision, thread, finding)
    assert item.prepared_at == start.isoformat()
    ctx.session_mgr._clock = lambda: start + timedelta(minutes=5)
    present = dict(action="delivery.present", request_id="first-view", delivery_id=item.delivery_id)
    from opal.knowledge.project_memory import build_project_memory_view
    memory = build_project_memory_view(ctx.store, "bob")
    chat = BrowserReader(ctx, "bob").chat_context("calibration")
    store_bytes = ctx.store.store_path.read_bytes()
    assert apply_action(ctx, "alice", present)[0] == 200
    assert ctx.store.store_path.read_bytes() == store_bytes
    assert build_project_memory_view(ctx.store, "bob") == memory and BrowserReader(ctx, "bob").chat_context("calibration") == chat
    assert not InboxStore(ctx.root).surfaced_evidence_entry_ids("alice", store=ctx.store)
    ctx.session_mgr._clock = lambda: start + timedelta(minutes=20)
    request = _response(ctx, decision, finding, discovery_ref=_reference(ctx, thread), delivery_id=item.delivery_id)
    assert apply_browser_command(ctx, "bob", request)[0] == 403
    requests = [request, {**request, "request_id": "concurrent"}]
    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(lambda data: apply_browser_command(ctx, "alice", data), requests))
    assert sorted(status for status, _ in outcomes) == [200, 409]
    winner = next(i for i, (status, _) in enumerate(outcomes) if status == 200)
    assert apply_browser_command(ctx, "alice", requests[winner]) == outcomes[winner]
    target = ctx.store.get_entry(decision)
    row, = target.metadata["browser_history"]
    assert row["discovery_id"] == "test-thread" and row["eligibility"]["kind"] == "step"
    assert row["prior_version"] == 1 and row["decision_version"] == 2 and row["objective_revision"]
    assert item.delivery_id not in ctx.store.store_path.read_text()
    assert presentation_for_response(ctx, "bob", target, row) is None
    first = presentation_for_response(ctx, "alice", target, row)
    assert first["channel"] == "browser"
    assert datetime.fromisoformat(row["timestamp"]) - datetime.fromisoformat(first["presented_at"]) == timedelta(minutes=15)
    ctx.store.update_entry_metadata(finding, "revoked", True)
    assert presentation_for_response(ctx, "alice", target, row) is None


def test_owner_can_explicitly_cite_adopted_estimate_without_delivery(example):
    """An estimate becomes an eligible link only on adoption, and a later explicit review that cites the still-adopted
    basis is kept as a second response on the next decision version."""
    from opal.optimization.impact_economics import apply_action as save_estimate
    ctx, decision, thread, finding = example
    ctx.store.update_entry_metadata(decision, "selected_option", "pool")
    ref = _reference(ctx, thread)
    objective, = current_objectives(ctx.store, ctx.workspace_id, "alice")
    inputs = dict(pool_hours=4, stratify_hours=8, rework_hours=12, rework_probability=0.5, unit="analyst_hours",
                  rate_per_hour=100, currency="USD", feasible={"pool": True, "stratify": True})
    draft = dict(action="economics.save", request_id="assumptions", target_id=decision,
                 record_token=_reference(ctx, decision)["record_token"], previous=None,
                 objective=_reference(ctx, objective["revision"]), discoveries=[ref], inputs=inputs,
                 sources=dict.fromkeys(inputs, "human_estimate"))
    status, saved = save_estimate(ctx, "alice", draft)
    assert status == 200, saved
    estimate = _reference(ctx, saved["record_id"])
    keep = _response(ctx, decision, finding, discovery_ref=ref, selected_option="pool", estimate_ref=estimate)
    assert apply_browser_command(ctx, "alice", keep)[0] == 409
    switch = {**keep, "request_id": "adopt", "selected_option": "stratify", "disposition": "change",
              "text": "Analyze separately by sampling time."}
    assert apply_browser_command(ctx, "alice", switch)[0] == 200
    repeat = _response(ctx, decision, finding, discovery_ref=ref)
    assert apply_browser_command(ctx, "alice", repeat)[0] == 200
    target = ctx.store.get_entry(decision)
    history = target.metadata["browser_history"]
    assert [(row["request_id"], row["disposition"], row["prior_version"], row["decision_version"]) for row in history] == [
        (switch["request_id"], "change", 1, 2), (repeat["request_id"], "keep", 2, 3)]
    for row in history:
        assert row["eligibility"] == {"kind": "estimate", **estimate}
        assert row["discovery_ref"] == ref and presentation_for_response(ctx, "alice", target, row) is None
