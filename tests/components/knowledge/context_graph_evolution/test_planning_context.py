"""Test contract: reconciliation and recipient selection use only authorized scientific records.

How: compare complete prompts and target IDs before and after adding plan history or revoking its basis.
Out of scope: model judgment, task execution and actual delivery.
"""

import json

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.mycelium_model import build_model_view, render_reconciliation_prompt
from opal.knowledge.mycelium_model_runtime import select_changed_threads
from opal.knowledge.planning import Plan, source_pins
from opal.networking.inbox import InboxStore
from opal.networking.pollinate_batch_runtime import _authored_target_entries, _bounded_prior_progress
from opal.networking.pollinate_delivery_work import _select_recipient_messages
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import (
    make_workspace, publish_thread_result,
)

pytestmark = pytest.mark.gate


def _baseline(tmp_path):
    root, store = make_workspace(tmp_path)
    source = store.write_entry("observation", "Reference reading.", "bob")
    batch = publish_thread_result(store, root, evidence_ids=[source], key="reference",
                                  question="Is the reference stable?")
    store.write_entry("task", "Compare the reference readings.", "alice")
    return root, store, batch


def _propose(store, question):
    task = dict(owner="alice", questions=[question], inputs=[], output="Draft comparison",
                check="Include the measurement range.", reason="Check stability.")
    plan = Plan(store, "pilot", {"alice", "bob"})
    return plan.propose("alice", "compare", task, source_pins(store, [question]))


def _reconciliation(root, store, batch):
    view = build_model_view(store, None, "system")
    settings = dict(max_threads_per_run=8, max_prompt_bytes=200_000)
    with store.locked():
        selection = select_changed_threads(store, root, view, settings)
    assert [row["thread_id"] for row in selection["changes"]] == [batch.thread_states[0].thread_id]
    return render_reconciliation_prompt(view, selection["changes"], selection["source_records"])


class _PromptCaptured(Exception):
    pass


def _routing(root, store, batch):
    def capture(prompt, schema, stage):
        raise _PromptCaptured(prompt)

    with pytest.raises(_PromptCaptured) as sent:
        _select_recipient_messages(
            store=store, updates=batch.material_updates, thread_states=batch.thread_states, objectives=(),
            recipient_profiles={"alice": {}}, inbox_store=InboxStore(root, root / "sessions"), complete=capture,
        )
    return str(sent.value)


def _restrict(root, store, ancestor, change):
    if change == "revoked":
        store.update_entry_metadata(ancestor, "revoked", True)
        return KnowledgeStore(str(store.store_path))
    # Simulate a restored store where a previously shared record is now private to its author.
    path = root / "restricted.jsonl"
    with path.open("w") as target:
        for line in store.store_path.read_text().splitlines():
            record = json.loads(line)
            if record["entry_id"] == ancestor:
                record["share_scope"] = "private"
            target.write(json.dumps(record) + "\n")
    return KnowledgeStore(str(path))


@pytest.mark.parametrize("reader", [_reconciliation, _routing])
@pytest.mark.parametrize("change", ["revoked", "private"])
def test_restricted_ancestor_removes_all_derived_targets_and_material(tmp_path, reader, change):
    """Revoking or privatizing an ancestor restores each prompt exactly, including the original legacy task."""
    root, store, batch = _baseline(tmp_path)
    before = reader(root, store, batch)
    ancestor = store.write_entry("observation", "Unpublished sample.", "bob")
    claim = store.write_entry("hypothesis", "Unexpected offset.", "alice", derived_from=[ancestor])
    question = store.write_entry("open_question", "Does the offset persist?", "alice", derived_from=[claim])
    _propose(store, question)
    membership = dict(thread_id=batch.thread_states[0].thread_id, kind="material", entry_id=claim)
    store.write_entry("relationship", "Earlier membership.", "system", metadata={"membership_changes": [membership]})
    assert "Unexpected offset." in reader(root, store, batch)

    restricted = _restrict(root, store, ancestor, change)
    after = reader(root, restricted, batch)

    assert "Compare the reference readings." in before
    assert after == before


@pytest.mark.parametrize("reader", [_reconciliation, _routing])
def test_plan_history_does_not_become_scientific_evidence_or_authored_goals(tmp_path, reader):
    """A live proposal stays outside both prompts even when linked as a task or indexed as thread material."""
    root, store, batch = _baseline(tmp_path)
    question = store.write_entry("open_question", "Does the reference drift?", "alice")
    before = reader(root, store, batch)
    event = _propose(store, question)
    membership = dict(thread_id=batch.thread_states[0].thread_id, kind="material", entry_id=event)
    store.write_entry("relationship", "Proposal references this question.", "alice",
                      metadata=dict(source_id=event, target_id=question, predicate="addresses",
                                    membership_changes=[membership]))

    after = reader(root, store, batch)

    assert "Does the reference drift?" in before
    assert after == before


def test_hidden_history_does_not_displace_authorized_targets(tmp_path):
    """A full window of 16 hidden records and 16 plan events must leave both earlier authorized targets."""
    _, store, _ = _baseline(tmp_path)
    question = store.write_entry("open_question", "Does the reference drift?", "alice")
    before = _authored_target_entries(store, ["alice"])
    ancestor = store.write_entry("observation", "Unpublished sample.", "bob")
    plan = Plan(store, "pilot", {"alice", "bob"})
    task = head = _propose(store, question)
    for index in range(16):
        store.write_entry("recommendation", f"Hidden recommendation {index}.", "alice", derived_from=[ancestor])
        head = plan.event("alice", f"read-{index}", task, head, "read")
    store.update_entry_metadata(ancestor, "revoked", True)

    after = _authored_target_entries(store, ["alice"])

    assert [entry.entry_type for entry in before.values()] == ["open_question", "task"]
    assert list(after) == list(before)


@pytest.mark.parametrize("basis", ["thread", "evidence"])
def test_prior_progress_checks_both_thread_and_evidence_lineage(tmp_path, basis):
    """Withdrawing a thread ancestor or a separately cited source hides the associated progress summary."""
    _, store = make_workspace(tmp_path)
    ancestor = store.write_entry("observation", "Unpublished sample.", "bob")
    source = store.write_entry("finding", "Unexpected offset.", "alice", derived_from=[ancestor])
    evidence = [source] if basis == "evidence" else []
    parents = [source] if basis == "thread" else []
    progress = dict(objective_id="calibration", status="active", summary="Offset under review.",
                    unresolved_gaps=[], evidence_entry_ids=evidence)
    store.write_entry("thread", "Calibration check.", "system", derived_from=parents,
                      metadata={"objective_progress": [progress]})
    assert [item.summary for item in _bounded_prior_progress(store)] == ["Offset under review."]

    store.update_entry_metadata(ancestor, "revoked", True)

    assert _bounded_prior_progress(store) == ()
