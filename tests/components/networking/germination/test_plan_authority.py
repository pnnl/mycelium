"""Test contract: decisions keep their authority and exact basis across recovery.

How: interrupt an append, narrow visibility, revise supporting records and replay the plan.
Out of scope: inference quality and dispatch of the proposed work.
"""

import pytest

from opal.knowledge import knowledge_store
from opal.knowledge.planning import Plan, source_pins


pytestmark = pytest.mark.gate


@pytest.fixture
def plan(tmp_path):
    store = knowledge_store.KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    return Plan(store, "atlas", {"sam", "jay"})


def _proposal(plan):
    question = plan.store.write_entry("open_question", "Do versions agree?", "sam")
    task = dict(owner="jay", reviewer="sam", questions=[question], output="record", inputs=[],
                check="Compare both versions.", reason="Resolve the discrepancy.")
    key = plan.propose("sam", "request", task, source_pins(plan.store, [question]))
    return question, key, task


def test_interrupted_acceptance_precedes_competing_decision(plan, monkeypatch):
    """An intent persisted before the interrupted append wins over a stale instruction after restart."""
    _, key, _ = _proposal(plan)
    save = knowledge_store.prepare_append

    def crash(path, payload):
        save(path, payload)
        raise OSError("interrupted after intent")

    with monkeypatch.context() as fault:
        fault.setattr(knowledge_store, "prepare_append", crash)
        with pytest.raises(OSError, match="interrupted"):
            plan.event("jay", "accept", key, key, "accept")

    restored = Plan(knowledge_store.KnowledgeStore(str(plan.store.store_path)), "atlas", plan.people)
    with pytest.raises(ValueError):
        restored.event("jay", "ignore", key, key, "ignore", reason="No time")
    assert restored.view("jay")["tasks"][key]["state"] == "accepted"


def test_shared_question_reader_omits_private_metadata_and_records(plan):
    """The shared worker cannot inherit a private question or a forged source list from an ordinary question."""
    private = plan.store.write_entry("open_question", "Private", "system", share_scope="private")
    key = plan.store.write_entry("open_question", "Public", "sam", metadata={"sources": {private: "hidden"}})

    questions = plan.view("system")["questions"]

    assert set(questions) == {key}
    assert questions[key]["sources"] == {}


def test_edit_does_not_grant_self_review(plan):
    """A task owner cannot turn a predeclared independent review into their own approval."""
    question, key, task = _proposal(plan)
    proposal = dict(task, reviewer="jay")
    with pytest.raises(PermissionError):
        plan.revise("jay", "edit", key, key, proposal, source_pins(plan.store, [question]))
    assert plan.view("jay")["tasks"][key]["reviewer"] == "sam"


@pytest.mark.parametrize("change", ["pending_review", "revoked"])
def test_unavailable_answer_leaves_visible_question_open(plan, change):
    """A pending or revoked report stops answering a still-visible question and discloses no report ID."""
    question, _, _ = _proposal(plan)
    report = plan.store.write_entry("finding", "Reviewed pair.", "jay")
    plan.resolve("sam", "answer", question, question, "answer", reason="Both agree",
                 sources=source_pins(plan.store, [question, report]))
    assert plan.view("sam")["questions"][question]["state"] == "answered"

    plan.store.update_entry_metadata(report, change, True)
    current = plan.view("sam")["questions"][question]

    assert current["state"] == "open" and report not in str(current)


@pytest.mark.parametrize("field", ["pending_review", "result"])
def test_later_change_to_review_evidence_suspends_accepted_output(plan, field):
    """Revising the supporting check or sending it back to review prevents further reliance on the report."""
    _, task, _ = _proposal(plan)
    note = plan.store.write_entry("observation", "Review cross-check.", "sam")
    report = plan.store.write_entry("finding", "Both agree.", "jay")
    accepted = plan.event("jay", "accept", task, task, "accept")
    start = plan.event("jay", "start", task, accepted, "start")
    submitted = plan.event("jay", "submit", task, start, "submit", sources=source_pins(plan.store, [report]))
    plan.event("sam", "approve", task, submitted, "approve", sources=source_pins(plan.store, [note]))
    assert not plan.view("jay")["tasks"][task]["held"]

    plan.store.update_entry_metadata(note, field, True if field == "pending_review" else "Incomplete")

    assert plan.view("jay")["tasks"][task]["held"] is True


def test_private_correction_does_not_change_another_viewer(plan):
    """Only the author of a private challenge sees the affected task held for review."""
    question, key, _ = _proposal(plan)
    before = plan.view("jay")
    source = plan.store.write_entry("finding", "One version was mislabeled.", "sam", share_scope="private")
    plan.store.write_entry("relationship", "Labels need review.", "sam", share_scope="private",
                           metadata=dict(predicate="challenges", source_id=source, target_id=question))

    assert plan.view("sam")["tasks"][key]["held"]
    assert plan.view("jay") == before
    assert plan.view("system") == before
