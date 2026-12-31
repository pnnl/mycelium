"""Test contract: Pollinate queues and drains one exact batch safely.

How: use a real Knowledge Store and derived cursor state while replacing only
the structured model boundary. The tests cover candidate locking, task version,
cursor advancement, circuit behavior, call bounds, and state serialization.
Out of scope: semantic quality and recipient accuracy, which have real-model evals.
"""

from __future__ import annotations

import json

import pytest

from opal.networking import pollinate
from opal.knowledge.knowledge_store import KnowledgeStore


pytestmark = pytest.mark.gate


def test_enqueue_locks_all_new_semantic_types_and_excludes_unsafe_entries(tmp_path):
    """Queue one exact frontier containing findings, observations, and recommendations."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    expected = {
        store.write_entry("finding", "A reviewed finding changes the active redox mechanism.", "erin"),
        store.write_entry("observation", "A contextual observation supports the active redox mechanism.", "lummy"),
        store.write_entry("recommendation", "Perturb GND1 next and measure NADPH recovery.", "scott"),
    }
    private_id = store.write_entry(
        "finding",
        "A private strain result must not enter Pollinate.",
        "erin",
        share_scope="private",
    )
    stale_id = store.write_entry("finding", "A superseded result must not enter Pollinate.", "erin")
    store.flag_stale(stale_id, "superseded", next(iter(expected)))

    acknowledgement = pollinate.run_pollinate_impl(store, tmp_path, triggered_by="test")
    task = store.get_entry(acknowledgement["task_entry_id"])
    payload = json.loads(task.content)

    assert acknowledgement["candidates"] == 3
    assert set(payload["candidate_entry_ids"]) == expected
    assert private_id not in payload["candidate_entry_ids"]
    assert payload["pollinate_task_version"] == pollinate.POLLINATE_TASK_VERSION
    assert "engine" not in payload


def test_enqueue_is_a_cheap_noop_without_new_evidence(tmp_path):
    """Return a deterministic no-work acknowledgement without writing a task."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))

    result = pollinate.run_pollinate_impl(store, tmp_path, triggered_by="test")

    assert result["queued"] is False
    assert result["candidates"] == 0
    assert store.read_entries(entry_type="background_task") == []


def test_active_task_prevents_duplicate_enqueue(tmp_path):
    """Keep one outstanding locked frontier when Pollinate is triggered twice. The store still holds only
    the first task after the second trigger."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    store.write_entry("finding", "A new reviewed result changes the mechanism.", "erin")

    first = pollinate.run_pollinate_impl(store, tmp_path, triggered_by="test")
    second = pollinate.run_pollinate_impl(store, tmp_path, triggered_by="test")

    assert first["queued"] is True
    assert second["queued"] is False
    assert "already pending" in second["message"]
    stored_tasks = store.read_entries(entry_type="background_task")
    assert [task.entry_id for task in stored_tasks] == [first["task_entry_id"]]


def test_nonsemantic_locked_batch_advances_cursor_without_inference(tmp_path, monkeypatch):
    """Consume an opaque analysis capture once without invoking either model stage."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    entry_id = store.write_entry(
        "observation",
        "Auto-captured differential_abundance: file_path=data.csv, condition_a=A.",
        "erin",
        metadata={"auto_captured": True, "pollinate_eligible": False},
    )
    acknowledgement = pollinate.run_pollinate_impl(store, tmp_path, triggered_by="test")
    task = store.get_entry(acknowledgement["task_entry_id"])
    monkeypatch.setattr(
        pollinate,
        "_complete_pollinate_structured",
        lambda *args, **kwargs: pytest.fail("Opaque evidence must not invoke a model."),
    )

    result = pollinate.dispatch_pollinate_task(
        store=store,
        workspace_root=tmp_path,
        workspace_id="pilot",
        project_description="Resolve redox control.",
        project_objectives=[{"id": "redox", "outcome": "Rank redox regulators"}],
        task_entry=task,
    )

    state = pollinate._load_pollinate_state(tmp_path)
    assert result["semantic_candidates"] == 0
    assert result["ignored_nonsemantic_candidates"] == 1
    assert result["llm_calls_used"] == 0
    assert state["completed_cursor"] == store.get_entry(entry_id).timestamp


def test_systemic_failure_opens_circuit_and_requires_explicit_retry(tmp_path, monkeypatch):
    """Open the workspace circuit on a provider failure and queue nothing while it is open. Closing it
    still blocks the unchanged failed frontier until an operator explicitly permits retry."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    store.write_entry("finding", "A reviewed finding changes the active mechanism.", "erin")
    acknowledgement = pollinate.run_pollinate_impl(store, tmp_path, triggered_by="test")
    task = store.get_entry(acknowledgement["task_entry_id"])
    monkeypatch.setattr(
        pollinate,
        "_complete_pollinate_structured",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("provider failed")),
    )

    with pytest.raises(RuntimeError, match="provider failed"):
        pollinate.dispatch_pollinate_task(
            store=store,
            workspace_root=tmp_path,
            workspace_id="pilot",
            project_description="Resolve redox control.",
            project_objectives=[{"id": "redox", "outcome": "Rank redox regulators"}],
            task_entry=task,
        )
    store.flag_stale(task.entry_id, "failed task", task.entry_id)
    circuit = pollinate.pollinate_circuit_status(tmp_path)
    while_open = pollinate.run_pollinate_impl(store, tmp_path, triggered_by="test")
    pollinate.clear_pollinate_circuit(tmp_path)
    still_blocked = pollinate.run_pollinate_impl(store, tmp_path, triggered_by="test")
    pollinate.clear_pollinate_circuit(tmp_path, allow_failed_candidate_retry=True)
    retry = pollinate.run_pollinate_impl(store, tmp_path, triggered_by="test")

    assert circuit["open"] is True
    assert while_open["queued"] is False
    assert while_open.get("circuit_open") is True
    assert still_blocked["queued"] is False
    assert "unchanged candidate set is blocked" in still_blocked["message"]
    assert retry["queued"] is True


def test_dispatch_rejects_obsolete_task_shape(tmp_path):
    """Reject an old queued-task version before reading evidence or invoking a model."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    task_id = store.write_entry(
        "background_task",
        json.dumps({
            "pollinate_task_version": pollinate.POLLINATE_TASK_VERSION - 1,
            "pending_pollination": True,
            "candidate_entry_ids": ["old"],
        }),
        "system",
    )

    with pytest.raises(ValueError, match="Unsupported Pollinate task version"):
        pollinate.dispatch_pollinate_task(
            store=store,
            workspace_root=tmp_path,
            workspace_id="pilot",
            project_description="Resolve redox control.",
            project_objectives=[{"id": "redox", "outcome": "Rank redox regulators"}],
            task_entry=store.get_entry(task_id),
        )


def test_call_budget_fails_before_a_third_inference():
    """Allow synthesis and routing but reject any third semantic call."""
    with pollinate._pollinate_call_budget(2) as budget:
        budget.consume("thread_batch_synthesis")
        budget.consume("recipient_message_policy")
        with pytest.raises(pollinate.PollinateCallBudgetExceeded, match="third_stage"):
            budget.consume("third_stage")

    assert budget.used == 2


def test_state_transactions_reject_nested_access(tmp_path):
    """Reject same-thread state nesting instead of deadlocking the scheduler."""
    with pollinate._locked_pollinate_state(tmp_path):
        with pytest.raises(RuntimeError, match="cannot be nested"):
            pollinate._load_pollinate_state(tmp_path)
