"""Test contract: the session briefing says where an investigation nobody explicitly asked for came from.

How: seed a historical job, or write a task a session review inferred, into a real Knowledge Store; set its investigation status, then render the briefing and compare the exact text.
Out of scope: worker execution.
"""

from __future__ import annotations

import json

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_updates import render_session_briefing, select_session_updates
from tests.components.networking.germination.historical_steps import seed_historical_job

pytestmark = pytest.mark.gate

COMPLETED_AT = "2026-11-16T12:00:00+00:00"


def _germinate_task(store: KnowledgeStore) -> str:
    """Create a historical investigation task for Jeff."""
    step = {"thread_id": "thread-01", "actor": "agent", "step": "Compare titer across the nitrogen-limited runs.",
            "reason": "Jeff plans the next run on it.", "record_ids": [], "result_for": "jeff",
            "thread_entry_id": "thread-01-version-1"}
    return seed_historical_job(store, step, "journal-1")


def _session_review_task(store: KnowledgeStore) -> str:
    """An investigation task for Jeff that a session review inferred; it carries no origin."""
    scope = {"description": "Compare titer across the nitrogen-limited runs.", "consumer": "jeff", "benefit": "",
             "required_data": [], "estimated_cost": "light", "source": "inferred"}
    return store.write_entry("background_task", json.dumps({"pending_investigation": True, "scope": scope}), "system")


def _complete(store: KnowledgeStore, task_id: str) -> None:
    finding_id = store.write_entry("finding", "Titer falls in every nitrogen-limited run.", "system",
                                   derived_from=[task_id])
    store.update_entry_metadata_fields(task_id, {"investigation_status": "completed", "completed_at": COMPLETED_AT,
                                                 "investigation_finding_id": finding_id})


def _jeffs_briefing(store: KnowledgeStore) -> str:
    updates = select_session_updates(store.read_entries(viewer="jeff"), "jeff", None)
    return render_session_briefing("jeff", updates).message


def test_finished_germinate_investigation_is_introduced_as_the_teams_open_work(tmp_path):
    """Seed a historical job and complete it with a finding. The test passes when Jeff's
    briefing introduces the result as started from the team's open work, not from his prior session."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _complete(store, _germinate_task(store))

    message = _jeffs_briefing(store)

    assert "The investigation started from the team's open work is complete: Titer falls in every nitrogen-limited run." in message
    assert "prior session" not in message


def test_finished_session_review_investigation_greeting_is_unchanged(tmp_path):
    """Complete a task a session review inferred. The test passes when Jeff's whole briefing equals, byte for byte,
    the greeting written before tasks carried an origin: it still says started from your prior session."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _complete(store, _session_review_task(store))

    message = _jeffs_briefing(store)

    assert message == (
        "Welcome back. The investigation started from your prior session is complete: "
        "Titer falls in every nitrogen-limited run."
    )


@pytest.mark.parametrize("status", [None, "pending", "executing"])
def test_unfinished_historical_job_is_absent_from_the_briefing(tmp_path, status):
    """A retired job, including an unclaimed one without a status, leaves only live session work in the greeting."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    old = _germinate_task(store)
    if status:
        store.update_entry_metadata_fields(old, {"investigation_status": status})
    live = _session_review_task(store)

    updates = select_session_updates(store.read_entries(viewer="jeff"), "jeff", None)

    assert [update.entry_id for update in updates] == [live]


def test_historical_failure_is_still_reported_with_its_original_source(tmp_path):
    """Jeff still sees a failure attributed to the team's open work after the old queue is retired."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    task_id = _germinate_task(store)
    store.update_entry_metadata_fields(task_id, {"investigation_status": "failed", "completed_at": COMPLETED_AT})

    message = _jeffs_briefing(store)

    lead = "An investigation started from the team's open work did not complete"
    assert f"{lead}: Compare titer across the nitrogen-limited runs." in message
    assert "prior session" not in message
