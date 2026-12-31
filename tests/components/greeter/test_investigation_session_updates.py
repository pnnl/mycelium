"""Test contract: session updates deterministically surface background investigations.

How: build real Knowledge Store tasks and findings, then exercise selection,
cursor recovery, bounded pulls, status rendering, and review warnings.
Out of scope: Pollinate delivery, which is owned by the recipient inbox tests.
"""

from __future__ import annotations

import json

import pytest

from opal.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager
from opal.session_updates import (
    ACTIVE_INVESTIGATION,
    INVESTIGATION_RESULT,
    render_session_briefing,
    select_session_update_batch,
    select_session_updates,
)


pytestmark = pytest.mark.gate


def _task(
    store: KnowledgeStore,
    *,
    consumer: str = "jeff",
    status: str = "completed",
    source: str = "explicit",
) -> str:
    task_id = store.write_entry(
        "background_task",
        json.dumps({
            "pending_investigation": True,
            "scope": {
                "description": "test the redox mechanism",
                "consumer": consumer,
                "benefit": "resolve the mechanism",
                "required_data": [],
                "estimated_cost": "light",
                "source": source,
            },
        }),
        "system",
    )
    store.update_entry_metadata(task_id, "investigation_status", status)
    return task_id


def _completed(
    store: KnowledgeStore,
    content: str,
    available_at: str,
    *,
    consumer: str = "jeff",
    pending_review: bool = False,
) -> tuple[str, str]:
    task_id = _task(store, consumer=consumer)
    finding_id = store.write_entry(
        "finding",
        content,
        consumer,
        derived_from=[task_id],
        metadata={"pending_review": pending_review},
    )
    store.update_entry_metadata_fields(task_id, {
        "completed_at": available_at,
        "investigation_finding_id": finding_id,
    })
    return task_id, finding_id


def test_completed_investigation_reaches_only_its_consumer(tmp_path):
    """Deliver a linked finding once to the user named by the task scope."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _, finding_id = _completed(
        store, "GND1 rises after zwf deletion.", "2026-08-16T12:00:00+00:00",
    )

    jeff = select_session_updates(store.read_entries(viewer="jeff"), "jeff", None)
    lummy = select_session_updates(store.read_entries(viewer="lummy"), "lummy", None)

    assert [(update.kind, update.entry_id) for update in jeff] == [
        (INVESTIGATION_RESULT, finding_id),
    ]
    assert lummy == []


@pytest.mark.parametrize("status", ("pending", "executing", "failed"))
def test_active_investigation_status_is_truthful(tmp_path, status):
    """Render the actual queued, running, or failed state without inventing a result."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _task(store, status=status, source="inferred")

    updates = select_session_updates(store.read_entries(viewer="jeff"), "jeff", None)
    briefing = render_session_briefing("jeff", updates)

    assert updates[0].kind == ACTIVE_INVESTIGATION
    expected = {"pending": "queued", "executing": "still running", "failed": "did not complete"}
    assert expected[status] in briefing.message
    assert briefing.entry_ids == ()


def test_completed_results_precede_active_status(tmp_path):
    """Present completed scientific work before a lower-priority running status."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _completed(store, "Completed redox result.", "2026-08-16T12:00:00+00:00")
    _task(store, status="executing")

    updates = select_session_updates(store.read_entries(viewer="jeff"), "jeff", None)

    assert [update.kind for update in updates] == [
        INVESTIGATION_RESULT, ACTIVE_INVESTIGATION,
    ]


def test_bounded_cursor_drains_five_results_once_across_restart(tmp_path):
    """Drain a five-result backlog as three then two without loss or replay."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    for hour in range(5):
        _completed(
            store,
            f"result {hour}",
            f"2026-08-16T{hour:02d}:00:00+00:00",
        )
    sessions_dir = tmp_path / "sessions"

    first = SessionManager(store, {}, [], sessions_dir, workspace_root=tmp_path).start_session("jeff")
    second = SessionManager(store, {}, [], sessions_dir, workspace_root=tmp_path).start_session("jeff")
    third = SessionManager(store, {}, [], sessions_dir, workspace_root=tmp_path).start_session("jeff")

    assert all(f"result {index}" in first for index in range(3))
    assert all(f"result {index}" in second for index in range(3, 5))
    assert third == "Welcome back. Nothing new is ready for you."


def test_pending_review_result_is_visible_with_a_warning(tmp_path):
    """Keep autonomous output visible while warning the user before reliance."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _completed(
        store,
        "A provisional GND1 mechanism.",
        "2026-08-16T12:00:00+00:00",
        pending_review=True,
    )

    updates = select_session_updates(store.read_entries(viewer="jeff"), "jeff", None)
    briefing = render_session_briefing("jeff", updates)

    assert updates[0].pending_review is True
    assert "Pending review" in briefing.message
    assert "review it before relying on it" in briefing.message


def test_capture_only_session_does_not_consume_a_completed_result(tmp_path):
    """Leave prepared work unread when a tool call auto-starts capture."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _completed(store, "Still waiting for explicit pull.", "2026-08-16T12:00:00+00:00")
    manager = SessionManager(store, {}, [], tmp_path / "sessions", workspace_root=tmp_path)

    manager.log_tool_call("jeff", "workspace_files", {}, "{}", 1)
    greeting = manager.start_session("jeff")

    assert "Still waiting for explicit pull" in greeting


def test_malformed_task_scope_is_ignored(tmp_path):
    """Skip malformed background work without breaking deterministic selection."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    store.write_entry(
        "background_task",
        json.dumps({"pending_investigation": True, "scope": "not a mapping"}),
        "system",
        metadata={"investigation_status": "pending"},
    )

    updates = select_session_updates(store.read_entries(viewer="jeff"), "jeff", None)

    assert updates == []


def test_equal_timestamp_cursor_uses_entry_id_without_loss(tmp_path):
    """Use the entry-id frontier to drain equal-time results over a pull boundary."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    expected = {
        _completed(store, f"equal result {index}", "2026-08-16T12:00:00+00:00")[1]
        for index in range(5)
    }

    first = select_session_update_batch(store.read_entries(viewer="jeff"), "jeff", None, limit=3)
    second = select_session_update_batch(
        store.read_entries(viewer="jeff"), "jeff", first.next_cursor, limit=3,
    )

    assert {update.entry_id for update in first.updates + second.updates} == expected
