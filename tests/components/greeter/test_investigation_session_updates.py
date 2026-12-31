"""Test contract: session updates deterministically surface background investigations.

How: build real Knowledge Store tasks and findings, then exercise selection,
cursor recovery, bounded pulls, status rendering, and review warnings.
Out of scope: Pollinate delivery, which is owned by the recipient inbox tests.
"""

from __future__ import annotations

import json

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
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
    source: str = "explicit",
) -> tuple[str, str]:
    task_id = _task(store, consumer=consumer, source=source)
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
    """Render only the actual queued, running, or failed state. The greeting states none of the other
    states, including completion, and ends with the question still open, so no result claim follows it."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _task(store, status=status, source="inferred")

    updates = select_session_updates(store.read_entries(viewer="jeff"), "jeff", None)
    briefing = render_session_briefing("jeff", updates)

    assert updates[0].kind == ACTIVE_INVESTIGATION
    phrases = {"pending": "queued", "executing": "still running", "failed": "did not complete",
               "completed": "is complete"}
    stated = [state for state, phrase in phrases.items() if phrase in briefing.message]
    assert stated == [status]
    assert briefing.message.endswith("test the redox mechanism")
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
    """Drain a five-result backlog as exactly the first three then the last two, each shown once. The first
    session's log keeps the time and entry ID of result 2, the last one shown, for the next process."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    finding_ids = []
    for hour in range(5):
        _, finding_id = _completed(
            store,
            f"result {hour}",
            f"2026-08-16T{hour:02d}:00:00+00:00",
        )
        finding_ids.append(finding_id)
    sessions_dir = tmp_path / "sessions"

    first = SessionManager(store, {}, [], sessions_dir, workspace_root=tmp_path).start_session("jeff")
    log, = (sessions_dir / "jeff").glob("*.jsonl")
    events = [json.loads(line) for line in log.read_text().splitlines()]
    cursor, = [event["cursor"] for event in events if event["event"] == "delivery_pull"]
    second = SessionManager(store, {}, [], sessions_dir, workspace_root=tmp_path).start_session("jeff")
    third = SessionManager(store, {}, [], sessions_dir, workspace_root=tmp_path).start_session("jeff")

    assert [first.count(f"result {index}") for index in range(5)] == [1, 1, 1, 0, 0]
    assert cursor[INVESTIGATION_RESULT] == {
        "available_at": "2026-08-16T02:00:00+00:00", "entry_id": finding_ids[2],
    }
    assert [second.count(f"result {index}") for index in range(5)] == [0, 0, 0, 1, 1]
    assert third == "Welcome back. Nothing new is ready for you."


@pytest.mark.parametrize("source", ("explicit", "inferred"))
def test_pending_review_result_is_visible_with_a_warning(tmp_path, source):
    """Show a provisional finding together with its warning, whether Jeff asked for the work or a session
    review started it."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _completed(
        store,
        "A provisional GND1 mechanism.",
        "2026-08-16T12:00:00+00:00",
        pending_review=True,
        source=source,
    )

    updates = select_session_updates(store.read_entries(viewer="jeff"), "jeff", None)
    briefing = render_session_briefing("jeff", updates)

    assert updates[0].pending_review is True
    assert "A provisional GND1 mechanism." in briefing.message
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
    """Drain five equal-time results in entry-ID order as three then two, with none repeated. The first pull's
    cursor names the third entry ID, because the shared time alone cannot mark the boundary."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    expected = sorted(
        _completed(store, f"equal result {index}", "2026-08-16T12:00:00+00:00")[1]
        for index in range(5)
    )

    first = select_session_update_batch(store.read_entries(viewer="jeff"), "jeff", None, limit=3)
    second = select_session_update_batch(
        store.read_entries(viewer="jeff"), "jeff", first.next_cursor, limit=3,
    )

    assert [update.entry_id for update in first.updates] == expected[:3]
    assert first.next_cursor[INVESTIGATION_RESULT] == {
        "available_at": "2026-08-16T12:00:00+00:00", "entry_id": expected[2],
    }
    assert [update.entry_id for update in second.updates] == expected[3:]
