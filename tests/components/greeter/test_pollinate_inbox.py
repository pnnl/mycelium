"""Test contract: prepared Pollinate inbox items are cheap and exactly surfaced.

How: enqueue immutable JSONL items, prefetch without mutation, and start a real
session whose assistant-turn receipt makes only the shown recipient item read.
Out of scope: recipient inference and non-session-start conversational pulls.
"""

from __future__ import annotations

import json

import pytest

from opal.inbox import InboxItem, InboxStore
from opal.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager, _combine_prepared_updates
from opal.session_updates import INVESTIGATION_RESULT, SessionUpdate


pytestmark = pytest.mark.gate


def test_prefetch_does_not_consume_and_enqueue_is_idempotent(tmp_path):
    """Read the same item repeatedly while a replayed enqueue remains a no-op."""
    inbox = InboxStore(tmp_path, tmp_path / "sessions")
    item = _item("jeff")

    assert inbox.enqueue(item) is True
    assert inbox.enqueue(item) is False
    assert inbox.unread("jeff") == (item,)
    assert inbox.unread("jeff") == (item,)


def test_session_start_renders_precomputed_message_and_records_surface(tmp_path):
    """Return one prepared message and make its unified-log receipt suppress replay."""
    sessions_dir = tmp_path / "sessions"
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    inbox = InboxStore(tmp_path, sessions_dir)
    item = _item("jeff")
    inbox.enqueue(item)
    manager = SessionManager(
        store,
        {},
        [],
        sessions_dir,
        workspace_root=tmp_path,
    )

    greeting = manager.start_session("jeff")
    session_file = next((sessions_dir / "jeff").glob("*.jsonl"))
    events = [json.loads(line) for line in session_file.read_text().splitlines()]

    assert item.message in greeting
    assert inbox.unread("jeff") == ()
    assert events[1]["surfaced_delivery_ids"] == [item.delivery_id]


def test_session_start_renders_precomputed_alternatives_without_inference(tmp_path):
    """Include the policy's compact alternative line in the deterministic greeting."""
    sessions_dir = tmp_path / "sessions"
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    inbox = InboxStore(tmp_path, sessions_dir)
    item = _item(
        "jeff",
        alternative_summary="Also available: membrane stress and citrate overflow.",
    )
    inbox.enqueue(item)

    greeting = SessionManager(
        store, {}, [], sessions_dir, workspace_root=tmp_path,
    ).start_session("jeff")

    assert item.message in greeting
    assert "Also available: membrane stress and citrate overflow." in greeting


def test_only_actually_surfaced_items_contribute_to_prior_awareness(tmp_path):
    """Record evidence awareness after display, never from an unread prefetch."""
    sessions_dir = tmp_path / "sessions"
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    inbox = InboxStore(tmp_path, sessions_dir)
    item = _item("jeff")
    inbox.enqueue(item)

    assert inbox.surfaced_evidence_entry_ids("jeff") == set()

    SessionManager(
        store, {}, [], sessions_dir, workspace_root=tmp_path,
    ).start_session("jeff")

    assert inbox.surfaced_evidence_entry_ids("jeff") == {
        "evidence-a", "evidence-b",
    }


def test_session_start_renders_one_primary_and_compact_secondary_mentions(tmp_path):
    """Show the highest-utility item in full and mention the remaining items once."""
    sessions_dir = tmp_path / "sessions"
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    inbox = InboxStore(tmp_path, sessions_dir)
    primary = _item("jeff", message="Primary finding. Take the primary action.", utility=0.95)
    second = _item("jeff", thread_id="thread-two", message="Second finding. Full secondary detail.", utility=0.8)
    third = _item("jeff", thread_id="thread-three", message="Third finding. More full detail.", utility=0.7)
    for item in (third, primary, second):
        inbox.enqueue(item)

    greeting = SessionManager(
        store, {}, [], sessions_dir, workspace_root=tmp_path,
    ).start_session("jeff")

    assert "Primary finding. Take the primary action." in greeting
    assert "Other potentially relevant updates: Second finding.; Third finding." in greeting
    assert "Full secondary detail" not in greeting
    assert "More full detail" not in greeting
    assert inbox.unread("jeff") == ()


def test_investigation_primary_keeps_every_secondary_update_compact():
    """Keep the investigation primary while reducing every alternative to one sentence."""
    updates = [
        SessionUpdate(
            INVESTIGATION_RESULT, "finding-1", "2026-08-24T10:00:00+00:00",
            "system", "Primary investigation conclusion. Take the primary action.",
        ),
        SessionUpdate(
            INVESTIGATION_RESULT, "finding-2", "2026-08-24T11:00:00+00:00",
            "system", "Second investigation conclusion. Full secondary evidence must stay compact.",
        ),
    ]
    inbox_item = _item(
        "jeff", message="Inbox mechanism update. Run the detailed follow-up experiment.",
    )

    greeting = _combine_prepared_updates("jeff", updates, (inbox_item,))

    assert "Primary investigation conclusion. Take the primary action." in greeting
    assert "Other potentially relevant updates:" in greeting
    assert "Second investigation conclusion." in greeting
    assert "Full secondary evidence" not in greeting
    assert "Inbox mechanism update." in greeting
    assert "Run the detailed follow-up experiment" not in greeting


def test_one_users_surface_does_not_consume_another_users_item(tmp_path):
    """Keep Lummy's independently addressed envelope unread after Jeff starts."""
    sessions_dir = tmp_path / "sessions"
    inbox = InboxStore(tmp_path, sessions_dir)
    jeff_item = _item("jeff")
    lummy_item = _item("lummy")
    inbox.enqueue(jeff_item)
    inbox.enqueue(lummy_item)
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    SessionManager(store, {}, [], sessions_dir, workspace_root=tmp_path).start_session("jeff")

    assert inbox.unread("jeff") == ()
    assert inbox.unread("lummy") == (lummy_item,)


def test_every_prepared_item_uses_the_session_start_delivery_channel(tmp_path):
    """Expose every accepted inbox item at session start with no write-only priority."""
    sessions_dir = tmp_path / "sessions"
    inbox = InboxStore(tmp_path, sessions_dir)
    item = _item("jeff")
    inbox.enqueue(item)
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))

    greeting = SessionManager(
        store,
        {},
        [],
        sessions_dir,
        workspace_root=tmp_path,
    ).start_session("jeff")

    assert "priority" not in item.to_dict()
    assert item.message in greeting
    assert inbox.unread("jeff") == ()


def _item(
    user_id: str,
    *,
    thread_id: str = "thread-membrane",
    message: str | None = None,
    utility: float = 0.9,
    alternative_summary: str = "",
) -> InboxItem:
    return InboxItem.create(
        workspace_id="synthetic",
        recipient_user_id=user_id,
        thread_id=thread_id,
        source_entry_id="source-thread-entry",
        material_version="thread-membrane:v1",
        message=message or f"A prepared message for {user_id}.",
        reason="This connection advances the active mechanism question.",
        target_advanced="Resolve membrane damage.",
        evidence_entry_ids=("evidence-a", "evidence-b"),
        utility=utility,
        alternative_summary=alternative_summary,
    )
