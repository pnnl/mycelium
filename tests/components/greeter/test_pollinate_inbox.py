"""Test contract: prepared Pollinate inbox items are cheap and exactly surfaced.

How: enqueue immutable JSONL items, prefetch without mutation, and start a real
session whose assistant-turn receipt makes only the shown recipient item read.
Out of scope: recipient inference and non-session-start conversational pulls.
"""

from __future__ import annotations

import json

import pytest

from opal.networking.inbox import InboxItem, InboxStore
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager, _combine_prepared_updates
from opal.session_updates import INVESTIGATION_RESULT, SessionUpdate
from tests.components.greeter.thread_version_support import publish_thread_version


pytestmark = pytest.mark.gate


def test_prefetch_does_not_consume_and_enqueue_is_idempotent(tmp_path):
    """Read the same item repeatedly while a replayed enqueue remains a no-op."""
    inbox = InboxStore(tmp_path, tmp_path / "sessions")
    item = _item("jeff", "thread-version-entry")

    assert inbox.enqueue(item) is True
    assert inbox.enqueue(item) is False
    assert inbox.unread("jeff") == (item,)
    assert inbox.unread("jeff") == (item,)


def test_session_start_renders_precomputed_message_and_records_surface(tmp_path):
    """Return one prepared message, whose stored form carries no priority, and make its unified-log receipt
    suppress replay."""
    sessions_dir = tmp_path / "sessions"
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    inbox = InboxStore(tmp_path, sessions_dir)
    item = _item("jeff", _version(store))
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

    assert "priority" not in item.to_dict()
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
        _version(store),
        alternative_summary="Also available: membrane stress and citrate overflow.",
        alternative_ids=(_version(store, "thread-stress"), _version(store, "thread-citrate")),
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
    evidence = tuple(store.write_entry("finding", text, "lummy") for text in ("First finding.", "Second finding."))
    item = _item("jeff", _version(store), evidence_ids=evidence)
    inbox.enqueue(item)

    assert inbox.surfaced_evidence_entry_ids("jeff") == set()

    SessionManager(
        store, {}, [], sessions_dir, workspace_root=tmp_path,
    ).start_session("jeff")

    assert inbox.surfaced_evidence_entry_ids("jeff") == set(evidence)


def test_session_start_renders_only_the_highest_utility_item(tmp_path):
    """Enqueue three items and open a session. The highest-utility item is shown
    in full; the other two are neither mentioned nor marked, so both stay unread."""
    sessions_dir = tmp_path / "sessions"
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    inbox = InboxStore(tmp_path, sessions_dir)
    primary = _item("jeff", _version(store), message="Primary finding. Take the primary action.", utility=0.95)
    second = _item("jeff", _version(store, "thread-two"), thread_id="thread-two",
                   message="Second finding. Full secondary detail.", utility=0.8)
    third = _item("jeff", _version(store, "thread-three"), thread_id="thread-three",
                  message="Third finding. More full detail.", utility=0.7)
    for item in (third, primary, second):
        inbox.enqueue(item)

    greeting = SessionManager(
        store, {}, [], sessions_dir, workspace_root=tmp_path,
    ).start_session("jeff")

    assert greeting == "Welcome back. Primary finding. Take the primary action."
    assert inbox.unread("jeff") == (second, third)


def test_investigation_primary_is_followed_by_the_whole_inbox_message():
    """Render two investigation updates and one inbox item with an alternative
    summary. The first update comes first in full, the inbox message follows it
    whole, and "Other potentially relevant updates" comes last, holding the
    second update cut to its first sentence and the item's alternative summary."""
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
        "jeff", "thread-version-entry", message="Inbox mechanism update. Run the detailed follow-up experiment.",
        alternative_summary="Also available: citrate overflow.",
    )

    greeting = _combine_prepared_updates("jeff", updates, inbox_item)
    primary = greeting.index("Primary investigation conclusion. Take the primary action.")
    message = greeting.index("Inbox mechanism update. Run the detailed follow-up experiment.")
    other = greeting.index("Other potentially relevant updates:")

    assert primary < message < other
    assert "Second investigation conclusion." in greeting[other:]
    assert "Also available: citrate overflow." in greeting[other:]
    assert "Full secondary evidence" not in greeting


def test_one_users_surface_does_not_consume_another_users_item(tmp_path):
    """Keep Lummy's independently addressed envelope unread after Jeff starts."""
    sessions_dir = tmp_path / "sessions"
    inbox = InboxStore(tmp_path, sessions_dir)
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    version = _version(store)
    jeff_item = _item("jeff", version)
    lummy_item = _item("lummy", version)
    inbox.enqueue(jeff_item)
    inbox.enqueue(lummy_item)
    SessionManager(store, {}, [], sessions_dir, workspace_root=tmp_path).start_session("jeff")

    assert inbox.unread("jeff") == ()
    assert inbox.unread("lummy") == (lummy_item,)


def _version(store: KnowledgeStore, thread_id: str = "thread-membrane") -> str:
    """The entry ID of a newly published version of the thread, for a row the session-start pull will read."""
    entry_id, _ = publish_thread_version(store, thread_id)
    return entry_id


def _item(
    user_id: str,
    source_entry_id: str,
    *,
    thread_id: str = "thread-membrane",
    message: str | None = None,
    utility: float = 0.9,
    alternative_summary: str = "",
    evidence_ids: tuple[str, ...] = (),
    alternative_ids: tuple[str, ...] = (),
) -> InboxItem:
    return InboxItem.create(
        workspace_id="synthetic",
        recipient_user_id=user_id,
        thread_id=thread_id,
        source_entry_id=source_entry_id,
        material_version="thread-membrane:v1",
        message=message or f"A prepared message for {user_id}.",
        reason="This connection advances the active mechanism question.",
        target_advanced="Resolve membrane damage.",
        evidence_entry_ids=evidence_ids or (source_entry_id,),
        alternative_entry_ids=alternative_ids,
        utility=utility,
        alternative_summary=alternative_summary,
    )
