"""Test contract: a pull shows one prepared inbox message in full, marks only that one as shown, and passes over a message whose thread has since been contradicted, refined or resolved. A session pulls at the first user turn of each sitting. That is its start when it was opened with session_start, its first user turn recorded without an event_id when it was auto-started, and in any session a user turn recorded without an event_id six hours or more after the session's last pull or previous such turn.

How: publish real thread versions through Pollinate's publication, enqueue
real inbox rows naming them, write real investigation records where a test
needs them, open a session through SessionManager, explicitly or by a tool
call or turn, and read the greeting or the turn's return, the assistant turn's
surfaced_delivery_ids and the delivery_pull events from the unified log; the
session_record_turn adapter is called directly for its result shape; the walk
over many unread rows and the order at equal utility are read from
current_inbox_item directly; the six-hour rule runs on a clock the test moves,
passed to SessionManager, and every time in the session log is read against it.
Out of scope: how routing writes the rows, and reading the last user turn's
time back after a restart, which the session does not do.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from opal.networking.inbox import InboxItem, InboxStore, step_identity
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.mcp_registration import _session_record_turn
from opal.session_integration import SessionManager
from opal.session_updates import INVESTIGATION_RESULT
from opal.networking.signal_stage import STEP_UTILITY, _step_row, current_inbox_item
from tests.components.greeter.thread_version_support import publish_thread_version


pytestmark = pytest.mark.gate


# The greeting the code before one-message pulls gave for one unread item
# carrying an alternative summary and no investigation update. It was captured
# by running that code's pull on GOLDEN_ITEM_FIELDS.
GOLDEN_GREETING = (
    "Welcome back. Lummy's lipidomics shows saturated phosphatidylcholine rising "
    "at 48 hours. That bears on the membrane-damage question your proteomics is "
    "testing. Other potentially relevant updates: Also available: citrate "
    "overflow at the 60 percent oxygen setpoint."
)
GOLDEN_DELIVERY_ID = "15cd607c-3d9f-51c2-be2a-3c032d354147"
GOLDEN_ITEM_FIELDS = {
    "thread_id": "thread-membrane",
    "material_version": "thread-membrane:v1",
    "message": (
        "Lummy's lipidomics shows saturated phosphatidylcholine rising at 48 hours. "
        "That bears on the membrane-damage question your proteomics is testing."
    ),
    "reason": "It advances the membrane question.",
    "target_advanced": "Resolve membrane damage.",
    "utility": 0.9,
    "alternative_summary": "Also available: citrate overflow at the 60 percent oxygen setpoint.",
}


def _item(**fields) -> InboxItem:
    return InboxItem.create(workspace_id="synthetic", recipient_user_id="jeff", **fields)


def _news_item(store: KnowledgeStore, thread_id: str, message: str, utility: float,
               source_entry_id: str | None = None) -> InboxItem:
    """A news row as routing writes one, naming `source_entry_id` or else a newly published first version."""
    if source_entry_id is None:
        source_entry_id, _ = publish_thread_version(store, thread_id)
    return _item(
        thread_id=thread_id,
        source_entry_id=source_entry_id,
        material_version=f"{thread_id}:v1",
        message=message,
        reason="It bounds the work this person owns.",
        target_advanced="redox",
        evidence_entry_ids=tuple(store.get_entry(source_entry_id).derived_from),
        utility=utility,
    )


def _workspace(tmp_path) -> tuple[KnowledgeStore, InboxStore, SessionManager]:
    sessions_dir = tmp_path / "sessions"
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    inbox = InboxStore(tmp_path, sessions_dir)
    manager = SessionManager(store, {}, [], sessions_dir, workspace_root=tmp_path)
    return store, inbox, manager


def _surfaced_ids(tmp_path, user_id: str) -> list[str]:
    """Every delivery ID the user's assistant turns recorded as shown, in log order."""
    surfaced = []
    for session_path in sorted((tmp_path / "sessions" / user_id).glob("*.jsonl")):
        for line in session_path.read_text().splitlines():
            event = json.loads(line)
            if event.get("event") == "turn" and event.get("role") == "assistant":
                surfaced.extend(event.get("surfaced_delivery_ids") or [])
    return surfaced


def _session_events(tmp_path, user_id: str) -> list[dict]:
    """The events of the user's one session log, in order."""
    [session_path] = (tmp_path / "sessions" / user_id).glob("*.jsonl")
    return [json.loads(line) for line in session_path.read_text().splitlines()]


def _event_kinds(tmp_path, user_id: str) -> list[str]:
    return [event["event"] for event in _session_events(tmp_path, user_id)]


def _completed_investigation(store: KnowledgeStore, finding: str,
                             completed_at: str = "2026-08-16T12:00:00+00:00") -> None:
    task_id = store.write_entry(
        "background_task",
        json.dumps({
            "pending_investigation": True,
            "scope": {
                "description": "test the redox mechanism",
                "consumer": "jeff",
                "benefit": "resolve the mechanism",
                "required_data": [],
                "estimated_cost": "light",
                "source": "explicit",
            },
        }),
        "system",
    )
    finding_id = store.write_entry("finding", finding, "jeff", derived_from=[task_id])
    store.update_entry_metadata_fields(task_id, {
        "investigation_status": "completed",
        "completed_at": completed_at,
        "investigation_finding_id": finding_id,
    })


# ---------------------------------------------------------------------------
# One message in full
# ---------------------------------------------------------------------------

def test_three_unread_items_show_one_in_full_and_surface_only_it(tmp_path):
    """Enqueue three unread items for Jeff and open his session. The greeting
    must contain the whole two-sentence message of the highest-utility item,
    no sentence of the other two, and the assistant turn must name only that
    item's delivery ID, so the other two stay unread for the next pull."""
    store, inbox, manager = _workspace(tmp_path)
    shown = _news_item(store, "thread-setpoint",
                       "Formate appears above 40 percent oxygen. Test that setpoint first.", 0.9)
    second = _news_item(store, "thread-replicates",
                        "The replicates agree within five percent. Carbon balance closes.", 0.8)
    third = _news_item(store, "thread-offgas", "One off-gas sample is missing. It reruns on Thursday.", 0.7)
    for item in (third, shown, second):
        inbox.enqueue(item)

    greeting = manager.start_session("jeff")

    assert shown.message in greeting
    assert "replicates" not in greeting and "Carbon balance" not in greeting
    assert "off-gas" not in greeting and "Thursday" not in greeting
    assert _surfaced_ids(tmp_path, "jeff") == [shown.delivery_id]
    assert inbox.unread("jeff", limit=3) == (second, third)


# ---------------------------------------------------------------------------
# Investigation briefing and message together
# ---------------------------------------------------------------------------

def test_investigation_update_and_inbox_message_are_both_rendered_in_full(tmp_path):
    """Write a completed investigation for Jeff and enqueue one inbox item whose
    message has two sentences, then open his session. The greeting must carry
    the investigation's finding and the inbox message whole, not cut to its
    first sentence, and the assistant turn must name the item's delivery ID."""
    store, inbox, manager = _workspace(tmp_path)
    _completed_investigation(store, "GND1 rises after zwf deletion.")
    item = _news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9)
    inbox.enqueue(item)

    greeting = manager.start_session("jeff")

    assert "GND1 rises after zwf deletion." in greeting
    assert item.message in greeting
    assert _surfaced_ids(tmp_path, "jeff") == [item.delivery_id]


# ---------------------------------------------------------------------------
# Rows written before a pull showed one message
# ---------------------------------------------------------------------------

def test_a_row_written_with_a_secondary_summary_still_loads(tmp_path):
    """Write by hand one inbox row in the format used before the compact
    one-sentence mention was removed, carrying a secondary_summary key. It must
    still load as unread with its delivery ID and message intact, carry no
    secondary_summary once loaded, and be shown in full at the next pull."""
    store, inbox, manager = _workspace(tmp_path)
    row = _news_item(store, "thread-membrane",
                     "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9).to_dict()
    row["secondary_summary"] = "Saturated lipids rise at 48 hours."
    inbox._user_path("jeff").write_text(json.dumps(row, sort_keys=True) + "\n")

    (loaded,) = inbox.unread("jeff")
    greeting = manager.start_session("jeff")

    assert (loaded.delivery_id, loaded.message) == (row["delivery_id"], row["message"])
    assert "secondary_summary" not in loaded.to_dict()
    assert loaded.message in greeting


# ---------------------------------------------------------------------------
# Explicit start is unchanged
# ---------------------------------------------------------------------------

def test_one_unread_item_and_no_investigation_matches_the_golden_greeting(tmp_path):
    """Publish one version of the membrane thread, enqueue the one item
    described by GOLDEN_ITEM_FIELDS naming that version, with no investigation
    in the store, and open Jeff's session. The greeting must equal
    GOLDEN_GREETING, captured from the code before a pull was limited to one
    message, and the assistant turn must name GOLDEN_DELIVERY_ID alone."""
    store, inbox, manager = _workspace(tmp_path)
    version_entry_id, _ = publish_thread_version(store, "thread-membrane")
    alternative, _ = publish_thread_version(store, "thread-citrate")
    inbox.enqueue(_item(**GOLDEN_ITEM_FIELDS, source_entry_id=version_entry_id,
                        evidence_entry_ids=tuple(store.get_entry(version_entry_id).derived_from),
                        alternative_entry_ids=(alternative,)))

    greeting = manager.start_session("jeff")

    assert greeting == GOLDEN_GREETING
    assert _surfaced_ids(tmp_path, "jeff") == [GOLDEN_DELIVERY_ID]


# ---------------------------------------------------------------------------
# Withhold what the thread has moved past
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("change_type", ["contradiction", "refinement", "resolution"])
def test_a_message_whose_thread_later_changed_this_way_is_withheld(tmp_path, change_type):
    """Enqueue Jeff a 0.9 message on the setpoint thread's first version and a
    0.5 message on another thread, then publish a later setpoint version whose
    change type is the parametrized contradiction, refinement or resolution, and
    open his session. The pull must show the 0.5 message and surface only it,
    and neither sentence of the 0.9 message may appear in the greeting. That
    message must stay unread."""
    store, inbox, manager = _workspace(tmp_path)
    first_version, first_material = publish_thread_version(store, "thread-setpoint")
    moved_past = _news_item(store, "thread-setpoint", "Formate appears above 40 percent oxygen. Test it first.", 0.9,
                            source_entry_id=first_version)
    eligible = _news_item(store, "thread-replicates", "The replicates agree within five percent.", 0.5)
    inbox.enqueue(moved_past)
    inbox.enqueue(eligible)
    publish_thread_version(store, "thread-setpoint", change_type, previous=first_material)

    greeting = manager.start_session("jeff")

    assert eligible.message in greeting
    assert "Formate" not in greeting and "Test it first" not in greeting
    assert _surfaced_ids(tmp_path, "jeff") == [eligible.delivery_id]
    assert inbox.unread("jeff") == (moved_past,)


def test_a_message_is_shown_after_a_later_support_version(tmp_path):
    """Enqueue Jeff one message on the setpoint thread's first version, publish
    a later version of that thread whose change type is support, and open his
    session. Support leaves what the message says true, so the greeting must
    carry the message and the assistant turn must surface it."""
    store, inbox, manager = _workspace(tmp_path)
    first_version, first_material = publish_thread_version(store, "thread-setpoint")
    item = _news_item(store, "thread-setpoint", "Formate appears above 40 percent oxygen. Test it first.", 0.9,
                      source_entry_id=first_version)
    inbox.enqueue(item)
    publish_thread_version(store, "thread-setpoint", "support", previous=first_material)

    greeting = manager.start_session("jeff")

    assert item.message in greeting
    assert _surfaced_ids(tmp_path, "jeff") == [item.delivery_id]


def test_seventy_withheld_messages_ahead_do_not_hide_the_eligible_one(tmp_path):
    """Enqueue Jeff seventy 0.9 messages on the setpoint thread's first version,
    publish a later contradiction version of that thread, and enqueue one 0.1
    message naming the contradiction version itself. All seventy rank ahead of
    the one and are withheld, so current_inbox_item must return the 0.1 message:
    the walk covers every unread item, not a window the withheld ones fill."""
    store, inbox, _ = _workspace(tmp_path)
    first_version, first_material = publish_thread_version(store, "thread-setpoint")
    for index in range(70):
        inbox.enqueue(_item(
            thread_id="thread-setpoint", source_entry_id=first_version, material_version=f"setpoint:{index}",
            message=f"Withheld message {index}.", reason="", target_advanced="redox",
            evidence_entry_ids=(), utility=0.9))
    contradiction_version, _ = publish_thread_version(store, "thread-setpoint", "contradiction",
                                                      previous=first_material)
    eligible = _news_item(store, "thread-setpoint", "The setpoint result did not replicate.", 0.1,
                          source_entry_id=contradiction_version)
    inbox.enqueue(eligible)

    assert current_inbox_item(store, inbox, "jeff") == eligible


def test_a_step_whose_thread_later_changed_is_withheld(tmp_path):
    """Restore Jeff's historical step on the first version, then publish a later contradiction version of that
    thread. A step row names its thread version as its source, so it is
    withheld like news and current_inbox_item must return nothing."""
    store, inbox, _ = _workspace(tmp_path)
    first_version, first_material = publish_thread_version(store, "thread-setpoint")
    step = {"thread_id": "thread-setpoint", "actor": "jeff", "step": "Rerun the 40 percent setpoint.",
            "reason": "Jeff runs the bioreactors.", "record_ids": [], "result_for": None,
            "thread_entry_id": first_version}
    inbox.enqueue(_step_row(store, step, journal_entry_id="journal-1", workspace_id="synthetic"))
    publish_thread_version(store, "thread-setpoint", "contradiction", previous=first_material)

    assert len(inbox.unread("jeff")) == 1
    assert current_inbox_item(store, inbox, "jeff") is None


def _unvouched_item(store: KnowledgeStore, flaw: str) -> InboxItem:
    """A 0.9 setpoint message the walk cannot vouch for. With `source_is_a_finding` it names a finding instead
    of a thread version; with `later_version_lacks_change_type` it names the first version, and a later version,
    written by hand as no production writer would, carries no change_type."""
    first_version, _ = publish_thread_version(store, "thread-setpoint")
    source = first_version
    if flaw == "source_is_a_finding":
        source = store.write_entry("finding", "Formate appears above 40 percent oxygen.", "lummy")
    else:
        store.write_entry("thread", "The setpoint thread changed.", "system",
                          metadata={"thread_id": "thread-setpoint", "thread_state": {"thread_id": "thread-setpoint"}})
    return _news_item(store, "thread-setpoint", "Formate appears above 40 percent oxygen.", 0.9,
                      source_entry_id=source)


@pytest.mark.parametrize("flaw", ["source_is_a_finding", "later_version_lacks_change_type"])
def test_a_message_the_walk_cannot_vouch_for_is_skipped_and_logged(tmp_path, caplog, flaw):
    """Enqueue Jeff a 0.9 setpoint message the walk cannot vouch for, built by _unvouched_item for the
    parametrized flaw, and a 0.5 message on another thread. current_inbox_item must skip the first as withheld,
    return the second, and log an error naming the skipped row's delivery ID, its source_entry_id and its
    thread, so one bad row neither stops the pull nor is shown as current."""
    store, inbox, _ = _workspace(tmp_path)
    unvouched = _unvouched_item(store, flaw)
    eligible = _news_item(store, "thread-replicates", "The replicates agree within five percent.", 0.5)
    inbox.enqueue(unvouched)
    inbox.enqueue(eligible)

    with caplog.at_level(logging.ERROR, logger="opal.networking.signal_stage"):
        chosen = current_inbox_item(store, inbox, "jeff")

    assert chosen == eligible
    [record] = caplog.records
    assert record.levelno == logging.ERROR
    assert all(name in record.getMessage()
               for name in (unvouched.delivery_id, unvouched.source_entry_id, "thread-setpoint"))


@pytest.mark.parametrize("retire", ["stale", "revoked"])
def test_a_later_contradiction_that_was_retired_does_not_withhold(tmp_path, retire):
    """Enqueue Jeff one message on the setpoint thread's first version, publish a later contradiction version,
    then mark that version stale or revoked, as the parametrized case says. A retired version is no longer part
    of the thread, so current_inbox_item must return the message."""
    store, inbox, _ = _workspace(tmp_path)
    first_version, first_material = publish_thread_version(store, "thread-setpoint")
    item = _news_item(store, "thread-setpoint", "Formate appears above 40 percent oxygen.", 0.9,
                      source_entry_id=first_version)
    inbox.enqueue(item)
    contradiction, _ = publish_thread_version(store, "thread-setpoint", "contradiction", previous=first_material)
    if retire == "stale":
        store.flag_stale(contradiction, "The repeat series used the wrong strain.", first_version)
    else:
        store.update_entry_metadata(contradiction, "revoked", True)

    assert current_inbox_item(store, inbox, "jeff") == item


# ---------------------------------------------------------------------------
# A step does not win a tie
# ---------------------------------------------------------------------------

def test_at_equal_utility_the_earlier_prepared_row_is_returned_step_or_news(tmp_path):
    """Give Jeff a news row and a step row on the same thread version, both at
    the step utility of 1.0, first with the news row prepared earlier and then,
    in a second inbox, with the step row prepared earlier. current_inbox_item
    must return the earlier row each time: no field marks a row as a step, so
    the tie keeps the inbox order of utility, then preparation time."""
    store, _, _ = _workspace(tmp_path)
    version, _ = publish_thread_version(store, "thread-setpoint")
    news = _news_item(store, "thread-setpoint", "Formate appears above 40 percent oxygen.", STEP_UTILITY,
                      source_entry_id=version)
    step = _item(thread_id="thread-setpoint", source_entry_id=version, material_version="thread-setpoint:v1",
                 message="Rerun the 40 percent setpoint.", reason="", target_advanced="redox",
                 evidence_entry_ids=(), utility=STEP_UTILITY, identity=step_identity("journal-1"))
    earlier, later = "2026-08-16T09:00:00+00:00", "2026-08-16T10:00:00+00:00"
    news_first, step_first = InboxStore(tmp_path / "news-first"), InboxStore(tmp_path / "step-first")
    for inbox, (news_at, step_at) in ((news_first, (earlier, later)), (step_first, (later, earlier))):
        inbox.enqueue(replace(news, prepared_at=news_at))
        inbox.enqueue(replace(step, prepared_at=step_at))

    assert current_inbox_item(store, news_first, "jeff").message == news.message
    assert current_inbox_item(store, step_first, "jeff").message == step.message


# ---------------------------------------------------------------------------
# An auto-started session pulls at its first user turn
# ---------------------------------------------------------------------------

def _auto_start(manager: SessionManager, opened_by: str) -> None:
    """Open Jeff's session the way the parametrized case names, without session_start, unless it opens by the
    user turn the test records next."""
    if opened_by == "tool_call":
        manager.log_tool_call("jeff", "workspace_files", {"op": "list"}, "[]", 3)
    elif opened_by == "assistant_turn":
        manager.record_assistant_turn("jeff", "The workspace holds two growth curves.")


@pytest.mark.parametrize("opened_by", ["user_turn", "tool_call", "assistant_turn"])
def test_the_first_user_turn_of_an_auto_started_session_pulls_and_the_second_does_not(tmp_path, opened_by):
    """Enqueue one message for Jeff and open his session without session_start: by the user turn itself, by a
    tool call, or by an assistant turn, as the parametrized case says. His first recorded user turn must return
    the whole message, surface its delivery ID and write one delivery_pull event after the turn; his second
    user turn must return "" and write no second pull."""
    store, inbox, manager = _workspace(tmp_path)
    item = _news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9)
    inbox.enqueue(item)
    _auto_start(manager, opened_by)

    first = manager.record_user_turn("jeff", "Which growth curves are in?")
    second = manager.record_user_turn("jeff", "Then start with glucose.")

    assert item.message in first and second == ""
    assert _surfaced_ids(tmp_path, "jeff") == [item.delivery_id]
    assert _event_kinds(tmp_path, "jeff").count("delivery_pull") == 1
    assert inbox.unread("jeff") == ()


def test_a_host_turn_does_not_pull(tmp_path):
    """Enqueue one message for Jeff and record two of his user turns through record_host_turn, each with an
    event_id, the first of which auto-starts his session. A host hook receives that result, so neither turn
    may pull: the log holds no delivery_pull and no assistant turn, and the message stays unread."""
    store, inbox, manager = _workspace(tmp_path)
    item = _news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9)
    inbox.enqueue(item)

    manager.record_host_turn("jeff", "user", "Which growth curves are in?", event_id="host-1")
    manager.record_host_turn("jeff", "user", "Then start with glucose.", event_id="host-2")

    assert _event_kinds(tmp_path, "jeff") == ["session_start", "turn", "turn"]
    assert inbox.unread("jeff") == (item,)


def test_a_session_opened_with_session_start_does_not_pull_again_at_its_first_user_turn(tmp_path):
    """Open Jeff's session with session_start while nothing is prepared, then enqueue one message and record
    his first user turn. The session already pulled at its start, so the turn must return "", the log must
    hold the start's one delivery_pull, and the message must stay unread for his next pull."""
    store, inbox, manager = _workspace(tmp_path)
    manager.start_session("jeff")
    item = _news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9)
    inbox.enqueue(item)

    returned = manager.record_user_turn("jeff", "Which growth curves are in?")

    assert returned == ""
    assert _event_kinds(tmp_path, "jeff").count("delivery_pull") == 1
    assert inbox.unread("jeff") == (item,)


def test_a_turn_pull_shows_what_was_prepared_after_the_auto_start_and_advances_through_the_turn(tmp_path):
    """Auto-start Jeff's session with a tool call, then complete an investigation for him after that start,
    then record his first user turn. The turn's pull must show the finding, and its delivery_pull cursor for
    investigation results must stand at the turn's own timestamp with the entry-ID ceiling, so the pull counts
    as having seen everything up to the turn; a pull through the session's start would instead stop at the
    finding."""
    store, _, manager = _workspace(tmp_path)
    manager.log_tool_call("jeff", "workspace_files", {"op": "list"}, "[]", 3)
    _completed_investigation(store, "GND1 rises after zwf deletion.", datetime.now(timezone.utc).isoformat())

    returned = manager.record_user_turn("jeff", "Did the zwf investigation finish?")

    events = _session_events(tmp_path, "jeff")
    user_turn = next(event for event in events if event.get("role") == "user")
    [pull] = [event for event in events if event["event"] == "delivery_pull"]
    assert "GND1 rises after zwf deletion." in returned
    assert pull["cursor"][INVESTIGATION_RESULT] == {"available_at": user_turn["timestamp"], "entry_id": "\uffff"}


def _record_turn_through_the_adapter(manager: SessionManager, user_id: str, content: str) -> dict:
    """Call the session_record_turn adapter for one user turn, as the MCP wire does, and parse its result."""
    dependencies = SimpleNamespace(get_workspace=lambda workspace_id: SimpleNamespace(session_mgr=manager))
    arguments = {"workspace_id": "synthetic", "user_id": user_id, "role": "user", "content": content,
                 "tool_names": "", "conversation_id": "default", "event_id": ""}
    return json.loads(_session_record_turn(dependencies, arguments))


def test_session_record_turn_returns_prepared_updates_only_when_there_are_some(tmp_path):
    """Enqueue one message for Jeff and record his first two user turns through the session_record_turn
    adapter, which auto-starts his session; then do the same for Erin, for whom nothing is prepared. Jeff's
    first result must be {"recorded": true, "prepared_updates": <the greeting>} and every other result must be
    exactly {"recorded": true}, the shape the tool returned before it could pull."""
    store, inbox, manager = _workspace(tmp_path)
    item = _news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9)
    inbox.enqueue(item)

    jeff_first = _record_turn_through_the_adapter(manager, "jeff", "Which growth curves are in?")
    jeff_second = _record_turn_through_the_adapter(manager, "jeff", "Then start with glucose.")
    erin_first = _record_turn_through_the_adapter(manager, "erin", "Anything new?")

    assert jeff_first == {"recorded": True, "prepared_updates": "Welcome back. " + item.message}
    assert jeff_second == erin_first == {"recorded": True}


# ---------------------------------------------------------------------------
# A return after six hours is a new sitting
# ---------------------------------------------------------------------------

class _SteppedClock:
    """A clock that stands still until a test moves it, starting now in UTC unless told otherwise."""

    def __init__(self, start: datetime | None = None):
        self.at = start or datetime.now(timezone.utc)

    def now(self) -> datetime:
        return self.at

    def advance(self, gap: timedelta) -> None:
        self.at += gap


def _clocked_workspace(tmp_path, start: datetime | None = None
                       ) -> tuple[KnowledgeStore, InboxStore, SessionManager, _SteppedClock]:
    sessions_dir = tmp_path / "sessions"
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    clock = _SteppedClock(start)
    manager = SessionManager(store, {}, [], sessions_dir, workspace_root=tmp_path, clock=clock.now)
    return store, InboxStore(tmp_path, sessions_dir), manager, clock


@pytest.mark.parametrize("gap, pulls", [
    (timedelta(hours=6), True),
    (timedelta(hours=6) - timedelta(microseconds=1), False),
    (timedelta(hours=5), False),
])
def test_a_user_turn_six_hours_after_the_previous_one_pulls(tmp_path, gap, pulls):
    """Open Jeff's session with session_start while nothing is prepared and record one user turn; then enqueue
    one message and record his next user turn after the parametrized gap on the manager's clock. Exactly six
    hours or more starts a new sitting, so that turn must return the whole message, surface it and write a
    second delivery_pull; one microsecond short of six hours, or five hours, must return "", write no second
    pull and leave the message unread. The session was opened explicitly, so the rule holds beyond
    auto-started sessions."""
    store, inbox, manager, clock = _clocked_workspace(tmp_path)
    manager.start_session("jeff")
    manager.record_user_turn("jeff", "Which growth curves are in?")
    item = _news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9)
    inbox.enqueue(item)
    clock.advance(gap)

    returned = manager.record_user_turn("jeff", "Back again. Where were we?")

    if pulls:
        assert item.message in returned
        assert _surfaced_ids(tmp_path, "jeff") == [item.delivery_id]
        assert _event_kinds(tmp_path, "jeff").count("delivery_pull") == 2
    else:
        assert returned == ""
        assert _surfaced_ids(tmp_path, "jeff") == []
        assert _event_kinds(tmp_path, "jeff").count("delivery_pull") == 1


def test_the_gap_runs_from_the_previous_user_turn_not_from_the_session_start(tmp_path):
    """Open Jeff's session with session_start, enqueue one message, and record his user turns five hours and
    ten hours after the start. The second turn comes ten hours after the start but only five after his
    previous user turn, so neither turn starts a sitting: both must return "" and the message stays unread."""
    store, inbox, manager, clock = _clocked_workspace(tmp_path)
    manager.start_session("jeff")
    item = _news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9)
    inbox.enqueue(item)

    clock.advance(timedelta(hours=5))
    first = manager.record_user_turn("jeff", "Which growth curves are in?")
    clock.advance(timedelta(hours=5))
    second = manager.record_user_turn("jeff", "Then start with glucose.")

    assert first == second == ""
    assert inbox.unread("jeff") == (item,)


def test_each_sitting_of_an_auto_started_session_shows_the_next_message_through_its_turn(tmp_path):
    """Enqueue two messages for Jeff, the membrane one ranked first, and record his user turns at hour 0, hour
    1 and hour 8 without session_start. The first turn auto-starts the session and shows the membrane message;
    the turn an hour later shows nothing; the turn seven hours after that is a new sitting and shows the
    citrate message. That last pull's investigation cursor must stand at its own turn's timestamp, so the
    sitting pull reads the store through the time of the turn."""
    store, inbox, manager, clock = _clocked_workspace(tmp_path)
    membrane = _news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9)
    citrate = _news_item(store, "thread-citrate", "Citrate overflows at the 60 percent oxygen setpoint.", 0.7)
    inbox.enqueue(membrane)
    inbox.enqueue(citrate)

    first = manager.record_user_turn("jeff", "Which growth curves are in?")
    clock.advance(timedelta(hours=1))
    second = manager.record_user_turn("jeff", "Then start with glucose.")
    clock.advance(timedelta(hours=7))
    third = manager.record_user_turn("jeff", "Back again. Where were we?")

    events = _session_events(tmp_path, "jeff")
    last_user_turn = [event for event in events if event.get("role") == "user"][-1]
    last_pull = [event for event in events if event["event"] == "delivery_pull"][-1]
    assert membrane.message in first and second == "" and citrate.message in third
    assert _surfaced_ids(tmp_path, "jeff") == [membrane.delivery_id, citrate.delivery_id]
    assert last_pull["cursor"][INVESTIGATION_RESULT]["available_at"] == last_user_turn["timestamp"]


def test_a_first_user_turn_ten_hours_after_session_start_pulls(tmp_path):
    """Open Jeff's session with session_start while nothing is prepared, enqueue one message, and record his
    first user turn ten hours later. With no earlier user turn, the gap runs from the session's last pull,
    the one its start made, so the turn starts a sitting: it must return the whole message and surface it."""
    store, inbox, manager, clock = _clocked_workspace(tmp_path)
    manager.start_session("jeff")
    item = _news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9)
    inbox.enqueue(item)
    clock.advance(timedelta(hours=10))

    returned = manager.record_user_turn("jeff", "Back again. Where were we?")

    assert item.message in returned
    assert _surfaced_ids(tmp_path, "jeff") == [item.delivery_id]


def test_a_host_turn_just_before_a_return_does_not_use_up_the_sitting(tmp_path):
    """Open Jeff's session with session_start and record one user turn; enqueue one message; seven hours
    later a host hook records his returning message through record_host_turn, and two seconds after that the
    same message arrives through record_user_turn, as a hook-enabled host and the chat model both send it.
    Host-hook turns do not move the gap, so the record_user_turn call is still seven hours after his previous
    one and must return the whole message."""
    store, inbox, manager, clock = _clocked_workspace(tmp_path)
    manager.start_session("jeff")
    manager.record_user_turn("jeff", "Which growth curves are in?")
    item = _news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours. Run the membrane stain next.", 0.9)
    inbox.enqueue(item)

    clock.advance(timedelta(hours=7))
    manager.record_host_turn("jeff", "user", "Back again. Where were we?", event_id="host-return")
    clock.advance(timedelta(seconds=2))
    returned = manager.record_user_turn("jeff", "Back again. Where were we?")

    assert item.message in returned
    assert _surfaced_ids(tmp_path, "jeff") == [item.delivery_id]


def test_every_time_in_the_session_log_comes_from_the_managers_clock(tmp_path):
    """Run SessionManager on a clock standing at a fixed moment years from the wall clock, auto-start Jeff's
    session with a tool call, record his user turn, which pulls one message, and end the session, with the
    session review it would dispatch switched off. The session file's name and every event's timestamp,
    session_start, tool_call, both turns, delivery_pull and session_end, must be that moment, so the log never
    mixes two clocks."""
    moment = datetime(2031, 3, 4, 5, 6, 7, 890123, tzinfo=timezone.utc)
    store, inbox, manager, _ = _clocked_workspace(tmp_path, moment)
    inbox.enqueue(_news_item(store, "thread-membrane", "Saturated lipids rise at 48 hours.", 0.9))
    manager._dispatch_async_review = lambda *args, **kwargs: None

    manager.log_tool_call("jeff", "workspace_files", {"op": "list"}, "[]", 3)
    manager.record_user_turn("jeff", "Which growth curves are in?")
    manager.end_session("jeff")

    [session_path] = (tmp_path / "sessions" / "jeff").glob("*.jsonl")
    events = _session_events(tmp_path, "jeff")
    assert session_path.stem == "2031-03-04T05_06_07.890123Z"
    assert [event["event"] for event in events] == [
        "session_start", "tool_call", "turn", "turn", "delivery_pull", "session_end"]
    assert {event["timestamp"] for event in events} == {moment.isoformat()}


def test_a_clock_without_a_time_zone_is_refused(tmp_path):
    """Give SessionManager a clock that returns a datetime with no UTC offset and open Jeff's session. Session
    times are compared and written as UTC instants, so the start must raise ValueError rather than write a
    log on an unknown zone."""
    manager = SessionManager(KnowledgeStore(str(tmp_path / "knowledge_store.jsonl")), {}, [], tmp_path / "sessions",
                             workspace_root=tmp_path, clock=lambda: datetime(2031, 3, 4, 5, 6, 7))

    with pytest.raises(ValueError, match="timezone-aware"):
        manager.start_session("jeff")


@pytest.mark.parametrize('fault', ['source', 'evidence', 'ancestor', 'missing', 'alternative', 'unbound', 'none'])
def test_prepared_text_uses_current_recipient_access(tmp_path, fault):
    """A change after preparation suppresses the affected message or alternative and records only a delivered item."""
    store, inbox, manager = _workspace(tmp_path)
    source, _ = publish_thread_version(store, 'primary')
    ancestor = store.write_entry('finding', 'Measurements.', 'lummy')
    evidence = store.write_entry('interpretation', 'Conclusion.', 'lummy', derived_from=[ancestor])
    alternative, _ = publish_thread_version(store, 'secondary')
    item = _item(thread_id='primary', source_entry_id=source, material_version='v1', message='Cached conclusion.',
                 reason='', target_advanced='', evidence_entry_ids=(evidence,), utility=1.0,
                 alternative_summary='Cached alternative.', alternative_entry_ids=(alternative,))
    if fault == 'missing':
        item = replace(item, evidence_entry_ids=('unavailable-input',))
    if fault == 'unbound':
        item = replace(item, alternative_entry_ids=())
    inbox.enqueue(item)
    revoked = dict(source=source, evidence=evidence, ancestor=ancestor, alternative=alternative)
    if fault in revoked:
        store.update_entry_metadata(revoked[fault], 'revoked', True)

    greeting = manager.start_session('jeff')
    deliver_primary = fault in ('alternative', 'unbound', 'none')
    assert (item.message in greeting) == deliver_primary
    assert (item.alternative_summary in greeting) == (fault == 'none')
    assert (item.delivery_id in inbox.surfaced_delivery_ids('jeff')) == deliver_primary


def test_routing_binds_alternative_to_the_published_thread_version(tmp_path):
    """A prepared alternative retains its published version and disappears when that version loses an ancestor."""
    from opal.networking.pollinate_delivery_work import _enqueue_messages
    store, inbox, manager = _workspace(tmp_path)
    primary, _ = publish_thread_version(store, 'primary')
    secondary, _ = publish_thread_version(store, 'secondary')
    message = SimpleNamespace(recipient_user_id='jeff', thread_id='primary', material_version='v1',
                              message='Primary message.', reason='', target_advanced='',
                              evidence_entry_ids=tuple(store.get_entry(primary).derived_from), utility=1,
                              alternative_summary='Secondary evidence.', alternative_thread_ids=('secondary',))
    updates = tuple(SimpleNamespace(thread_id=key) for key in ('primary', 'secondary'))
    _enqueue_messages(workspace_id='synthetic', updates=updates, published_entry_ids=(primary, secondary),
                      prepared_messages=(message,), inbox_store=inbox)
    row, = inbox.unread('jeff')
    assert row.alternative_entry_ids == (secondary,) and current_inbox_item(store, inbox, 'jeff') == row

    store.update_entry_metadata(store.get_entry(secondary).derived_from[0], 'revoked', True)
    greeting = manager.start_session('jeff')
    assert row.message in greeting and row.alternative_summary not in greeting
