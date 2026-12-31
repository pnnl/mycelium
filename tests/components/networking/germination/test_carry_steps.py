"""Test contract: historical inbox entries preserve identity, ordering and currency.

How: reconstruct saved steps and read the session selection and routing eligibility.
Out of scope: planning new requests and executing investigations.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest

from opal.networking.inbox import InboxItem, InboxStore
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_batch import ThreadState, ThreadUpdate, material_version, publish_thread_updates
from opal.networking.pollinate_delivery import build_recipient_contexts, material_version_for_thread, select_recipient_messages
from opal.networking.signal_stage import _step_row, current_inbox_item

pytestmark = pytest.mark.gate

NOW = "2026-11-16T12:00:00+00:00"
WORKSPACE = "test-carry"


@dataclass(frozen=True)
class RoutingThread:
    """The thread surface routing reads, as Pollinate's dispatch builds it from a thread update."""

    thread_id: str
    named_question: str
    entry_ids: tuple[str, ...]
    material_version: str


def _thread_version(store, thread_id: str = "thread-01") -> tuple[str, str]:
    """Publish one version of the thread citing a new finding by lummy, toward objectives yield and titer.

    Returns the version's entry ID and the finding's entry ID.
    """
    finding = store.write_entry("finding", "Titer drops when nitrogen runs out.", "lummy")
    provisional = ThreadState(
        thread_id=thread_id, title="Nitrogen and titer", synthesis="Titer tracks nitrogen.",
        open_question="Does nitrogen limit titer?", material_evidence_ids=(finding,),
        objective_ids=("yield", "titer"), version="", updated_at=NOW, observed_entry_ids=(finding,),
        remaining_gap="No nitrogen-replete control.")
    state = replace(provisional, version=material_version(provisional))
    update = ThreadUpdate(
        thread_id=state.thread_id, previous_version=None, material_version=state.version, title=state.title,
        synthesis=state.synthesis, open_question=state.open_question, change_type="support",
        update_summary="Titer tracks nitrogen.", material_evidence_ids=(finding,),
        objective_ids=state.objective_ids, novelty=0.5, scientific_importance=0.5, actionability=0.5,
        priority=0.5, remaining_gap=state.remaining_gap, created_at=NOW)
    return publish_thread_updates(store, (update,), (state,), ())[0], finding


def _step(thread_entry_id: str, finding: str, actor: str = "jeff", text: str = "Run the nitrogen-replete control.",
          result_for: str | None = None) -> dict:
    """One saved journal step, in the shape Germinate's journal stores it; only the agent's step names `result_for`."""
    return {"thread_id": "thread-01", "actor": actor, "step": text, "reason": "Jeff runs the bioreactors.",
            "record_ids": [finding], "result_for": result_for, "thread_entry_id": thread_entry_id}


def _news_row(store, thread_entry_id: str, finding: str, recipient: str) -> InboxItem:
    """A news row for the thread version, as routing writes one: identified by the version, utility below 1."""
    metadata = store.get_entry(thread_entry_id).metadata
    thread = RoutingThread("thread-01", "", (finding,), metadata["material_version"])
    return InboxItem.create(
        workspace_id=WORKSPACE, recipient_user_id=recipient, thread_id="thread-01",
        source_entry_id=thread_entry_id, material_version=material_version_for_thread(thread),
        message="Lummy found that titer tracks nitrogen.", reason="It bears on your run plan.",
        target_advanced="Plan the next run.", evidence_entry_ids=(finding,), utility=0.9)


def _setup(tmp_path):
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    inbox = InboxStore(tmp_path, tmp_path / "sessions")
    thread_entry_id, finding = _thread_version(store)
    return store, inbox, thread_entry_id, finding


def _restore(store, inbox, step, journal_entry_id="journal-1"):
    return inbox.enqueue(_step_row(store, step, journal_entry_id=journal_entry_id, workspace_id=WORKSPACE))


def _routing_reached(store, inbox, thread_entry_id: str, finding: str, user_id: str) -> bool:
    """Route the thread version to `user_id` as Pollinate's dispatch does; true when the routing call is made.

    The stand-in for the routing call abstains for the user. It shows only whether routing's eligibility
    gate let the user through to the call, and nothing about what a model would route.
    """
    metadata = store.get_entry(thread_entry_id).metadata
    thread = RoutingThread("thread-01", "Titer tracks nitrogen.", (finding,), metadata["material_version"])
    contexts = build_recipient_contexts([], {user_id: {}}, {user_id: inbox.prepared_material_versions(user_id)}, notes={})
    calls = []

    def complete(prompt, schema):
        calls.append(prompt)
        return {"decisions": [{"thread_id": "", "recipient_user_id": user_id, "action": "abstain", "utility": 0.1,
                               "target_advanced": "", "reason": "Not now.", "message": "",
                               "evidence_entry_ids": [], "alternative_thread_ids": [], "alternative_summary": ""}]}

    select_recipient_messages(threads=[thread], entries_by_id={finding: store.get_entry(finding)},
                              recipient_contexts=contexts, project_objectives=[], complete=complete)
    return bool(calls)


def test_a_persons_step_becomes_one_row_with_the_specified_fields(tmp_path):
    """Restoring the same saved request twice must retain its fields and create only one row."""
    store, inbox, thread_entry_id, finding = _setup(tmp_path)
    step = _step(thread_entry_id, finding)
    first = _restore(store, inbox, step)
    second = _restore(store, inbox, step)
    rows = inbox.unread("jeff", limit=10)
    news_version = _news_row(store, thread_entry_id, finding, "jeff").material_version

    assert first and not second
    assert len(rows) == 1
    row = rows[0]
    assert (row.recipient_user_id, row.message, row.reason) == (
        "jeff", "Run the nitrogen-replete control.", "Jeff runs the bioreactors.")
    assert (row.thread_id, row.source_entry_id, row.material_version) == ("thread-01", thread_entry_id, news_version)
    assert (row.evidence_entry_ids, row.utility, row.target_advanced) == ((finding,), 1.0, "yield, titer")
    assert row.delivery_id == InboxItem.create(
        workspace_id=WORKSPACE, recipient_user_id="jeff", thread_id="thread-01", source_entry_id=thread_entry_id,
        material_version=news_version, message="", reason="", target_advanced="", evidence_entry_ids=(),
        utility=1.0, identity="step:journal-1").delivery_id


def test_the_session_start_pull_chooses_a_step_ahead_of_news(tmp_path):
    """Give jeff a news row for the thread version, then carry a step for him on the same version. The test
    passes when both rows are unread and current_inbox_item, which the session-start pull shows, returns the
    step, because a step's utility of 1.0 is above the news row's 0.9."""
    store, inbox, thread_entry_id, finding = _setup(tmp_path)
    inbox.enqueue(_news_row(store, thread_entry_id, finding, "jeff"))

    _restore(store, inbox, _step(thread_entry_id, finding))
    chosen = current_inbox_item(store, inbox, "jeff")

    assert len(inbox.unread("jeff", limit=None)) == 2
    assert chosen.message == "Run the nitrogen-replete control."


def test_routing_does_not_offer_news_of_a_version_a_person_holds_a_step_for(tmp_path):
    """Route the thread version to jeff before and after carrying a step for him on it. The test passes when
    routing reaches its call with jeff as a candidate before the step and does not reach it after, because
    the step row's material version counts as already prepared for him."""
    store, inbox, thread_entry_id, finding = _setup(tmp_path)

    before = _routing_reached(store, inbox, thread_entry_id, finding, "jeff")
    _restore(store, inbox, _step(thread_entry_id, finding))
    after = _routing_reached(store, inbox, thread_entry_id, finding, "jeff")

    assert (before, after) == (True, False)


def test_a_news_row_for_the_version_does_not_block_a_step_row(tmp_path):
    """Give jeff a news row for the thread version, then carry a step for him on it. The test passes when the
    carry reports one row and jeff's inbox holds the news row unchanged beside one row with the step's text."""
    store, inbox, thread_entry_id, finding = _setup(tmp_path)
    news = _news_row(store, thread_entry_id, finding, "jeff")
    inbox.enqueue(news)

    carried = _restore(store, inbox, _step(thread_entry_id, finding))
    rows = inbox.unread("jeff", limit=10)
    step, = [row for row in rows if row.delivery_id != news.delivery_id]

    assert carried
    assert len(rows) == 2 and news in rows
    assert step.message == "Run the nitrogen-replete control."


def test_two_runs_on_one_version_give_one_person_two_rows(tmp_path):
    """Carry a step for jeff on the thread version from journal-1, then a second step for him on the same
    unchanged version from journal-2. The test passes when each carry reports one row and jeff's inbox
    holds both steps."""
    store, inbox, thread_entry_id, finding = _setup(tmp_path)

    first = _restore(store, inbox, _step(thread_entry_id, finding), journal_entry_id="journal-1")
    second = _restore(store, inbox, _step(thread_entry_id, finding, text="Repeat the control in triplicate."),
                    journal_entry_id="journal-2")
    messages = sorted(item.message for item in inbox.unread("jeff", limit=10))

    assert first and second
    assert messages == ["Repeat the control in triplicate.", "Run the nitrogen-replete control."]


def test_a_step_naming_another_threads_version_raises(tmp_path):
    """Carry a step on thread-01 whose `thread_entry_id` names a version of thread-02. The test passes when
    Reconstruction raises ValueError and jeff's inbox stays empty."""
    store, inbox, _, finding = _setup(tmp_path)
    other_version, _ = _thread_version(store, "thread-02")

    with pytest.raises(ValueError, match="names a version of thread 'thread-02'"):
        _restore(store, inbox, _step(other_version, finding))

    assert inbox.unread("jeff", limit=10) == ()


def test_a_step_naming_an_entry_that_is_not_a_thread_version_raises(tmp_path):
    """Carry a step whose `thread_entry_id` names a background task carrying `metadata.thread_id` for thread-01,
    as Germinate's investigation tasks do. The entry is not a thread version, so the test passes when
    Reconstruction raises ValueError and jeff's inbox stays empty, instead of writing a row the pull could not
    vouch for."""
    store, inbox, _, finding = _setup(tmp_path)
    task = store.write_entry("background_task", '{"pending_investigation": true}', "system",
                             metadata={"origin": "germinate", "thread_id": "thread-01"})

    with pytest.raises(ValueError, match="which is not a thread version"):
        _restore(store, inbox, _step(task, finding))

    assert inbox.unread("jeff", limit=10) == ()
