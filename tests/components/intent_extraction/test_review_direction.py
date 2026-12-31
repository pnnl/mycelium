"""Test contract: session_direction.direction shows a session review at most eight open threads, those holding a record the session referenced first, only the work in flight the speaker may see, and a block within 16 KiB.

How: publish real thread versions through Pollinate's own publisher into a real Knowledge Store, queue investigation tasks as a session review publishes them, written by `system` for a consumer, then call direction and read its block and its rendered size.
Out of scope: rendering the block into the review's prompt and the review's use of it, objective progress and notes, which build_context's and the store's own tests cover, and any model call.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from opal.networking.session_direction import direction, direction_json
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_batch import ThreadState, ThreadUpdate, material_version, publish_thread_updates

pytestmark = pytest.mark.gate

NOW = "2026-11-16T12:00:00+00:00"
MAX_RENDERED_BYTES = 16384  # The design's 16 KiB, stated here so a change to the production limit is noticed.


def _thread(number: int, *, priority: float, evidence_ids: tuple[str, ...], previous_version: str | None = None,
            open_question: str | None = None):
    """One open thread version as Pollinate would publish it, citing `evidence_ids`.

    A later version of the same thread names its `previous_version`. The open question is
    "Question <number>?" unless `open_question` is given.
    """
    question = open_question if open_question is not None else f"Question {number}?"
    provisional = ThreadState(
        thread_id=f"thread-{number:02d}", title=f"Thread {number}", synthesis=f"Synthesis {number}.",
        open_question=question, material_evidence_ids=evidence_ids, objective_ids=("yield",),
        version="", updated_at=NOW, observed_entry_ids=evidence_ids, remaining_gap="")
    state = replace(provisional, version=material_version(provisional))
    update = ThreadUpdate(
        thread_id=state.thread_id, previous_version=previous_version, material_version=state.version,
        title=state.title, synthesis=state.synthesis, open_question=question, change_type="support",
        update_summary=f"Thread {number} gained support.", material_evidence_ids=evidence_ids,
        objective_ids=("yield",), novelty=0.5, scientific_importance=0.5, actionability=0.5,
        priority=priority, remaining_gap="", created_at=NOW)
    return update, state


def _publish(store, threads) -> None:
    publish_thread_updates(store, tuple(update for update, _ in threads), tuple(state for _, state in threads), ())


def _scrambled_priority(number: int) -> float:
    """11n mod 21, in hundredths: distinct for threads 1 to 20 and unrelated to thread number or publish order.

    The highest are threads 19, 17, 15, 13, 11 and 9 (0.20 down to 0.15); thread 4 has 0.02 and thread 2 0.01.
    """
    return (11 * number % 21) / 100


def _investigation(store, number: int, *, consumer: str, description: str, share_scope: str) -> None:
    """Queue one pending investigation on thread-01 for `consumer`, written by `system` as every task is."""
    scope = {"description": description, "consumer": consumer, "benefit": "It settles the question.",
             "required_data": [], "estimated_cost": "moderate", "source": "inferred"}
    task = dict(output_id="task", entry_type="background_task", metadata={"thread_id": "thread-01"},
                content=json.dumps({"pending_investigation": True, "scope": scope}))
    store.publish(f"review-task:{number}", [task], source_user="system", share_scope=share_scope)


def _rendered_bytes(block: dict) -> int:
    return len(direction_json(block).encode("utf-8"))


def test_twenty_open_threads_yield_eight_those_the_session_referenced_first(tmp_path):
    """Publish twenty open threads, each citing a finding of its own, with scrambled priorities, then a second
    version of thread 4 that cites only a new finding, so the finding the session referenced on it is held
    only through the thread's earlier version. The session referenced thread 4's first finding and thread 2's
    finding, the two lowest-priority threads. The direction shows eight threads: thread 4 then thread 2, by
    priority, because a thread's evidence accumulated across every version holds a referenced record, then
    the six highest-priority others."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    findings = {number: store.write_entry("finding", f"Finding behind thread {number}.", "jeff")
                for number in range(1, 21)}
    first_versions = [_thread(number, priority=_scrambled_priority(number), evidence_ids=(findings[number],))
                      for number in range(1, 21)]
    _publish(store, first_versions)
    added = store.write_entry("finding", "A later finding on thread 4.", "jeff")
    _publish(store, [_thread(4, priority=_scrambled_priority(4), evidence_ids=(added,),
                             previous_version=first_versions[3][0].material_version)])

    block = direction(store, objectives=[], user_id="lummy", referenced_entry_ids={findings[4], findings[2]})

    assert [thread["thread_id"] for thread in block["open_threads"]] == [
        "thread-04", "thread-02", "thread-19", "thread-17", "thread-15", "thread-13", "thread-11", "thread-09"]


def test_a_task_private_to_a_colleague_is_absent_from_in_flight(tmp_path):
    """Publish one open thread and queue three pending investigations on it, each written by `system`: a shared
    one for Jeff, a private one for Jeff and a private one for Lummy. Lummy's direction shows the shared task and
    her own private one, and not Jeff's, because a private task is shown only to the person it is for."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    finding = store.write_entry("finding", "Finding behind thread 1.", "jeff")
    _publish(store, [_thread(1, priority=0.5, evidence_ids=(finding,))])
    _investigation(store, 1, consumer="jeff", description="Shared work.", share_scope="workspace")
    _investigation(store, 2, consumer="jeff", description="Jeff's private work.", share_scope="private")
    _investigation(store, 3, consumer="lummy", description="Lummy's private work.", share_scope="private")

    block = direction(store, objectives=[], user_id="lummy", referenced_entry_ids=set())

    (thread,) = block["open_threads"]
    assert thread["in_flight"] == [{"for": "jeff", "what": "Shared work."},
                                   {"for": "lummy", "what": "Lummy's private work."}]


@pytest.mark.parametrize("letter", ["x", "µ"])
def test_an_oversized_direction_drops_threads_from_the_end(tmp_path, letter):
    """Publish eight open threads with falling priorities, each with an open question of 3,000 characters, so
    all eight would render to about 25 KiB, or about 48 KiB when the letter takes two bytes in UTF-8. The block
    keeps the highest-priority threads, in order, drops at least one from the end, keeps its one objective, and
    renders within 16 KiB of UTF-8, however many characters that is."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    threads = []
    for number in range(1, 9):
        finding = store.write_entry("finding", f"Finding behind thread {number}.", "jeff")
        threads.append(_thread(number, priority=1 - number / 10, evidence_ids=(finding,),
                               open_question=f"Question {number}: ".ljust(3000, letter)))
    _publish(store, threads)

    block = direction(store, objectives=["Raise lipid titer"], user_id="lummy", referenced_entry_ids=set())

    shown = [thread["thread_id"] for thread in block["open_threads"]]
    assert 0 < len(shown) < 8
    assert shown == [f"thread-{number:02d}" for number in range(1, len(shown) + 1)]
    assert [objective["id"] for objective in block["objectives"]] == ["objective-1"]
    assert _rendered_bytes(block) <= MAX_RENDERED_BYTES


def test_objectives_are_dropped_from_the_end_when_threads_alone_are_not_enough(tmp_path):
    """Configure sixteen objectives, each an outcome of 2,000 characters, about 33 KiB in all, beside one open
    thread. Dropping the thread is not enough, so the block shows no thread and the first objectives in
    configured order, each with its whole outcome, drops at least one from the end, and renders within 16 KiB;
    it does not raise."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    finding = store.write_entry("finding", "Finding behind thread 1.", "jeff")
    _publish(store, [_thread(1, priority=0.5, evidence_ids=(finding,))])
    objectives = [f"Outcome {number}: ".ljust(2000, "x") for number in range(1, 17)]

    block = direction(store, objectives=objectives, user_id="lummy", referenced_entry_ids=set())

    shown = [objective["id"] for objective in block["objectives"]]
    assert block["open_threads"] == []
    assert 0 < len(shown) < 16
    assert shown == [f"objective-{number}" for number in range(1, len(shown) + 1)]
    assert [objective["outcome"] for objective in block["objectives"]] == objectives[:len(shown)]
    assert _rendered_bytes(block) <= MAX_RENDERED_BYTES
