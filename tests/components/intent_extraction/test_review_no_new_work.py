"""Test contract: a session review's answer carries a boolean `no_new_work`; when it is true the review queues no inferred task and still queues a task the person requested, an answer whose `no_new_work` is missing or not a boolean fails before anything is written, and a review journaled before the field existed replays as false.

How: close a session through the review's production path, directly or through a real session journal that is interrupted and replayed, with a stand-in for the model call that returns a hand-built review, and read the queued tasks back from the store.
Out of scope: whether a model sets `no_new_work` when a person says not to start work, which the intent-review evals and the capability profile's C5 measure, and the other fields' validation, which test_intent_review.py covers.
"""

from __future__ import annotations

import json

import pytest

import opal.intent_review as intent_review
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager

pytestmark = pytest.mark.gate

TRANSCRIPT = [
    {"role": "user", "content": "Save an evidence map of the formate phenotype. Do not start new analyses."},
]


def _workspace(tmp_path) -> tuple[SessionManager, KnowledgeStore]:
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    return SessionManager(store, {}, [], tmp_path / "sessions"), store


def _review(no_new_work, source: str) -> dict:
    """A review with one task scope of `source`, and `no_new_work` set to the value given, or no such key when
    it is "absent"."""
    scope = {"description": "Correlate FDH transcripts with formate across oxygen levels.",
             "benefit": "It tests the formate hypothesis.", "required_data": [], "estimated_cost": "light",
             "source": source}
    review = {"new_statements": [], "resolutions": [], "merges": [], "implicit_intents": [],
              "task_scopes": [scope], "cross_user_links": []}
    if no_new_work != "absent":
        review["no_new_work"] = no_new_work
    return review


def _close_session(manager, monkeypatch, review: dict) -> None:
    """Close lummy's session through the production path, with a stand-in model call that returns `review`.

    The stand-in proves what the review does with an answer, nothing about what a model would answer.
    """
    monkeypatch.setattr(intent_review, "llm_call", lambda **kwargs: review)
    manager._run_intent_review("lummy", "session-review", TRANSCRIPT, set())


def _interrupt_journaled_review(manager, store, monkeypatch, review: dict) -> str:
    """Record a turn of lummy's, then let her journaled review prepare `review` and fail before it writes anything.

    The stand-in model call returns `review`; the store's append raises once the review has journaled its
    prepared payload. Returns the session ID, whose log now holds the prepared review.
    """
    monkeypatch.setattr(intent_review, "llm_call", lambda **kwargs: review)
    manager.record_user_turn("lummy", TRANSCRIPT[0]["content"])
    session_id = manager.active_session_id("lummy")
    append = store._append_entry

    def fail(entry):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(store, "_append_entry", fail)
    manager.mark_idle("lummy")
    with pytest.raises(RuntimeError, match="interrupted"):
        manager.wait_for_reviews(raise_errors=True)
    monkeypatch.setattr(store, "_append_entry", append)
    return session_id


def _drop_journaled_no_new_work(tmp_path, session_id: str) -> None:
    """Rewrite the session log so its prepared review has no `no_new_work`, as one written before the field existed lacked it."""
    log_path = tmp_path / "sessions" / "lummy" / f"{session_id}.jsonl"
    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    for event in events:
        if event.get("event") == "review_prepared":
            del event["parsed"]["no_new_work"]
    log_path.write_text("".join(json.dumps(event) + "\n" for event in events))


def _replay_review(tmp_path, store, monkeypatch, session_id: str) -> None:
    """Replay lummy's interrupted review in a restarted manager whose model call would fail if it were made."""

    def no_model_call(**kwargs):
        raise AssertionError("a prepared review must not call the model again")

    monkeypatch.setattr(intent_review, "llm_call", no_model_call)
    SessionManager(store, {}, [], tmp_path / "sessions")._run_intent_review("lummy", session_id, [], set())


def _queued_sources(store) -> list[str]:
    tasks = store.read_entries(entry_type="background_task", viewer="lummy")
    return [json.loads(task.content)["scope"]["source"] for task in tasks]


@pytest.mark.parametrize("no_new_work, source, queued", [
    (True, "inferred", []),
    (True, "explicit", ["explicit"]),
    (False, "inferred", ["inferred"]),
])
def test_no_new_work_holds_back_inferred_work_and_keeps_a_request(tmp_path, monkeypatch, no_new_work, source,
                                                                  queued):
    """Close lummy's session with a review whose one task scope is inferred or explicit and whose `no_new_work`
    is true or false. With it true the inferred scope queues no task while the explicit one, a request lummy
    made, is still queued; with it false the inferred scope is queued as before."""
    manager, store = _workspace(tmp_path)

    _close_session(manager, monkeypatch, _review(no_new_work, source))

    assert _queued_sources(store) == queued


@pytest.mark.parametrize("no_new_work", ["absent", None, "true", 1, 0, []])
def test_a_missing_or_non_boolean_no_new_work_fails_and_nothing_is_written(tmp_path, monkeypatch, no_new_work):
    """Close lummy's session with a review whose `no_new_work` is, per case, missing, null, the string "true",
    the integers 1 and 0, or a list. The review raises a ValueError naming `no_new_work`, and the store holds
    exactly the records it held before."""
    manager, store = _workspace(tmp_path)
    before = store.count()

    with pytest.raises(ValueError, match="no_new_work"):
        _close_session(manager, monkeypatch, _review(no_new_work, "inferred"))

    assert store.count() == before


def test_a_review_journaled_before_no_new_work_replays_as_false(tmp_path, monkeypatch):
    """Let lummy's journaled review prepare an inferred task scope, then fail before writing, and remove
    `no_new_work` from the prepared payload, as a review journaled before the field existed lacks it. A
    restarted manager replays it without a model call and queues the inferred task, as false does."""
    manager, store = _workspace(tmp_path)
    session_id = _interrupt_journaled_review(manager, store, monkeypatch, _review(False, "inferred"))
    _drop_journaled_no_new_work(tmp_path, session_id)

    _replay_review(tmp_path, store, monkeypatch, session_id)

    assert _queued_sources(store) == ["inferred"]


def test_no_new_work_still_records_the_idea(tmp_path, monkeypatch):
    """Close lummy's session with a review whose `no_new_work` is true, one inferred task scope and one implicit
    intent. The implicit intent is written as an open question while no task is queued: the idea recorded,
    nothing queued, as the design's worked example has it."""
    manager, store = _workspace(tmp_path)
    review = _review(True, "inferred")
    review["implicit_intents"] = [{"description": "The FDH-formate link is untested across oxygen levels.",
                                   "entry_type": "open_question"}]

    _close_session(manager, monkeypatch, review)

    questions = [entry.content for entry in store.read_entries(entry_type="open_question", viewer="lummy")]
    assert questions == ["The FDH-formate link is untested across oxygen levels."]
    assert _queued_sources(store) == []
