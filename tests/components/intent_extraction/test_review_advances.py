"""Test contract: a session review in a workspace with Germinate enabled is shown the direction, each task it queues may name the thread or objective it advances, and the review saves that name on the task, while a workspace without Germinate gets a prompt with no direction, pinned byte for byte.

How: build a real workspace with a project.yaml, a Knowledge Store holding an open thread published through Pollinate's own publisher, and a SessionManager; drive the session-close path, directly or through a real session journal that is interrupted and replayed, with a stand-in for the model call that records the prompt and returns a hand-built review, and read the task it queues back from the store and through Germinate's In flight.
Out of scope: whether a model names the right thread, which the real-model cases in test_review_direction_evals.py measure, and how the direction block itself is chosen, which test_review_direction.py covers.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

import opal.intent_review as intent_review
from opal.networking.session_direction import direction, direction_json, in_flight_investigations
from opal.intent_review import apply_review_result
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_batch import ThreadState, ThreadUpdate, material_version, publish_thread_updates
from opal.project_config import ProjectConfig
from opal.session_integration import SessionManager

pytestmark = pytest.mark.gate

GOLDEN = Path(__file__).parent / "golden"
NOW = "2026-11-16T12:00:00+00:00"
THREAD_ID = "thread-ros-citrate"
OBJECTIVE_ID = "citrate_yield"
# The Direction section the review's task prompt shows, before the block's JSON: the design's instruction
# paragraph, then the definition of `advances`.
DIRECTION_HEADER = (
    "## Direction\n"
    "Direction shows what the project is trying to settle and the work already under way. Prefer follow-up work "
    "that advances a listed open question or gap, and name it in `advances`. Work on something new is welcome "
    "when it continues what the person was doing; set `advances` to null. Do not queue work that In flight "
    "already lists, and honor the person's notes.\n"
    'Each task_scopes item may also carry "advances": the `thread_id` or objective `id` from Direction that this '
    "work would move forward, or null when it follows the person's own new line of work.\n\n"
)
TRANSCRIPT = [
    {"role": "user", "content": "The oscillation run at 24 h shows SOD1 and CAT up in the proteomics."},
    {"role": "assistant", "content": "Both are ROS-response proteins; citrate is lower in the same run."},
    {"role": "user", "content": "Can you check whether those proteins track citrate titer across timepoints?"},
]


class _PromptCaptured(Exception):
    """Raised by the prompt-capturing stand-in once it has recorded the review's prompt."""


def _workspace(tmp_path, *, germinate_enabled: bool) -> tuple[SessionManager, KnowledgeStore, dict[str, str]]:
    """A workspace with one objective, an open thread citing Lummy's finding and Jeff's open #idea.

    Pollinate is enabled, and Germinate is enabled or disabled as asked, so a direction could always be built.
    Every record is published under a fixed operation, so its entry ID is the same on every run. Returns the
    manager, its store and the IDs of the idea and the finding.
    """
    _write_project(tmp_path, germinate_enabled=germinate_enabled)
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    (idea,) = store.publish("seed:idea", [dict(
        output_id="0", entry_type="hypothesis", content="Oxidative stress under oscillation suppresses citrate.",
        metadata={"tag": "idea", "capture": "explicit", "tests": "Compare ROS proteins with citrate titer."})],
        source_user="jeff")
    (finding,) = store.publish("seed:finding", [dict(
        output_id="0", entry_type="finding", content="Citrate titer falls by a third at 24 h under oscillation.",
        metadata={"capture": "explicit"})], source_user="lummy")
    _publish_thread(store, evidence_ids=(finding,))
    manager = SessionManager(store, {}, [], tmp_path / "sessions", project_config=ProjectConfig(str(tmp_path)),
                             workspace_root=tmp_path)
    return manager, store, {"idea": idea, "finding": finding}


def _write_project(tmp_path, *, germinate_enabled: bool,
                   outcome: str = "Find what limits citrate yield under DO oscillation") -> None:
    """Write the workspace's project.yaml: Jeff and Lummy on the team, one objective with `outcome`, Pollinate
    enabled, Germinate enabled or not."""
    project = {"project": {"objectives": [{"id": OBJECTIVE_ID, "priority": "high", "outcome": outcome}]},
               "users": {"jeff": {"role": "experimentalist"}, "lummy": {"role": "computational biologist"}},
               "pollinate": {"enabled": True}, "germinate": {"enabled": germinate_enabled}}
    (tmp_path / "project.yaml").write_text(yaml.safe_dump(project))


def _publish_thread(store, *, evidence_ids: tuple[str, ...]) -> None:
    """Publish one open thread citing `evidence_ids`, as Pollinate would."""
    provisional = ThreadState(
        thread_id=THREAD_ID, title="Oxidative stress and citrate yield",
        synthesis="ROS-response proteins rise as citrate falls.",
        open_question="Does the ROS response explain the citrate drop at 24 h?",
        material_evidence_ids=evidence_ids, objective_ids=(OBJECTIVE_ID,), version="", updated_at=NOW,
        observed_entry_ids=evidence_ids, remaining_gap="No test links ROS-protein abundance to citrate titer.")
    state = replace(provisional, version=material_version(provisional))
    update = ThreadUpdate(
        thread_id=THREAD_ID, previous_version=None, material_version=state.version, title=state.title,
        synthesis=state.synthesis, open_question=state.open_question, change_type="support",
        update_summary="The thread gained support.", material_evidence_ids=evidence_ids,
        objective_ids=(OBJECTIVE_ID,), novelty=0.5, scientific_importance=0.5, actionability=0.5,
        priority=0.5, remaining_gap=state.remaining_gap, created_at=NOW)
    publish_thread_updates(store, (update,), (state,), ())


def _capture_review_prompt(manager, monkeypatch, referenced_entry_ids: set[str]) -> dict[str, str]:
    """Close Jeff's session through the review's production path and return the prompt its model call is given.

    The model call is replaced by a stand-in that records its prompt and raises, so nothing is written. It
    proves only what the review would send, nothing about how a model would answer.
    """
    captured = {}

    def capture(**kwargs):
        captured.update(sys_prompt=kwargs["sys_prompt"], task_prompt=kwargs["task_prompt"])
        raise _PromptCaptured

    monkeypatch.setattr(intent_review, "llm_call", capture)
    with pytest.raises(_PromptCaptured):
        manager._run_intent_review("jeff", "session-guard", TRANSCRIPT, referenced_entry_ids)
    return captured


def _review_queueing(advances) -> dict:
    """A review whose one task scope is inferred and carries `advances`, or no `advances` key when it is "absent"."""
    scope = {"description": "Correlate SOD1 and CAT abundance with citrate titer across 12, 24 and 48 h.",
             "benefit": "It tests whether the ROS response explains the citrate drop.",
             "required_data": ["proteomics"], "estimated_cost": "moderate", "source": "inferred"}
    if advances != "absent":
        scope["advances"] = advances
    return {"new_statements": [], "resolutions": [], "merges": [], "implicit_intents": [],
            "task_scopes": [scope], "cross_user_links": [], "no_new_work": False}


def _close_session_with_review(manager, monkeypatch, review: dict, referenced_entry_ids: set[str]) -> None:
    """Close Jeff's session through the production path, with a stand-in model call that returns `review`.

    The stand-in proves what the review does with an answer, nothing about what a model would answer.
    """
    monkeypatch.setattr(intent_review, "llm_call", lambda **kwargs: review)
    manager._run_intent_review("jeff", "session-review", TRANSCRIPT, referenced_entry_ids)


def _interrupt_journaled_review(manager, store, monkeypatch, review: dict) -> str:
    """Record a turn of Jeff's, then let his journaled review prepare `review` and fail before it writes anything.

    The stand-in model call returns `review`, which proves nothing about what a model would answer; the store's
    append raises once the review has journaled its prepared payload. Returns the session ID, whose log now
    holds the prepared review.
    """
    monkeypatch.setattr(intent_review, "llm_call", lambda **kwargs: review)
    manager.record_user_turn("jeff", TRANSCRIPT[0]["content"])
    session_id = manager.active_session_id("jeff")
    append = store._append_entry

    def fail(entry):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(store, "_append_entry", fail)
    manager.mark_idle("jeff")
    with pytest.raises(RuntimeError, match="interrupted"):
        manager.wait_for_reviews(raise_errors=True)
    monkeypatch.setattr(store, "_append_entry", append)
    return session_id


def _replay_review(tmp_path, store, monkeypatch, session_id: str) -> None:
    """Replay Jeff's interrupted review in a restarted manager whose model call would fail if it were made."""

    def no_model_call(**kwargs):
        raise AssertionError("a prepared review must not call the model again")

    monkeypatch.setattr(intent_review, "llm_call", no_model_call)
    restarted = SessionManager(store, {}, [], tmp_path / "sessions", project_config=ProjectConfig(str(tmp_path)),
                               workspace_root=tmp_path)
    restarted._run_intent_review("jeff", session_id, [], set())


def _drop_journaled_direction(tmp_path, session_id: str) -> None:
    """Rewrite the session log so its prepared review has no `direction` key, as one written before G23 had."""
    log_path = tmp_path / "sessions" / "jeff" / f"{session_id}.jsonl"
    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    for event in events:
        if event.get("event") == "review_prepared":
            del event["direction"]
    log_path.write_text("".join(json.dumps(event) + "\n" for event in events))


def _direction_listing(thread_id: str, objective_id: str) -> dict:
    """A hand-built direction block listing one thread and one objective, in session_direction.direction's shape."""
    return {"objectives": [{"id": objective_id, "outcome": "Raise citrate yield", "status": "unknown",
                            "unresolved_gaps": []}],
            "open_threads": [{"thread_id": thread_id, "title": "A thread", "open_question": "A question?",
                              "remaining_gap": "", "in_flight": []}],
            "notes": []}


def _records(store) -> list[dict]:
    """Every stored record in full, so a rewrite of an existing one shows as well as an added one."""
    return [entry.to_dict() for entry in store.read_entries()]


def _queued_task_metadata(store) -> list[dict]:
    return [entry.metadata for entry in store.read_entries(entry_type="background_task", viewer="jeff")]


def test_without_germinate_the_review_prompt_is_pinned_byte_for_byte(tmp_path, monkeypatch):
    """Close a session in a workspace whose Germinate is disabled, although its store holds an open thread
    holding the record the session referenced and its project an objective. The system prompt and the task
    prompt the review sends are byte for byte the golden files: the system prompt defines `for_user` in the
    task_scopes shape and `no_new_work` beside the six arrays, and the task prompt lists the team with Jeff marked as the speaker and shows no direction
    and no `advances` field."""
    manager, _, ids = _workspace(tmp_path, germinate_enabled=False)

    prompt = _capture_review_prompt(manager, monkeypatch, {ids["finding"]})

    assert prompt["sys_prompt"] == (GOLDEN / "review_system_prompt.txt").read_text()
    assert prompt["task_prompt"] == (GOLDEN / "review_task_prompt_without_direction.txt").read_text()


def test_with_germinate_the_review_is_shown_the_direction_after_the_referenced_entries(tmp_path, monkeypatch):
    """Close the same session in a workspace with Germinate enabled. The system prompt is unchanged, and the task
    prompt shows `## Direction` after the referenced entries and before the closing request. That section is
    exactly DIRECTION_HEADER, the design's instruction paragraph and the definition of `advances`, followed by
    the block session_direction.direction builds for Jeff, rendered by direction_json, which lists the open thread."""
    manager, store, ids = _workspace(tmp_path, germinate_enabled=True)

    prompt = _capture_review_prompt(manager, monkeypatch, {ids["finding"]})

    block = direction(store, objectives=list(manager._project_config.project_objectives), user_id="jeff",
                      referenced_entry_ids={ids["finding"]})
    task_prompt = prompt["task_prompt"]
    section = task_prompt[task_prompt.index("## Direction"):task_prompt.index("Produce the JSON review now.")]
    assert prompt["sys_prompt"] == (GOLDEN / "review_system_prompt.txt").read_text()
    assert task_prompt.index("## Referenced store entries") < task_prompt.index("## Direction")
    assert section == DIRECTION_HEADER + direction_json(block) + "\n\n"
    assert [thread["thread_id"] for thread in block["open_threads"]] == [THREAD_ID]


@pytest.mark.parametrize("advances, saved", [
    (THREAD_ID, {"thread_id": THREAD_ID}),
    (OBJECTIVE_ID, {"objective_id": OBJECTIVE_ID}),
    (None, {}),
    ("absent", {}),
])
def test_a_listed_id_is_saved_on_the_task_and_null_saves_neither(tmp_path, monkeypatch, advances, saved):
    """Close a session in a Germinate-enabled workspace with a review whose one inferred task scope advances,
    per case, the listed thread, the listed objective, null, or carries no `advances` at all. The queued task's
    metadata holds exactly the expected `thread_id` or `objective_id`, and neither key for null or absent."""
    manager, store, ids = _workspace(tmp_path, germinate_enabled=True)

    _close_session_with_review(manager, monkeypatch, _review_queueing(advances), {ids["finding"]})

    (metadata,) = _queued_task_metadata(store)
    assert {key: metadata[key] for key in ("thread_id", "objective_id") if key in metadata} == saved


def test_an_unlisted_id_fails_validation_and_nothing_is_written(tmp_path, monkeypatch):
    """Close a session in a Germinate-enabled workspace with a review whose task scope advances a thread
    Direction did not list. The review raises a ValueError naming `advances`, and the store holds exactly
    the records it held before."""
    manager, store, ids = _workspace(tmp_path, germinate_enabled=True)
    before = _records(store)

    with pytest.raises(ValueError, match="advances"):
        _close_session_with_review(manager, monkeypatch, _review_queueing("thread-not-listed"), {ids["finding"]})

    assert _records(store) == before


def test_without_germinate_any_advances_value_fails_validation(tmp_path, monkeypatch):
    """Close a session in a workspace whose Germinate is disabled with a review whose task scope advances the
    store's own open thread. No direction was shown, so no ID is listed: the review raises a ValueError naming
    `advances` and writes nothing."""
    manager, store, ids = _workspace(tmp_path, germinate_enabled=False)
    before = _records(store)

    with pytest.raises(ValueError, match="advances"):
        _close_session_with_review(manager, monkeypatch, _review_queueing(THREAD_ID), {ids["finding"]})

    assert _records(store) == before


def test_a_review_queued_task_appears_in_flight_for_germinate_and_a_later_review(tmp_path, monkeypatch):
    """Close a session in a Germinate-enabled workspace with a review whose task scope advances the open thread.
    The queued task is pending, so Germinate's In flight on that thread lists it for Jeff, and the direction a
    later review of Jeff's is shown lists it under the thread's `in_flight`."""
    manager, store, ids = _workspace(tmp_path, germinate_enabled=True)

    _close_session_with_review(manager, monkeypatch, _review_queueing(THREAD_ID), {ids["finding"]})

    expected = {"for": "jeff", "what": _review_queueing(THREAD_ID)["task_scopes"][0]["description"]}
    (in_flight,) = in_flight_investigations(store, {THREAD_ID}, viewer=None)[THREAD_ID]
    later = direction(store, objectives=[], user_id="jeff", referenced_entry_ids=set())
    assert {"for": in_flight.for_user, "what": in_flight.what} == expected
    assert later["open_threads"][0]["in_flight"] == [expected]


def test_a_prepared_review_is_checked_against_the_direction_it_was_shown(tmp_path):
    """Apply a prepared review directly, as a replayed journal does, with the direction it was shown. A listed
    objective is saved as `objective_id`; the same review applied with no direction raises a ValueError naming
    `advances`, because a replay checks the answer against what the call was shown."""
    _, store, _ = _workspace(tmp_path, germinate_enabled=True)
    shown = direction(store, objectives=[{"id": OBJECTIVE_ID, "outcome": "Raise citrate yield"}],
                      user_id="jeff", referenced_entry_ids=set())
    review = _review_queueing(OBJECTIVE_ID)
    common = dict(prior_open_statements=[], user_id="jeff", session_id="session", knowledge_store=store,
                  operation_id="interval-1")

    with pytest.raises(ValueError, match="advances"):
        apply_review_result(parsed=review, **common)
    result = apply_review_result(parsed=review, direction=shown, **common)

    assert store.get_entry(result.task_scope_ids[0]).metadata["objective_id"] == OBJECTIVE_ID


def test_switching_germinate_on_takes_effect_at_the_next_review(tmp_path, monkeypatch):
    """Build a manager while the workspace's Germinate is disabled, then switch it on and reword the objective in
    project.yaml without building a new manager. The next review's task prompt shows `## Direction` with the open
    thread and the objective as now worded, because the project config is read again for every review."""
    manager, _, ids = _workspace(tmp_path, germinate_enabled=False)
    _write_project(tmp_path, germinate_enabled=True, outcome="Hold citrate yield steady at 48 h")

    task_prompt = _capture_review_prompt(manager, monkeypatch, {ids["finding"]})["task_prompt"]

    assert DIRECTION_HEADER in task_prompt
    shown = task_prompt.split(DIRECTION_HEADER)[1].split("Produce the JSON review now.")[0]
    block = json.loads(shown)
    assert [thread["thread_id"] for thread in block["open_threads"]] == [THREAD_ID]
    assert [objective["outcome"] for objective in block["objectives"]] == ["Hold citrate yield steady at 48 h"]


def test_a_replayed_review_saves_what_it_advances_from_the_direction_it_was_shown(tmp_path, monkeypatch):
    """Let a journaled review in a Germinate-enabled workspace prepare a task scope advancing the open thread,
    then fail before writing. Switch Germinate off, so no direction is current, and replay the review in a
    restarted manager without a model call. The task is written with `metadata.thread_id` set to the thread,
    because the replay checks and saves the answer against the direction its journal kept."""
    manager, store, _ = _workspace(tmp_path, germinate_enabled=True)
    session_id = _interrupt_journaled_review(manager, store, monkeypatch, _review_queueing(THREAD_ID))
    _write_project(tmp_path, germinate_enabled=False)

    _replay_review(tmp_path, store, monkeypatch, session_id)

    (metadata,) = _queued_task_metadata(store)
    assert metadata["thread_id"] == THREAD_ID


def test_a_review_prepared_before_directions_were_journaled_replays_as_before(tmp_path, monkeypatch):
    """Let a journaled review in a workspace without Germinate prepare a task scope with no `advances`, then
    fail before writing, and remove the prepared event's `direction` key, as an event written before reviews
    were shown a direction lacks it. A restarted manager replays it without a model call and writes the task,
    with neither `thread_id` nor `objective_id`."""
    manager, store, _ = _workspace(tmp_path, germinate_enabled=False)
    session_id = _interrupt_journaled_review(manager, store, monkeypatch, _review_queueing("absent"))
    _drop_journaled_direction(tmp_path, session_id)

    _replay_review(tmp_path, store, monkeypatch, session_id)

    (metadata,) = _queued_task_metadata(store)
    assert "thread_id" not in metadata and "objective_id" not in metadata


@pytest.mark.parametrize("advances, listing", [
    ("shared-id", _direction_listing("shared-id", "shared-id")),
    (["thread-ros-citrate"], _direction_listing(THREAD_ID, OBJECTIVE_ID)),
])
def test_an_ambiguous_or_non_string_advances_fails_and_nothing_is_written(tmp_path, advances, listing):
    """Apply a review whose task scope advances, per case, an ID the direction lists both as a thread and as an
    objective, or a list instead of a string. Each raises a ValueError naming `advances`, and the store holds
    exactly the records it held before."""
    _, store, _ = _workspace(tmp_path, germinate_enabled=True)
    before = _records(store)

    with pytest.raises(ValueError, match="advances"):
        apply_review_result(parsed=_review_queueing(advances), prior_open_statements=[], user_id="jeff",
                            session_id="session", knowledge_store=store, direction=listing)

    assert _records(store) == before
