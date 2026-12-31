"""Test contract: a session review is shown the workspace's team, read again for every review, a task it queues for a listed colleague is owned by that colleague and names the speaker as who asked, a `for_user` that is empty or names the speaker means the speaker, any other `for_user` that is not a listed person fails the review before anything is written, and the owner, not the requester, is told about the work, by the requester's name.

How: build a workspace whose project.yaml lists erin, jeff and lummy, close lummy's session through the review's production path with a stand-in for the model call that records the prompt or returns a hand-built review, then run the queued task through the real BackgroundWorker and open each person's next session to read the greeting.
Out of scope: whether a model returns `for_user` when a person asks for a colleague, which the capability profile's C6 measures, and how the investigator reads and credits a task that names its requester, which test_task_owner.py covers.
"""

from __future__ import annotations

import json

import pytest
import yaml

import opal.intent_review as intent_review
from opal.background_worker import BackgroundWorker
from opal.intent_review import apply_review_result
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.project_config import ProjectConfig
from opal.session_integration import SessionManager
from tests.components.agentic_analysis.background_executor.test_background_worker import _FakeContext, _FakeRegistry
from tests.components.intent_extraction.test_task_owner import _scripted_investigator

pytestmark = pytest.mark.gate

TEAM = ("erin", "jeff", "lummy")
DESCRIPTION = "Audit which accession and locus identify the GnuR regulator in the proteomics workbook."
TRANSCRIPT = [
    {"role": "user", "content": "#question Run a small audit of the GnuR identity. This belongs to erin; "
                                "deliver the result to erin only."},
]


class _PromptCaptured(Exception):
    """Raised by the prompt-capturing stand-in once it has recorded the review's task prompt."""


class _PrivateFindingInvestigator:
    """A stand-in investigator that saves one finding private to lummy and returns its ID.

    The production investigator always writes workspace scope, so this is the only way to put a finding
    private to the requester behind a task's delivery.
    """

    def __init__(self, store):
        self._store = store

    def investigate(self, scope):
        return self._store.write_entry("finding", "GnuR is Q88HE5/PP_3415 in this workbook.", "lummy",
                                       share_scope="private")


def _workspace(tmp_path, users=TEAM) -> tuple[SessionManager, KnowledgeStore]:
    """A workspace whose project.yaml lists `users` and leaves Germinate disabled, with its manager and store."""
    _write_project(tmp_path, users)
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    manager = SessionManager(store, {}, [], tmp_path / "sessions", project_config=ProjectConfig(str(tmp_path)),
                             workspace_root=tmp_path)
    return manager, store


def _write_project(tmp_path, users) -> None:
    project = {"users": {user_id: {"role": "researcher"} for user_id in users}, "germinate": {"enabled": False}}
    (tmp_path / "project.yaml").write_text(yaml.safe_dump(project))


def _review_for(for_user, source: str = "explicit") -> dict:
    """A review whose one task scope carries `for_user`, or no `for_user` key when it is "absent"."""
    scope = {"description": DESCRIPTION, "benefit": "Erin plans the next strain build on it.",
             "required_data": [], "estimated_cost": "light", "source": source}
    if for_user != "absent":
        scope["for_user"] = for_user
    return {"new_statements": [], "resolutions": [], "merges": [], "implicit_intents": [],
            "task_scopes": [scope], "cross_user_links": [], "no_new_work": False}


def _close_lummys_session(manager, monkeypatch, review: dict) -> None:
    """Close lummy's session through the production path, with a stand-in model call that returns `review`.

    The stand-in proves what the review does with an answer, nothing about what a model would answer.
    """
    monkeypatch.setattr(intent_review, "llm_call", lambda **kwargs: review)
    manager._run_intent_review("lummy", "session-review", TRANSCRIPT, set())


def _capture_task_prompt(manager, monkeypatch) -> str:
    captured = {}

    def capture(**kwargs):
        captured["task_prompt"] = kwargs["task_prompt"]
        raise _PromptCaptured

    monkeypatch.setattr(intent_review, "llm_call", capture)
    with pytest.raises(_PromptCaptured):
        manager._run_intent_review("lummy", "session-prompt", TRANSCRIPT, set())
    return captured["task_prompt"]


def _queued_scope(store) -> dict:
    (task,) = store.read_entries(entry_type="background_task", viewer="lummy")
    return json.loads(task.content)["scope"]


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


def _replay_in_restarted_manager(tmp_path, store, monkeypatch, session_id: str) -> None:
    def no_model_call(**kwargs):
        raise AssertionError("a prepared review must not call the model again")

    monkeypatch.setattr(intent_review, "llm_call", no_model_call)
    restarted = SessionManager(store, {}, [], tmp_path / "sessions", project_config=ProjectConfig(str(tmp_path)),
                               workspace_root=tmp_path)
    restarted._run_intent_review("lummy", session_id, [], set())


def _run_worker(store, investigator) -> None:
    BackgroundWorker(_FakeRegistry([_FakeContext("test", store)]), build_investigator=lambda context: investigator).tick()


def _greetings(tmp_path, store) -> dict[str, str]:
    """Each person's greeting at an explicit session start in a freshly built manager."""
    manager = SessionManager(store, {}, [], tmp_path / "sessions", project_config=ProjectConfig(str(tmp_path)),
                             workspace_root=tmp_path)
    return {user_id: manager.start_session(user_id) for user_id in TEAM}


def test_the_review_is_shown_the_team_with_the_speaker_marked(tmp_path, monkeypatch):
    """Close lummy's session in a workspace whose project.yaml lists erin, jeff and lummy. The review's task
    prompt holds a Team members section listing all three, lummy marked as the speaker; `for_user` itself is
    defined in the system prompt's task_scopes shape, so the section holds the list alone."""
    manager, _ = _workspace(tmp_path)

    prompt = _capture_task_prompt(manager, monkeypatch)

    assert "## Team members\n- erin\n- jeff\n- lummy (the speaker)\n\n" in prompt


def test_the_team_never_lists_system_or_the_agent(tmp_path, monkeypatch):
    """Close lummy's session in a workspace whose project.yaml also lists `system` and `agent` as users. The
    Team members section lists only erin, jeff and lummy, because neither ID is a person."""
    manager, _ = _workspace(tmp_path, users=(*TEAM, "system", "agent"))

    prompt = _capture_task_prompt(manager, monkeypatch)

    assert "## Team members\n- erin\n- jeff\n- lummy (the speaker)\n\n" in prompt


def test_a_change_to_the_team_takes_effect_at_the_next_review(tmp_path, monkeypatch):
    """Build the manager while project.yaml lists jeff and lummy, then add erin without building a new manager.
    The next review's Team members section lists erin, because the project config is read again for every
    review."""
    manager, _ = _workspace(tmp_path, users=("jeff", "lummy"))
    _write_project(tmp_path, TEAM)

    prompt = _capture_task_prompt(manager, monkeypatch)

    assert "## Team members\n- erin\n- jeff\n- lummy (the speaker)\n\n" in prompt


def test_a_scope_for_a_colleague_is_owned_by_them_and_names_the_speaker_as_requester(tmp_path, monkeypatch):
    """Close lummy's session with a review whose task scope says `for_user: erin`. The queued task's scope names
    erin as its consumer and lummy as `requested_by`."""
    manager, store = _workspace(tmp_path)

    _close_lummys_session(manager, monkeypatch, _review_for("erin"))

    scope = _queued_scope(store)
    assert (scope["consumer"], scope["requested_by"]) == ("erin", "lummy")


@pytest.mark.parametrize("for_user", [None, "absent", "", "lummy"])
def test_a_scope_without_a_colleague_is_queued_for_the_speaker_as_before(tmp_path, monkeypatch, for_user):
    """Close lummy's session with a review whose task scope has `for_user` null, no such key, empty, or naming
    lummy herself; all four mean the result is the speaker's, so none fails the review. The queued scope
    is exactly the six fields every review-queued task carried before, with lummy as its consumer and no
    `requested_by`."""
    manager, store = _workspace(tmp_path)

    _close_lummys_session(manager, monkeypatch, _review_for(for_user))

    assert _queued_scope(store) == {"description": DESCRIPTION, "consumer": "lummy",
                                    "benefit": "Erin plans the next strain build on it.", "required_data": [],
                                    "estimated_cost": "light", "source": "explicit"}


@pytest.mark.parametrize("for_user", ["maria", "Erin", "system", "agent", ["erin"]])
def test_a_for_user_that_is_not_a_listed_colleague_fails_and_nothing_is_written(tmp_path, monkeypatch, for_user):
    """Close lummy's session with a review whose task scope names, per case, someone not on the team, erin's ID
    in another case than listed, `system`, `agent`, or a list instead of a user ID. The review raises a ValueError naming
    `for_user`, and the store holds exactly the records it held before."""
    manager, store = _workspace(tmp_path)
    before = store.count()

    with pytest.raises(ValueError, match="for_user"):
        _close_lummys_session(manager, monkeypatch, _review_for(for_user))

    assert store.count() == before


@pytest.mark.parametrize("non_person", ["system", "agent"])
def test_a_non_person_is_rejected_even_when_a_team_lists_it(tmp_path, non_person):
    """Apply a review directly, as a replayed journal does, with a team that lists `non_person` beside erin and
    a task scope for that ID. The review raises a ValueError naming `for_user` and writes nothing, because
    a result is never for an actor that is not a person."""
    _, store = _workspace(tmp_path)
    before = store.count()

    with pytest.raises(ValueError, match="for_user"):
        apply_review_result(parsed=_review_for(non_person), prior_open_statements=[], user_id="lummy",
                            session_id="session", knowledge_store=store, team_members=("erin", non_person))

    assert store.count() == before


def test_a_replayed_review_checks_for_user_against_the_team_it_was_shown(tmp_path, monkeypatch):
    """Let lummy's journaled review prepare a task scope for erin, then fail before writing. Remove erin from
    project.yaml and replay the review in a restarted manager without a model call. The task is written for
    erin, because the replay checks the answer against the team its journal kept."""
    manager, store = _workspace(tmp_path)
    session_id = _interrupt_journaled_review(manager, store, monkeypatch, _review_for("erin"))
    _write_project(tmp_path, ("jeff", "lummy"))

    _replay_in_restarted_manager(tmp_path, store, monkeypatch, session_id)

    assert _queued_scope(store)["consumer"] == "erin"


def test_the_owner_is_told_who_asked_while_the_work_is_queued(tmp_path, monkeypatch):
    """Close lummy's session with a review whose explicit task scope is for erin, and open everyone's next
    session before the worker runs. Erin's greeting says the queued investigation is Lummy's, not hers, and
    lummy's and jeff's greetings say nothing is ready."""
    manager, store = _workspace(tmp_path)
    _close_lummys_session(manager, monkeypatch, _review_for("erin"))

    greetings = _greetings(tmp_path, store)

    assert greetings["erin"] == f"Welcome back. Lummy's investigation is queued: {DESCRIPTION}"
    assert greetings["lummy"] == greetings["jeff"] == "Welcome back. Nothing new is ready for you."


def test_a_finished_request_for_a_colleague_reaches_the_colleague_alone(tmp_path, monkeypatch):
    """Close lummy's session with a review whose explicit task scope is for erin, let the real worker run it
    with the production investigator scripted to save one report, and open everyone's next session. Erin's
    greeting introduces the report as Lummy's investigation, and lummy's and jeff's say nothing is ready. The
    investigator's model turns are scripted, so this proves the routing and wording, not a model's report."""
    manager, store = _workspace(tmp_path)
    _close_lummys_session(manager, monkeypatch, _review_for("erin"))
    investigator, _ = _scripted_investigator(store, tmp_path, monkeypatch, "adaptive")

    _run_worker(store, investigator)
    greetings = _greetings(tmp_path, store)

    assert greetings["erin"].startswith("Welcome back. Lummy's investigation is complete: Measured value is 42")
    assert greetings["lummy"] == greetings["jeff"] == "Welcome back. Nothing new is ready for you."


def test_an_inferred_result_for_a_colleague_names_the_session_it_came_from(tmp_path, monkeypatch):
    """Close lummy's session with a review whose inferred task scope is for erin, and let the real worker run it
    with the production investigator scripted to save one report. Erin's greeting says the investigation
    started from Lummy's session, not from her own, because the session was lummy's, and warns that the finding,
    which the system wrote and nobody has reviewed, is pending review. Lummy's and jeff's say nothing is ready."""
    manager, store = _workspace(tmp_path)
    _close_lummys_session(manager, monkeypatch, _review_for("erin", source="inferred"))
    investigator, _ = _scripted_investigator(store, tmp_path, monkeypatch, "adaptive")

    _run_worker(store, investigator)
    greetings = _greetings(tmp_path, store)

    (finding,) = store.read_entries(entry_type="finding", viewer="erin")
    assert (finding.source_user, finding.metadata["pending_review"]) == ("system", True)
    assert "The investigation started from Lummy's session is complete: Measured value is 42" in greetings["erin"]
    assert "pending review" in greetings["erin"].lower()
    assert greetings["lummy"] == greetings["jeff"] == "Welcome back. Nothing new is ready for you."


def test_a_finding_private_to_the_requester_is_not_shown_to_the_owner(tmp_path, monkeypatch):
    """Close lummy's session with a review whose task scope is for erin, and let the real worker run it with a
    stand-in investigator that saves a finding private to lummy. The worker addresses the finding's delivery to
    erin, yet erin's greeting says nothing is ready, because session start reads only what erin may see. The
    production investigator cannot write a private finding, so this proves delivery's existing viewer check
    holds for a task owned by someone other than its requester, not that an investigation could produce one."""
    manager, store = _workspace(tmp_path)
    _close_lummys_session(manager, monkeypatch, _review_for("erin"))

    _run_worker(store, _PrivateFindingInvestigator(store))
    (finding,) = store.read_entries(entry_type="finding", viewer="lummy")
    greetings = _greetings(tmp_path, store)

    assert finding.share_scope == "private" and finding.metadata["delivery"]["recipient_user_ids"] == ["erin"]
    assert greetings["erin"] == "Welcome back. Nothing new is ready for you."
