"""Test contract: an investigation that fails runs once more and, if it fails again, reaches the person it was for. The background worker returns a first failure to pending with one attempt counted, under the hourly throttle on inferred launches, and leaves a second failure, or any failure of a run that saved a finding, failed and not stale, so the consumer's next session pull reports it once, in the wording of where the task came from, and no other person's pull reports it. A retry that succeeds is delivered as any result is.

How: queue a session investigation, run real worker ticks with a scripted investigator, and read the saved status and session greetings. Seed a historical failure directly to verify its original wording without reactivating a retired job.
Out of scope: why a real investigation fails, and that the real investigators keep the ID of a finding saved by a run that then raised, neither of which a scripted stand-in can show.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from opal.agentic_analysis.background_investigator import TaskScope
from opal.background_worker import BackgroundWorker
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.project_config import ProjectConfig
from opal.session_integration import SessionManager

pytestmark = pytest.mark.gate

WORKSPACE_ID = "pilot"
START = datetime(2026, 11, 16, 12, tzinfo=timezone.utc)
CONSUMER = "jeff"
PEER = "lummy"
DESCRIPTION = "Compare NADPH-linked enzyme abundance between the zwf deletion and the parent strain."
STEP = timedelta(minutes=10)
# Longer than the hour within which the queue launches at most one inferred investigation per consumer.
PAST_THE_THROTTLE = timedelta(hours=1, minutes=1)


# ---------------------------------------------------------------------------
# Workspace: one store, one worker and one session manager on a shared clock
# ---------------------------------------------------------------------------

class _SteppedClock:
    """A clock that stands still until the test moves it."""

    def __init__(self, start: datetime):
        self.at = start

    def now(self) -> datetime:
        return self.at

    def advance(self, gap: timedelta = STEP) -> None:
        self.at += gap


class _Context:
    def __init__(self, root: Path):
        self.workspace_id, self.root = WORKSPACE_ID, root
        self.store = KnowledgeStore(str(root / "knowledge_store.jsonl"))
        self.sessions_dir = root / "sessions"


class _Registry:
    """One workspace whose project.yaml names the two researchers and switches no stage on."""

    def __init__(self, context: _Context):
        self.context = context
        document = {
            "project": {"name": WORKSPACE_ID, "description": "Redox study."},
            "paths": {"data": "./data", "schemas": "./schemas", "data_root": "./store"},
            "users": {CONSUMER: {"role": "proteomics lead"}, PEER: {"role": "metabolomics lead"}},
        }
        (context.root / "project.yaml").write_text(yaml.safe_dump(document))

    def get(self, workspace_id):
        return self.context

    def iter_contexts(self):
        yield WORKSPACE_ID, self.context

    def reload_project_config(self, workspace_id):
        return ProjectConfig(str(self.context.root))


FINDING = "NADPH-linked enzymes are 1.8-fold higher in the zwf deletion than in the parent strain."


class _StandInInvestigator:
    """Stands in for the investigator's model-driven run; each run takes the next behaviour from its script.

    "raise" raises, as a provider error would. "save then raise" saves a finding and then raises, as a run whose
    wrap-up model call fails after its store_write does. "save" saves a finding and returns its ID. "return a
    non-finding" saves an observation and returns its ID. Once the script runs out every run raises. Like the real
    investigator it keeps the ID of the finding a run saved in `last_finding_id`, and it counts its runs.
    """

    def __init__(self, store: KnowledgeStore, script: tuple[str, ...]):
        self.store, self.script = store, list(script)
        self.runs = 0
        self.last_finding_id = None

    def investigate(self, scope):
        behaviour = self.script[self.runs] if self.runs < len(self.script) else "raise"
        self.runs += 1
        self.last_finding_id = None
        if behaviour == "return a non-finding":
            return self.store.write_entry("observation", FINDING, "system")
        if behaviour in ("save", "save then raise"):
            self.last_finding_id = self.store.write_entry("finding", FINDING, "system")
        if behaviour == "save":
            return self.last_finding_id
        raise RuntimeError("stand-in investigator failure")


class _Workspace:
    def __init__(self, root: Path, script: tuple[str, ...] = ()):
        self.clock = _SteppedClock(START)
        self.context = _Context(root)
        self.store = self.context.store
        self.investigator = _StandInInvestigator(self.store, script)
        self.worker = BackgroundWorker(_Registry(self.context), lambda _: self.investigator,
                                       clock=self.clock.now, raise_workspace_errors=True)
        self.manager = SessionManager(self.store, {}, [], self.context.sessions_dir,
                                      workspace_root=root, clock=self.clock.now)

    def run_failing_tick(self, gap: timedelta = STEP) -> None:
        """One worker tick that completes no task, whether or not an investigation runs; then the clock moves."""
        assert self.worker.tick() == 0
        self.clock.advance(gap)

    def task(self, entry_id: str):
        return self.store.get_entry(entry_id)

    def pull(self, user_id: str) -> str:
        """Open a session for the user with session_start and return its greeting."""
        greeting = self.manager.start_session(user_id)
        self.clock.advance()
        return greeting


def _queue_investigation(store: KnowledgeStore, *, source: str, metadata: dict) -> str:
    """Write an investigation in the format used by the specified producer."""
    scope = TaskScope(description=DESCRIPTION, consumer=CONSUMER, benefit="It bounds the redox question.",
                      required_data=[], estimated_cost="light", source=source)
    content = json.dumps({"pending_investigation": True, "scope": asdict(scope)})
    return store.write_entry("background_task", content, "system", metadata=metadata)


# Where a task came from, as its writer records it, and how the briefing says it did not complete.
ORIGINS = {
    "requested in a session": ("explicit", {"session_id": "s-1"}, "Your investigation did not complete"),
    "inferred by a session review": ("inferred", {"session_id": "s-1"},
                                     "An investigation started from your prior session did not complete"),
    "historical Germinate step": ("inferred", {"origin": "germinate", "thread_id": "thread-redox",
                                               "investigation_status": "failed", "investigation_attempts": 2},
                                    "An investigation started from the team's open work did not complete"),
}


def _failed_investigation(tmp_path: Path, origin: str = "requested in a session") -> tuple[_Workspace, str]:
    """A retired job already failed. Live jobs exhaust both attempts outside the inferred launch throttle."""
    workspace = _Workspace(tmp_path)
    source, metadata, lead = ORIGINS[origin]
    _queue_investigation(workspace.store, source=source, metadata=metadata)
    if metadata.get("investigation_status") != "failed":
        workspace.run_failing_tick(PAST_THE_THROTTLE)
        workspace.run_failing_tick()
        assert workspace.investigator.runs == 2
    return workspace, f"{lead}: {DESCRIPTION}"


# ---------------------------------------------------------------------------
# A failed investigation is reported, once, to its consumer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("origin", ORIGINS)
def test_the_consumers_next_pull_reports_the_failed_investigation(tmp_path, origin):
    """Each live or historical failed investigation reaches Jeff with its original attribution and description."""
    workspace, failure_line = _failed_investigation(tmp_path, origin)
    greeting = workspace.pull(CONSUMER)
    assert failure_line in greeting


def test_a_peers_pull_does_not_report_it_and_leaves_it_for_the_consumer(tmp_path):
    """Fail Jeff's investigation twice, so it is failed and not only awaiting its retry, then open Lummy's session
    and after it Jeff's. Lummy's greeting must not mention the task at all, and Jeff's must still carry the failure
    line, so a peer's pull neither shows it nor uses it up."""
    workspace, failure_line = _failed_investigation(tmp_path)
    peer_greeting = workspace.pull(PEER)
    consumer_greeting = workspace.pull(CONSUMER)
    assert DESCRIPTION not in peer_greeting and failure_line in consumer_greeting


def test_the_consumers_following_pull_does_not_repeat_it(tmp_path):
    """Fail Jeff's investigation twice, so it is failed and not only awaiting its retry, and open two of Jeff's
    sessions in turn. The first greeting must carry the failure line and the second must not mention the task,
    because the first pull's cursor moved past the failure."""
    workspace, failure_line = _failed_investigation(tmp_path)
    first_greeting = workspace.pull(CONSUMER)
    second_greeting = workspace.pull(CONSUMER)
    assert failure_line in first_greeting and DESCRIPTION not in second_greeting


# ---------------------------------------------------------------------------
# A first failure runs once more
# ---------------------------------------------------------------------------

def test_a_first_failure_returns_the_task_to_pending_with_one_attempt(tmp_path):
    """Queue one requested investigation for Jeff and fail it in one worker tick. The task must be pending again
    with investigation_attempts 1, keep the error, carry no completed_at, and not be stale, so it can be claimed for
    its second run."""
    workspace = _Workspace(tmp_path)
    task_id = _queue_investigation(workspace.store, source="explicit", metadata={"session_id": "s-1"})
    workspace.run_failing_tick()
    task = workspace.task(task_id)
    assert _retry_state(task) == ("pending", 1, "stand-in investigator failure", None, False)


def test_a_requested_tasks_retry_runs_on_the_next_tick(tmp_path):
    """Queue one requested investigation for Jeff and run two worker ticks ten minutes apart. The investigator must
    have run twice and the task must be failed with two attempts, because a requested task is not under the hourly
    throttle on inferred launches."""
    workspace = _Workspace(tmp_path)
    task_id = _queue_investigation(workspace.store, source="explicit", metadata={"session_id": "s-1"})
    workspace.run_failing_tick()
    workspace.run_failing_tick()
    task = workspace.task(task_id)
    assert workspace.investigator.runs == 2 and _status_and_attempts(task) == ("failed", 2)


def test_an_inferred_tasks_retry_waits_an_hour_from_its_first_launch(tmp_path):
    """Queue one investigation a session review inferred for Jeff and fail it at noon. A tick at 12:59 must not run
    it again, since the first run's start still counts toward the one inferred launch per consumer per hour; a tick
    at 13:01 must run it, leaving it failed with two attempts."""
    workspace = _Workspace(tmp_path)
    task_id = _queue_investigation(workspace.store, source="inferred", metadata={"session_id": "s-1"})
    workspace.run_failing_tick(timedelta(minutes=59))
    workspace.run_failing_tick(timedelta(minutes=2))
    runs_within_the_hour = workspace.investigator.runs
    workspace.run_failing_tick()
    task = workspace.task(task_id)
    assert runs_within_the_hour == 1 and workspace.investigator.runs == 2
    assert _status_and_attempts(task) == ("failed", 2)


def test_a_claim_that_ages_out_neither_counts_nor_resets_an_attempt(tmp_path):
    """Queue one requested investigation for Jeff whose claim ages out, as a crashed worker's would, before each of
    two failing ticks. After the first tick the task must be pending with one attempt, so the aged-out claim counted
    none; after the second it must be failed with two, so the aged-out claim between the runs did not reset the
    count."""
    workspace = _Workspace(tmp_path)
    task_id = _queue_investigation(workspace.store, source="explicit", metadata={"session_id": "s-1"})
    _age_out_a_claim(workspace, task_id)
    workspace.run_failing_tick()
    after_first = _status_and_attempts(workspace.task(task_id))
    _age_out_a_claim(workspace, task_id)
    workspace.run_failing_tick()
    assert after_first == ("pending", 1) and _status_and_attempts(workspace.task(task_id)) == ("failed", 2)


def test_a_task_awaiting_its_retry_is_shown_as_queued_and_its_final_failure_once(tmp_path):
    """Fail Jeff's requested investigation once and open Jeff's session, then fail it again and open two more of
    Jeff's sessions. The first greeting must say the investigation is queued and not that it did not complete; the
    second must carry the failure line; the third must not mention the task, so the final failure is shown once."""
    workspace = _Workspace(tmp_path)
    _queue_investigation(workspace.store, source="explicit", metadata={"session_id": "s-1"})
    workspace.run_failing_tick()
    awaiting_retry = workspace.pull(CONSUMER)
    workspace.run_failing_tick()
    after_failure, following = workspace.pull(CONSUMER), workspace.pull(CONSUMER)
    failure_line = f"Your investigation did not complete: {DESCRIPTION}"
    assert f"Your investigation is queued: {DESCRIPTION}" in awaiting_retry
    assert "did not complete" not in awaiting_retry
    assert failure_line in after_failure and DESCRIPTION not in following


def _status_and_attempts(task) -> tuple:
    return task.metadata.get("investigation_status"), task.metadata.get("investigation_attempts")


def _retry_state(task) -> tuple:
    metadata = task.metadata
    return (metadata.get("investigation_status"), metadata.get("investigation_attempts"),
            metadata.get("investigation_error"), metadata.get("completed_at"), task.stale)


def _age_out_a_claim(workspace: _Workspace, task_id: str) -> None:
    """Leave the task executing with a start older than the worker's stale threshold, as a crashed worker would."""
    started_at = (workspace.clock.now() - timedelta(hours=2)).isoformat()
    workspace.store.update_entry_metadata_fields(task_id, {"investigation_status": "executing",
                                                           "started_at": started_at})


# ---------------------------------------------------------------------------
# A run that saved a finding is not run again; a retry that succeeds is delivered
# ---------------------------------------------------------------------------

def test_a_run_that_saved_a_finding_before_it_raised_fails_without_a_retry(tmp_path):
    """Queue one requested investigation for Jeff whose stand-in saves a finding and then raises, and tick again an
    hour later. The task must be failed after one run with one attempt recorded and the saved finding named, the
    later tick must not run it again, and the store must hold one finding, because a retry would save a second
    beside the first."""
    workspace = _Workspace(tmp_path, script=("save then raise", "save"))
    task_id = _queue_investigation(workspace.store, source="explicit", metadata={"session_id": "s-1"})
    workspace.run_failing_tick(PAST_THE_THROTTLE)
    workspace.run_failing_tick()
    task = workspace.task(task_id)
    findings = workspace.store.read_entries(entry_type="finding")
    assert workspace.investigator.runs == 1 and _status_and_attempts(task) == ("failed", 1)
    assert [finding.entry_id for finding in findings] == [task.metadata["investigation_finding_id"]]


def test_a_run_that_returned_a_saved_report_the_worker_rejects_fails_without_a_retry(tmp_path):
    """Queue one requested investigation for Jeff whose stand-in returns the ID of an observation it saved, so the
    worker raises after the run returned, and tick again. The task must be failed after one run with one attempt,
    as for any failure that follows a saved report."""
    workspace = _Workspace(tmp_path, script=("return a non-finding", "save"))
    task_id = _queue_investigation(workspace.store, source="explicit", metadata={"session_id": "s-1"})
    workspace.run_failing_tick()
    workspace.run_failing_tick()
    assert workspace.investigator.runs == 1 and _status_and_attempts(workspace.task(task_id)) == ("failed", 1)


def test_a_retry_that_succeeds_completes_the_task_and_delivers_its_result(tmp_path):
    """Queue one requested investigation for Jeff that raises on its first run and saves a finding on its retry,
    then open Jeff's session. The task must be completed, keeping the first run's attempt count and error, and the
    greeting must carry the finding without a failure line."""
    workspace = _Workspace(tmp_path, script=("raise", "save"))
    task_id = _queue_investigation(workspace.store, source="explicit", metadata={"session_id": "s-1"})
    workspace.run_failing_tick()
    assert workspace.worker.tick() == 1
    workspace.clock.advance()
    greeting = workspace.pull(CONSUMER)
    metadata = workspace.task(task_id).metadata
    assert _status_and_attempts(workspace.task(task_id)) == ("completed", 1)
    assert metadata["investigation_error"] == "stand-in investigator failure"
    assert FINDING in greeting and "did not complete" not in greeting
