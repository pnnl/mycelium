"""Test contract: Germinate uses the current planner, stays in observation mode unless configured, and isolates workspace failures.

How: drive scheduled and manual worker drains against real stores and reloaded project files. Script every model response.
Out of scope: model judgment, production registry discovery and Signal's authorization policy.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from opal.background_worker import BackgroundWorker
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking import pollinate
from opal.networking.planning_wake import pending
from opal.project_config import ProjectConfig
from tests.infrastructure.cycle_sequence_support import CountingModel

pytestmark = pytest.mark.gate

WORKSPACE_ID = "pilot"
# The stand-in files each batch under this objective and prepares its one message for jeff.
OBJECTIVE = {"id": "redox", "outcome": "Explain NADPH supply after the zwf deletion.", "priority": "high"}


class _Context:
    def __init__(self, root: Path, workspace_id: str = WORKSPACE_ID):
        self.workspace_id, self.root = workspace_id, root
        self.store = KnowledgeStore(str(root / "knowledge_store.jsonl"))
        self.sessions_dir = root / "sessions"


class _Registry:
    """One workspace whose project.yaml is read again on every reload, as the production registry reads it."""

    def __init__(self, context: _Context, config_dir: Path):
        self.context, self.config_dir = context, config_dir

    def get(self, workspace_id):
        return self.context

    def iter_contexts(self):
        yield WORKSPACE_ID, self.context

    def reload_project_config(self, workspace_id):
        return ProjectConfig(str(self.config_dir))

    def reload_root_project_config(self):
        return ProjectConfig(str(self.config_dir))


class _Registries:
    """Several workspaces, each with its own project.yaml read again on every reload; the first holds the global
    switch."""

    def __init__(self, workspaces: list["_Workspace"]):
        self.workspaces = {workspace.context.workspace_id: workspace for workspace in workspaces}

    def get(self, workspace_id):
        return self.workspaces[workspace_id].context

    def iter_contexts(self):
        for workspace_id, workspace in self.workspaces.items():
            yield workspace_id, workspace.context

    def reload_project_config(self, workspace_id):
        return ProjectConfig(str(self.workspaces[workspace_id].config_dir))

    def reload_root_project_config(self):
        return ProjectConfig(str(next(iter(self.workspaces.values())).config_dir))


class _Workspace:
    def __init__(self, tmp_path: Path, monkeypatch, *, germinate, model: CountingModel | None = None,
                 workspace_id: str = WORKSPACE_ID, pollinate_here: bool = True):
        self.config_dir = tmp_path / "distro"
        self.config_dir.mkdir(parents=True)
        self.write_config(germinate=germinate, pollinate_here=pollinate_here)
        self.context = _Context(tmp_path / "workspace", workspace_id)
        self.store, self.root = self.context.store, self.context.root
        self.model = model or CountingModel(recipient="jeff")
        monkeypatch.setattr(pollinate, "complete_structured", self.model)
        self.worker = BackgroundWorker(_Registry(self.context, self.config_dir), build_investigator=lambda ctx: None,
                                       config={"pollinate_enabled": True})

    def write_config(self, *, germinate, pollinate_globally: bool = True, pollinate_here: bool = True,
                     planning: dict | None = None) -> None:
        """Write project.yaml with Pollinate on and no schedule, so only the test queues Pollinate work."""
        document = {
            "project": {"name": "pilot", "description": "Redox study.", "objectives": [OBJECTIVE]},
            "paths": {"data": "./data", "schemas": "./schemas", "data_root": "./store"},
            "users": {"jeff": {"role": "proteomics lead"}, "lummy": {"role": "metabolomics lead"}},
            "pollinate": {"enabled": pollinate_here},
            "background_worker": {"pollinate_enabled": pollinate_globally},
            "germinate": germinate,
        }
        if planning is not None:
            document["planning"] = planning
        (self.config_dir / "project.yaml").write_text(yaml.safe_dump(document))

    def write_unparsable_config(self) -> None:
        """Overwrite project.yaml with a mapping left unclosed, as a mistaken edit leaves it, so the real reader
        raises a YAML error on every reload. Removing the file would not show that failure: the production
        registry reloads the root configuration for a workspace whose own project.yaml is missing."""
        (self.config_dir / "project.yaml").write_text("project: {name: pilot\n")

    def queue_pollinate(self, text: str) -> str:
        self.store.write_entry("finding", text, "lummy")
        return pollinate.run_pollinate_impl(self.store, self.root, "test")["task_entry_id"]

    def queue_held_back(self, *texts: str) -> list[str]:
        """Write findings by lummy that await review and queue one Pollinate task over them; return their IDs."""
        findings = [self.store.write_entry("finding", text, "lummy", metadata=dict(pending_review=True))
                    for text in texts]
        pollinate.run_pollinate_impl(self.store, self.root, "test")
        return findings

    def germination_tasks(self) -> list:
        return [row for row in self.store.read_entries(entry_type="background_task")
                if json.loads(row.content).get("pending_germination") is True]

    def routing_queued(self, result_id: str) -> bool:
        return self.store.get_publication("deliver-organization:" + result_id, "0") is not None

    def inbox_recipients(self) -> list[str]:
        rows = [json.loads(line) for path in sorted((self.root / "inbox").glob("*.jsonl"))
                for line in path.read_text().splitlines() if line.strip()]
        return [row["recipient_user_id"] for row in rows]


@pytest.mark.parametrize("manual", [False, True])
def test_germinate_without_planning_observes_on_each_worker_start(tmp_path, monkeypatch, manual):
    """A tick or one-shot run processes each new batch once, including after restart. Neither grants contact."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": True})
    for text in ("A first report arrived.", "A second report arrived."):
        task_id = workspace.queue_pollinate(text)
        worker = _worker_at(workspace, datetime.now(timezone.utc))
        if manual:
            outcome = worker.run_pollination_once(WORKSPACE_ID)
            assert outcome["status"] == "completed"
            assert outcome.get("germinate") == {"status": "no_change"}
        else:
            assert worker.tick() == 1
        assert workspace.store.get_entry(task_id).metadata["pollination_status"] == "completed"

    workspace.worker.tick()

    receipts = [json.loads(row.content) for row in workspace.store.read_entries(entry_type="relationship")
                if row.metadata.get("origin") == "planning_wake"]
    assert [(row["consumer"], row["outcome"]) for row in receipts] == [("germinate", "no_change")] * 2
    assert workspace.model.stages == ["thread_batch_synthesis", "germinate_decision"] * 2
    assert workspace.germination_tasks() == _routing_tasks(workspace.store) == workspace.inbox_recipients() == []


@pytest.mark.parametrize("actor,purpose", [("jeff", "invite"), ("agent", "job")])
def test_observation_records_requests_without_carrying_them(tmp_path, monkeypatch, actor, purpose):
    """An invitation or investigation proposal survives as a journal request. Nothing reaches an inbox, and the
    only background tasks in the store, whatever their status, are Pollinate's, so no job waits even on hold."""
    model = CountingModel(recipient="jeff", step_actors=(actor,), agent_result_for="jeff")
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": True}, model=model)
    workspace.queue_pollinate("The record dates need checking.")

    workspace.worker.tick()
    workspace.worker.tick()

    steps = [step for row in workspace.store.read_entries(entry_type="relationship")
             if row.metadata.get("origin") == "planning_decision" for step in json.loads(row.content)["steps"]]
    other_tasks = [row for row in workspace.store.read_entries(entry_type="background_task")
                   if "pending_pollination" not in json.loads(row.content)]
    assert [(step["actor"], step["purpose"]) for step in steps] == [(actor, purpose)]
    assert workspace.inbox_recipients() == []
    assert other_tasks == []


def test_old_queue_and_quiet_interval_cannot_start_another_run(tmp_path, monkeypatch):
    """A saved second look and an elapsed one-day setting cannot trigger work beyond the new batch's receipt."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": True, "second_look_days": 1})
    content = json.dumps(dict(pending_germination=True, organization_ids=[], released=[]))
    metadata = dict(germination_status="pending", germination_attempts=0, pollinate_eligible=False)
    old = workspace.store.write_entry("background_task", content, "system", metadata=metadata)
    original = workspace.store.get_entry(old).to_dict()
    workspace.queue_pollinate("A shared report needs review.")

    workspace.worker.tick()
    _worker_at(workspace, datetime.now(timezone.utc) + timedelta(days=2)).tick()

    assert [row.to_dict() for row in workspace.germination_tasks()] == [original]
    assert workspace.model.stages == ["thread_batch_synthesis", "germinate_decision"]
    assert workspace.inbox_recipients() == []


def test_observation_retains_the_activation_id_read_by_previous_workers(tmp_path, monkeypatch):
    """The prior worker recognizes this exact receipt and pauses on rollback. An upgrade leaves it unchanged."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": True})
    workspace.worker.tick()
    receipt = workspace.store.get_publication("mycelium-plan:activation:v1", "worker")

    workspace.write_config(germinate={"enabled": True}, planning={"mode": "observe"})
    workspace.worker.tick()

    assert receipt is not None
    assert workspace.store.get_entry(receipt.entry_id).to_dict() == receipt.to_dict()


def test_enabling_germinate_during_synthesis_does_not_authorize_contact(tmp_path, monkeypatch):
    """Switch from Pollinate-only to observing during synthesis. Both the delivery queue and inbox stay empty."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": False})
    workspace.queue_pollinate("A report awaiting a decision.")

    def enable_planning(prompt, **options):
        answer = workspace.model(prompt, **options)
        workspace.write_config(germinate={"enabled": True})
        return answer

    monkeypatch.setattr(pollinate, "complete_structured", enable_planning)
    workspace.worker.tick()

    assert workspace.model.stages == ["thread_batch_synthesis"]
    assert _routing_tasks(workspace.store) == workspace.inbox_recipients() == []


def test_enabling_germinate_during_routing_blocks_inbox_writes(tmp_path, monkeypatch):
    """An in-flight Pollinate-only answer has no authority to contact a recipient after the switch."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": False})
    workspace.queue_pollinate("A report awaiting a decision.")

    def enable_planning(prompt, **options):
        answer = workspace.model(prompt, **options)
        if workspace.model.stages[-1] == "recipient_message_policy":
            workspace.write_config(germinate={"enabled": True})
        return answer

    monkeypatch.setattr(pollinate, "complete_structured", enable_planning)
    workspace.worker.tick()

    assert workspace.model.stages == ["thread_batch_synthesis", "recipient_message_policy"]
    assert workspace.inbox_recipients() == []


@pytest.mark.parametrize("upgrade", [False, True])
def test_removing_the_activated_switch_pauses_pending_work(tmp_path, monkeypatch, upgrade):
    """Disable implicit observation or remove an explicit mode after upgrading. Both entry points hold the batch."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": True})
    workspace.worker.tick()
    if upgrade:
        workspace.write_config(germinate={"enabled": True}, planning={"mode": "active", "signal": False})
        workspace.worker.tick()
    workspace.write_config(germinate={"enabled": upgrade})
    workspace.queue_pollinate("A report awaiting a decision.")
    before = workspace.store.store_path.read_bytes()

    worker = _worker_at(workspace, datetime.now(timezone.utc))
    completed = worker.tick()
    manual = worker.run_pollination_once(WORKSPACE_ID)

    assert completed == 0 and manual["status"] == "paused"
    assert workspace.store.store_path.read_bytes() == before
    assert workspace.model.stages == []


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("operation, markers", [
    pytest.param(None, {"origin": "germinate"}, id="origin"),
    pytest.param(None, {"germinate_trial": True}, id="trial"),
    pytest.param("germinate-step:old", {}, id="step-operation"),
    pytest.param("imported-trial:germinate-step:old", {}, id="imported-operation"),
])
def test_retired_agent_work_stays_inert_without_blocking_a_later_investigation(
    tmp_path, monkeypatch, enabled, operation, markers,
):
    """Neither dispatcher may claim or recover past step jobs identified by metadata or either operation prefix."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": enabled})
    store = workspace.store
    investigator = _RecordingInvestigator(store)
    worker = BackgroundWorker(_Registry(workspace.context, workspace.config_dir),
                              build_investigator=lambda ctx: investigator, config={"pollinate_enabled": True})
    old = []
    for status in ("pending", "executing"):
        metadata = dict(markers, investigation_status=status)
        if status == "executing":
            metadata["started_at"] = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        content = _investigation_payload("Former agent step.")
        if operation:
            task = dict(output_id="task", entry_type="background_task", content=content, metadata=metadata)
            [key] = store.publish(operation + status, [task], source_user="system")
        else:
            key = store.write_entry("background_task", content, "system", metadata=metadata)
        old.append(store.get_entry(key))
    live = _write_pending_investigation(store)
    active = store.read_work_queue("investigation", ("pending", "executing"))

    worker.tick()
    worker.tick()

    assert [task.entry_id for task in active] == [live]
    assert [store.get_entry(row.entry_id).to_dict() for row in old] == [row.to_dict() for row in old]
    assert store.get_entry(live).metadata["investigation_status"] == "completed"
    assert investigator.investigated == ["Re-run the contrast."]


def test_a_review_reawakens_the_implicit_planner_and_scientific_model(tmp_path, monkeypatch):
    """Review one source after its batch. Each consumer revisits the thread once and leaves Signal pending."""
    from opal.knowledge.mycelium_model_runtime import run_model_batch
    from tests.components.knowledge.context_graph_evolution.mycelium_model_support import ScriptedReconciler

    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": True})
    [finding] = workspace.queue_held_back("A provisional report.")
    model = ScriptedReconciler()
    config = ProjectConfig(str(workspace.config_dir))

    def reconcile():
        return run_model_batch(workspace.store, workspace.root, config, WORKSPACE_ID, complete=model)["status"]

    workspace.worker.tick()
    assert reconcile() == "applied"
    _review(workspace.store, finding)
    workspace.worker.tick()
    released = reconcile()
    workspace.worker.tick()
    quiet = reconcile()

    now = datetime.now(timezone.utc).isoformat()
    assert released == "applied" and quiet == "no_input"
    assert len(model.prompts) == 2
    assert workspace.model.stages == ["thread_batch_synthesis", "germinate_decision", "germinate_decision"]
    assert not pending(workspace.store, "model", now)
    assert not pending(workspace.store, "germinate", now)
    assert pending(workspace.store, "signal", now)
    assert workspace.inbox_recipients() == []


def test_with_the_global_pollinate_switch_off_germinate_stays_quiet(tmp_path, monkeypatch):
    """Leave a batch pending with Germinate enabled. The global switch prevents both model calls."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": True})
    task_id = workspace.queue_pollinate("A new report.")
    workspace.write_config(germinate={"enabled": True}, pollinate_globally=False)

    workspace.worker.tick()

    assert "pollination_status" not in workspace.store.get_entry(task_id).metadata
    assert workspace.germination_tasks() == []
    assert workspace.model.stages == []


def test_with_germinate_off_a_tick_routes_as_before(tmp_path, monkeypatch):
    """Queue one Pollinate task with Germinate off and tick once. The test passes when the tick makes the two
    calls it made before Germinate existed, synthesis and then routing, prepares jeff's message, queues no
    Germinate task, and leaves the delivery queue with the one routing task the worker queued after the dispatch
    and the delivery drain ran."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": False})
    workspace.queue_pollinate("NADPH falls by half in the zwf deletion.")

    workspace.worker.tick()

    assert workspace.model.stages == ["thread_batch_synthesis", "recipient_message_policy"]
    assert workspace.inbox_recipients() == ["jeff"]
    assert workspace.germination_tasks() == []
    assert len(workspace.store.read_work_queue("delivery", ("completed",))) == 1


def test_a_malformed_germinate_section_is_logged_and_its_workspace_does_nothing(tmp_path, monkeypatch, caplog):
    """Write `germinate.enabled: "yes"` and tick with a Pollinate task and an investigation pending. The test
    passes when the tick returns without raising, an error is logged with its traceback, the investigation is
    never claimed, since the section is read before investigations, the Pollinate task is left pending and no
    model call is made: nothing runs for the misconfigured workspace, and nothing falls back to a default."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": True})
    task_id = workspace.queue_pollinate("NADPH falls by half.")
    investigation_id = _write_pending_investigation(workspace.store)
    workspace.write_config(germinate={"enabled": "yes"})

    with caplog.at_level(logging.ERROR, logger="opal.background_worker"):
        workspace.worker.tick()

    [(workspace_id, error)] = _logged_errors(caplog)
    assert workspace_id == WORKSPACE_ID and error.startswith("germinate.enabled must be true or false")
    assert "investigation_status" not in workspace.store.get_entry(investigation_id).metadata
    assert workspace.store.get_entry(task_id).metadata.get("pollination_status") in (None, "pending")
    assert workspace.model.stages == []


def test_a_config_that_cannot_be_read_is_logged_and_its_workspace_claims_and_runs_nothing(tmp_path, monkeypatch,
                                                                                          caplog):
    """Leave a workspace's project.yaml unparsable and tick with a Pollinate task and an investigation pending,
    work that a tick over a readable project.yaml would take through the investigation, synthesis, Germinate's
    decision. The real reader raises a YAML error on every reload, so the worker cannot learn whether
    the workspace declares its own LLM credential and runs none of its work under the server's shared one. The
    test passes when the tick returns zero completed tasks without raising, the skip is logged once as an error
    with its traceback, naming the workspace and carrying the reader's YAML error, neither task is claimed, the
    investigator stand-in and the counting model are never called, and no Germinate task is queued. No failed tick
    is logged either: that record is what a readable project.yaml with an invalid `germinate` section produces, a
    different failure from this one."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": True})
    # Built first, so the Pollinate batch queued next covers the finding this stand-in saves.
    investigator = _RecordingInvestigator(workspace.store)
    pollinate_task_id = workspace.queue_pollinate("NADPH falls by half.")
    investigation_id = _write_pending_investigation(workspace.store)
    workspace.write_unparsable_config()
    worker = BackgroundWorker(_Registry(workspace.context, workspace.config_dir),
                              build_investigator=lambda ctx: investigator, config={"pollinate_enabled": True})

    with caplog.at_level(logging.ERROR, logger="opal.background_worker"):
        completed = worker.tick()

    [(workspace_id, error)] = _unreadable_config_skips(caplog)
    assert workspace_id == WORKSPACE_ID
    assert isinstance(error, yaml.YAMLError)
    assert completed == 0
    assert _logged_errors(caplog) == []
    assert "investigation_status" not in workspace.store.get_entry(investigation_id).metadata
    assert "pollination_status" not in workspace.store.get_entry(pollinate_task_id).metadata
    assert investigator.investigated == []
    assert workspace.model.stages == []
    assert workspace.germination_tasks() == []


@pytest.mark.parametrize("workspace_workers", [1, 2])
def test_one_misconfigured_workspace_does_not_stop_the_others(tmp_path, monkeypatch, caplog, workspace_workers):
    """Tick two workspaces, the first with Germinate enabled while its own Pollinate is off and a Pollinate task
    queued, the second correct with Germinate on, once one workspace at a time and once side by side. The test
    passes when the first workspace's error is logged with its traceback and its Pollinate task is left as it was,
    while the second workspace runs synthesis, Germinate's decision and no delivery."""
    model = CountingModel(recipient="jeff")
    broken = _Workspace(tmp_path / "broken", monkeypatch, germinate={"enabled": True}, model=model,
                        workspace_id="broken", pollinate_here=False)
    healthy = _Workspace(tmp_path / "healthy", monkeypatch, germinate={"enabled": True}, model=model,
                         workspace_id="healthy")
    broken_task = broken.queue_pollinate("NADPH falls by half.")
    healthy.queue_pollinate("GND1 rises twofold.")
    worker = BackgroundWorker(_Registries([broken, healthy]), build_investigator=lambda ctx: None,
                              config={"pollinate_enabled": True, "max_workspace_workers": workspace_workers})

    with caplog.at_level(logging.ERROR, logger="opal.background_worker"):
        worker.tick()

    [(workspace_id, error)] = _logged_errors(caplog)
    assert workspace_id == "broken" and error.startswith("germinate.enabled requires pollinate.enabled")
    assert "pollination_status" not in broken.store.get_entry(broken_task).metadata
    assert model.stages == ["thread_batch_synthesis", "germinate_decision"]
    assert healthy.inbox_recipients() == []


@pytest.mark.parametrize("workspace_workers", [1, 2])
def test_a_workspace_whose_config_cannot_be_read_does_not_stop_the_others(tmp_path, monkeypatch, caplog,
                                                                          workspace_workers):
    """Tick three workspaces with Germinate on, once one workspace at a time and once two side by side. The first
    has no work, and its readable project.yaml holds the global Pollinate switch; the second has an investigation
    pending and its project.yaml left unparsable; the third has a Pollinate task queued and is correct. The test
    passes when only the second workspace is logged as skipped for a config that could not be read and its
    investigation is left unclaimed, while the third, which follows it in the registry's order, runs synthesis,
    Germinate's decision and no delivery. The three share one counting model, so those
    two calls are all the model work the tick did."""
    model = CountingModel(recipient="jeff")
    idle = _Workspace(tmp_path / "idle", monkeypatch, germinate={"enabled": True}, model=model, workspace_id="idle")
    unreadable = _Workspace(tmp_path / "unreadable", monkeypatch, germinate={"enabled": True}, model=model,
                            workspace_id="unreadable")
    healthy = _Workspace(tmp_path / "healthy", monkeypatch, germinate={"enabled": True}, model=model,
                         workspace_id="healthy")
    skipped_investigation = _write_pending_investigation(unreadable.store)
    healthy.queue_pollinate("GND1 rises twofold.")
    unreadable.write_unparsable_config()
    worker = BackgroundWorker(_Registries([idle, unreadable, healthy]), build_investigator=lambda ctx: None,
                              config={"pollinate_enabled": True, "max_workspace_workers": workspace_workers})

    with caplog.at_level(logging.ERROR, logger="opal.background_worker"):
        worker.tick()

    [(workspace_id, error)] = _unreadable_config_skips(caplog)
    assert workspace_id == "unreadable" and isinstance(error, yaml.YAMLError)
    assert "investigation_status" not in unreadable.store.get_entry(skipped_investigation).metadata
    assert model.stages == ["thread_batch_synthesis", "germinate_decision"]
    assert healthy.inbox_recipients() == []


def test_a_skipped_workspace_runs_its_waiting_investigation_once_its_config_can_be_read_again(tmp_path, monkeypatch):
    """Tick a workspace whose project.yaml is unparsable, with an investigation pending, then write a valid
    project.yaml and tick the same worker again. The test passes when the first tick leaves the investigation
    unclaimed and the second claims and completes it, calling the investigator stand-in once, for the queued
    scope "Re-run the contrast.": the skipped work waited in the queue, and the worker read the repaired file
    without a restart."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": True})
    investigation_id = _write_pending_investigation(workspace.store)
    investigator = _RecordingInvestigator(workspace.store)
    worker = BackgroundWorker(_Registry(workspace.context, workspace.config_dir),
                              build_investigator=lambda ctx: investigator, config={"pollinate_enabled": True})
    workspace.write_unparsable_config()
    worker.tick()
    status_while_unreadable = workspace.store.get_entry(investigation_id).metadata.get("investigation_status")

    workspace.write_config(germinate={"enabled": True})
    worker.tick()

    assert status_while_unreadable is None
    assert workspace.store.get_entry(investigation_id).metadata.get("investigation_status") == "completed"
    assert investigator.investigated == ["Re-run the contrast."]


def test_with_germinate_off_an_immaterial_result_queues_no_routing(tmp_path, monkeypatch):
    """Drain one Pollinate task with Germinate off, with a stand-in whose synthesis files the finding as
    irrelevant, so the result changes no thread. The test passes when the result is published and the worker
    queues no routing for it, no `deliver-organization:` chunk `0`: a result with nothing to route asks routing for
    nothing."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": False}, model=_ImmaterialSynthesis())
    workspace.queue_pollinate("The lab moved the freezer to room 204.")

    workspace.worker._drain_one_pollination(workspace.context, WORKSPACE_ID)

    [result_id] = _pollinate_results(workspace.store)
    assert not workspace.routing_queued(result_id)


def test_with_germinate_off_the_worker_routes_a_released_version_itself(tmp_path, monkeypatch):
    """With Germinate off, Pollinate one held-back finding and tick, so Pollinate's dispatch routes it and holds the
    thread back, then review the finding and tick. The test passes when no one is told before the review, no
    Germinate task is queued, and after the review the worker queues routing for the released version and tells
    jeff."""
    workspace = _Workspace(tmp_path, monkeypatch, germinate={"enabled": False})
    [finding] = workspace.queue_held_back("NADPH falls by half in the zwf deletion.")
    workspace.worker.tick()
    told_before_review = workspace.inbox_recipients()
    _review(workspace.store, finding)

    workspace.worker.tick()

    [result_id], version_id = _pollinate_results(workspace.store), _latest_thread_version(workspace.store)
    assert workspace.germination_tasks() == []
    assert _released_routing_queued(workspace.store, result_id, version_id)
    assert told_before_review == []
    assert workspace.inbox_recipients() == ["jeff"]


def _worker_at(workspace: _Workspace, at: datetime) -> BackgroundWorker:
    """A worker over the workspace whose clock reads `at`, as a replay's step clock does after a quiet stretch."""
    return BackgroundWorker(_Registry(workspace.context, workspace.config_dir), build_investigator=lambda ctx: None,
                            config={"pollinate_enabled": True}, clock=lambda: at)


def _review(store, entry_id: str) -> None:
    """Clear the review mark the way `review_entry` does: it rewrites the flag and stamps the reviewer and time."""
    store.update_entry_metadata_fields(entry_id, dict(pending_review=False, reviewed_by="jeff",
                                                      reviewed_at=datetime.now(timezone.utc).isoformat()))


def _latest_thread_version(store) -> str:
    """The entry ID of the one thread's latest version, as the index records it."""
    store._index.ensure()
    return store._index.connection.execute("SELECT entry_id FROM thread_latest").fetchone()[0]


def _released_routing_queued(store, result_id: str, version_id: str) -> bool:
    return store.get_publication("deliver-organization:" + result_id, "released:" + version_id + ":0") is not None


def _routing_tasks(store) -> list:
    return store.read_work_queue("delivery", ("pending", "executing", "failed", "completed", "exhausted"))


class _ImmaterialSynthesis(CountingModel):
    """Answers synthesis by filing every new record as irrelevant, so the result changes no thread."""

    def _file_into_new_thread(self, prompt: str) -> dict:
        aliases = sorted(set(re.findall(r'"entry_id": "(E\d{3})"', prompt)))
        return {"entry_decisions": [{"entry_id": alias, "action": "ignore_irrelevant", "thread_id": None,
                                     "new_thread_key": None, "reason": "The record is housekeeping."}
                                    for alias in aliases],
                "thread_updates": [],
                "objective_progress": [{"objective_id": "redox", "status": "active", "summary": "Nothing new.",
                                        "unresolved_gaps": ["Perturb GND1."], "evidence_entry_ids": []}]}


def _pollinate_results(store) -> list[str]:
    return [entry.entry_id for entry in store.read_entries(entry_type="relationship")
            if entry.metadata.get("origin") == "pollinate_prepared"]


def _logged_errors(caplog) -> list[tuple[str, str]]:
    """Each workspace tick the worker logged as failed and skipped, with its traceback, as the workspace it names
    and its exception's text."""
    return [(record.args[0], str(record.exc_info[1])) for record in caplog.records
            if record.levelno == logging.ERROR and record.exc_info and record.msg.startswith("Workspace tick failed")]


def _unreadable_config_skips(caplog) -> list[tuple[str, Exception]]:
    """Each workspace the worker skipped because its project config could not be read, logged as an error with its
    traceback, as the workspace it names and the exception the reload raised. A failed tick is a different record,
    which `_logged_errors` lists, and so is the worker's error for the global Pollinate switch, which the same
    file causes when the registry also reads it as the root configuration."""
    return [(record.args[0], record.exc_info[1]) for record in caplog.records
            if record.levelno == logging.ERROR and record.exc_info
            and "project config could not be read" in record.msg]


class _RecordingInvestigator:
    """Stands in for the investigator: saves one finding when built, then records the description of each scope it
    is asked to investigate and returns that finding, running nothing."""

    def __init__(self, store):
        self.finding_id = store.write_entry("finding", "Recorded investigation result.", "system")
        self.investigated: list[str] = []

    def investigate(self, scope):
        self.investigated.append(scope.description)
        return self.finding_id


def _investigation_payload(description):
    scope = {"description": description, "consumer": "jeff", "benefit": "testing",
             "required_data": [], "estimated_cost": "light", "source": "explicit"}
    return json.dumps({"pending_investigation": True, "scope": scope})


def _write_pending_investigation(store) -> str:
    return store.write_entry("background_task", _investigation_payload("Re-run the contrast."),
                             "system", metadata={"session_id": "s-test"})
