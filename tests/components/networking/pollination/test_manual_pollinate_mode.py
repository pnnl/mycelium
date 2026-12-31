"""Test contract: Pollinate can be paused globally and run for one workspace manually.

How: use real workspace stores with fake investigators and Pollinate execution,
then verify the worker preserves investigations, the MCP trigger does not queue,
and the operator runner never scans or drains another workspace.
Out of scope: model-backed Pollinate stages and scientific output quality.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from opal.background_worker import BackgroundWorker
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.project_config import ProjectConfig
from scripts import run_pollinate_once


pytestmark = pytest.mark.gate


class FakeContext:
    def __init__(self, workspace_id: str, root: Path):
        self.workspace_id = workspace_id
        self.root = root
        self.root.mkdir(parents=True)
        self.schema_dir = root / "schemas"
        self.schema_dir.mkdir()
        self.store = KnowledgeStore(str(root / "knowledge_store.jsonl"))


class FakeRegistry:
    def __init__(
        self,
        contexts: list[FakeContext],
        pollinate_config: dict | None = None,
    ):
        self.contexts = {context.workspace_id: context for context in contexts}
        self.project_config = SimpleNamespace(
            pollinate=pollinate_config or {"enabled": True},
            project_description="test workspace",
            project_objectives=({
                "id": "test-objective",
                "outcome": "Connect the test evidence.",
                "priority": "high",
                "success_criteria": [],
            },),
            pollinate_user_profiles={"pilot-user": {"role": "researcher"}},
        )
        self.iterated = False

    def get(self, workspace_id: str) -> FakeContext:
        return self.contexts[workspace_id]

    def iter_contexts(self):
        self.iterated = True
        for workspace_id, context in self.contexts.items():
            yield workspace_id, context

    def reload_project_config(self, workspace_id: str):
        return self.project_config


class FakeInvestigator:
    def __init__(self, store):
        self.descriptions = []
        self.store = store

    def investigate(self, scope):
        self.descriptions.append(scope.description)
        return self.store.write_entry("finding", "Recorded test result", "system")


def _write_pollination_task(context: FakeContext) -> str:
    return context.store.write_entry(
        entry_type="background_task",
        content=json.dumps({
            "pollinate_task_version": 3,
            "task_type": "pollinate",
            "pending_pollination": True,
            "candidate_entry_ids": [],
        }),
        source_user="system",
        metadata={"task_type": "pollinate"},
    )


def _write_investigation_task(context: FakeContext) -> str:
    return context.store.write_entry(
        entry_type="background_task",
        content=json.dumps({
            "pending_investigation": True,
            "scope": {
                "description": "investigate the requested workspace",
                "consumer": "pilot-user",
                "benefit": "test isolation",
                "required_data": [],
                "estimated_cost": "light",
                "source": "explicit",
            },
        }),
        source_user="system",
    )


def test_root_config_enables_the_reviewed_pollinate_gate():
    """Production enables the global gate while workspaces remain opt-in."""
    repository_root = Path(__file__).resolve().parents[4]
    config = ProjectConfig(str(repository_root))

    assert config.background_worker == {
        "enabled": True,
        "pollinate_enabled": True,
    }


def test_disabled_pollinate_still_runs_investigations(tmp_path):
    """A worker tick completes investigations but leaves every pollination untouched."""
    first = FakeContext("first", tmp_path / "first")
    second = FakeContext("second", tmp_path / "second")
    first_pollination = _write_pollination_task(first)
    second_pollination = _write_pollination_task(second)
    _write_investigation_task(first)
    registry = FakeRegistry([first, second])
    investigator = FakeInvestigator(first.store)
    worker = BackgroundWorker(
        registry,
        build_investigator=lambda context: investigator,
        config={"pollinate_enabled": False},
    )

    completed = worker.tick()

    assert completed == 1
    assert investigator.descriptions == ["investigate the requested workspace"]
    for context, entry_id in (
        (first, first_pollination),
        (second, second_pollination),
    ):
        entry = context.store.get_entry(entry_id)
        assert entry.stale is False
        assert "pollination_status" not in entry.metadata


def test_disabled_workspace_leaves_queued_pollinate_but_runs_investigation(tmp_path):
    """A workspace pause blocks its Pollinate queue without blocking other work."""
    context = FakeContext("inactive", tmp_path / "inactive")
    pending_pollination_id = _write_pollination_task(context)
    stale_pollination_id = _write_pollination_task(context)
    context.store.update_entry_metadata(
        stale_pollination_id,
        "pollination_status",
        "executing",
    )
    context.store.update_entry_metadata(
        stale_pollination_id,
        "started_at",
        "2020-01-01T00:00:00+00:00",
    )
    _write_investigation_task(context)
    registry = FakeRegistry(
        [context],
        pollinate_config={"enabled": False},
    )
    investigator = FakeInvestigator(context.store)
    worker = BackgroundWorker(
        registry,
        build_investigator=lambda candidate: investigator,
        config={"pollinate_enabled": True},
    )

    completed = worker.tick()

    pending_pollination = context.store.get_entry(pending_pollination_id)
    stale_pollination = context.store.get_entry(stale_pollination_id)
    assert completed == 1
    assert investigator.descriptions == ["investigate the requested workspace"]
    assert pending_pollination.stale is False
    assert "pollination_status" not in pending_pollination.metadata
    assert stale_pollination.metadata["pollination_status"] == "executing"


def test_missing_workspace_activation_is_disabled(tmp_path):
    """A workspace without pollinate.enabled cannot schedule or drain Pollinate.

    One workspace already has a queued task, which the tick leaves untouched. The
    other has an unprocessed finding and a daily run that fell due at 03:00, nine
    hours before the tick, and the finding is still its only record afterwards.
    """
    queued = FakeContext("queued", tmp_path / "queued")
    due = FakeContext("due", tmp_path / "due")
    task_id = _write_pollination_task(queued)
    due.store.write_entry("finding", "NADPH falls in the zwf deletion.", "pilot-user")
    registry = FakeRegistry([queued, due], pollinate_config={"daily_at": "03:00", "timezone": "UTC"})
    worker = BackgroundWorker(
        registry,
        build_investigator=lambda candidate: None,
        config={"pollinate_enabled": True},
        clock=lambda: datetime(2026, 10, 1, 12, tzinfo=timezone.utc),
        raise_workspace_errors=True,
    )

    worker.tick()

    entry = queued.store.get_entry(task_id)
    assert entry.stale is False
    assert "pollination_status" not in entry.metadata
    assert due.store.count() == 1


def test_root_activation_hot_reloads_without_restart(tmp_path):
    """Changing the root switch from false to true takes effect on the next tick."""
    context = FakeContext("canary", tmp_path / "canary")
    task_id = _write_pollination_task(context)

    class ReloadingRegistry(FakeRegistry):
        root_enabled = False

        def reload_root_project_config(self):
            return SimpleNamespace(
                background_worker={"pollinate_enabled": self.root_enabled},
            )

    registry = ReloadingRegistry([context], pollinate_config={"enabled": True})
    worker = BackgroundWorker(
        registry,
        build_investigator=lambda candidate: None,
        config={"pollinate_enabled": True},
    )

    worker.tick()
    before = context.store.get_entry(task_id)
    registry.root_enabled = True
    worker.tick()
    after = context.store.get_entry(task_id)

    assert before.stale is False
    assert "pollination_status" not in before.metadata
    assert after.metadata["pollination_status"] == "completed"
    assert after.stale is True


def test_obsolete_pollination_task_is_quarantined_without_execution(tmp_path, monkeypatch):
    """A task without the current contract becomes stale without reaching dispatch."""
    context = FakeContext("obsolete", tmp_path / "obsolete")
    task_id = context.store.write_entry(
        entry_type="background_task",
        content=json.dumps({
            "task_type": "pollinate",
            "pending_pollination": True,
            "candidate_entry_ids": ["historical-candidate"],
        }),
        source_user="system",
        metadata={"task_type": "pollinate"},
    )
    registry = FakeRegistry([context], pollinate_config={"enabled": True})
    worker = BackgroundWorker(
        registry,
        build_investigator=lambda candidate: None,
        config={"pollinate_enabled": True},
    )

    def fail_if_executed(*args, **kwargs):
        pytest.fail("obsolete task must not reach Pollinate dispatch")

    monkeypatch.setattr(BackgroundWorker, "_execute_pollination", fail_if_executed)
    worker.tick()

    entry = context.store.get_entry(task_id)
    assert entry.metadata["pollination_status"] == "quarantined"
    assert entry.stale is True


def test_disabled_mcp_trigger_reports_manual_mode_without_queueing(monkeypatch, tmp_path):
    """With Pollinate off for the server and on for the workspace, the Claude-facing
    trigger explains manual mode and never invokes enqueueing."""
    import server

    workspace = SimpleNamespace(
        store=KnowledgeStore(str(tmp_path / "knowledge_store.jsonl")),
        session_mgr=SimpleNamespace(active_session_id=lambda user_id: None),
    )
    enabled_config = SimpleNamespace(pollinate={"enabled": True})
    registry = SimpleNamespace(
        get=lambda workspace_id: workspace,
        reload_project_config=lambda workspace_id: enabled_config,
    )
    server_config = SimpleNamespace(background_worker={"pollinate_enabled": False})
    monkeypatch.setattr(server, "project_config", server_config)
    monkeypatch.setattr(server, "workspaces", registry)
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: None)

    def fail_if_enqueued(**kwargs):
        pytest.fail("run_pollinate_impl must not run in manual mode")

    monkeypatch.setattr(server, "run_pollinate_impl", fail_if_enqueued)

    result = json.loads(server.run_pollinate("pilot", "pilot-user"))

    assert result["queued"] is False
    assert result["task_entry_id"] is None
    assert "scripts/run_pollinate_once.py" in result["message"]


def test_disabled_workspace_mcp_trigger_does_not_queue(monkeypatch, tmp_path):
    """The Claude trigger honors an individual workspace's Pollinate pause."""
    import server

    workspace = SimpleNamespace(
        store=KnowledgeStore(str(tmp_path / "knowledge_store.jsonl")),
        project_config=SimpleNamespace(pollinate={"enabled": True}),
    )
    disabled_config = SimpleNamespace(
        pollinate={"enabled": False},
    )
    registry = SimpleNamespace(
        get=lambda workspace_id: workspace,
        reload_project_config=lambda workspace_id: disabled_config,
    )
    worker_config = SimpleNamespace(
        background_worker={"pollinate_enabled": True},
    )
    monkeypatch.setattr(server, "project_config", worker_config)
    monkeypatch.setattr(server, "workspaces", registry)
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: None)

    def fail_if_enqueued(**kwargs):
        pytest.fail("run_pollinate_impl must not run for a paused workspace")

    monkeypatch.setattr(server, "run_pollinate_impl", fail_if_enqueued)

    result = json.loads(server.run_pollinate("inactive", "pilot-user"))

    assert result["queued"] is False
    assert result["task_entry_id"] is None
    assert "workspace 'inactive'" in result["message"]


def test_manual_runner_drains_only_the_named_workspace(monkeypatch, tmp_path):
    """The operator runner queues the named workspace's finding and drains that task, though Pollinate is
    paused for the server and for the workspace, without iterating or changing another workspace."""
    target = FakeContext("target", tmp_path / "target")
    other = FakeContext("other", tmp_path / "other")
    target.store.write_entry("finding", "NADPH falls in the zwf deletion.", "pilot-user")
    other_task_id = _write_pollination_task(other)
    registry = FakeRegistry([target, other], pollinate_config={"enabled": False})
    registry.reload_root_project_config = lambda: SimpleNamespace(background_worker={"pollinate_enabled": False})
    executed = []

    def fake_execute(worker, context, entry, workspace_id):
        executed.append((workspace_id, entry.entry_id))
        return {"candidates": 1, "events": 1, "questions_persisted": 0}

    monkeypatch.setattr(BackgroundWorker, "_execute_pollination", fake_execute)

    report = run_pollinate_once.run_manual_pollinate(registry, "target")

    other_entry = other.store.get_entry(other_task_id)
    assert report["workspace_id"] == "target"
    assert report["drain"]["status"] == "completed"
    assert report["enqueue"]["queued"] is True
    assert executed == [("target", report["enqueue"]["task_entry_id"])]
    assert registry.iterated is False
    assert other_entry.stale is False
    assert "pollination_status" not in other_entry.metadata
