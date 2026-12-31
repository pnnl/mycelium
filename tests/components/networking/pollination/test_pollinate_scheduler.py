"""Test contract: the worker schedules and dispatches the Pollinate batch pipeline.

How: inject a deterministic clock and replace enqueue/dispatch boundaries while
using real scheduler state and background-task records. The tests cover timing,
disablement, interval clamping, task-version quarantine, and project context wiring.
Out of scope: semantic inference, which is covered by batch tests and regressions.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from opal.networking import pollinate
from opal.background_worker import BackgroundWorker
from opal.knowledge.knowledge_store import KnowledgeStore


pytestmark = pytest.mark.gate


class _Context:
    def __init__(self, root, store):
        self.workspace_id = "pilot"
        self.root = root
        self.store = store
        self.schema_dir = root / "schemas"
        self.schema_dir.mkdir(exist_ok=True)
        self.sessions_dir = root / "sessions"


class _ProjectConfig:
    project_description = "Resolve redox control."
    project_objectives = (
        {"id": "redox", "outcome": "Rank redox regulators", "priority": "high"},
        {"id": "lipid", "outcome": "Explain lipid yield", "priority": "low"},
    )
    pollinate_user_profiles = {
        "scott": {"current_goals": ["Resolve the zwf redox mechanism."]},
    }
    background_worker = {"pollinate_enabled": True}

    def __init__(self, pollinate_config=None):
        self.pollinate = pollinate_config or {}


class _Registry:
    def __init__(self, context, pollinate_config=None):
        self.context = context
        self.project_config = _ProjectConfig(pollinate_config)

    def get(self, workspace_id):
        return self.context

    def iter_contexts(self):
        yield self.context.workspace_id, self.context

    def reload_project_config(self, workspace_id):
        return self.project_config

    def reload_root_project_config(self):
        return self.project_config


def _workspace(tmp_path):
    root = tmp_path / "pilot"
    root.mkdir()
    store = KnowledgeStore(str(root / "knowledge_store.jsonl"))
    return _Context(root, store)


def test_due_schedule_queues_once_and_records_its_trigger(tmp_path, monkeypatch):
    """Queue one due interval in the scheduled workspace and record when it triggered."""
    context = _workspace(tmp_path)
    config = {"enabled": True, "interval_minutes": 60}
    worker = BackgroundWorker(
        _Registry(context, config),
        build_investigator=lambda ctx: None,
        clock=lambda: datetime(2026, 8, 24, 12, tzinfo=timezone.utc),
    )
    calls = []

    def fake_enqueue(**kwargs):
        calls.append(kwargs)
        return {"queued": True, "task_entry_id": "task-1", "candidates": 2}

    monkeypatch.setattr(pollinate, "run_pollinate_impl", fake_enqueue)

    worker._maybe_enqueue_scheduled_pollinate(context, "pilot", config)
    worker._maybe_enqueue_scheduled_pollinate(context, "pilot", config)

    timing = pollinate.pollinate_schedule_state(context.root)
    assert len(calls) == 1
    assert set(calls[0]) == {"store", "workspace_root", "triggered_by", "session_id"}
    assert calls[0]["store"] is context.store
    assert calls[0]["workspace_root"] == context.root
    assert calls[0]["triggered_by"] == "scheduler"
    assert timing["last_interval_trigger_at"] == "2026-08-24T12:00:00+00:00"


@pytest.mark.parametrize("outcome", ("refused", "raised"))
def test_unsuccessful_enqueue_records_the_check_but_no_trigger(tmp_path, monkeypatch, outcome):
    """Refuse or fail an enqueue at noon, when both the hourly interval and the 04:00 daily run are due. The
    check time is recorded, so a second tick at noon does not try again. Neither an interval trigger nor a daily
    trigger date is recorded, because nothing was queued and a stamped date would skip the rest of the day."""
    context = _workspace(tmp_path)
    config = {"enabled": True, "interval_minutes": 60, "daily_at": "04:00", "timezone": "UTC"}
    worker = BackgroundWorker(
        _Registry(context, config),
        build_investigator=lambda ctx: None,
        clock=lambda: datetime(2026, 8, 24, 12, tzinfo=timezone.utc),
    )
    attempts = []

    def unsuccessful_enqueue(**kwargs):
        attempts.append(kwargs)
        if outcome == "raised":
            raise RuntimeError("The store is unavailable.")
        return {"queued": False, "message": "No new eligible entries."}

    monkeypatch.setattr(pollinate, "run_pollinate_impl", unsuccessful_enqueue)

    worker._maybe_enqueue_scheduled_pollinate(context, "pilot", config)
    worker._maybe_enqueue_scheduled_pollinate(context, "pilot", config)

    assert len(attempts) == 1
    assert pollinate.pollinate_schedule_state(context.root) == {
        "last_schedule_check_at": "2026-08-24T12:00:00+00:00",
    }


def test_disabled_schedule_does_not_enqueue_or_write_timing(tmp_path, monkeypatch):
    """Leave both queue and scheduler state untouched when a workspace is disabled."""
    context = _workspace(tmp_path)
    worker = BackgroundWorker(
        _Registry(context),
        build_investigator=lambda ctx: None,
        clock=lambda: datetime(2026, 8, 24, 12, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(
        pollinate,
        "run_pollinate_impl",
        lambda **kwargs: pytest.fail("Disabled Pollinate must not enqueue."),
    )

    worker._maybe_enqueue_scheduled_pollinate(context, "pilot", {"enabled": False})

    assert pollinate.pollinate_schedule_state(context.root) == {}


@pytest.mark.parametrize("configured_minutes", (10, 59))
def test_subhour_interval_is_clamped_to_the_operational_minimum(tmp_path, configured_minutes):
    """Clamp a positive subhour interval to the accepted 60-minute minimum rather than creating a hot
    polling loop."""
    context = _workspace(tmp_path)
    worker = BackgroundWorker(_Registry(context), build_investigator=lambda ctx: None)

    valid, interval = worker._read_interval_minutes(
        {"interval_minutes": configured_minutes},
        "pilot",
    )

    assert valid is True
    assert interval == 60


def test_worker_quarantines_an_obsolete_task_version(tmp_path):
    """Quarantine an old task shape rather than sending it through current Pollinate."""
    context = _workspace(tmp_path)
    task_id = context.store.write_entry(
        "background_task",
        json.dumps({
            "pollinate_task_version": pollinate.POLLINATE_TASK_VERSION - 1,
            "pending_pollination": True,
            "candidate_entry_ids": ["old"],
        }),
        "system",
    )
    worker = BackgroundWorker(_Registry(context), build_investigator=lambda ctx: None)

    result = worker.run_pollination_once("pilot")

    task = context.store.get_entry(task_id)
    assert result["status"] == "quarantined"
    assert task.stale is True
    assert task.metadata["pollination_status"] == "quarantined"


def test_worker_dispatches_project_objectives_and_no_roster(tmp_path, monkeypatch):
    """Pass the project description and every complete objective into the sole Pollinate dispatcher, and no
    roster or inbox, since the worker queues routing itself after the dispatch."""
    context = _workspace(tmp_path)
    evidence_id = context.store.write_entry(
        "finding", "A reviewed finding changes the active redox mechanism.", "erin",
    )
    acknowledgement = pollinate.run_pollinate_impl(
        context.store,
        context.root,
        triggered_by="test",
    )
    captured = {}

    def fake_dispatch(**kwargs):
        captured.update(kwargs)
        return {"candidates": 1, "events": 0, "material_thread_updates": 0, "thread_updates_persisted": 0}

    monkeypatch.setattr(pollinate, "dispatch_pollinate_task", fake_dispatch)
    worker = BackgroundWorker(_Registry(context), build_investigator=lambda ctx: None)

    result = worker.run_pollination_once("pilot")

    assert result["status"] == "completed"
    assert captured["project_description"] == "Resolve redox control."
    assert captured["project_objectives"] == [
        {"id": "redox", "outcome": "Rank redox regulators", "priority": "high"},
        {"id": "lipid", "outcome": "Explain lipid yield", "priority": "low"},
    ]
    assert "recipient_profiles" not in captured and "inbox_store" not in captured
    assert context.store.get_entry(acknowledgement["task_entry_id"]).stale is True
    assert context.store.get_entry(evidence_id).stale is False
