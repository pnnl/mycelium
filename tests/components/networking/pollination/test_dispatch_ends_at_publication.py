"""Test contract: Pollinate's dispatch ends when its threads are published, within a call budget of one, and queues
no routing; the worker then queues the result's routing, one task per roster chunk, and not again for a result whose
first chunk exists; and its delivery drain prepares the messages: in a tick, the same inbox rows the dispatch's own
inline delivery used to prepare, and in the operator's single run too.

How: drive a real Knowledge Store, inbox and BackgroundWorker over a project.yaml with Pollinate on and Germinate
off, with the model call answered by a counting stand-in that files the batch into one thread and prepares one
message for jeff; the call budget is the production one, opened by the dispatch and by the delivery drain.
Out of scope: what a real model would synthesize or route, which the stand-in cannot show; and Germinate-enabled
workspaces, whose routing Germinate's run queues, covered in tests/components/agentic_analysis/background_executor/.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from opal.networking import pollinate
from opal.background_worker import BackgroundWorker
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_batch_runtime import dispatch_batch_task
from opal.project_config import ProjectConfig
from tests.infrastructure.cycle_sequence_support import CountingModel

pytestmark = pytest.mark.gate

WORKSPACE_ID = "pilot"

# The one inbox row a tick prepared for this batch before the dispatch stopped delivering, captured from that code
# with the same stand-in. Entry IDs are drawn fresh on each run, so the finding, the thread version and the
# version's material version appear by name; the delivery ID is derived from those and the prepared time is a clock.
INBOX_ROWS_BEFORE = [{
    "alternative_summary": "",
    "evidence_entry_ids": ["<finding>"],
    "material_version": "thread_99bc5ceb69ef360e:<material version>",
    "message": "GND1 overexpression restores NADPH in the zwf deletion strain.",
    "reason": "It bears on the NADPH question.",
    "recipient_user_id": "jeff",
    "source_entry_id": "<thread version>",
    "target_advanced": "redox",
    "thread_id": "thread_99bc5ceb69ef360e",
    "utility": 0.9,
}]


class _Context:
    def __init__(self, root: Path):
        self.workspace_id, self.root = WORKSPACE_ID, root
        self.store = KnowledgeStore(str(root / "knowledge_store.jsonl"))
        self.sessions_dir = root / "sessions"


class _Registry:
    """One workspace whose project.yaml is read again on every reload."""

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


ROSTER = {"jeff": {"role": "proteomics lead"}, "lummy": {"role": "metabolomics lead"}}
# The stand-in files each batch under this objective.
OBJECTIVE = {"id": "redox", "outcome": "Explain NADPH supply.", "priority": "high"}


def _worker(tmp_path: Path, monkeypatch, roster: dict = ROSTER) -> tuple[BackgroundWorker, _Context, CountingModel]:
    """A worker over one workspace with Pollinate on, Germinate off, and `roster` as its users."""
    config_dir = tmp_path / "distro"
    config_dir.mkdir()
    _write_config(config_dir, roster)
    context = _Context(tmp_path / "workspace")
    model = CountingModel(recipient="jeff")
    monkeypatch.setattr(pollinate, "complete_structured", model)
    worker = BackgroundWorker(_Registry(context, config_dir), build_investigator=lambda ctx: None,
                              config={"pollinate_enabled": True})
    return worker, context, model


def _write_config(config_dir: Path, roster: dict) -> None:
    """Write project.yaml with Pollinate on, Germinate off, and `roster` as its users."""
    (config_dir / "project.yaml").write_text(yaml.safe_dump({
        "project": {"name": "pilot", "description": "Redox study.", "objectives": [OBJECTIVE]},
        "paths": {"data": "./data", "schemas": "./schemas", "data_root": "./store"},
        "users": roster,
        "pollinate": {"enabled": True},
        "background_worker": {"pollinate_enabled": True},
    }))


def _routing_tasks(context: _Context) -> list:
    """Every routing task in the workspace, whatever its status."""
    return context.store.read_work_queue("delivery", ("pending", "executing", "failed", "completed", "exhausted"))


def _queue_one_batch(context: _Context) -> str:
    """Write lummy's finding and queue it as one Pollinate batch; return the finding's ID."""
    finding = context.store.write_entry("finding", "NADPH falls by half in the zwf deletion.", "lummy")
    pollinate.run_pollinate_impl(context.store, context.root, "test")
    return finding


def _inbox_rows(context: _Context, finding: str) -> list[dict]:
    """Every inbox row in the workspace, with the IDs drawn fresh on each run replaced by their names."""
    [version] = context.store.read_entries(entry_type="thread")
    names = {finding: "<finding>", version.entry_id: "<thread version>",
             version.metadata["material_version"]: "<material version>"}
    rows = [json.loads(line) for path in sorted((context.root / "inbox").glob("*.jsonl"))
            for line in path.read_text().splitlines() if line.strip()]
    return [_named(row, names) for row in rows]


def _named(row: dict, names: dict[str, str]) -> dict:
    row = {key: value for key, value in row.items() if key not in ("delivery_id", "prepared_at")}
    text = json.dumps(row)
    for entry_id, name in names.items():
        text = text.replace(entry_id, name)
    return json.loads(text)


def test_a_second_model_call_inside_the_dispatch_raises(tmp_path, monkeypatch):
    """Run a queued Pollinate task through the production dispatch, with its batch step replaced by one that asks
    the model twice. The test passes when the second call raises the budget error before it reaches the model,
    so the dispatch's own budget allows exactly the one synthesis call. The stand-in proves the budget and nothing
    about what a model would answer."""
    _, context, model = _worker(tmp_path, monkeypatch)
    _queue_one_batch(context)
    [task] = context.store.read_work_queue("pollination", ("pending",))

    def ask_twice(*, complete, **_):
        complete("The synthesis prompt.", {"properties": {}}, "thread_batch_synthesis")
        complete("A second prompt.", {"properties": {}}, "recipient_message_policy")

    monkeypatch.setattr(pollinate, "dispatch_batch_task", ask_twice)

    with pytest.raises(pollinate.PollinateCallBudgetExceeded, match="recipient_message_policy"):
        pollinate.dispatch_pollinate_task(store=context.store, workspace_root=context.root,
                                          workspace_id=WORKSPACE_ID, project_description="Redox study.",
                                          project_objectives=[], task_entry=task)
    assert model.prompts == ["The synthesis prompt."]


def test_a_tick_prepares_the_same_inbox_rows_as_before(tmp_path, monkeypatch):
    """Queue one batch of lummy's finding and tick once. The test passes when the tick calls synthesis and then
    routing, the Pollinate task records one call, and the inbox holds exactly the row the tick prepared before the
    dispatch stopped delivering, now prepared by the tick's delivery drain. It shows the move changed no row, and
    nothing about what a model would route."""
    worker, context, model = _worker(tmp_path, monkeypatch)
    finding = _queue_one_batch(context)
    [task] = context.store.read_work_queue("pollination", ("pending",))

    worker.tick()

    assert model.stages == ["thread_batch_synthesis", "recipient_message_policy"]
    assert context.store.get_entry(task.entry_id).metadata["pollination_llm_calls"] == 1
    assert _inbox_rows(context, finding) == INBOX_ROWS_BEFORE


def test_the_operators_single_run_still_prepares_messages(tmp_path, monkeypatch):
    """Queue one batch and run the operator's single drain instead of a tick, in a workspace without Germinate.
    The test passes when it completes the Pollinate task and prepares jeff's message, because the single run
    drains one delivery after the dispatch has only queued it; no tick runs in manual mode."""
    worker, context, model = _worker(tmp_path, monkeypatch)
    finding = _queue_one_batch(context)

    outcome = worker.run_pollination_once(WORKSPACE_ID)

    assert outcome["status"] == "completed"
    assert model.stages == ["thread_batch_synthesis", "recipient_message_policy"]
    assert _inbox_rows(context, finding) == INBOX_ROWS_BEFORE


def test_the_dispatch_queues_no_routing_and_returns_its_saved_result(tmp_path, monkeypatch):
    """Run Pollinate's batch dispatch on one queued batch, in a workspace whose roster is jeff and lummy. The test
    passes when the dispatch reports one thread update, no routing task exists afterwards, and the dispatch returns
    as `organization_entry_id` the entry ID of the Pollinate result it saved, which the worker needs to queue the
    routing itself. The store must also hold the one thread version that saved result names, with lummy's finding
    as its evidence."""
    _, context, model = _worker(tmp_path, monkeypatch)
    finding = _queue_one_batch(context)

    result = dispatch_batch_task(store=context.store, workspace_root=context.root, workspace_id=WORKSPACE_ID,
                                 project_description="Redox study.", objectives=[OBJECTIVE], candidate_ids=[finding],
                                 scan_cursor=None, complete=lambda prompt, schema, stage: model(prompt, schema=schema))

    saved = context.store.get_entry(result["organization_entry_id"])
    [update] = json.loads(saved.content)["result"]["material_updates"]
    versions = context.store.read_entries(entry_type="thread")
    assert result["material_thread_updates"] == 1
    assert _routing_tasks(context) == []
    assert saved.metadata["origin"] == "pollinate_prepared"
    assert [version.metadata["material_version"] for version in versions] == [update["material_version"]]
    assert versions[0].metadata["thread_state"]["material_evidence_ids"] == [finding]


def test_the_worker_queues_one_routing_task_per_roster_chunk(tmp_path, monkeypatch):
    """Drain one Pollinate task in a workspace without Germinate whose roster is forty people, more than the
    thirty-two one routing task covers. The test passes when, with the Pollinate task completed and no delivery
    drain run, the worker has queued two routing tasks for the dispatch's result, the first for the first
    thirty-two people in sorted order and the second for the other eight."""
    roster = {f"user{number:02d}": {"role": "researcher"} for number in range(40)}
    worker, context, _ = _worker(tmp_path, monkeypatch, roster)
    _queue_one_batch(context)

    outcome = worker._drain_one_pollination(context, WORKSPACE_ID)

    result_id = outcome["result"]["organization_entry_id"]
    chunks = [json.loads(task.content) for task in _routing_tasks(context)]
    assert outcome["status"] == "completed"
    assert [chunk["organization_id"] for chunk in chunks] == [result_id, result_id]
    assert [chunk["recipient_ids"] for chunk in chunks] == [sorted(roster)[:32], sorted(roster)[32:]]


def test_a_result_already_routed_is_not_queued_again_after_the_roster_changes(tmp_path, monkeypatch):
    """Drain one Pollinate task so the worker queues its routing for jeff and lummy, add erin to the roster, and run
    the same Pollinate task through the worker again, as a dispatch that runs again after a crash would. The test
    passes when the second run completes without raising and leaves the one routing task for jeff and lummy as it
    was: queueing the result again under the new roster would reuse the first chunk's identity with a changed
    payload, which raises and would keep the workspace's circuit open."""
    worker, context, _ = _worker(tmp_path, monkeypatch)
    _queue_one_batch(context)
    [task] = context.store.read_work_queue("pollination", ("pending",))
    worker._drain_one_pollination(context, WORKSPACE_ID)
    _write_config(tmp_path / "distro", {**ROSTER, "erin": {"role": "strain engineer"}})

    worker._execute_pollination(context, task, WORKSPACE_ID)

    [routing] = _routing_tasks(context)
    assert json.loads(routing.content)["recipient_ids"] == ["jeff", "lummy"]
