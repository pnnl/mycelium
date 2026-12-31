"""Test contract: a task that names who asked, `requested_by`, apart from its owner, `consumer`, is investigated with the requester's view of the store, credits an explicit request's finding to the requester, and is delivered to the owner alone; a task that names no requester reads and credits as its owner.

How: drive the production investigators, baseline and adaptive, over real tool executors and a real Knowledge Store under the strict-solo context policy, with the model's turns replaced by a script that reads the store, saves one report and stops, and record the viewer of the opening context packet and of each store call; for delivery, drive the real BackgroundWorker over a stored task.
Out of scope: anything a real model would do, since the transport is scripted, and the session review that will set `requested_by`.
"""

import json

import pytest

from opal.agentic_analysis import context_execution
from opal import core_utils as core
from opal.agentic_analysis.background_investigator import TaskScope
from opal.background_worker import BackgroundWorker
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import BACKGROUND_TOOL_DEFS, build_tool_executors
from tests.components.agentic_analysis.background_executor.test_adaptive_investigator import _report, _response, _text, _tool
from tests.components.agentic_analysis.background_executor.test_background_worker import _FakeContext, _FakeRegistry

pytestmark = pytest.mark.gate

INVESTIGATORS = ["baseline", "adaptive"]


def _scope(source: str = "explicit", requested_by: str | None = "lummy") -> TaskScope:
    """A task owned by erin; lummy asked for it unless `requested_by` says otherwise."""
    return TaskScope("Audit the titer series.", "erin", "Erin plans the next run on it.", [], "light", source,
                     requested_by=requested_by)


def _scripted_investigator(store, tmp_path, monkeypatch, policy: str, author: str = "system"):
    """The production investigator named by `policy`, scripted to call read_entries, save one report naming
    `author` as its source_user, then stop.

    Returns the investigator and the list of viewers, in call order: the opening context packet's, then the
    `user_id` of each read_entries and store_write call. The store is empty, so the packet needs no model call.
    """
    tools = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path / "schemas"))
    viewers = []
    tools["read_entries"] = _recording(tools["read_entries"], viewers)
    tools["store_write"] = _recording(tools["store_write"], viewers)
    definitions = [tool for tool in BACKGROUND_TOOL_DEFS if tool["function"]["name"] in {"read_entries", "store_write"}]
    investigator = make_investigator(policy, tool_executors=tools, tool_definitions=definitions,
                                     knowledge_store=store, context_mode="solo")
    script = iter([_response(_tool("read_entries", {"context_ids": []}, "read")),
                   _response(_tool("store_write", {**_report(), "source_user": author}, "save")),
                   _response(_text("Saved."), stop="end_turn")])
    monkeypatch.setattr(context_execution, "get_network_context",
                        _recording_packet(context_execution.get_network_context, viewers))
    monkeypatch.setattr(core, "_get_client", lambda: object())
    monkeypatch.setattr(core, "_create_unbudgeted_message", lambda client, **request: next(script))
    monkeypatch.setattr(core, "_usage_ledger_path_cache", tmp_path / "usage.jsonl")
    return investigator, viewers


def _recording_packet(get_network_context, viewers: list):
    def record(store, user_id, task, **options):
        viewers.append(user_id)
        return get_network_context(store, user_id, task, **options)
    return record


def _recording(executor, viewers: list):
    def record(**arguments):
        viewers.append(arguments.get("user_id"))
        return executor(**arguments)
    return record


def _store(tmp_path) -> KnowledgeStore:
    return KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))


@pytest.mark.parametrize("policy", INVESTIGATORS)
def test_the_requester_is_the_viewer_of_every_store_call(tmp_path, monkeypatch, policy):
    """Investigate erin's task that lummy asked for with the parametrized investigator. The test passes when the
    opening context packet, the read_entries call and the store_write call all carry lummy as the viewer. The
    model is scripted, so this proves the viewer the investigator reads with and nothing about what a model would call."""
    investigator, viewers = _scripted_investigator(_store(tmp_path), tmp_path, monkeypatch, policy)

    investigator.investigate(_scope(), max_iterations=3)

    assert viewers == ["lummy", "lummy", "lummy"]


@pytest.mark.parametrize("policy", INVESTIGATORS)
def test_an_explicit_request_is_credited_to_the_requester(tmp_path, monkeypatch, policy):
    """Investigate erin's explicit task that lummy asked for. The test passes when the saved finding is written
    by lummy, marked system-generated and not awaiting review, and names lummy as its requester. The model is
    scripted, so this proves the attribution the investigator stamps and nothing about a model's report."""
    store = _store(tmp_path)
    investigator, _ = _scripted_investigator(store, tmp_path, monkeypatch, policy)

    finding = store.get_entry(investigator.investigate(_scope(), max_iterations=3))

    assert (finding.source_user, finding.metadata["requester"]) == ("lummy", "lummy")
    assert finding.metadata["system_generated"] is True and "pending_review" not in finding.metadata


@pytest.mark.parametrize("author", ["system", "erin", "lummy"])
@pytest.mark.parametrize("policy", INVESTIGATORS)
def test_an_inferred_request_stays_with_the_system_and_names_the_requester(tmp_path, monkeypatch, policy, author):
    """Investigate erin's inferred task that lummy asked for, with a scripted report that names `author` as its
    source_user: the system as instructed, or erin, the owner, or lummy, the requester. The test passes when the
    saved finding is written by the system and awaiting review whoever the report names, because no person asked
    for the work or wrote it, names erin as the user it was derived for, and names lummy, whose view it was read
    with, as its requester. The model is scripted, so this proves the stamped fields and nothing more."""
    store = _store(tmp_path)
    investigator, _ = _scripted_investigator(store, tmp_path, monkeypatch, policy, author)

    finding = store.get_entry(investigator.investigate(_scope(source="inferred"), max_iterations=3))

    assert (finding.source_user, finding.metadata["pending_review"]) == ("system", True)
    assert (finding.metadata["derived_from_user"], finding.metadata["requester"]) == ("erin", "lummy")


def test_the_worker_delivers_a_requested_finding_to_the_owner_alone(tmp_path, monkeypatch):
    """Store a pending explicit task owned by erin whose scope names lummy as `requested_by`, and let the real
    worker run it with the scripted adaptive investigator. The test passes when the task loads and completes,
    the finding is credited to lummy, and its delivery lists erin and no one else. The model is scripted, so
    this proves the task's round trip and the delivery recipient, not what a model would find."""
    store = _store(tmp_path)
    investigator, _ = _scripted_investigator(store, tmp_path, monkeypatch, "adaptive")
    task = store.write_entry("background_task", json.dumps({"pending_investigation": True, "scope": {
        "description": "Audit the titer series.", "consumer": "erin", "benefit": "Erin plans the next run on it.",
        "required_data": [], "estimated_cost": "light", "source": "explicit", "requested_by": "lummy"}}), "system")

    BackgroundWorker(_FakeRegistry([_FakeContext("test", store)]), build_investigator=lambda context: investigator).tick()
    finding = store.get_entry(store.get_entry(task).metadata["investigation_finding_id"])

    assert store.get_entry(task).metadata["investigation_status"] == "completed"
    assert finding.source_user == "lummy" and finding.metadata["delivery"]["recipient_user_ids"] == ["erin"]


@pytest.mark.parametrize("policy", INVESTIGATORS)
def test_a_task_that_names_no_requester_reads_and_credits_as_its_owner(tmp_path, monkeypatch, policy):
    """Investigate erin's explicit task with no `requested_by`. The test passes when the context packet and both
    store calls carry erin as the viewer and the finding is written by erin and names erin as its requester, as every task did before
    a task could name who asked. The model is scripted, so this proves the plumbing and nothing more."""
    store = _store(tmp_path)
    investigator, viewers = _scripted_investigator(store, tmp_path, monkeypatch, policy)

    finding = store.get_entry(investigator.investigate(_scope(requested_by=None), max_iterations=3))

    assert viewers == ["erin", "erin", "erin"]
    assert (finding.source_user, finding.metadata["requester"]) == ("erin", "erin")
