"""Test contract: a thread version whose held-back evidence is later reviewed is released, the worker queues routing for that thread alone once, routing for it reads only that thread, and a person who already holds the version is not a candidate.

How: publish real Pollinate results and thread versions into a real Knowledge Store, review records by writing the two fields `review_entry` writes, and drive both `released_thread_versions` and a real BackgroundWorker tick whose model calls are answered by a counting stand-in that prepares one message for jeff.
Out of scope: what a real routing model would decide, which the stand-in cannot show; and the planner's separate consumer receipts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from opal.networking import pollinate
from opal.background_worker import BackgroundWorker
from opal.networking.inbox import InboxItem, InboxStore
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_batch import BatchPollinateResult, ThreadState, ThreadUpdate, material_version, publish_thread_updates
from opal.networking.pollinate_delivery_work import deliver_one, queue_deliveries, released_thread_versions
from opal.project_config import ProjectConfig
from tests.infrastructure.cycle_sequence_support import CountingModel

pytestmark = pytest.mark.gate

NOW = "2026-11-16T12:00:00+00:00"
WORKSPACE_ID = "pilot"


class RecordingRouting:
    """Stands in for the routing call: records each prompt and abstains for every requested user.

    It shows which threads and candidates routing was given, and nothing about what a model would decide.
    """

    def __init__(self):
        self.prompts: list[str] = []

    def __call__(self, prompt: str, schema: dict, stage: str) -> dict:
        self.prompts.append(prompt)
        return {"decisions": [dict(recipient_user_id=user, action="abstain", thread_id="", utility=0.0,
                                   target_advanced="", reason="The stand-in abstains.", message="",
                                   evidence_entry_ids=[], alternative_thread_ids=[], alternative_summary="")
                              for user in self.candidates()]}

    def candidates(self) -> dict:
        """The last prompt's eligible thread IDs by user, the block routing prints before its instructions."""
        block = self.prompts[-1].split("ELIGIBLE THREAD IDS BY USER:\n", 1)[1]
        return json.loads(block.split("\n\nReturn exactly", 1)[0])


def _finding(store, text: str, *, author: str = "lummy", pending: bool = True) -> str:
    return store.write_entry("finding", text, author, metadata=dict(pending_review=pending))


def _review(store, entry_id: str) -> None:
    """Clear the review mark the way `review_entry` does: it rewrites the flag and stamps the reviewer and time."""
    store.update_entry_metadata_fields(entry_id, dict(pending_review=False, reviewed_by="jeff",
                                                      reviewed_at=datetime.now(timezone.utc).isoformat()))


def _thread_update(thread_id: str, evidence: tuple[str, ...], previous: ThreadState | None = None):
    """A thread state citing `evidence` and the material update that writes it, after `previous` when given."""
    provisional = ThreadState(
        thread_id=thread_id, title=f"Title of {thread_id}", synthesis=f"Synthesis over {len(evidence)} records.",
        open_question=f"Question on {thread_id}?", material_evidence_ids=evidence, objective_ids=("redox",),
        version="", updated_at=NOW, observed_entry_ids=evidence, remaining_gap="Perturb GND1.")
    state = replace(provisional, version=material_version(provisional))
    update = ThreadUpdate(
        thread_id=thread_id, previous_version=previous.version if previous else None,
        material_version=state.version, title=state.title, synthesis=state.synthesis,
        open_question=state.open_question, change_type="support", update_summary=f"{thread_id} gained support.",
        material_evidence_ids=evidence, objective_ids=("redox",), novelty=0.5, scientific_importance=0.5,
        actionability=0.5, priority=0.5, remaining_gap=state.remaining_gap, created_at=NOW)
    return state, update


def _pollinate_result(store, pairs) -> tuple[str, list[str]]:
    """Save one Pollinate result over these (state, update) pairs and publish its thread versions, as dispatch does.

    Returns the result's entry ID and the published thread version entry IDs, in the pairs' order.
    """
    states, updates = tuple(pair[0] for pair in pairs), tuple(pair[1] for pair in pairs)
    evidence = sorted({entry_id for state in states for entry_id in state.material_evidence_ids})
    result = BatchPollinateResult(tuple(evidence), (), updates, states, ())
    result_id = _save_result(store, json.dumps(dict(result=asdict(result), objectives=[])), key=json.dumps(evidence))
    return result_id, list(publish_thread_updates(store, updates, states, ()))


def _save_result(store, content: str, *, key: str) -> str:
    """Publish a saved Pollinate result's record with this content, under the operation `key` digests into."""
    operation = "pollinate-prepared:" + hashlib.sha256(key.encode()).hexdigest()
    output = dict(output_id="result", entry_type="relationship", content=content,
                  metadata=dict(origin="pollinate_prepared", pollinate_eligible=False))
    return store.publish(operation, [output], source_user="system")[0]


def _routed_result(store, thread_id: str, evidence: tuple[str, ...]) -> tuple[str, str, ThreadState]:
    """A Pollinate result writing one version of the thread, with routing already queued for it as the worker queues it."""
    state, update = _thread_update(thread_id, evidence)
    result_id, (version_id,) = _pollinate_result(store, [(state, update)])
    queue_deliveries(store, result_id, ["jeff"])
    return result_id, version_id, state


def _other_routed_results(store, label: str, count: int) -> None:
    """Save this many routed Pollinate results, each writing its own thread on a finding that never awaited review."""
    for number in range(count):
        finding = _finding(store, f"{label} record {number}.", pending=False)
        _routed_result(store, f"{label}-{number}", (finding,))


def test_a_newer_version_releases_only_itself(tmp_path):
    """Write a thread version on one held-back finding and route it, then write a newer version of the same thread
    on that finding and a second one, and review both findings. The test passes when only the newer version is
    released, because the older one is no longer its thread's latest version."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    first = _finding(store, "NADPH falls by half in the zwf deletion.")
    _, _, old_state = _routed_result(store, "thread-01", (first,))
    second = _finding(store, "GND1 abundance rises twofold.")
    newer_result, (newer_version,) = _pollinate_result(store, [_thread_update("thread-01", (first, second), old_state)])
    _review(store, first)
    _review(store, second)

    assert released_thread_versions(store) == [(newer_result, newer_version)]


def test_a_version_with_evidence_still_awaiting_review_releases_nothing(tmp_path):
    """Route a thread version on two held-back findings, save 32 other results before it and 31 after it, and review
    the findings one at a time. The test passes when the first review releases nothing, because routing would still
    skip the thread for its other unreviewed record, and the second releases the version, because its result is still
    among the 32 newest, the ones a release scan must cover however late the review comes."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _other_routed_results(store, "earlier", 32)
    first = _finding(store, "NADPH falls by half in the zwf deletion.")
    second = _finding(store, "GND1 abundance rises twofold.")
    result_id, version_id, _ = _routed_result(store, "thread-01", (first, second))
    _other_routed_results(store, "later", 31)

    _review(store, first)
    released_while_one_awaits_review = released_thread_versions(store)
    _review(store, second)

    assert released_while_one_awaits_review == []
    assert released_thread_versions(store) == [(result_id, version_id)]


def test_a_version_with_no_review_since_it_was_written_releases_nothing(tmp_path):
    """Route a thread version whose only finding never awaited review. The test passes when nothing is released,
    so a workspace where no one reviews after routing queues no extra routing."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    _routed_result(store, "thread-01", (_finding(store, "NADPH falls by half.", pending=False),))

    assert released_thread_versions(store) == []


def test_a_review_before_the_version_was_written_releases_nothing(tmp_path):
    """Review a held-back finding first, then write a thread version on it and route it. The test passes when
    nothing is released, because no evidence was reviewed after the version was written, so routing already saw
    it reviewed."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    finding = _finding(store, "NADPH falls by half in the zwf deletion.")
    _review(store, finding)
    _routed_result(store, "thread-01", (finding,))

    assert released_thread_versions(store) == []


def test_an_unreadable_result_or_missing_evidence_is_logged_and_not_released(tmp_path, caplog):
    """Save a Pollinate result whose content is not JSON, and a result whose thread state cites a record that does
    not exist beside the reviewed finding its version was written on, then a third result whose version is
    properly released. The test passes when only the third is released and a warning names each of the other
    two, so one bad record does not stop the scan."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    unreadable = _save_result(store, "not json", key="unreadable")
    finding = _finding(store, "NADPH falls by half in the zwf deletion.")
    state, update = _thread_update("thread-01", (finding,))
    (missing_version,) = publish_thread_updates(store, (update,), (state,), ())
    cites_missing = replace(state, material_evidence_ids=(finding, "no-such-record"))
    missing_result = _save_result(store, json.dumps(dict(
        result=asdict(BatchPollinateResult((finding,), (), (update,), (cites_missing,), ())), objectives=[])),
        key="missing")
    _review(store, finding)
    good_result, good_version, _ = _routed_result(store, "thread-02", (_finding(store, "GND1 rises twofold."),))
    _review(store, store.get_entry(good_version).derived_from[0])

    with caplog.at_level("WARNING", logger="opal.networking.pollinate_delivery_work"):
        released = released_thread_versions(store)

    assert released == [(good_result, good_version)]
    assert unreadable in caplog.text and missing_version in caplog.text and missing_result in caplog.text


def test_a_released_routing_task_names_exactly_one_thread_version(tmp_path):
    """Queue routing for a result naming two thread versions, and again naming none. The test passes when both
    raise ValueError, because a released task's output ID names one thread version."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))

    with pytest.raises(ValueError, match="exactly one"):
        queue_deliveries(store, "result-id", ["jeff"], thread_entry_ids=["version-a", "version-b"])
    with pytest.raises(ValueError, match="exactly one"):
        queue_deliveries(store, "result-id", ["jeff"], thread_entry_ids=[])


def test_a_task_naming_a_version_its_result_did_not_publish_fails_that_delivery(tmp_path):
    """Queue a released routing task that names a thread version its Pollinate result never published, and run it
    four times, each as if its retry delay had passed. The test passes when the first three runs fail with an error
    naming that version, the fourth does not run because three attempts exhaust a delivery, and the task stays
    recorded as failed after three attempts with no routing call made."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    result_id, _, _ = _routed_result(store, "thread-01", (_finding(store, "NADPH falls.", pending=False),))
    task_id = queue_deliveries(store, result_id, ["jeff"], thread_entry_ids=["unpublished-version"])[0]
    routing = RecordingRouting()

    def run_when_due() -> dict:
        """Run the task as if its retry delay had passed; the outcome names an error only when the run happened."""
        store.update_entry_metadata_fields(task_id, dict(delivery_retry_at="2000-01-01T00:00:00+00:00"))
        return deliver_one(store, store.get_entry(task_id), workspace_id=WORKSPACE_ID,
                           recipient_profiles={"jeff": {}}, inbox_store=InboxStore(tmp_path, tmp_path / "sessions"),
                           complete=routing)

    outcomes = [run_when_due() for _ in range(4)]
    task = store.get_entry(task_id).metadata

    assert [outcome["delivery_status"] for outcome in outcomes[:3]] == ["failed", "failed", "failed"]
    assert all("unpublished-version" in outcome.get("delivery_error", "") for outcome in outcomes[:3])
    assert "delivery_error" not in outcomes[3]
    assert task["delivery_status"] == "failed" and task["delivery_attempts"] == 3 and routing.prompts == []


def test_released_routing_reads_only_the_named_thread_and_skips_who_already_holds_it(tmp_path):
    """Save one result writing two threads on findings by erin, who is not on the roster, give jeff an inbox item
    for the first thread's version, and run a routing task that names the first thread's version for jeff and
    lummy, with a stand-in that records the prompt and abstains. The test passes when the prompt shows the first
    thread and not the second, and lummy is its only candidate, because jeff already holds that version."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    named = _thread_update("thread-01", (_finding(store, "NADPH falls by half.", author="erin", pending=False),))
    other = _thread_update("thread-02", (_finding(store, "Citrate rises.", author="erin", pending=False),))
    result_id, (named_version, _) = _pollinate_result(store, [named, other])
    inbox = InboxStore(tmp_path, tmp_path / "sessions")
    _hold_version(inbox, "jeff", named[1], named_version)
    task_id = queue_deliveries(store, result_id, ["jeff", "lummy"], thread_entry_ids=[named_version])[0]
    routing = RecordingRouting()

    outcome = deliver_one(store, store.get_entry(task_id), workspace_id=WORKSPACE_ID,
                          recipient_profiles={"jeff": {}, "lummy": {}}, inbox_store=inbox, complete=routing)

    assert outcome["delivery_status"] == "completed"
    assert '"thread_id": "thread-01"' in routing.prompts[0] and '"thread_id": "thread-02"' not in routing.prompts[0]
    assert routing.candidates() == {"lummy": ["thread-01"]}


def _hold_version(inbox: InboxStore, user_id: str, update: ThreadUpdate, version_id: str) -> None:
    """Give the person an inbox item for this thread version, as an earlier routing would have prepared it."""
    inbox.enqueue(InboxItem.create(
        workspace_id=WORKSPACE_ID, recipient_user_id=user_id, thread_id=update.thread_id,
        source_entry_id=version_id, material_version=f"{update.thread_id}:{update.material_version}",
        message="NADPH falls by half.", reason="It bears on redox.", target_advanced="redox",
        evidence_entry_ids=update.material_evidence_ids, utility=0.9, alternative_summary=""))


class _Context:
    def __init__(self, root: Path):
        self.workspace_id, self.root = WORKSPACE_ID, root
        self.store = KnowledgeStore(str(root / "knowledge_store.jsonl"))
        self.sessions_dir = root / "sessions"


class _Registry:
    """One workspace whose project.yaml, with Pollinate on and Germinate off, is read again on every reload."""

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


def _worker(tmp_path: Path, monkeypatch, users: dict = ROSTER) -> tuple[BackgroundWorker, _Context]:
    """A worker over one workspace with Pollinate on, Germinate off, and these users as its roster."""
    config_dir = tmp_path / "distro"
    config_dir.mkdir()
    (config_dir / "project.yaml").write_text(yaml.safe_dump({
        "project": {"name": "pilot", "description": "Redox study.",
                    "objectives": [{"id": "redox", "outcome": "Explain NADPH supply.", "priority": "high"}]},
        "paths": {"data": "./data", "schemas": "./schemas", "data_root": "./store"},
        "users": users,
        "pollinate": {"enabled": True},
        "background_worker": {"pollinate_enabled": True},
    }))
    context = _Context(tmp_path / "workspace")
    monkeypatch.setattr(pollinate, "complete_structured", CountingModel(recipient="jeff"))
    worker = BackgroundWorker(_Registry(context, config_dir), build_investigator=lambda ctx: None,
                              config={"pollinate_enabled": True})
    return worker, context


def _routing_tasks(store) -> list:
    return store.read_work_queue("delivery", ("pending", "executing", "failed", "completed", "exhausted"))


def _inbox_recipients(root: Path) -> list[str]:
    rows = [json.loads(line) for path in sorted((root / "inbox").glob("*.jsonl"))
            for line in path.read_text().splitlines() if line.strip()]
    return [row["recipient_user_id"] for row in rows]


def test_a_review_after_routing_queues_routing_for_that_thread_once(tmp_path, monkeypatch):
    """Let the worker pollinate one held-back finding by lummy, whose routing then tells no one, review the finding,
    and tick twice. The test passes when the first tick after the review adds exactly one routing task, named for
    that thread version alone and delivered to jeff in the same tick, where before the review no one was told, and
    the second tick adds no task and leaves jeff's one message as the only one in any inbox."""
    worker, context = _worker(tmp_path, monkeypatch)
    finding = _finding(context.store, "NADPH falls by half in the zwf deletion.")
    pollinate.run_pollinate_impl(context.store, context.root, "test")
    worker.tick()
    held_back, told_before = _routing_tasks(context.store), _inbox_recipients(context.root)
    _review(context.store, finding)

    worker.tick()
    after_review, told = _routing_tasks(context.store), _inbox_recipients(context.root)
    worker.tick()

    released = [task for task in after_review if task.entry_id not in {held.entry_id for held in held_back}]
    assert len(held_back) == 1 and told_before == [] and len(released) == 1 and told == ["jeff"]
    assert json.loads(released[0].content)["thread_entry_ids"] == [_latest_thread_version(context.store)]
    assert len(_routing_tasks(context.store)) == len(after_review) and _inbox_recipients(context.root) == ["jeff"]


def _latest_thread_version(store) -> str:
    store._index.ensure()
    return store._index.connection.execute("SELECT entry_id FROM thread_latest").fetchone()[0]


def test_a_workspace_with_no_roster_queues_and_logs_nothing_for_a_released_version(tmp_path, monkeypatch, caplog):
    """Give a workspace with no users a released thread version and ask the worker to queue released routing
    twice. The test passes when no routing task is queued and nothing is logged about a released thread, since
    with no one to route to nothing would ever be published and the version would be found again every tick."""
    worker, context = _worker(tmp_path, monkeypatch, users={})
    finding = _finding(context.store, "NADPH falls by half in the zwf deletion.")
    _routed_result(context.store, "thread-01", (finding,))
    _review(context.store, finding)
    before = len(_routing_tasks(context.store))

    with caplog.at_level("INFO", logger="opal.background_worker"):
        queued = [worker._queue_released_routing(context, WORKSPACE_ID) for _ in range(2)]

    assert queued == [0, 0] and len(_routing_tasks(context.store)) == before
    assert "released thread" not in caplog.text
