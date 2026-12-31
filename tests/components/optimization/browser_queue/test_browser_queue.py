"""Test explicit investigation requests against the store, reader and background worker.

An isolated workspace supplies real hashed input files and a persistent knowledge store.
The deterministic investigator double exercises only the worker's handoff and receipt.
Scientific execution and confidentiality of investigator output need their own real-path evidence.
"""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from opal.background_worker import BackgroundWorker
from opal.optimization.browser_queue import browser_inputs, enqueue_browser_investigation
from opal.optimization.browser_reader import BrowserReader
from opal.knowledge.knowledge_store import KnowledgeStore

pytestmark = pytest.mark.gate


@pytest.fixture
def workspace(tmp_path):
    config = SimpleNamespace(users={"ana": {}, "lee": {}}, datasets={"signal": {"file": "signal.csv"}},
                             project_objectives=[], germinate={}, mycelium_model={})
    data = tmp_path / "files"
    data.mkdir()
    (data / "signal.csv").write_text("group,signal\na,1\nb,3\n")
    return SimpleNamespace(workspace_id="sample", root=tmp_path, data_dir=data,
                           project_config=config, store=KnowledgeStore(str(tmp_path / "store.jsonl"), browser_config=lambda: config))


@pytest.fixture
def request_body(workspace):
    entry_id = workspace.store.write_entry("open_question", "How do the mean signals compare?", "ana")
    record = BrowserReader(workspace, "ana").record(entry_id)["record"]
    item, = browser_inputs(workspace, "ana")["inputs"]
    return dict(action="investigate", question=record["text"], request_id="first", target_id=entry_id,
                record_token=record["record_token"], inputs=[{"id": item["id"], "sha256": item["sha256"]}])


def _enqueue(workspace, body):
    return enqueue_browser_investigation(workspace, "ana", body)


def _worker(workspace, build):
    registry = SimpleNamespace(iter_contexts=lambda: [(workspace.workspace_id, workspace)],
                               reload_project_config=lambda _: workspace.project_config)
    return BackgroundWorker(registry, build, raise_workspace_errors=True)


def test_concurrent_and_reopened_replay(workspace, request_body):
    """Concurrent submissions and a fresh store reader return one private task and immutable acknowledgement."""
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: _enqueue(workspace, request_body), range(8)))
    status, ack = results[0]
    workspace.store = KnowledgeStore(str(workspace.store.store_path))
    assert status == 202 and all(result == results[0] for result in results)
    assert _enqueue(workspace, request_body) == results[0]
    assert _enqueue(workspace, {**request_body, "question": "Other research?"})[0] == 409
    tasks = workspace.store.read_work_queue("investigation", ("pending",))
    assert [task.entry_id for task in tasks] == [ack["task_id"]]
    with pytest.raises(KeyError):
        BrowserReader(workspace, "lee").task(ack["task_id"])


def test_hidden_target_private_input_and_scoped_listing(workspace, request_body):
    """A colleague cannot authorize a private question or learn a private input from the browser catalog."""
    private = workspace.store.write_entry("open_question", "Personal check.", "lee", share_scope="private")
    workspace.project_config.datasets["hidden"] = {"file": "signal.csv", "share_scope": "private", "source_user": "lee"}
    visible = browser_inputs(workspace, "ana")["inputs"]
    assert [item["id"] for item in visible] == ["signal"]
    assert _enqueue(workspace, {**request_body, "target_id": private})[0] == 404
    assert _enqueue(workspace, {**request_body, "inputs": [{**request_body["inputs"][0], "id": "hidden"}]})[0] == 404


@pytest.mark.parametrize("change,issue", [("missing", "input_missing"), ("changed", "input_changed"),
                                          ("revoked", "permission_changed"), ("target", "target_changed")])
def test_worker_rechecks_inputs_and_access(workspace, request_body, change, issue):
    """Removing bytes or access, or editing the question after enqueue, ends the task without a finding."""
    _, ack = _enqueue(workspace, request_body)
    path = workspace.data_dir / "signal.csv"
    if change == "missing":
        path.unlink()
    elif change == "changed":
        path.write_text("group,signal\na,7\n")
    elif change == "revoked":
        del workspace.project_config.users["ana"]
    else:
        workspace.store.update_entry_metadata(request_body["target_id"], "need", "A different question")
    worker = _worker(workspace, lambda _: pytest.fail("Blocked before investigator construction"))
    assert worker.tick() == 0
    task = workspace.store.get_entry(ack["task_id"])
    assert (task.metadata["investigation_status"], task.metadata["issue_code"]) == ("blocked", issue)
    assert workspace.store.read_entries(entry_type="finding") == []


def test_legacy_investigator_blocks_before_model(workspace, request_body):
    """The worker persists a restricted outcome when its investigator has no scoped publication entry point."""
    _, ack = _enqueue(workspace, request_body)
    legacy = SimpleNamespace(investigate=lambda _: pytest.fail("Legacy publication path"))
    worker = _worker(workspace, lambda _: legacy)
    assert worker.tick() == worker.tick() == 0
    task = BrowserReader(workspace, "ana").task(ack["task_id"])
    assert (task["state"], task["issue_code"], task["result_record_id"]) == ("blocked", "output_restricted", None)


def test_explicit_worker_handoff(workspace, request_body):
    """With autonomous selection disabled, the worker hands over exact bytes, requester and live guidance once."""
    _, ack = _enqueue(workspace, request_body)
    decision = workspace.store.write_entry("decision", "Use calibrated values.", "ana", share_scope="private")

    def accept(ctx, task_id, scope, *, inputs, guidance_ids, output_scope):
        assert task_id == ack["task_id"] and scope.source == "explicit" and scope.requested_by == "ana"
        assert scope.required_data == [request_body["target_id"]] and guidance_ids == [decision]
        assert output_scope == "private"
        frozen, = inputs
        assert frozen["relative_path"] == "signal.csv"
        assert frozen["sha256"] == request_body["inputs"][0]["sha256"]
        assert frozen["scope"] == "workspace"
        from tests.components.optimization.browser_queue.publication_support import stage_mean
        return stage_mean(ctx, task_id, scope, inputs, guidance_ids, output_scope)
    worker = _worker(workspace, lambda _: SimpleNamespace(investigate_browser=accept))
    assert worker.tick() == 1 and worker.tick() == 0
    task = BrowserReader(workspace, "ana").task(ack["task_id"])
    assert task["state"] == "completed" and task["result_record_id"]
    assert workspace.store.get_visible_entry(task["result_record_id"], "lee") is None


def _restart_phase(root, phase):
    import json
    from pathlib import Path

    root = Path(root)
    config = SimpleNamespace(users={"ana": {}}, datasets={"signal": {"file": "signal.csv"}},
                             project_objectives=[], germinate={}, mycelium_model={})
    ctx = SimpleNamespace(root=root, workspace_id="sample", project_config=config,
                          store=KnowledgeStore(str(root / "store.jsonl")), data_dir=root)
    envelope = root / "request.json"
    if phase == "submit":
        (root / "signal.csv").write_text("signal\n1\n2\n")
        entry_id = ctx.store.write_entry("open_question", "Mean signal?", "ana")
        token = BrowserReader(ctx, "ana").record(entry_id)["record"]["record_token"]
        item, = browser_inputs(ctx, "ana")["inputs"]
        payload = dict(action="investigate", target_id=entry_id, record_token=token, request_id="restart",
                       question="Mean signal?", inputs=[{"id": item["id"], "sha256": item["sha256"]}])
        envelope.write_text(json.dumps(payload))
    status, ack = _enqueue(ctx, json.loads(envelope.read_text()))
    assert status == 202
    if phase == "resume":
        assert _worker(ctx, lambda _: object()).tick() == 0
        task = BrowserReader(ctx, "ana").task(ack["task_id"])
        assert (task["state"], task["issue_code"]) == ("blocked", "output_restricted")
        assert len(ctx.store.read_entries(entry_type="background_task")) == 1
    print(json.dumps(ack, sort_keys=True))


def test_process_restart(tmp_path):
    """A fresh process recovers one acknowledged task and the existing worker claims that same task."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    import opal

    script = Path(__file__).resolve()
    # Preserve the installed package search roots, including editable source checkouts.
    runner = "import opal,runpy,sys; opal.__path__[:] = " + repr(list(map(str, opal.__path__)))
    runner += "; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
    def phase(name):
        return subprocess.check_output([sys.executable, "-c", runner, str(script), str(tmp_path), name],
                                       text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert phase("submit") == phase("resume")


if __name__ == "__main__":
    import sys
    _restart_phase(*sys.argv[1:])


def _other_tasks(workspace):
    """Include legacy queue rows that a full worker tick would claim or recover."""
    ids = []
    for state in ("pending", "executing", "failed"):
        entry_id = workspace.store.write_entry("background_task", '{"pending_investigation":true}', "ana",
                                               metadata=dict(investigation_status=state,
                                                             started_at="2000-01-01T00:00:00+00:00"))
        ids.append(entry_id)
    return ids


def test_targeted_drain_ignores_other_work(workspace, request_body):
    """An older legacy queue and another queued browser task remain byte-identical during targeted execution."""
    others = _other_tasks(workspace)
    others.append(_enqueue(workspace, {**request_body, "request_id": "other"})[1]["task_id"])
    _, ack = _enqueue(workspace, request_body)
    snapshots = [workspace.store.get_entry(i).to_dict() for i in others]
    worker = _worker(workspace, lambda _: object())
    for task_id in others[:3]:
        with pytest.raises(KeyError):
            worker.run_browser_task(workspace, task_id)
    assert worker.run_browser_task(workspace, ack["task_id"]) == "blocked"
    assert worker.run_browser_task(workspace, ack["task_id"]) == "blocked"
    assert snapshots == [workspace.store.get_entry(i).to_dict() for i in others]


def test_recover_only_named_stale_claim(workspace, request_body):
    """Two interrupted browser executions retain their state until the named one is explicitly recovered."""
    ids = [_enqueue(workspace, {**request_body, "request_id": key})[1]["task_id"] for key in ("a", "b")]
    for task_id in ids:
        workspace.store.update_entry_metadata_fields(task_id, dict(investigation_status="executing",
                                                                   started_at="2000-01-01T00:00:00+00:00"))
    worker = _worker(workspace, lambda _: pytest.fail("An interrupted execution must not be replayed"))
    assert worker.run_browser_task(workspace, ids[0]) == "blocked"
    assert workspace.store.get_entry(ids[0]).metadata["issue_code"] == "execution_interrupted"
    assert workspace.store.get_entry(ids[1]).metadata["investigation_status"] == "executing"


def test_targeted_claim_is_live_until_return(workspace, request_body):
    """A second call during a slow investigation observes the live claim even after the orphan timeout."""
    from datetime import datetime, timedelta, timezone
    from threading import Event

    _, ack = _enqueue(workspace, request_body)
    entered, release = Event(), Event()
    task_id = ack["task_id"]

    def scoped(ctx, claim, scope, *, inputs, guidance_ids, output_scope):
        entered.set()
        assert release.wait(5)
        from tests.components.optimization.browser_queue.publication_support import stage_mean
        return stage_mean(ctx, claim, scope, inputs, guidance_ids, output_scope)

    worker = _worker(workspace, lambda _: SimpleNamespace(investigate_browser=scoped))
    with ThreadPoolExecutor(1) as executor:
        running = executor.submit(worker.run_browser_task, workspace, task_id)
        try:
            assert entered.wait(5)
            worker._clock = lambda: datetime.now(timezone.utc) + timedelta(days=1)
            assert worker.run_browser_task(workspace, task_id) == "executing"
        finally:
            release.set()
        assert running.result() == "completed"
    assert worker.run_browser_task(workspace, task_id) == "completed"
    assert len(workspace.store.read_entries(entry_type="finding")) == 1


def test_evidence_reaches_investigator_and_stale_reference_blocks(workspace, request_body):
    """The dispatcher retains exact submitted evidence and rejects a changed version before execution."""
    from opal.optimization.browser_commands import apply_browser_command
    store = workspace.store
    item = store.write_entry("observation", "Calibration was complete.", "ana")
    token = BrowserReader(workspace, "ana").record(item)["record"]["record_token"]
    request = {**request_body, "evidence": [{"id": item, "record_token": token}]}
    status, ack = apply_browser_command(workspace, "ana", request)
    assert status == 202
    receipt = store.get_entry(ack["task_id"])
    import json
    scope = json.loads(receipt.content)["scope"]
    assert scope["required_data"] == receipt.derived_from == [request["target_id"], item]
    assert receipt.metadata["evidence"] == request["evidence"]
    seen = []

    def inspect(ctx, task_id, scope, *, inputs, guidance_ids, output_scope):
        from opal.optimization.browser_queue import BrowserTaskBlocked
        seen.append(scope.required_data)
        raise BrowserTaskBlocked("output_restricted")

    worker = _worker(workspace, lambda _: SimpleNamespace(investigate_browser=inspect))
    assert worker.run_browser_task(workspace, receipt.entry_id) == "blocked"
    assert seen == [[request["target_id"], item]]
    assert apply_browser_command(workspace, "ana", request_body)[0] == 409
    _, second = apply_browser_command(workspace, "ana", {**request, "request_id": "second"})
    store.update_entry_metadata(item, "pending_review", True)
    assert worker.run_browser_task(workspace, second["task_id"]) == "blocked"
    assert store.get_entry(second["task_id"]).metadata["issue_code"] == "target_changed"
    assert seen == [[request["target_id"], item]]
    assert apply_browser_command(workspace, "ana", {**request, "request_id": "third"})[0] == 409


def _leave_claim(workspace, body):
    _, ack = _enqueue(workspace, body)
    task_id = ack["task_id"]
    workspace.store.update_entry_metadata_fields(task_id, dict(investigation_status="executing",
                                                              started_at="2000-01-01T00:00:00+00:00"))
    return task_id


def _stage_claimed_result(workspace, body):
    """Leave a stale claim whose finding was already published with its captured basis."""
    import json
    from opal.agentic_analysis.background_investigator import TaskScope
    from tests.components.optimization.browser_queue.publication_support import stage_mean

    task_id = _leave_claim(workspace, body)
    scope = TaskScope(**json.loads(workspace.store.get_entry(task_id).content)["scope"])
    grants = [dict(body["inputs"][0], scope="workspace", relative_path="signal.csv")]
    stage_mean(workspace, task_id, scope, grants, [], "private")
    return task_id


def test_recovery_requires_a_durable_basis(workspace, request_body):
    """A handwritten finding and a complete one whose publication ledger is gone stay blocked. An intact one completes."""
    store = workspace.store
    task_id = _leave_claim(workspace, request_body)
    meta = dict(task_id=task_id, system_generated=True, requested_by="ana",
                browser_exposure_ids=[request_body["target_id"]], browser_input_ids=["signal"], pending_review=True)
    store.publish("browser-result:" + task_id, [dict(entry_type="finding", output_id="finding",
                  content="Measured result.", share_scope="private", metadata=meta)], source_user="ana")
    worker = _worker(workspace, lambda _: pytest.fail("Recovery must never rerun the investigator"))
    assert worker.run_browser_task(workspace, task_id) == worker.run_browser_task(workspace, task_id) == "blocked"

    damaged = _stage_claimed_result(workspace, {**request_body, "request_id": "damaged"})
    ledger, = workspace.root.rglob("basis.json")
    ledger.unlink()
    intact = _stage_claimed_result(workspace, {**request_body, "request_id": "intact"})
    assert worker.run_browser_task(workspace, damaged) == "blocked"
    assert worker.run_browser_task(workspace, intact) == "completed"
