"""Verify the local browser process serves and drains the same isolated workspace.

Use real catalog, enqueue, worker and storage paths. A deterministic completion checks
only the post-model handoff, while process restart exercises a changed-input failure.
Scientific computation and output confidentiality require separate investigator evidence.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import yaml
from starlette.testclient import TestClient

from opal.background_worker import BackgroundWorker
from opal.core_utils import _get_client
from opal.llm_credentials import WorkspaceCredentialError, current_scope
from opal.optimization.browser_commands import apply_browser_command
from opal.optimization.browser_http import create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal
from opal.optimization.browser_http_catalog import LocalCatalog
from opal.optimization.browser_queue import browser_inputs
from opal.optimization.browser_reader import BrowserReader
from opal.optimization.browser_worker_runtime import (
    BrowserWorker, _browser_page, build_browser_investigator, serving_browser_workers,
)

pytestmark = pytest.mark.gate


@pytest.fixture
def copy_root(tmp_path):
    root = tmp_path / "replica"
    root.mkdir(mode=0o700)
    for area in ("data", "schemas", "store", "distros"):
        (root / area / "team").mkdir(parents=True)
    (root / "store/team/knowledge_store.jsonl").touch()
    (root / "data/team/calibration.csv").write_text("group,signal\na,1\nb,3\n")
    cfg = {"paths": {"data": str(root / "data/team"), "schemas": str(root / "schemas/team"),
                     "data_root": str(root / "store")}, "project": {"name": "test"}, "users": {"a": {}},
           "datasets": {"counts": {"file": "calibration.csv"}}}
    (root / "distros/team/project.yaml").write_text(yaml.safe_dump(cfg))
    (root / "replay-manifest.json").write_text(json.dumps({"source": str(tmp_path / "source"), "workspace": "team"}))
    return root


def request_body(ctx, request_id):
    target = ctx.store.write_entry("open_question", "Compare group signals.", "a")
    record = BrowserReader(ctx, "a").record(target)["record"]
    file, = browser_inputs(ctx, "a")["inputs"]
    return dict(action="investigate", question=record["text"], request_id=request_id,
                target_id=target, record_token=record["record_token"],
                inputs=[dict(id=file["id"], sha256=file["sha256"])])


def submit(ctx, request_id):
    code, ack = apply_browser_command(ctx, "a", request_body(ctx, request_id))
    assert code == 202, ack
    return ack["task_id"]


def historical_rows(ctx):
    history = {}
    for state in ("pending", "executing", "failed"):
        entry = ctx.store.write_entry("background_task", '{"pending_investigation":true}', "a",
                                      metadata=dict(investigation_status=state, started_at="2000-01-01T00:00:00+00:00"))
        history[entry] = ctx.store.get_entry(entry).to_dict()
    return history


def wait_for(ctx, task, expected):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if ctx.store.get_entry(task).metadata.get("investigation_status") == expected:
            return
        time.sleep(0.02)
    pytest.fail(f"Browser task failed to reach {expected}")


def _poll_hourly(monkeypatch):
    """Leave the queue's wake signal as the only way a running worker can notice a new request in time."""
    construct = BackgroundWorker.__init__

    def construct_with_hourly_poll(worker, registry, build, config):
        construct(worker, registry, build, config={**config, "poll_interval_s": 3600})

    monkeypatch.setattr(BackgroundWorker, "__init__", construct_with_hourly_poll)


def test_server_worker_runs_only_explicit_browser_tasks(copy_root, monkeypatch):
    """An explicit request wakes the worker using the browser's store; historical jobs remain byte-equivalent."""
    _poll_hourly(monkeypatch)
    catalog = LocalCatalog([copy_root])
    ctx = catalog.context("team")
    historical = historical_rows(ctx)
    stores_seen = []

    def build(worker_ctx):
        stores_seen.append(worker_ctx.store)
        def finish(actual_ctx, task_id, scope, **kwargs):
            from tests.components.optimization.browser_queue.publication_support import stage_mean
            return stage_mean(actual_ctx, task_id, scope, **kwargs)
        return SimpleNamespace(investigate_browser=finish)

    with serving_browser_workers(catalog, execute=True, build=build):
        origin = "http://127.0.0.1:8791"
        sessions = LocalSessions(copy_root.parent / "auth", origin)
        with TestClient(create_browser_app(sessions, catalog), base_url=origin) as client:
            grant = sessions.issue(Principal("a", "team"))
            login = client.post("/api/mycelium/v1/session/exchange", data={"grant": grant},
                                headers={"Origin": origin}, follow_redirects=False)
            assert login.status_code == 303
            response = client.post("/api/mycelium/v1/workspaces/team/commands", json=request_body(ctx, "example"),
                                   headers={"Origin": origin})
            assert response.status_code == 202
            task = response.json()["task_id"]
            wait_for(ctx, task, "completed")
            assert client.get(response.json()["task_url"]).json()["state"] == "completed"
    after_stop = submit(ctx, "another")
    with serving_browser_workers(catalog, execute=False):
        assert ctx.store.get_entry(after_stop).metadata["investigation_status"] == "pending"
    assert stores_seen == [ctx.store]
    assert all(ctx.store.get_entry(key).to_dict() == original for key, original in historical.items())


def _declare_browser_credential(root, credential):
    path = root / "distros/team/project.yaml"
    config = yaml.safe_load(path.read_text())
    config["llm"] = {"provider": "anthropic", "credential": credential}
    path.write_text(yaml.safe_dump(config))


def _synthetic_key(name):
    return f"deterministic-{name}-not-a-real-key"


def _browser_credentials(tmp_path, monkeypatch):
    credentials = tmp_path / "credentials"
    credentials.mkdir()
    monkeypatch.setenv("OPAL_CREDENTIALS_DIR", str(credentials))
    for name in ("first", "second"):
        path = credentials / f"{name}.env"
        path.write_text(f"ANTHROPIC_API_KEY={_synthetic_key(name)}\n")
        path.chmod(0o600)


def _client_credential():
    """Name the synthetic credential whose key a model client would send now, without revealing any other key."""
    key = _get_client().api_key
    return next((name for name in ("first", "second") if key == _synthetic_key(name)), "unknown")


def _scope_recording_investigator(observed):
    def build(ctx):
        def finish(actual_ctx, task_id, scope, **kwargs):
            from tests.components.optimization.browser_queue.publication_support import stage_mean
            binding = current_scope()
            observed.append(None if binding is None else (
                binding.workspace_id, binding.llm.credential if binding.llm else None,
                _client_credential(), binding.server_work,
            ))
            return stage_mean(actual_ctx, task_id, scope, **kwargs)
        return SimpleNamespace(investigate_browser=finish)
    return build


def test_tick_binds_declared_workspace_credential(copy_root, tmp_path, monkeypatch):
    """A real queued request reaches the deterministic post-model handoff under its workspace credential, then restores the caller's scope."""
    _browser_credentials(tmp_path, monkeypatch)
    _declare_browser_credential(copy_root, "first")
    catalog = LocalCatalog([copy_root])
    ctx = catalog.context("team")
    task = submit(ctx, "credential")
    observed = []
    worker = BrowserWorker(catalog, "team", build=_scope_recording_investigator(observed))

    completed = worker.tick()

    assert completed == 1 and ctx.store.get_entry(task).metadata["investigation_status"] == "completed"
    assert observed == [("team", "first", "first", False)] and current_scope() is None


def test_tick_reloads_credential_rotation(copy_root, tmp_path, monkeypatch):
    """Changing the credential declaration between ticks makes the next queued request use the replacement credential's name and key without restarting the worker."""
    _browser_credentials(tmp_path, monkeypatch)
    _declare_browser_credential(copy_root, "first")
    catalog = LocalCatalog([copy_root])
    ctx = catalog.context("team")
    observed = []
    worker = BrowserWorker(catalog, "team", build=_scope_recording_investigator(observed))
    first = submit(ctx, "before-rotation")
    worker.tick()
    _declare_browser_credential(copy_root, "second")
    second = submit(ctx, "after-rotation")

    worker.tick()

    assert all(ctx.store.get_entry(task).metadata["investigation_status"] == "completed" for task in (first, second))
    assert observed == [("team", "first", "first", False), ("team", "second", "second", False)] and current_scope() is None


def test_missing_credential_leaves_request_unclaimed(copy_root, tmp_path, monkeypatch):
    """A missing declared credential raises before a queued request changes, and never reaches the investigator or leaks a scope."""
    _browser_credentials(tmp_path, monkeypatch)
    _declare_browser_credential(copy_root, "missing")
    catalog = LocalCatalog([copy_root])
    ctx = catalog.context("team")
    task = submit(ctx, "missing-credential")
    before = ctx.store.get_entry(task).to_dict()
    worker = BrowserWorker(catalog, "team", build=lambda _: pytest.fail("Unexpected investigator construction"))

    with pytest.raises(WorkspaceCredentialError, match="missing"):
        worker.tick()

    assert ctx.store.get_entry(task).to_dict() == before and current_scope() is None


def run_stage(root, stage):
    catalog = LocalCatalog([root])
    ctx = catalog.context("team")
    if stage == "compete":
        with pytest.raises(RuntimeError, match="owning writer process"):
            with serving_browser_workers(catalog, execute=True):
                pytest.fail("Second writer acquired a leased copy")
        return
    if stage == "submit":
        task = submit(ctx, "restart")
        (root / "task-id").write_text(task)
        return
    task = (root / "task-id").read_text()
    with serving_browser_workers(catalog, execute=True, build=lambda _: pytest.fail("Unexpected model path")):
        wait_for(ctx, task, "blocked")
    assert ctx.store.get_entry(task).metadata["issue_code"] == "input_missing"


def process_stage(root, stage):
    source = str(Path(__file__).resolve().parents[4] / "src")
    env = {**os.environ, "PYTHONPATH": source}
    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(root), stage],
                   env=env, check=True, timeout=30)


def test_pending_request_survives_server_process_restart(copy_root):
    """A second process acquires the writer lease and blocks a pending request whose input disappeared."""
    process_stage(copy_root, "submit")
    (copy_root / "data/team/calibration.csv").unlink()
    process_stage(copy_root, "resume")


def test_concurrent_server_cannot_claim_same_copy(copy_root):
    """A second server process sees a lease conflict even before the first investigation arrives."""
    with serving_browser_workers(LocalCatalog([copy_root]), execute=True):
        process_stage(copy_root, "compete")


@pytest.mark.parametrize("mode,expected", [("baseline", "BackgroundInvestigator"), ("adaptive", "AdaptiveInvestigator")])
def test_factory_uses_configured_mode_and_store(copy_root, monkeypatch, mode, expected):
    """The real factory constructs the configured investigator class without running a model."""
    monkeypatch.setenv("OPAL_INVESTIGATOR_MODE", mode)
    ctx = LocalCatalog([copy_root]).context("team")
    investigator = build_browser_investigator(ctx)
    assert type(investigator).__name__ == expected and investigator._store is ctx.store


def _outcome(ctx, task):
    metadata = ctx.store.get_entry(task).metadata
    return metadata["investigation_status"], metadata.get("issue_code")


def test_recovery_crosses_bounded_pages(copy_root):
    """A terminal first page and an idle executing claim cannot starve later pending work.

    A second pass from the start of the queue completes a request that sorts before the
    last one read, and leaves the tasks blocked by the first pass alone.
    """
    catalog = LocalCatalog([copy_root])
    ctx = catalog.context("team")
    for i in range(35):
        task_row = dict(output_id="task", entry_type="background_task", content='{"pending_investigation":true}',
                        metadata=dict(request_origin="browser", investigation_status="completed"))
        ctx.store.publish(f"browser-investigation:!{i:03d}", [task_row], source_user="a")
    recovered = submit(ctx, "recover")
    ctx.store.update_entry_metadata_fields(recovered, {"investigation_status": "executing",
                                                       "started_at": "2000-01-01T00:00:00+00:00"})
    pending = submit(ctx, "pending")
    readings = copy_root / "data/team/calibration.csv"
    contents = readings.read_text()
    readings.unlink()
    investigated = []

    def finish(actual_ctx, task_id, scope, **kwargs):
        from tests.components.optimization.browser_queue.publication_support import stage_mean
        investigated.append(task_id)
        return stage_mean(actual_ctx, task_id, scope, **kwargs)

    worker = BrowserWorker(catalog, "team", build=lambda _: SimpleNamespace(investigate_browser=finish))
    worker.tick()
    assert _outcome(ctx, pending) == ("pending", None)
    worker.tick()
    assert _outcome(ctx, pending) == ("blocked", "input_missing")
    assert _outcome(ctx, recovered) == ("blocked", "execution_interrupted")

    readings.write_text(contents)
    later = submit(ctx, "last")
    operations = [ctx.store.get_entry(task).metadata["publication_operation"] for task in (later, pending)]
    assert operations == sorted(operations)
    worker.tick()
    worker.tick()
    assert _outcome(ctx, later) == ("completed", None) and investigated == [later]
    assert _outcome(ctx, pending) == ("blocked", "input_missing")
    assert _outcome(ctx, recovered) == ("blocked", "execution_interrupted")


def _measure_page(connection, cursor):
    steps = 0
    def count_step():
        nonlocal steps
        steps += 1
        return 0

    connection.set_progress_handler(count_step, 1)
    try:
        rows = _browser_page(connection, cursor)
    finally:
        connection.set_progress_handler(None, 0)
    return [row[0] for row in rows], steps


def _complete_publications(db, operations):
    with db:
        db.executemany("INSERT INTO entry_rows(id,operation,output,active) VALUES (?,?, 'task',1)",
                       [(op, op) for op in operations])
        db.executemany("INSERT INTO work_queue(entry_id,kind,status) VALUES (?, 'investigation','completed')",
                       [(op,) for op in operations])


def test_late_cursor_has_bounded_sqlite_work(copy_root):
    """The work of reading one page depends on the page, not on the history around it.

    With 10,000 publications, the first page and the page after 9,900 of them each take within twice the
    SQLite VM steps of a first page read when only 64 exist.
    """
    store = LocalCatalog([copy_root]).context("team").store
    store.count()
    db = store._index.connection
    prefix = "browser-investigation:"
    operations = [f"{prefix}{i:05d}" for i in range(10000)]
    _complete_publications(db, ["before", *operations[:64], "later"])
    short, short_steps = _measure_page(db, prefix)
    _complete_publications(db, operations[64:])
    first, first_steps = _measure_page(db, prefix)
    late, late_steps = _measure_page(db, operations[9899])
    tail, _ = _measure_page(db, operations[-2])

    assert short == first == operations[:32] and late == operations[9900:9932] and tail == operations[-1:]
    assert late_steps <= 2 * first_steps, (first_steps, late_steps)
    assert max(first_steps, late_steps) <= 2 * short_steps, (short_steps, first_steps, late_steps)


if __name__ == "__main__":
    run_stage(Path(sys.argv[1]), sys.argv[2])
