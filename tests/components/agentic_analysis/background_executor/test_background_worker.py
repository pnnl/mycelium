"""Test contract: BackgroundWorker.tick() finds every pending background_task
entry across all workspaces and drives it through the claim cycle correctly —
pending becomes executing (atomic on the metadata write), then completed or
failed, with started_at and completed_at timestamps and the resulting
finding's entry_id stamped back onto the task. Entries already executing by a
peer are respected unless their claim is older than stale_threshold_s, in
which case they get reclaimed and re-run on the same tick. A first failure
returns the task to pending for one more run; a second marks it failed, not
stale, and only pending tasks are claimed, so it does not retry forever. The
worker processes one pending task per workspace per tick and iterates every
workspace the registry yields.

How: substitute the production WorkspaceRegistry and BackgroundInvestigator
with FakeRegistry and FakeInvestigator doubles that record the calls and
can be made to raise. Write background_task entries directly to a real
KnowledgeStore via a _write_pending_task helper, drive worker.tick(), and
assert on the resulting entry metadata and the doubles' recorded calls.

Out of scope: the agent_loop multi-step investigation chains themselves
(those run under regression tier in test_investigator_chain.py); the
daily-pollinate scheduler branch (covered separately in pollination tests).
"""

import pytest
pytestmark = pytest.mark.gate


import json
import threading
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.background_worker import BackgroundWorker
from opal.agentic_analysis.background_investigator import TaskScope


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------

class _FakeInvestigator:
    """Records every investigate() call. Optionally raises."""

    def __init__(self, return_id: str = "finding-001", raise_exc: Exception | None = None):
        self.calls: list[TaskScope] = []
        self._return_id = return_id
        self._raise = raise_exc

    def investigate(self, scope, **_kwargs):
        self.calls.append(scope)
        if self._raise is not None:
            raise self._raise
        return self._return_id


class _ReportingInvestigator(_FakeInvestigator):
    """Saves a new finding that names each scope it is asked to investigate and returns that finding's ID."""

    def __init__(self, store: KnowledgeStore):
        super().__init__()
        self._store = store

    def investigate(self, scope, **_kwargs):
        self.calls.append(scope)
        return self._store.write_entry("finding", f"Report on {scope.description}", "system")


class _OverlappingInvestigator(_FakeInvestigator):
    """Holds each investigation open until `cap` of them overlap, and records the most that ran at one time."""

    def __init__(self, cap: int):
        super().__init__()
        self._cap = cap
        self._overlap = threading.Barrier(cap)
        self._over_cap = threading.Event()
        self._guard = threading.Lock()
        self._running = 0
        self.most_running = 0

    def investigate(self, scope, **_kwargs):
        with self._guard:
            self.calls.append(scope)
            self._running += 1
            self.most_running = max(self.most_running, self._running)
            if self._running > self._cap:
                self._over_cap.set()
        self._overlap.wait(timeout=5.0)
        self._over_cap.wait(timeout=0.2)
        with self._guard:
            self._running -= 1
        return self._return_id


class _FakeContext:
    def __init__(self, workspace_id: str, store: KnowledgeStore):
        self.workspace_id = workspace_id
        self.store = store


class _FakeRegistry:
    """Mimics WorkspaceRegistry.iter_contexts() with a fixed list and counts the worker's scans of it."""

    def __init__(self, contexts):
        self._contexts = contexts
        self.scans = 0

    def iter_contexts(self):
        self.scans += 1
        for ctx in self._contexts:
            yield ctx.workspace_id, ctx

    def set_background_waker(self, callback):
        for ctx in self._contexts:
            ctx.store.set_background_task_callback(callback)


class _WatchedWake(threading.Event):
    """A worker's wake signal that also records the length of each poll wait the worker enters."""

    def __init__(self):
        super().__init__()
        self.waits: list[float | None] = []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        return super().wait(timeout)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_pending_task(store: KnowledgeStore, description: str = "test") -> str:
    """Write a background_task entry with pending_investigation=true."""
    return store.write_entry(
        entry_type="background_task",
        content=json.dumps({
            "pending_investigation": True,
            "scope": {
                "description":    description,
                "consumer":       "jeff",
                "benefit":        "testing",
                "required_data":  [],
                "estimated_cost": "light",
                "source":         "explicit",
            },
        }),
        source_user="system",
        derived_from=[],
        metadata={"session_id": "s-test"},
    )


def _make_workspace(tmp_path: Path) -> tuple[KnowledgeStore, _FakeContext]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "knowledge_store.jsonl"
    # Queue tests return these fixed IDs; successful execution requires real reports.
    reports = [dict(entry_id=identity, entry_type="finding", content="Recorded test result",
                    source_user="system", derived_from=[], metadata={},
                    timestamp="2026-01-01T00:00:00+00:00", stale=False)
               for identity in ("finding-001", "f-001")]
    path.write_text("".join(json.dumps(report) + "\n" for report in reports))
    store = KnowledgeStore(str(path))
    return store, _FakeContext(tmp_path.name, store)


def _write_claimed_task(store: KnowledgeStore, description: str, started_at: datetime) -> str:
    """Write a task that another worker claimed at `started_at` and has not finished."""
    entry_id = _write_pending_task(store, description)
    store.update_entry_metadata_fields(entry_id, {
        "investigation_status": "executing", "started_at": started_at.isoformat(),
    })
    return entry_id


def _delivered_report(store: KnowledgeStore, task_id: str) -> tuple:
    """The text of the finding a task records, with the task and the people that finding's delivery names."""
    finding = store.get_entry(store.get_entry(task_id).metadata["investigation_finding_id"])
    delivery = finding.metadata.get("delivery", {})
    return finding.content, delivery.get("source_task_id"), delivery.get("recipient_user_ids")


def _wait_until(condition, timeout: float = 5.0) -> bool:
    """Poll a condition that a worker thread makes true; return whether it became true in time."""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return bool(condition())


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_tick_runs_one_pending_task(tmp_path):
    """Run one task in a store that already holds two older findings. The task must complete and record the report
    this run saved, and that report's delivery must name this task and jeff, its consumer."""
    store, ctx = _make_workspace(tmp_path)
    eid = _write_pending_task(store, "investigate ceramide")

    inv = _ReportingInvestigator(store)
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: inv)
    n = worker.tick()

    assert n == 1
    assert len(inv.calls) == 1
    assert inv.calls[0].description == "investigate ceramide"

    entry = store.get_entry(eid)
    assert entry.metadata["investigation_status"] == "completed"
    assert _delivered_report(store, eid) == ("Report on investigate ceramide", eid, ["jeff"])
    assert entry.metadata.get("started_at") is not None
    assert entry.metadata.get("completed_at") is not None
    # Stale-flagged so the cascade doesn't re-run it
    assert entry.stale is True


def test_tick_no_pending_returns_zero(tmp_path):
    store, ctx = _make_workspace(tmp_path)
    inv = _FakeInvestigator()
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: inv)

    assert worker.tick() == 0
    assert inv.calls == []


def test_tick_skips_already_completed(tmp_path):
    """A task already marked completed should not be re-run."""
    store, ctx = _make_workspace(tmp_path)
    eid = _write_pending_task(store)
    store.update_entry_metadata(eid, "investigation_status", "completed")

    inv = _FakeInvestigator()
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: inv)
    assert worker.tick() == 0
    assert inv.calls == []


def test_tick_skips_currently_executing(tmp_path):
    """A claim from another worker (status=executing, fresh) is respected."""
    store, ctx = _make_workspace(tmp_path)
    eid = _write_pending_task(store)
    store.update_entry_metadata(eid, "investigation_status", "executing")
    store.update_entry_metadata(eid, "started_at", datetime.now(timezone.utc).isoformat())

    inv = _FakeInvestigator()
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: inv)
    assert worker.tick() == 0
    assert inv.calls == []


# ---------------------------------------------------------------------------
# Stale-claim recovery
# ---------------------------------------------------------------------------

def test_stale_executing_is_reclaimed_and_run(tmp_path):
    """An entry stuck at executing past stale_threshold is reclaimed
    (status -> pending) and then run on the same tick."""
    store, ctx = _make_workspace(tmp_path)
    eid = _write_pending_task(store)
    store.update_entry_metadata(eid, "investigation_status", "executing")
    long_ago = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    store.update_entry_metadata(eid, "started_at", long_ago)

    inv = _FakeInvestigator()
    worker = BackgroundWorker(
        _FakeRegistry([ctx]),
        build_investigator=lambda c: inv,
        config={"stale_threshold_s": 60},  # 1 min — easily exceeded
    )
    n = worker.tick()
    assert n == 1
    assert len(inv.calls) == 1

    entry = store.get_entry(eid)
    assert entry.metadata["investigation_status"] == "completed"


def test_fresh_executing_is_not_reclaimed(tmp_path):
    """An entry recently claimed by a peer is left alone."""
    store, ctx = _make_workspace(tmp_path)
    eid = _write_pending_task(store)
    store.update_entry_metadata(eid, "investigation_status", "executing")
    store.update_entry_metadata(eid, "started_at", datetime.now(timezone.utc).isoformat())

    inv = _FakeInvestigator()
    worker = BackgroundWorker(
        _FakeRegistry([ctx]),
        build_investigator=lambda c: inv,
        config={"stale_threshold_s": 1800},
    )
    assert worker.tick() == 0
    assert inv.calls == []
    # Status unchanged
    assert store.get_entry(eid).metadata["investigation_status"] == "executing"


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------

def test_investigator_failure_marks_failed(tmp_path):
    """Run a requested task through two ticks whose investigator raises, since a first failure only returns the
    task to pending for its one retry. The task must then be failed with the error kept and not stale."""
    store, ctx = _make_workspace(tmp_path)
    eid = _write_pending_task(store)

    inv = _FakeInvestigator(raise_exc=ValueError("agent_loop bombed"))
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: inv)
    assert [worker.tick(), worker.tick()] == [0, 0]   # failures don't count as completed runs
    assert len(inv.calls) == 2

    entry = store.get_entry(eid)
    assert entry.metadata["investigation_status"] == "failed"
    assert "agent_loop bombed" in entry.metadata.get("investigation_error", "")
    # Not stale, so the consumer's next pull reports it; only pending tasks are claimed again
    assert entry.stale is False


def test_failed_task_not_retried_next_tick(tmp_path):
    """Fail a requested task twice, its first run and its one retry, then swap in a healthy investigator. The next
    tick must run nothing after those two runs, so a twice-failed task is not retried forever."""
    store, ctx = _make_workspace(tmp_path)
    _write_pending_task(store)

    boom = _FakeInvestigator(raise_exc=RuntimeError("boom"))
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: boom)
    worker.tick()
    worker.tick()
    assert len(boom.calls) == 2
    # Now swap to a healthy investigator and tick again — must not re-run
    healthy = _FakeInvestigator()
    worker._build_investigator = lambda c: healthy
    assert worker.tick() == 0
    assert healthy.calls == []


# ---------------------------------------------------------------------------
# Multiple pending: one per tick (sequential)
# ---------------------------------------------------------------------------

def test_one_per_workspace_per_tick(tmp_path):
    """Queue two tasks in one workspace. Each tick must run the oldest one left, a third tick must find none, and
    each task must record and deliver to jeff the report saved for its own request."""
    store, ctx = _make_workspace(tmp_path)
    first = _write_pending_task(store, "first")
    second = _write_pending_task(store, "second")

    inv = _ReportingInvestigator(store)
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: inv)

    assert worker.tick() == 1
    assert len(inv.calls) == 1
    assert inv.calls[0].description == "first"
    # Second tick picks up the second task
    assert worker.tick() == 1
    assert inv.calls[1].description == "second"
    # Third tick: drained
    assert worker.tick() == 0
    assert _delivered_report(store, first) == ("Report on first", first, ["jeff"])
    assert _delivered_report(store, second) == ("Report on second", second, ["jeff"])


# ---------------------------------------------------------------------------
# Multi-workspace
# ---------------------------------------------------------------------------

def test_iterates_all_workspaces(tmp_path):
    """Queue one task in each of two workspaces and tick once. Each workspace's own investigator must run its task
    once, and each store must hold that task's report, delivered to jeff."""
    store_a, ctx_a = _make_workspace(tmp_path / "a")
    store_b, ctx_b = _make_workspace(tmp_path / "b")
    task_a = _write_pending_task(store_a, "task in A")
    task_b = _write_pending_task(store_b, "task in B")

    investigators = {"a": _ReportingInvestigator(store_a), "b": _ReportingInvestigator(store_b)}
    worker = BackgroundWorker(_FakeRegistry([ctx_a, ctx_b]),
                              build_investigator=lambda context: investigators[context.workspace_id])
    n = worker.tick()
    assert n == 2
    assert [call.description for call in investigators["a"].calls] == ["task in A"]
    assert [call.description for call in investigators["b"].calls] == ["task in B"]
    assert _delivered_report(store_a, task_a) == ("Report on task in A", task_a, ["jeff"])
    assert _delivered_report(store_b, task_b) == ("Report on task in B", task_b, ["jeff"])


def test_workspaces_execute_concurrently_with_bounded_pool(tmp_path):
    """Tick four workspaces holding one task each under a cap of two. Every investigation waits for a second one to
    be running, then stays open for 0.2 seconds, or until a third starts. All four must complete with exactly two
    running at the busiest moment."""
    names = ["a", "b", "c", "d"]
    contexts = []
    for name in names:
        store, context = _make_workspace(tmp_path / name)
        _write_pending_task(store, f"task in {name}")
        contexts.append(context)
    investigator = _OverlappingInvestigator(cap=2)
    worker = BackgroundWorker(
        _FakeRegistry(contexts),
        build_investigator=lambda context: investigator,
        config={"max_workspace_workers": 2},
    )

    assert worker.tick() == 4
    assert sorted(call.description for call in investigator.calls) == [f"task in {name}" for name in names]
    assert investigator.most_running == 2


def test_concurrent_consumers_cannot_both_claim_one_task(tmp_path):
    """Two consumers racing one pending entry produce exactly one successful claim."""
    store, ctx = _make_workspace(tmp_path)
    entry_id = _write_pending_task(store, "claim once")
    entry = store.get_entry(entry_id)
    registry = _FakeRegistry([ctx])
    workers = [
        BackgroundWorker(registry, build_investigator=lambda context: _FakeInvestigator())
        for _ in range(2)
    ]
    barrier = threading.Barrier(2)
    results = []

    def claim(worker):
        barrier.wait(timeout=1.0)
        results.append(worker._claim(store, entry, "test", "investigation_status"))

    threads = [threading.Thread(target=claim, args=(worker,)) for worker in workers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=1.0)

    assert sorted(results) == [False, True]
    assert store.get_entry(entry_id).metadata["investigation_status"] == "executing"


def test_empty_compare_update_still_validates_entry_and_expected_state(tmp_path):
    """A no-op conditional update checks both identity and current metadata."""
    store, _ctx = _make_workspace(tmp_path)
    entry_id = _write_pending_task(store, "inspect only")

    assert store.compare_and_update_entry_metadata(
        entry_id,
        expected={"investigation_status": (None,)},
        updates={},
    ) is True
    assert store.compare_and_update_entry_metadata(
        entry_id,
        expected={"investigation_status": ("executing",)},
        updates={},
    ) is False
    with pytest.raises(KeyError):
        store.compare_and_update_entry_metadata(
            "missing",
            expected={},
            updates={},
        )


# ---------------------------------------------------------------------------
# Config plumbing
# ---------------------------------------------------------------------------

def test_disabled_worker_does_not_start(tmp_path, monkeypatch):
    """Start a disabled worker with a task pending while recording every thread start. It must start no thread, so
    nothing can run the task later, and must not run the task itself."""
    store, ctx = _make_workspace(tmp_path)
    _write_pending_task(store)

    inv = _FakeInvestigator()
    worker = BackgroundWorker(
        _FakeRegistry([ctx]),
        build_investigator=lambda c: inv,
        config={"enabled": False, "poll_interval_s": 0.01},
    )
    started_threads = []
    monkeypatch.setattr(threading.Thread, "start", lambda thread: started_threads.append(thread))
    worker.start()
    assert started_threads == []
    worker.stop(timeout=1.0)
    # Disabled worker doesn't loop; tick was never called
    assert inv.calls == []


def test_default_stale_threshold_and_poll_interval(tmp_path):
    """Confirm the stale-claim threshold defaults to 1800 seconds (30 minutes) and the poll interval to 300 (5
    minutes), and that a worker built without configuration applies both: it reruns a claim 1801 seconds old,
    leaves one 1799 seconds old to the peer holding it, and then waits 300 seconds before the next scan. Drift
    in either silently changes the worker's contention behavior.
    """
    from opal.background_worker import DEFAULTS
    store, ctx = _make_workspace(tmp_path)
    now = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    held = _write_claimed_task(store, "held by a peer", now - timedelta(seconds=1799))
    _write_claimed_task(store, "abandoned", now - timedelta(seconds=1801))
    inv = _FakeInvestigator()
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: inv, clock=lambda: now)
    wake = _WatchedWake()
    worker._wake = wake

    worker.start()
    assert _wait_until(lambda: wake.waits)
    worker.stop(timeout=5.0)

    assert DEFAULTS["stale_threshold_s"] == 1800
    assert DEFAULTS["poll_interval_s"] == 300
    assert [call.description for call in inv.calls] == ["abandoned"]
    assert store.get_entry(held).metadata["investigation_status"] == "executing"
    assert wake.waits == [300]


# ---------------------------------------------------------------------------
# Loop lifecycle (smoke — no mocking of LLM, just thread mechanics)
# ---------------------------------------------------------------------------

def test_start_stop_cycle(tmp_path):
    """Start a worker that polls every 0.05 seconds, see it scan its workspaces at least twice, and stop it. The
    thread it started must have ended, beyond the worker no longer holding a reference to it."""
    store, ctx = _make_workspace(tmp_path)
    inv = _FakeInvestigator()
    registry = _FakeRegistry([ctx])
    worker = BackgroundWorker(
        registry,
        build_investigator=lambda c: inv,
        config={"poll_interval_s": 0.05},
    )
    worker.start()
    loop_thread = worker._thread
    assert _wait_until(lambda: registry.scans >= 2)
    worker.stop(timeout=5.0)
    assert not loop_thread.is_alive()
    assert worker._thread is None


def test_new_queue_entry_wakes_worker_without_waiting_for_poll_interval(tmp_path):
    """Append a task once the worker has scanned its workspaces and entered a 60-second poll wait. The task must run
    within five seconds, which only an interrupted wait allows."""
    store, ctx = _make_workspace(tmp_path)
    investigator = _FakeInvestigator()
    registry = _FakeRegistry([ctx])
    worker = BackgroundWorker(
        registry,
        build_investigator=lambda context: investigator,
        config={"poll_interval_s": 60},
    )
    wake = _WatchedWake()
    worker._wake = wake
    worker.start()
    assert _wait_until(lambda: registry.scans and 60 in wake.waits)

    _write_pending_task(store, "wake immediately")
    _wait_until(lambda: investigator.calls)
    worker.stop(timeout=5.0)

    assert [call.description for call in investigator.calls] == ["wake immediately"]
