"""Test contract: BackgroundWorker.tick() finds every pending background_task
entry across all workspaces and drives it through the claim cycle correctly
— pending becomes executing (atomic on the metadata write), then completed
or failed, with started_at and completed_at timestamps and the resulting
finding's entry_id stamped back onto the task. Entries already executing
by a peer are respected unless their claim is older than stale_threshold_s,
in which case they get reclaimed and re-run on the same tick. Failures mark
the task failed and stale so the cascade does not retry forever. The worker
processes one pending task per workspace per tick and iterates every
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

from opal.knowledge_store import KnowledgeStore
from opal.background_worker import BackgroundWorker
from opal.background_investigator import TaskScope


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


class _FakeContext:
    def __init__(self, workspace_id: str, store: KnowledgeStore):
        self.workspace_id = workspace_id
        self.store = store


class _FakeRegistry:
    """Mimics WorkspaceRegistry.iter_contexts() with a fixed list."""

    def __init__(self, contexts):
        self._contexts = contexts

    def iter_contexts(self):
        for ctx in self._contexts:
            yield ctx.workspace_id, ctx

    def set_background_waker(self, callback):
        for ctx in self._contexts:
            ctx.store.set_background_task_callback(callback)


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
    return store, _FakeContext("test", store)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_tick_runs_one_pending_task(tmp_path):
    store, ctx = _make_workspace(tmp_path)
    eid = _write_pending_task(store, "investigate ceramide")

    inv = _FakeInvestigator(return_id="f-001")
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: inv)
    n = worker.tick()

    assert n == 1
    assert len(inv.calls) == 1
    assert inv.calls[0].description == "investigate ceramide"

    entry = store.get_entry(eid)
    assert entry.metadata["investigation_status"] == "completed"
    assert entry.metadata["investigation_finding_id"] == "f-001"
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
    store, ctx = _make_workspace(tmp_path)
    eid = _write_pending_task(store)

    inv = _FakeInvestigator(raise_exc=ValueError("agent_loop bombed"))
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: inv)
    n = worker.tick()
    assert n == 0   # failures don't count as completed runs

    entry = store.get_entry(eid)
    assert entry.metadata["investigation_status"] == "failed"
    assert "agent_loop bombed" in entry.metadata.get("investigation_error", "")
    # Stale-flagged so it doesn't retry forever
    assert entry.stale is True


def test_failed_task_not_retried_next_tick(tmp_path):
    store, ctx = _make_workspace(tmp_path)
    _write_pending_task(store)

    boom = _FakeInvestigator(raise_exc=RuntimeError("boom"))
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: boom)
    worker.tick()
    # Now swap to a healthy investigator and tick again — must not re-run
    healthy = _FakeInvestigator()
    worker._build_investigator = lambda c: healthy
    assert worker.tick() == 0
    assert healthy.calls == []


# ---------------------------------------------------------------------------
# Multiple pending: one per tick (sequential)
# ---------------------------------------------------------------------------

def test_one_per_workspace_per_tick(tmp_path):
    store, ctx = _make_workspace(tmp_path)
    _write_pending_task(store, "first")
    _write_pending_task(store, "second")

    inv = _FakeInvestigator()
    worker = BackgroundWorker(_FakeRegistry([ctx]), build_investigator=lambda c: inv)

    assert worker.tick() == 1
    assert len(inv.calls) == 1
    assert inv.calls[0].description == "first"
    # Second tick picks up the second task
    assert worker.tick() == 1
    assert inv.calls[1].description == "second"
    # Third tick: drained
    assert worker.tick() == 0


# ---------------------------------------------------------------------------
# Multi-workspace
# ---------------------------------------------------------------------------

def test_iterates_all_workspaces(tmp_path):
    store_a, ctx_a = _make_workspace(tmp_path / "a")
    store_b, ctx_b = _make_workspace(tmp_path / "b")
    _write_pending_task(store_a, "task in A")
    _write_pending_task(store_b, "task in B")

    inv = _FakeInvestigator()
    worker = BackgroundWorker(_FakeRegistry([ctx_a, ctx_b]), build_investigator=lambda c: inv)
    n = worker.tick()
    assert n == 2
    descriptions = sorted(c.description for c in inv.calls)
    assert descriptions == ["task in A", "task in B"]


def test_workspaces_execute_concurrently_with_bounded_pool(tmp_path):
    """Two workspaces may progress together while each still drains one task."""
    store_a, ctx_a = _make_workspace(tmp_path / "a")
    store_b, ctx_b = _make_workspace(tmp_path / "b")
    _write_pending_task(store_a, "task in A")
    _write_pending_task(store_b, "task in B")
    barrier = threading.Barrier(2)

    class BarrierInvestigator(_FakeInvestigator):
        def investigate(self, scope, **kwargs):
            self.calls.append(scope)
            barrier.wait(timeout=1.0)
            return self._return_id

    investigator = BarrierInvestigator()
    worker = BackgroundWorker(
        _FakeRegistry([ctx_a, ctx_b]),
        build_investigator=lambda context: investigator,
        config={"max_workspace_workers": 2},
    )

    assert worker.tick() == 2
    assert sorted(call.description for call in investigator.calls) == ["task in A", "task in B"]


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

def test_disabled_worker_does_not_start(tmp_path):
    store, ctx = _make_workspace(tmp_path)
    _write_pending_task(store)

    inv = _FakeInvestigator()
    worker = BackgroundWorker(
        _FakeRegistry([ctx]),
        build_investigator=lambda c: inv,
        config={"enabled": False, "poll_interval_s": 0.01},
    )
    worker.start()
    time.sleep(0.05)
    worker.stop(timeout=1.0)
    # Disabled worker doesn't loop; tick was never called
    assert inv.calls == []


def test_default_stale_threshold_and_poll_interval(tmp_path):
    """Read the DEFAULTS dict on background_worker and confirm stale_threshold_s
    is 1800 (30 minutes) and poll_interval_s is 300 (5 minutes). These two
    constants are load-bearing: stale_threshold gates when a peer's claim
    gets reclaimed, poll_interval gates how often each workspace is scanned.
    Drift in either silently changes the worker's contention behavior.
    """
    from opal.background_worker import DEFAULTS
    assert DEFAULTS["stale_threshold_s"] == 1800
    assert DEFAULTS["poll_interval_s"] == 300


# ---------------------------------------------------------------------------
# Loop lifecycle (smoke — no mocking of LLM, just thread mechanics)
# ---------------------------------------------------------------------------

def test_start_stop_cycle(tmp_path):
    store, ctx = _make_workspace(tmp_path)
    inv = _FakeInvestigator()
    worker = BackgroundWorker(
        _FakeRegistry([ctx]),
        build_investigator=lambda c: inv,
        config={"poll_interval_s": 0.05},
    )
    worker.start()
    time.sleep(0.15)   # at least 2 poll cycles
    worker.stop(timeout=1.0)
    # No crashes; ticks ran (no work to do, but the loop is alive)
    assert worker._thread is None


def test_new_queue_entry_wakes_worker_without_waiting_for_poll_interval(tmp_path):
    """Appending a background task interrupts a long worker poll wait."""
    store, ctx = _make_workspace(tmp_path)
    investigator = _FakeInvestigator()
    registry = _FakeRegistry([ctx])
    worker = BackgroundWorker(
        registry,
        build_investigator=lambda context: investigator,
        config={"poll_interval_s": 60},
    )
    worker.start()
    time.sleep(0.05)

    _write_pending_task(store, "wake immediately")
    deadline = time.monotonic() + 1.0
    while not investigator.calls and time.monotonic() < deadline:
        time.sleep(0.01)
    worker.stop(timeout=1.0)

    assert [call.description for call in investigator.calls] == ["wake immediately"]
