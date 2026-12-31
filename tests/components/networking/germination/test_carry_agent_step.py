"""Test contract: historical journal jobs are preserved without launching new work.

How: seed a step under its original operation beside a current request and read the queue after restarts.
Out of scope: new planning work, covered by the planning job and investigator tests.
"""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from opal.background_worker import BackgroundWorker
from opal.knowledge.knowledge_store import KnowledgeStore
from tests.components.agentic_analysis.background_executor.test_background_worker import (
    _FakeContext, _FakeRegistry, _write_pending_task,
)
from tests.components.networking.germination.historical_steps import seed_historical_job

pytestmark = pytest.mark.gate


def test_historical_agent_request_does_not_grant_execution(tmp_path):
    """The original job remains readable and unclaimed while a newer request in the same store runs.
    The first restarted worker completes only that request, and the second finds nothing to do.
    """
    path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(path))
    finding = store.write_entry("finding", "Past reading", "lummy")
    step = dict(actor="agent", result_for="jeff", record_ids=[finding], thread_id="thread-01",
                step="Check dates", reason="Check the order")
    key = seed_historical_job(store, step, "old")
    current = _write_pending_task(store, "Check the new reading")
    launched = []

    def investigate(scope):
        launched.append(scope.description)
        return finding

    for completed in (1, 0):
        reader = KnowledgeStore(str(path))
        worker = BackgroundWorker(_FakeRegistry([_FakeContext("archive", reader)]),
                                  build_investigator=lambda ctx: SimpleNamespace(investigate=investigate))
        assert worker.tick() == completed
        job = reader.get_entry(key)
        assert json.loads(job.content)["scope"]["consumer"] == "jeff"
        assert not job.metadata.get("investigation_status")
        assert reader.get_entry(current).metadata["investigation_status"] == "completed"
    assert launched == ["Check the new reading"]


def test_restart_discards_a_cached_historical_claim(tmp_path):
    """An old disposable index still lists the historical job and has lost a current request.
    Restart rebuilds the queue with that request alone, without rewriting history.
    """
    path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(path)
    step = dict(actor="agent", result_for="jeff", record_ids=[], thread_id="thread-01",
                step="Check dates", reason="Check the order")
    key = seed_historical_job(store, step, "old")
    current = _write_pending_task(store)
    original = path.read_bytes()
    with sqlite3.connect(store._index.path) as cache:
        cache.execute("PRAGMA user_version=30")
        cache.execute("INSERT OR REPLACE INTO work_queue VALUES (?, 'investigation', 'pending', 0, 'jeff', 'inferred', '')",
                      (key,))
        cache.execute("DELETE FROM work_queue WHERE entry_id=?", (current,))

    reader = KnowledgeStore(path)

    assert [job.entry_id for job in reader.read_work_queue("investigation", ("pending",))] == [current]
    assert reader.get_entry(key).metadata["origin"] == "germinate"
    assert path.read_bytes() == original
