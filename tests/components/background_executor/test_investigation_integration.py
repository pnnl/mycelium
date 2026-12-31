"""Test contract: investigator selection, concurrent budgets, and queue outcomes agree.

How: use real stores and callers with scripted provider responses or execution
receipts to check mechanical integration. Real scientific reasoning and model
decisions are covered by separate real-model tests.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import threading
from types import SimpleNamespace

import pytest

from opal import core_utils as core
from opal.adaptive_investigator import AdaptiveInvestigator
from opal.background_investigator import BackgroundInvestigator, TaskScope
from opal.background_worker import BackgroundWorker
from opal.investigation_budget import Budget, request_budget
from opal.investigation_factory import make_investigator
from opal.knowledge_store import KnowledgeStore
from opal.session_updates import render_session_briefing, select_session_updates
from opal.tool_executors import build_tool_executors

pytestmark = pytest.mark.gate


@pytest.mark.parametrize('mode, expected', [('adaptive', AdaptiveInvestigator), ('baseline', BackgroundInvestigator)])
def test_foreground_factory_uses_rollback_setting(tmp_path, monkeypatch, mode, expected):
    """The public executor constructs the selected class and retains its existing response fields."""
    monkeypatch.setenv('OPAL_INVESTIGATOR_MODE', mode)
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    seen = []

    def inspect(investigator, scope, **kwargs):
        seen.append(type(investigator))
        return None

    monkeypatch.setattr(expected, 'investigate', inspect)
    tools = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path))
    result = json.loads(tools['run_investigation']('Read available evidence', 'alice'))
    assert seen == [expected] and result['entry_id'] is None and 'notebook_path' in result


def test_unknown_mode_fails_before_work(monkeypatch):
    """A misspelled rollout setting is rejected instead of silently selecting a different investigator."""
    monkeypatch.setenv('OPAL_INVESTIGATOR_MODE', 'adapative')
    with pytest.raises(ValueError, match='adaptive or baseline'):
        make_investigator(tool_executors={}, tool_definitions=[], knowledge_store=None)


def test_concurrent_budgets_do_not_capture_other_work(monkeypatch):
    """Two overlapping investigations count only their own calls and leave unrelated requests unbudgeted."""
    barrier = threading.Barrier(3)
    response = SimpleNamespace(usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    monkeypatch.setattr(core, '_create_unbudgeted_message', lambda *args, **kwargs: response)

    def execute(model):
        budget = Budget()
        with request_budget(budget):
            barrier.wait(timeout=5)
            core._create_message(None, model=model, max_tokens=10)
            barrier.wait(timeout=5)
        return budget.calls

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(execute, 'first')
        second = pool.submit(execute, 'second')
        barrier.wait(timeout=5)
        core._create_message(None, model='unrelated', max_tokens=10)
        barrier.wait(timeout=5)
    assert [call['model'] for call in first.result()] == ['first']
    assert [call['model'] for call in second.result()] == ['second']
    assert core._REQUEST_BUDGET.get() is None


def _queued_task(store):
    scope = TaskScope('Assess the available measurements', 'alice', '', [], 'light', 'inferred')
    return store.write_entry('background_task', json.dumps({
        'pending_investigation': True, 'scope': vars(scope),
    }), 'system')


def _worker(store, investigator):
    context = SimpleNamespace(store=store)
    registry = SimpleNamespace(iter_contexts=lambda: iter([('test', context)]))
    return BackgroundWorker(registry, lambda _: investigator)


@pytest.mark.parametrize('resolution', ['complete', 'partial', 'blocked'])
def test_worker_retains_resolution_in_delivery(tmp_path, resolution):
    """Saved partial and blocked reports complete queue execution but keep their qualification in the welcome message."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    task_id = _queued_task(store)
    remaining = [] if resolution == 'complete' else ['Paired samples are unavailable']
    outcome = dict(resolution=resolution, remaining_work=remaining)
    finding_id = store.write_entry('finding', 'Measurement audit; paired samples unavailable.', 'system',
                                  metadata=dict(outcome=outcome, pending_review=True))
    investigator = SimpleNamespace(investigate=lambda _: finding_id, last_outcome=outcome)
    completed = _worker(store, investigator).tick()
    updates = select_session_updates(store.read_entries(), 'alice', None)
    message = render_session_briefing('alice', updates).message
    expected = {'complete': 'is complete', 'partial': 'partial result', 'blocked': 'is blocked'}[resolution]
    assert completed == 1 and store.get_entry(task_id).metadata['investigation_outcome'] == outcome
    assert expected in message and 'Pending review' in message


def test_missing_report_fails_queue_with_notebook_pointer(tmp_path):
    """A no-report execution is failed and its notebook remains discoverable in queue metadata."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    task_id = _queued_task(store)
    investigator = SimpleNamespace(investigate=lambda _: None, last_notebook_path='notebooks/failed.ipynb',
                                   last_outcome=dict(resolution='failed', remaining_work=['No report']))
    completed = _worker(store, investigator).tick()
    metadata = store.get_entry(task_id).metadata
    assert completed == 0 and metadata['investigation_status'] == 'failed'
    assert metadata['investigation_notebook_path'] == 'notebooks/failed.ipynb'


def test_provider_exception_keeps_queue_audit_pointer(tmp_path):
    """A propagated provider failure keeps the investigator's notebook pointer on the failed queue item."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    task_id = _queued_task(store)

    def fail(scope):
        raise RuntimeError('provider unavailable')

    investigator = SimpleNamespace(investigate=fail, last_notebook_path='notebooks/provider-error.ipynb',
                                   last_outcome=dict(resolution='failed', remaining_work=['Provider failed']))
    completed = _worker(store, investigator).tick()
    metadata = store.get_entry(task_id).metadata
    assert completed == 0 and metadata['investigation_status'] == 'failed'
    assert metadata['investigation_notebook_path'] == 'notebooks/provider-error.ipynb'


def test_cli_entrypoint_loads():
    """The executable CLI imports the selector and exposes its existing argument interface."""
    from pathlib import Path
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[3] / 'scripts/investigate.py'
    result = subprocess.run([sys.executable, str(script), '--help'], capture_output=True, text=True)
    assert result.returncode == 0 and '--max-iterations' in result.stdout
