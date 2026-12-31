"""Test contract: investigator selection, concurrent budgets, and queue outcomes agree.

How: use real stores and callers with scripted provider responses or execution
receipts to check mechanical integration. Real scientific reasoning and model
decisions are covered by separate real-model tests.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import runpy
import sys
import threading
from types import SimpleNamespace

import pytest

from opal import core_utils as core
from opal.agentic_analysis.adaptive_investigator import AdaptiveInvestigator
from opal.agentic_analysis.background_investigator import BackgroundInvestigator, TaskScope
from opal.background_worker import BackgroundWorker
from opal.agentic_analysis.investigation_budget import Budget, request_budget
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.llm_credentials import current_scope
from opal.session_updates import render_session_briefing, select_session_updates
from opal.tool_executors import background_tool_instructions, build_tool_executors

pytestmark = pytest.mark.gate

INVESTIGATE_SCRIPT = Path(__file__).resolve().parents[4] / 'scripts/investigate.py'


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


def _worker(store, investigator, clock=None):
    context = SimpleNamespace(store=store)
    registry = SimpleNamespace(iter_contexts=lambda: iter([('test', context)]))
    return BackgroundWorker(registry, lambda _: investigator, clock=clock)


def _run_and_retry(store, task_id, investigator):
    """Tick twice, more than an hour apart, so the inferred task's one retry clears the hourly throttle; returns
    the number of investigations completed and the task's status between the two ticks."""
    now = [datetime(2026, 11, 16, 12, tzinfo=timezone.utc)]
    worker = _worker(store, investigator, clock=lambda: now[0])
    completed = worker.tick()
    status_after_first_run = store.get_entry(task_id).metadata['investigation_status']
    now[0] += timedelta(hours=1, minutes=1)
    return completed + worker.tick(), status_after_first_run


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
    """A no-report execution returns the task to pending, and only its second run marks the task failed. The
    notebook path the investigator reports remains discoverable in queue metadata."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    task_id = _queued_task(store)
    runs = []

    def save_nothing(scope):
        runs.append(scope)
        return None

    investigator = SimpleNamespace(investigate=save_nothing, last_notebook_path='notebooks/failed.ipynb',
                                   last_outcome=dict(resolution='failed', remaining_work=['No report']))
    completed, status_after_first_run = _run_and_retry(store, task_id, investigator)
    metadata = store.get_entry(task_id).metadata
    assert status_after_first_run == 'pending' and len(runs) == 2
    assert completed == 0 and metadata['investigation_status'] == 'failed'
    assert metadata['investigation_notebook_path'] == 'notebooks/failed.ipynb'


def test_provider_exception_keeps_queue_audit_pointer(tmp_path):
    """A propagated provider failure returns the task to pending, and the same failure on its one retry marks it
    failed. The failed queue item keeps the notebook path the investigator reports."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    task_id = _queued_task(store)
    runs = []

    def fail(scope):
        runs.append(scope)
        raise RuntimeError('provider unavailable')

    investigator = SimpleNamespace(investigate=fail, last_notebook_path='notebooks/provider-error.ipynb',
                                   last_outcome=dict(resolution='failed', remaining_work=['Provider failed']))
    completed, status_after_first_run = _run_and_retry(store, task_id, investigator)
    metadata = store.get_entry(task_id).metadata
    assert status_after_first_run == 'pending' and len(runs) == 2
    assert completed == 0 and metadata['investigation_status'] == 'failed'
    assert metadata['investigation_notebook_path'] == 'notebooks/provider-error.ipynb'


def test_cli_entrypoint_loads():
    """The executable CLI imports the selector and exposes its existing argument interface."""
    import subprocess

    result = subprocess.run([sys.executable, str(INVESTIGATE_SCRIPT), '--help'], capture_output=True, text=True)
    assert result.returncode == 0 and '--max-iterations' in result.stdout


def _write_annotated_proteins(data_dir, schema_dir):
    """Save a two-protein annotation table and its schema, each in its own directory."""
    data_dir.mkdir()
    schema_dir.mkdir()
    (data_dir / 'cli_proteins.csv').write_text('feature_id,process\nP1,glycolysis\nP2,apoptosis\n')
    sheet = dict(sheet='default', status='no_recognizable_samples', feature_index_name='feature_id',
                 annotation_columns=['process'], columns=['feature_id', 'process'])
    schema = dict(file='cli_proteins.csv', confirmed=True, sheets=[sheet])
    (schema_dir / 'schema__cli_proteins.json').write_text(json.dumps(schema))


@pytest.mark.parametrize('reports, exit_code', [(['Viability fell by half.'], 0), ([], 1)])
def test_cli_runs_its_question_and_prints_the_saved_report(tmp_path, monkeypatch, capsys, reports, exit_code):
    """Run the script past argument parsing with the model-driven run replaced by one that records its request,
    searches an annotation table with the investigator's own tool and saves the given reports. The investigator must
    receive the command line's task, iteration cap and reasoning effort, hold every default specialist rule, and work
    under the server's credential. Its search must find P2, the one apoptosis protein, which takes both the data and
    the schema directory named on the command line. A saved report must reach the named workspace's store and the
    terminal, and the exit code must be 0 only when a report was saved. This says nothing about what a model would
    find."""
    _write_annotated_proteins(tmp_path / 'data', tmp_path / 'schemas')
    requests, prompts, credential_scopes, searches = [], [], [], []

    def investigate(investigator, scope, **options):
        requests.append((scope, options['max_iterations'], options['reasoning_effort']))
        prompts.append(investigator._system_prompt)
        credential_scopes.append(current_scope())
        searches.append(json.loads(investigator._execute_tool('find_features_by_annotation', dict(
            annotation_file='cli_proteins.csv', query_terms_json='["apoptosis"]'))))
        saved = [investigator._store.write_entry('finding', report, 'system') for report in reports]
        return saved[-1] if saved else None

    monkeypatch.setenv('OPAL_INVESTIGATOR_MODE', 'adaptive')
    monkeypatch.setattr(AdaptiveInvestigator, 'investigate', investigate)
    monkeypatch.setattr(sys, 'argv', [
        'investigate.py', 'Did viability fall?', '--consumer', 'alice', '--benefit', 'Choose a dose',
        '--cost', 'light', '--max-iterations', '7', '--reasoning', 'low',
        '--workspace', 'cli/check', '--data-root', str(tmp_path / 'store'),
        '--data-dir', str(tmp_path / 'data'), '--schema-dir', str(tmp_path / 'schemas')])
    with pytest.raises(SystemExit) as finished:
        runpy.run_path(str(INVESTIGATE_SCRIPT), run_name='__main__')

    store = KnowledgeStore(str(tmp_path / 'store/cli/check/knowledge_store.jsonl'))
    printed = capsys.readouterr().out
    assert finished.value.code == exit_code
    assert requests == [(TaskScope('Did viability fall?', 'alice', 'Choose a dose', [], 'light', 'explicit'), 7, 'low')]
    assert [rule for rule in background_tool_instructions() if rule not in prompts[0]] == []
    assert credential_scopes[0] is not None and credential_scopes[0].server_work
    assert searches[0].get('feature_ids') == ['P2']
    assert [finding.content for finding in store.read_entries(entry_type='finding')] == reports
    assert all(report in printed for report in reports)
