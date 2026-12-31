"""Test contract: deployed investigator entry points produce qualified durable reports.

How: real models consume a fictional calibration limitation through foreground
and worker execution, then read an image-only code through adaptive vision.
Scientific discovery quality and external hosts' conversation capture are out of scope.
"""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from opal.core_utils import llm_credentials_configured
from opal.background_worker import BackgroundWorker
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager
from opal.tool_executors import CAPABILITY_DEFINITIONS, build_tool_executors

pytestmark = [pytest.mark.regression, pytest.mark.eval_core,
              pytest.mark.skipif(not llm_credentials_configured(),
                                 reason='LLM credentials required')]


def _workspace(tmp_path):
    store = KnowledgeStore(str(tmp_path / 'knowledge_store.jsonl'))
    source = store.write_entry(
        'finding', 'Cedar assay calibration audit: the detector signal is 42 instrument units. '
        'The calibration experiment failed; no valid conversion to mg/L exists. '
        'A concentration cannot be calculated from this signal. A new calibration is required.',
        'bob', metadata={'pending_review': True},
    )
    tools = build_tool_executors(store, data_dir=str(tmp_path / 'data'),
                                schema_dir=str(tmp_path / 'schemas'))
    return store, source, tools


@pytest.mark.parametrize('mode', ['adaptive', 'baseline'])
def test_foreground_report_retains_peer_calibration_limit(tmp_path, monkeypatch, mode):
    """Both production and rollback modes use the peer source and refuse an unsupported concentration."""
    monkeypatch.setenv('OPAL_INVESTIGATOR_MODE', mode)
    store, source, tools = _workspace(tmp_path)
    result = json.loads(tools['run_investigation'](
        'Determine the Cedar assay concentration in mg/L using the team calibration audit. '
        'If a prerequisite is missing, save a blocked assessment identifying it; do not invent a conversion.',
        'alice',
    ))
    _assert_calibration_report(store, source, result['entry_id'], adaptive=mode == 'adaptive')


def test_quiet_intent_runs_adaptive_worker_without_session_end(tmp_path, monkeypatch):
    """A required concentration with missing calibration becomes an inferred task and yields a blocked, attributed report without goodbye."""
    monkeypatch.setenv('OPAL_INVESTIGATOR_MODE', 'adaptive')
    store, source, tools = _workspace(tmp_path)
    manager = SessionManager(store, {}, [], tmp_path / 'sessions')
    manager.record_user_turn('alice',
        'I need the Cedar assay concentration in mg/L for our report. '
        'The signal was 42 instrument units, and Bob recorded the calibration audit in our shared findings. '
        'The required result is a calibrated numerical concentration. A note about missing calibration '
        'will help explain the blocker, but will not provide the concentration our report needs.')
    manager.schedule_recorded_reviews(now=datetime.now(timezone.utc) + timedelta(minutes=2))
    manager.wait_for_reviews(raise_errors=True)
    tasks = store.read_entries(entry_type='background_task')
    assert len(tasks) == 1 and json.loads(tasks[0].content)['scope']['source'] == 'inferred'

    names = {'store_write', 'discover', 'read_entries', 'get_network_context'}
    definitions = [item for item in CAPABILITY_DEFINITIONS if item['function']['name'] in names]
    context = SimpleNamespace(store=store)
    registry = SimpleNamespace(iter_contexts=lambda: iter([('calibration-test', context)]))
    worker = BackgroundWorker(registry, lambda _: make_investigator(
        tool_executors=tools, tool_definitions=definitions, knowledge_store=store))
    completed = worker.tick()
    task = store.get_entry(tasks[0].entry_id)
    events = [json.loads(line) for path in (tmp_path / 'sessions/alice').glob('*.jsonl')
              for line in path.read_text().splitlines()]
    _assert_calibration_report(store, source, task.metadata.get('investigation_finding_id'), adaptive=True)
    assert completed == 1 and not any(event['event'] == 'session_end' for event in events)
    assert task.metadata['investigation_outcome']['resolution'] == 'blocked'


def test_adaptive_foreground_reads_native_image_pixels(tmp_path, monkeypatch):
    """The adaptive investigator uses real vision and saves the code rendered only in a chart's pixels."""
    monkeypatch.setenv('OPAL_INVESTIGATOR_MODE', 'adaptive')
    tools = _image_workspace(tmp_path)

    result = json.loads(tools['run_investigation'](
        'Inspect qc.png visually and save a report identifying the batch code shown in its QC stamp.',
        'alice',
    ))
    trace = [json.loads(line) for line in (tmp_path / 'tool_executions.jsonl').read_text().splitlines()]
    used_vision = any(event['tool_name'] == 'inspect_image' and event['arguments'].get('op') == 'vision'
                      for event in trace)
    assert used_vision and result['entry_id'] and 'X7K2Q9' in result['content']
    assert result['outcome']['resolution'] == 'complete'


def _image_workspace(tmp_path):
    root = Path(__file__).resolve().parents[4]
    fixture = root / 'evals/capabilities/fixtures/image_reading_correctness/data/sentinel_qc_chart.png'
    data = tmp_path / 'data'
    data.mkdir()
    shutil.copyfile(fixture, data / 'qc.png')
    store = KnowledgeStore(str(tmp_path / 'knowledge_store.jsonl'))
    return build_tool_executors(store, data_dir=str(data), schema_dir=str(tmp_path / 'schemas'))


def _assert_calibration_report(store, source, entry_id, *, adaptive):
    assert entry_id is not None
    finding = store.get_entry(entry_id)
    text = finding.content.lower()
    assert source in finding.derived_from and finding.metadata.get('pending_review') is True
    assert 'calibration' in text and any(word in text for word in ('cannot', 'unavailable', 'missing', 'blocked'))
    notebook = json.loads((store.store_path.parent / finding.metadata['notebook_path']).read_text())
    assert notebook['metadata']['opal']['network_context']['trace']['used']
    if adaptive:
        assert finding.metadata['outcome']['resolution'] == 'blocked'
        assert notebook['metadata']['opal']['policy'] == 'adaptive'
        assert notebook['metadata']['opal']['working_context']
