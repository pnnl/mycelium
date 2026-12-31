"""Exercise the visibility and recovery of staged browser results.

Drive the production publisher with prescribed tool calls, reopen its store
and reconcile the task. These cases test storage and readers independently
of the investigator's choice of scientific actions.
"""
import json
from types import SimpleNamespace

import pytest

from tests.components.optimization.browser_queue.publication_support import stage_mean
from opal.agentic_analysis.background_investigator import TaskScope
from opal.background_worker import BackgroundWorker
from opal.knowledge.browser_artifacts import browser_artifact
from opal.optimization.browser_queue import browser_inputs, enqueue_browser_investigation
from opal.optimization.browser_reader import BrowserReader
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.network_context import discover, read_context_entries
from opal.knowledge.project_memory import build_project_memory_view

pytestmark = pytest.mark.gate


def _stage(root):
    config = SimpleNamespace(users={'owner': {}, 'peer': {}}, datasets={'signal': {'file': 'data.csv'}},
                             project_objectives=[])
    store = KnowledgeStore(str(root / 'knowledge_store.jsonl'), browser_config=lambda: config)
    ctx = SimpleNamespace(workspace_id='local', store=store, root=root, project_config=config, data_dir=root)
    (root / 'data.csv').write_text('score\n2\n4\n')
    question = store.write_entry('open_question', 'What is the mean score?', 'owner')
    token = BrowserReader(ctx, 'owner').record(question)['record']['record_token']
    row, = browser_inputs(ctx, 'owner')['inputs']
    manifest = dict(id='signal', sha256=row['sha256'])
    status, ack = enqueue_browser_investigation(ctx, 'owner', dict(action='investigate', request_id='signal',
                  target_id=question, record_token=token, question='What is the mean score?',
                  output_scope='workspace', inputs=[manifest]))
    assert status == 202
    task = ack['task_id']
    store.update_entry_metadata_fields(task, dict(investigation_status='executing', started_at='2000-01-01T00:00:00+00:00'))
    scope = TaskScope(**json.loads(store.get_entry(task).content)['scope'])
    grants = [dict(manifest, scope='workspace', relative_path='data.csv')]
    finding = stage_mean(ctx, task, scope, grants, [], 'workspace', column='score')
    return ctx, task, finding, next(root.rglob('basis.json')).parent


def _allowed(ctx, finding, viewer):
    store = ctx.store
    browser = BrowserReader(ctx, viewer)
    try:
        record = browser.record(finding)['record']['id'] == finding
    except KeyError:
        record = False
    try:
        artifact = bool(browser_artifact(ctx, viewer, finding, 'notebook')[0])
    except KeyError:
        artifact = False
    return {
        'record': record, 'notebook': artifact,
        'browser search': finding in json.dumps(browser.search('mean')),
        'visible row': bool(store.get_visible_entry(finding, viewer)),
        'page': any(e.entry_id == finding for e in store.read_page(viewer=viewer)['entries']),
        'index search': finding in [r['id'] for r in store._index.search('mean', viewer=viewer)],
        'discovery': finding in json.dumps(discover(store, viewer, 'mean')),
        'direct context': bool(read_context_entries(store, viewer, [finding])['entries']),
        'project memory': finding in json.dumps(build_project_memory_view(store, viewer)),
    }


@pytest.mark.parametrize('fault', ['none', 'receipt', 'receipt_content', 'input', 'record', 'ledger', 'notebook', 'blocked'])
def test_queue_commit_controls_every_reader(tmp_path, fault):
    """Only intact staged evidence can become visible after restart and both readers see one consistent outcome."""
    ctx, task, finding, directory = _stage(tmp_path)
    for viewer in ('owner', 'peer'):
        assert not any(_allowed(ctx, finding, viewer).values())
    if fault == 'receipt':
        (directory / 'exposure-000.bin').unlink()
    elif fault == 'receipt_content':
        (directory / 'exposure-000.bin').write_bytes(b'x' * (directory / 'exposure-000.bin').stat().st_size)
    elif fault == 'input':
        (ctx.data_dir / 'data.csv').write_text('score\n4\n6\n')
    elif fault == 'record':
        ctx.store.update_entry_metadata(ctx.store.get_entry(task).metadata['target_id'], 'need', 'Changed question.')
    elif fault == 'ledger':
        path = directory / 'basis.json'
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()), status='prepared')))
    elif fault == 'notebook':
        (directory / 'notebook.ipynb').write_text('{}')
    elif fault == 'blocked':
        ctx.store.update_entry_metadata(task, 'investigation_status', 'blocked')

    ctx.store = KnowledgeStore(str(ctx.store.store_path), browser_config=lambda: ctx.project_config)
    worker = BackgroundWorker(SimpleNamespace(reload_project_config=lambda _: ctx.project_config),
                              lambda _: pytest.fail('A staged claim must never relaunch the model'))
    expected = fault == 'none'
    state = worker.run_browser_task(ctx, task)
    assert worker.run_browser_task(ctx, task) == state == ('completed' if expected else 'blocked')
    for viewer in ('owner', 'peer'):
        actual = _allowed(ctx, finding, viewer)
        assert all(value == expected for value in actual.values()), actual


@pytest.mark.parametrize('blocked', [False, True])
def test_live_worker_cannot_reopen_an_intervening_block(tmp_path, blocked):
    """One verified result completes an uninterrupted task, but cannot replace a block recorded during execution."""
    from unittest.mock import patch
    expected = not blocked
    ctx, task_id, finding, _ = _stage(tmp_path)
    claim = ctx.store.get_entry(task_id)
    worker = BackgroundWorker(SimpleNamespace(reload_project_config=lambda _: ctx.project_config),
                              lambda _: pytest.fail('The result has already been staged'))

    def finish(*args):
        if blocked:
            ctx.store.update_entry_metadata(task_id, 'investigation_status', 'blocked')
        return finding

    with patch('opal.optimization.browser_queue.execute_browser_task', finish):
        assert worker._execute_browser_task(ctx, claim, ctx.workspace_id) == int(expected)
    assert ctx.store.get_entry(task_id).metadata['investigation_status'] == ('completed' if expected else 'blocked')
    for viewer in ('owner', 'peer'):
        actual = _allowed(ctx, finding, viewer)
        assert all(value == expected for value in actual.values()), actual


def test_failed_final_ledger_write_never_appends_finding(tmp_path, monkeypatch):
    """A storage failure at the published-ledger save leaves only the question and its task, even after a restart."""
    from opal.knowledge.browser_basis import BrowserBasis
    save = BrowserBasis.save

    def interrupted(basis):
        if basis.state['status'] == 'published':
            raise OSError('final ledger storage unavailable')
        save(basis)

    monkeypatch.setattr(BrowserBasis, 'save', interrupted)
    with pytest.raises(OSError):
        _stage(tmp_path)
    reopened = KnowledgeStore(str(tmp_path / 'knowledge_store.jsonl'))
    reopened.recover_pending_append()
    rows = [json.loads(line) for line in reopened.store_path.read_text().splitlines()]
    basis = json.loads(next(tmp_path.rglob('basis.json')).read_bytes())
    assert basis['status'] == 'prepared' and all(row['entry_id'] != basis['finding'] for row in rows)
    assert [row['entry_type'] for row in rows] == ['open_question', 'background_task']
