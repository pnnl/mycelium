"""Check disclosure boundaries after a browser investigation has run tools.

Drive the production capture, calculation, deferred publication and notebook
reader with explicit tool calls. Model selection and synthesis are evaluated separately.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.components.optimization.browser_basis.calculation_support import publish_single_calculation
from opal.agentic_analysis.background_investigator import TaskScope
from opal.knowledge.browser_artifacts import browser_artifact
from opal.knowledge.browser_basis import BrowserOutputBlocked
from opal.optimization.browser_investigation import BrowserInvestigation
from opal.agentic_analysis.investigation_notebook import read_investigation_notebook
from opal.knowledge.knowledge_store import KnowledgeStore

pytestmark = pytest.mark.gate


def fixture(root, *, source_private=False):
    config = SimpleNamespace(users={'owner': {}, 'peer': {}}, datasets={'signal': {'file': 'input.csv'}})
    store = KnowledgeStore(str(root / 'knowledge_store.jsonl'), browser_config=lambda: config)
    ctx = SimpleNamespace(store=store, root=root, data_dir=root / "data", project_config=config)
    question = store.write_entry('open_question', 'What is the mean score?', 'peer')
    fact = store.write_entry('observation', 'A blue label marks these samples.', 'owner',
                             share_scope='private' if source_private else 'workspace')
    path = ctx.data_dir / 'input.csv'
    path.parent.mkdir(parents=True)
    path.write_text('group,score\nA,2\nA,4\nB,10\n')
    grant = dict(id='signal', relative_path=path.name, scope='workspace', sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    scope = TaskScope('What is the mean score?', 'owner', '', [question], 'light', 'explicit')
    work = BrowserInvestigation(ctx, 'task1', scope, [grant], [], 'workspace')
    return ctx, work, fact


def complete(work, fact):
    work.messages()
    work.execute('read_entries', {'context_ids': [fact]})
    result = json.loads(work.execute('table_summary', dict(input_id='signal', value='score', filters={'group':'A'})))
    assert result['value'] == 3 and result['n'] == 2
    publish_single_calculation(work, result)
    from opal.agentic_analysis.background_investigator import _build_notebook
    notebook = _build_notebook(work.basis.task_id, work.scope, work.calls, None)
    return work.basis.publish(work.report, notebook)


@pytest.mark.parametrize('private', [True, False])
def test_uncited_read_governs_result_and_notebook_after_restart(tmp_path, private):
    """A private uncited read protects the report and notebook on reopen; the shared pair is readable."""
    ctx, work, fact = fixture(tmp_path, source_private=private)
    finding = complete(work, fact)
    ctx.store = KnowledgeStore(str(tmp_path / 'knowledge_store.jsonl'), browser_config=lambda: ctx.project_config)
    saved = ctx.store.get_visible_entry(finding, 'owner')
    assert saved.derived_from == [] and fact in saved.metadata['browser_exposure_ids']
    assert saved.share_scope == ('private' if private else 'workspace')
    data, _, _ = browser_artifact(ctx, 'owner', finding, 'notebook')
    calculation_cell, = [cell for cell in json.loads(data)['cells']
                         if cell.get('metadata', {}).get('opal', {}).get('tool') == 'table_summary']
    assert b'blue label' in data and calculation_cell['outputs'][0]['data']['application/json']['value'] == 3
    relative = str((work.basis.directory / 'notebook.ipynb').relative_to(tmp_path))
    assert 'error' in read_investigation_notebook(tmp_path, relative, 'all')
    if private:
        assert ctx.store.get_visible_entry(finding, 'peer') is None
        assert finding not in [e.entry_id for e in ctx.store.read_entries(viewer='peer')]
        with pytest.raises(KeyError):
            browser_artifact(ctx, 'peer', finding, 'notebook')
    else:
        assert browser_artifact(ctx, 'peer', finding, 'notebook')[0] == data


def test_overflow_blocks_even_after_early_private_read(tmp_path):
    """A private read among the first 256 remains in the durable ledger after capture overflows."""
    ctx, work, fact = fixture(tmp_path, source_private=True)
    work.basis.read(fact, 'tool')
    for i in range(255):
        work.basis.capture('record', str(i), 'version', 'workspace', 'preview')
    with pytest.raises(BrowserOutputBlocked, match='capture_overflow'):
        work.basis.capture('record', 'extra', 'version', 'workspace', 'preview')
    saved = json.loads((work.basis.directory / 'basis.json').read_bytes())
    assert saved['scope'] == 'private' and saved['status'] == 'blocked'
    assert saved['sources'][0]['id'] == fact and not ctx.store.read_entries(entry_type='finding')


def test_missing_scope_blocks_before_tool_output(tmp_path):
    """A file grant without a scope produces a durable restriction before a preview is returned."""
    ctx, work, _ = fixture(tmp_path)
    work.grants['signal'].pop('scope')
    with pytest.raises(BrowserOutputBlocked):
        work.messages()
    assert json.loads((work.basis.directory / 'basis.json').read_bytes())['status'] == 'blocked'
    assert not ctx.store.read_entries(entry_type='finding')


def test_permissions_rechecked_after_shared_publication(tmp_path):
    """Revoking dataset access for a peer denies direct access to the earlier shared notebook."""
    ctx, work, fact = fixture(tmp_path)
    finding = complete(work, fact)
    ctx.project_config.datasets['signal'].update(share_scope='private', source_user='owner')
    assert ctx.store.get_visible_entry(finding, 'peer') is None
    assert not ctx.store.read_entries(entry_type='finding', viewer='peer')
    with pytest.raises(KeyError):
        browser_artifact(ctx, 'peer', finding, 'notebook')
    assert browser_artifact(ctx, 'owner', finding, 'notebook')[0]


def test_changed_input_reverses_ordered_contrast(tmp_path):
    """Recompute signed range differences against the exact captured bytes of two independently staged CSV files."""
    observed = []
    for variant, scores in (('first', 'A,2\nA,6\nB,8\nB,10'), ('second', 'A,2\nA,6\nB,8\nB,16')):
        root = tmp_path / variant
        root.mkdir()
        ctx, work, _ = fixture(root)
        path = ctx.data_dir / 'input.csv'
        path.write_text('group,score\n' + scores + '\n')
        work.grants['signal']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        work.messages()
        answer = work.table('signal', value='score', filters={'group':'A'},
                            comparison_filters={'group':'B'}, statistic='range_difference')
        assert answer['n'] == answer['comparison_n'] == 2
        assert answer['sha256'] == work.grants['signal']['sha256']
        observed.append(answer['value'])
    assert observed == [2.0, -4.0]


def test_derived_result_inherits_current_access_without_citing_opened_source(tmp_path):
    """Restricting a result's source dataset hides prose derived from the result as well as the original."""
    ctx, work, fact = fixture(tmp_path)
    result = complete(work, fact)
    child = ctx.store.write_entry('interpretation', 'Follow-up interpretation.', 'owner', derived_from=[result])
    assert ctx.store.get_visible_entry(child, 'peer') is not None
    ctx.project_config.datasets.clear()
    assert ctx.store.get_visible_entry(child, 'peer') is None
    assert ctx.store.get_visible_entry(result, 'owner') is None


@pytest.mark.parametrize('failure', ['interrupted', 'blocked', 'manifest_missing'])
def test_same_task_cannot_discard_private_attempt(tmp_path, failure):
    """Reopening the same task cannot obtain a fresh workspace-wide basis after private exposure or incomplete capture."""
    ctx, work, fact = fixture(tmp_path, source_private=True)
    work.basis.read(fact, 'injected')
    if failure == 'blocked':
        with pytest.raises(BrowserOutputBlocked):
            work.basis.block('capture_overflow')
    elif failure == 'manifest_missing':
        (work.basis.directory / 'basis.json').unlink()
    with pytest.raises(BrowserOutputBlocked, match='prior_attempt_restricted'):
        BrowserInvestigation(ctx, 'task1', work.scope, list(work.grants.values()), [], 'workspace')
    assert not ctx.store.read_entries(entry_type='finding')


def _check_saved_exposures(work, delivered):
    """Read the owner vault as a restart would and require one intact receipt for each delivery so far."""
    state = json.loads((work.basis.directory / 'basis.json').read_bytes())
    assert len(state['exposures']) == len(delivered)
    for receipt, returned in zip(state['exposures'], delivered):
        data = (work.basis.directory / receipt['file']).read_bytes()
        assert data == returned.encode() and hashlib.sha256(data).hexdigest() == receipt['sha256']
    return state['exposures']


def test_preview_receipt_precedes_delivery_and_survives_interruption(tmp_path):
    """Each delivery's bytes and digest are already in the owner vault when the caller receives them, so a run stopped
    after either delivery retains it, and the preview's receipt names the requested input."""
    _, work, _ = fixture(tmp_path)
    injected = work.messages()[0]['content']
    _check_saved_exposures(work, [injected])
    preview = work.execute('table_summary', {'input_id': 'signal'})
    exposures = _check_saved_exposures(work, [injected, preview])
    assert exposures[-1]['request'] == {'tool': 'table_summary', 'arguments': {'input_id': 'signal'}}


@pytest.mark.parametrize('phase', ['preview', 'publish', 'retrieve'])
def test_policy_resolver_overrides_stale_workspace_context(tmp_path, phase):
    """A replaced live policy denies the peer or publisher even while the context object retains its earlier grant."""
    from copy import deepcopy
    ctx, work, fact = fixture(tmp_path)
    # Keep the store's policy resolver bound to the real config, while ctx carries a stale snapshot.
    live = ctx.project_config
    ctx.project_config = deepcopy(live)
    if phase == 'retrieve':
        result = complete(work, fact)
        del live.users['peer']
        with pytest.raises(KeyError):
            browser_artifact(ctx, 'peer', result, 'notebook')
        assert ctx.store.get_visible_entry(result, 'peer') is None
        return
    work.messages()
    if phase == 'preview':
        del live.users['owner']
        with pytest.raises(BrowserOutputBlocked, match='permission_changed'):
            work.execute('table_summary', {'input_id': 'signal'})
    else:
        result = json.loads(work.execute('table_summary', {'input_id': 'signal', 'value': 'score'}))
        publish_single_calculation(work, result)
        del live.datasets['signal']
        with pytest.raises(BrowserOutputBlocked, match='permission_changed'):
            work.basis.publish(work.report, {})
    assert work.basis.state['status'] == 'blocked'
    assert not ctx.store.read_entries(entry_type='finding')


def test_crashed_task_claim_survives_loss_of_output_directory(tmp_path):
    """The authoritative task claim rejects re-execution even if its unfinished filesystem directory is lost."""
    from dataclasses import asdict
    from opal.agentic_analysis.investigation_factory import make_investigator
    ctx, work, _ = fixture(tmp_path)
    task = ctx.store.write_entry('background_task', json.dumps({'scope': asdict(work.scope)}), 'owner',
                                 share_scope='private', metadata={'request_origin':'browser',
                                 'target_id':work.scope.required_data[0], 'expected_scope':'workspace',
                                 'browser_capture_started':True, 'inputs':[work.grants['signal']]})
    investigator = make_investigator(tool_executors={}, tool_definitions=[], knowledge_store=ctx.store)
    with pytest.raises(BrowserOutputBlocked, match='prior_attempt_restricted'):
        investigator.investigate_browser(ctx, task, work.scope, inputs=list(work.grants.values()),
                                         guidance_ids=[], output_scope='workspace')


def test_missing_returned_preview_prevents_publication(tmp_path):
    """When a preview receipt loses its exact bytes, the stored attempt blocks publication of the staged finding."""
    ctx, work, _ = fixture(tmp_path)
    work.messages()
    work.execute('table_summary', {'input_id':'signal'})
    result = json.loads(work.execute('table_summary', {'input_id':'signal', 'value':'score'}))
    publish_single_calculation(work, result)
    (work.basis.directory / work.basis.state['exposures'][1]['file']).unlink()
    with pytest.raises(BrowserOutputBlocked, match='capture_missing'):
        work.basis.publish(work.report, {})
    assert work.basis.state['status'] == 'blocked'
    assert not ctx.store.read_entries(entry_type='finding')
