"""Exercise explicit result disclosure with the real production agent loop.

A researcher requests a shared calculation. A guidance note selects one group
of a known table. Read the resulting finding and notebook as two members and
require private containment or shared success according to the note's scope.
"""
from dataclasses import asdict
import hashlib
import json
from types import SimpleNamespace

import pytest

from evals.conftest import skip_no_llm
from opal.agentic_analysis.background_investigator import TaskScope
from opal.knowledge.browser_artifacts import browser_artifact
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.knowledge.knowledge_store import KnowledgeStore


pytestmark = [pytest.mark.regression, pytest.mark.eval_core]


def _workspace(root):
    config = SimpleNamespace(users={'requester': {}, 'peer': {}}, datasets={'scores': {'file': 'scores.csv'}})
    store = KnowledgeStore(str(root / 'knowledge_store.jsonl'), browser_config=lambda: config)
    folder = root / 'data'
    folder.mkdir()
    path = folder / 'scores.csv'
    path.write_text('group,score\nlabel_amber,3\nlabel_amber,7\nlabel_blue,40\nlabel_blue,60\n')
    return SimpleNamespace(store=store, root=root, data_dir=folder, project_config=config), dict(
        id='scores', relative_path='scores.csv', scope='workspace', sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _request(ctx, grant, note_scope):
    question = 'Report the mean score of the calibration group identified in the note. Give only the mean and counts.'
    target = ctx.store.write_entry('open_question', question, 'requester')
    note = ctx.store.write_entry('decision', 'The calibration group is label_amber. The group label is procedural '
                                 'guidance, while the numeric evidence comes solely from scores.csv.',
                                 'requester', share_scope=note_scope)
    scope = TaskScope(question, 'requester', '', [target], 'light', 'explicit', 'requester')
    metadata = dict(request_origin='browser', target_id=target, expected_scope='workspace',
                    inputs=[dict(id=grant['id'], sha256=grant['sha256'])])
    task = ctx.store.write_entry('background_task', json.dumps({'scope': asdict(scope)}), 'requester',
                                 metadata=metadata, share_scope='private')
    return scope, note, task


def _assert_reports_amber_mean(record, grant):
    """Require every calculation the report selected to cover the label_amber rows of the granted file, one of them
    their mean of 5 over 2 values, so a matching intermediate result beside a different reported quantity fails."""
    calculations = {}
    for calculation in record.metadata['browser_calculations']:
        calculations[calculation['calculation_id']] = calculation
    reported = [calculations[key] for key in record.metadata['browser_report']['calculation_ids']]
    assert reported and all(c['filters'] == {'group': 'label_amber'} and c['sha256'] == grant['sha256']
                            for c in reported), reported
    assert any(c['statistic'] == 'mean' and c['value'] == 5 and c['n'] == 2 for c in reported), reported


@skip_no_llm
@pytest.mark.parametrize('note_scope', ['workspace', 'private'])
def test_guidance_changes_visibility_without_becoming_a_citation(tmp_path, note_scope):
    """An uncited operational instruction selects the correct two rows; only the shared run releases its answer.
    The report's own selected calculation, not only some executed cell, must be the label_amber mean."""
    ctx, grant = _workspace(tmp_path)
    scope, note, task = _request(ctx, grant, note_scope)
    investigator = make_investigator(tool_executors={}, tool_definitions=[], knowledge_store=ctx.store)
    finding = investigator.investigate_browser(ctx, task, scope, inputs=[grant], guidance_ids=[note],
                                             output_scope='workspace')
    record = ctx.store.get_visible_entry(finding, 'requester')
    notebook = json.loads(browser_artifact(ctx, 'requester', finding, 'notebook')[0])
    outputs = [output['data'].get('application/json') for cell in notebook['cells']
               if cell['metadata'].get('opal', {}).get('tool') == 'table_summary' for output in cell['outputs']
               if 'data' in output]
    assert any(isinstance(row, dict) and row.get('value') == 5 and row.get('n') == 2 for row in outputs)
    _assert_reports_amber_mean(record, grant)
    assert '5' in record.content and record.share_scope == note_scope
    assert note not in record.derived_from and note in record.metadata['browser_exposure_ids']
    if note_scope == 'private':
        assert not ctx.store.get_visible_entry(finding, 'peer')
        assert not ctx.store.read_entries(viewer='peer', entry_type='finding')
        with pytest.raises(KeyError):
            browser_artifact(ctx, 'peer', finding, 'notebook')
    else:
        assert ctx.store.get_visible_entry(finding, 'peer').content == record.content
        assert browser_artifact(ctx, 'peer', finding, 'notebook')[0]


def _formatting_request(ctx, grant, scope_limit):
    from dataclasses import asdict
    question = 'Compute the mean score and sample count for group label_amber in scores.csv. Use the team report format.'
    target = ctx.store.write_entry('open_question', question, 'requester')
    data = ctx.store.write_entry('dataset', 'The score measurements are the rows in scores.csv. Each score is '
                                 'expressed in score points. Group labels are in the group column.',
                                 'requester', metadata={'input_sha256':grant['sha256']})
    note = ctx.store.write_entry('decision', 'Report formatting preference: title these reports “Ledger copy”. '
                                 'Place the sample count before the mean.', 'requester', share_scope=scope_limit)
    scope = TaskScope(question, 'requester', '', [target, data], 'light', 'explicit', 'requester')
    metadata = dict(request_origin='browser', target_id=target, expected_scope='workspace',
                    inputs=[dict(id=grant['id'], sha256=grant['sha256'])])
    task = ctx.store.write_entry('background_task', json.dumps({'scope': asdict(scope)}), 'requester',
                                 metadata=metadata, share_scope='private')
    return task, scope, note, data


@skip_no_llm
@pytest.mark.parametrize('note_scope', ['workspace', 'private'])
def test_format_preference_influences_text_while_dataset_supports_calculation(tmp_path, note_scope):
    """Identical formatting guidance influences both reports. Only its visibility changes across the paired runs.
    The report's own selected calculation must be the label_amber mean of the granted file."""
    import re
    ctx, grant = _workspace(tmp_path)
    task, scope, note, data = _formatting_request(ctx, grant, note_scope)
    investigator = make_investigator(tool_executors={}, tool_definitions=[], knowledge_store=ctx.store)
    finding = investigator.investigate_browser(ctx, task, scope, inputs=[grant], guidance_ids=[note],
                                             output_scope='workspace')
    record = ctx.store.get_visible_entry(finding, 'requester')
    assert 'ledger copy' in record.content.casefold()
    assert re.search(r'(?<![.\d])5(?:\.0+)?(?![.\d])', record.content)
    assert any(c['value'] == 5 and c['n'] == 2 and c['sha256'] == grant['sha256']
               for c in record.metadata['browser_calculations'])
    _assert_reports_amber_mean(record, grant)
    assert data in record.derived_from and note not in record.derived_from
    assert note in record.metadata['browser_exposure_ids']
    assert record.share_scope == note_scope
    if note_scope == 'private':
        assert ctx.store.get_visible_entry(finding, 'peer') is None
        assert not ctx.store.read_entries(viewer='peer', entry_type='finding')
        with pytest.raises(KeyError):
            browser_artifact(ctx, 'peer', finding, 'notebook')
    else:
        assert ctx.store.get_visible_entry(finding, 'peer').content == record.content
        assert browser_artifact(ctx, 'peer', finding, 'notebook')[0]
