"""Verify that numerical findings reproduce a prescribed request and an executed calculation.

Run tools over frozen text and workbook bytes, then compare the signed outputs,
published wording, counts, row groups, and recovery binding against independent
expectations. These tests cover the post-model contract and semantic response
validation; model interpretation of free-form text needs credentialed evaluation.
"""
import copy
import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from opal.agentic_analysis.background_investigator import _build_notebook
from opal.optimization.browser_calculation_plan import _checked_plan
from opal.optimization.browser_calculation_report import check_report, check_saved_report
from tests.components.optimization.browser_basis.calculation_support import prescribe_quantities
from tests.components.optimization.browser_basis.test_result_exposure import fixture


pytestmark = pytest.mark.gate

PLAN_INPUTS = {'signal': {'column_units': {'score': 'mV'}, 'tables': [{'sheet': None, 'columns': ['score', 'group']}]}}


def _expected(**changes):
    return dict(dict(input_id='signal', sheet=None, column='score', statistic='mean_difference',
                     filters={'group': 'A'}, comparison_filters={'group': 'B'}, units='mV'), **changes)


def _work(root, scores, *, workbook=False):
    ctx, work, _ = fixture(root)
    grant = work.grants['signal']
    path = ctx.data_dir / grant['relative_path']
    if workbook:
        path = path.with_suffix('.xlsx')
        pd.DataFrame(scores, columns=['group', 'score']).to_excel(path, index=False, sheet_name='Scores')
    else:
        pd.DataFrame(scores, columns=['group', 'score']).to_csv(path, index=False)
    ctx.project_config.datasets['signal'].update(file=path.name, column_units={'score': 'mV'})
    grant.update(relative_path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    work.messages()
    return work


def _calculate(work, expected):
    args = dict(input_id=expected['input_id'], sheet=expected['sheet'], value=expected['column'],
                filters=expected['filters'], statistic=expected['statistic'])
    if expected['comparison_filters'] is not None:
        args['comparison_filters'] = expected['comparison_filters']
    return json.loads(work.execute('table_summary', args))


def _stage(work, ids, **extra):
    return json.loads(work.execute('store_write', dict(calculation_ids=ids, **extra)))


def _book(work):
    return _build_notebook(work.basis.task_id, work.scope, work.calls, None)


@pytest.mark.parametrize(('b', 'expected'), [(2, 3), (6, -1), (5, 0)])
def test_report_follows_changed_data_with_unequal_group_sizes(tmp_path, b, expected):
    """A minus B uses actual bytes, signed mean difference, original units, and the distinct observed counts."""
    work = _work(tmp_path, [('A', 3), ('A', 7), ('A', None), ('B', b)])
    request = _expected()
    prescribe_quantities(work, request)
    result = _calculate(work, request)
    assert _stage(work, [result['calculation_id']]) == {'status': 'staged'}
    book = _book(work)
    binding = check_report(work.report, book, work.basis.state['sources'])
    assert book['cells'][2]['outputs'][0]['data']['application/json'] == result
    assert (result['first_value'], result['comparison_value'], result['value']) == (5, b, expected)
    assert (result['n'], result['comparison_n'], result['units']) == (2, 1, 'mV')
    assert result['samples']['rows'] == [0, 1] and result['comparison_samples']['rows'] == [3]
    assert f"group=\"A\" (n=2)" in work.report['content'] and f"group=\"B\" (n=1)" in work.report['content']
    signed = f'+{expected}' if expected > 0 else str(expected)
    assert f'Signed difference (group="A" minus group="B") = {signed} mV' in work.report['content']
    assert result['sha256'] in work.report['content'] and binding['calculation_ids'] == [result['calculation_id']]


@pytest.mark.parametrize(('statistic','expected'), [('mean', 5), ('sum', 10), ('min', 3), ('max', 7),
                                                   ('range', 4), ('count', 2)])
def test_one_group_aggregate_can_be_published(tmp_path, statistic, expected):
    """Every scalar aggregate can satisfy a one-group request, with counts reported in observations."""
    work = _work(tmp_path, [('A', 3), ('A', 7), ('B', 99)])
    request = _expected(statistic=statistic, comparison_filters=None,
                        units='observations' if statistic == 'count' else 'mV')
    prescribe_quantities(work, request)
    result = _calculate(work, request)
    _stage(work, [result['calculation_id']])
    assert result['value'] == expected and result['n'] == 2
    assert check_report(work.report, _book(work), work.basis.state['sources'])


@pytest.mark.parametrize(('bmax', 'expected'), [(4, 2), (11, -5)])
def test_workbook_range_difference_preserves_sheet_counts_and_group_ranges(tmp_path, bmax, expected):
    """The selected workbook sheet supports either sign and records both ranges with their ordered counts."""
    work = _work(tmp_path, [('A', 3), ('A', 7), ('B', 2), ('B', 3), ('B', bmax)], workbook=True)
    request = _expected(sheet='Scores', statistic='range_difference')
    prescribe_quantities(work, request)
    result = _calculate(work, request)
    _stage(work, [result['calculation_id']])
    assert (result['first_range'], result['comparison_range'], result['value']) == (4, bmax-2, expected)
    assert (result['sheet'], result['n'], result['comparison_n']) == ('Scores', 2, 3)
    assert check_report(work.report, _book(work), work.basis.state['sources'])


@pytest.mark.parametrize('mismatch', ['reversed', 'units', 'statistic', 'different_group', 'incomplete',
                                      'two_means', 'free_text', 'invented', 'wrong_citation'])
def test_wrong_selection_cannot_stage_any_finding(tmp_path, mismatch):
    """Missing, extraneous, inverted or unrelated quantities and unbound prose cannot become a finding. Neither can a
    citation of an unrelated record beside the plan's question, although the question alone is an accepted citation."""
    work = _work(tmp_path, [('A', 5), ('B', 6), ('C', 7)])
    question = work.scope.required_data[0]
    request = _expected()
    prescribe_quantities(work, request)
    work.plan.update(dataset_records={}, question_records=[question])
    selected = request.copy()
    extra = {}
    if mismatch == 'reversed':
        selected.update(filters={'group': 'B'}, comparison_filters={'group': 'A'})
    if mismatch == 'units':
        prescribe_quantities(work, _expected(units='V'))
    if mismatch == 'different_group':
        selected['filters'] = {'group': 'C'}
    if mismatch == 'statistic':
        selected['statistic'] = 'range_difference'
    if mismatch in ('incomplete', 'two_means'):
        selected.update(statistic='mean', comparison_filters=None)
    if mismatch == 'free_text':
        extra['content'] = 'Group A exceeded group B by 99 mV.'
    if mismatch == 'wrong_citation':
        unrelated = work.basis.ctx.store.write_entry('observation', 'A different experiment.', 'owner')
        extra['derived_from'] = f'{question}, {unrelated}'
    ids = [_calculate(work, selected)['calculation_id']]
    if mismatch == 'two_means':
        ids.append(_calculate(work, dict(selected, filters={'group': 'B'}))['calculation_id'])
    if mismatch == 'invented':
        ids = ['calc_unexecuted']
    outcome = _stage(work, ids, **extra)
    assert outcome.get('error') == 'invalid_tool_input' and work.report is None
    if mismatch == 'wrong_citation':
        assert _stage(work, ids, derived_from=question) == {'status': 'staged'}


@pytest.mark.parametrize('tamper', ['text', 'sign', 'group', 'units', 'count', 'hash', 'missing_cell',
                                    'legacy_binding', 'unmodified'])
def test_recovery_requires_matching_notebook_and_rendered_content(tmp_path, tamper):
    """Only the original signed output and its bound finding survive publication recovery."""
    work = _work(tmp_path, [('A', 5), ('B', 6)])
    request = _expected()
    prescribe_quantities(work, request)
    result = _calculate(work, request)
    _stage(work, [result['calculation_id']])
    book = _book(work)
    meta = dict(browser_report=check_report(work.report, book, work.basis.state['sources']),
                browser_calculations=[result])
    finding = SimpleNamespace(content=work.report['content'], derived_from=[], metadata=meta)
    cell = book['cells'][2]['outputs'][0]['data']['application/json']
    if tamper in ('sign', 'group', 'units', 'count', 'hash'):
        field, replacement = dict(sign=('value', 1), group=('filters', {'group': 'B'}),
                                  units=('units', 'V'), count=('n', 9), hash=('sha256', '0'*64))[tamper]
        cell[field] = replacement
    if tamper == 'text':
        finding.content = 'Group A exceeded group B by 99 mV.'
    if tamper == 'legacy_binding':
        del meta['browser_report']
    if tamper == 'missing_cell':
        book['cells'].pop(2)
    assert check_saved_report(finding, book, work.basis.state['sources']) is (tamper == 'unmodified')


def test_single_quantity_plan_is_accepted():
    """A complete plan for one signed difference, the usual one-question request, is accepted as written."""
    plan = dict(quantities=[_expected()], title='')
    assert _checked_plan(json.dumps(dict(plan, status='supported')), PLAN_INPUTS, []) == plan


@pytest.mark.parametrize('error', ['ambiguous', 'unsupported', 'unknown_column', 'same_group', 'wrong_units',
                                  'invented_title', 'duplicate_quantity', 'missing_direction'])
def test_invalid_semantic_response_requires_clarification(error):
    """A partial, ambiguous, or structurally invalid pre-execution plan cannot authorize a calculation, while a complete
    plan with two distinct quantities and a title found in its sources is accepted as written."""
    item = _expected()
    raw = dict(status='supported', quantities=[item], title='')
    if error in ('ambiguous', 'unsupported'):
        raw = {'status': error}
    if error == 'unknown_column':
        item['column'] = 'unavailable'
    if error == 'same_group':
        item['comparison_filters'] = item['filters']
    if error == 'wrong_units':
        item['units'] = 'V'
    if error == 'invented_title':
        raw['title'] = 'The unmeasured claim'
    if error == 'duplicate_quantity':
        raw['quantities'].append(copy.copy(item))
    if error == 'missing_direction':
        item['comparison_filters'] = None
    supported = dict(quantities=[_expected(), _expected(statistic='mean', comparison_filters=None)], title='Baseline')
    accepted = _checked_plan(json.dumps(dict(supported, status='supported')), PLAN_INPUTS, ['Title the report Baseline.'])
    assert {key: accepted[key] for key in supported} == supported
    with pytest.raises(ValueError):
        _checked_plan(json.dumps(raw), PLAN_INPUTS, [])
