"""Verify literal row selections and lossless arithmetic in browser calculation results.

Use literal delimited fields and typed workbook cells, compare the published
quantities to independent integer or rational answers, and exercise the boundary
for numbers outside finite JSON range. Model interpretation is tested separately.
"""
import csv
from dataclasses import asdict
import json
from fractions import Fraction
from functools import partial
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

from openpyxl import Workbook
import pytest

from opal.knowledge.browser_artifacts import browser_artifact
from opal.knowledge.browser_basis import BrowserOutputBlocked
from opal.optimization import browser_calculation_report, browser_investigation
from opal.optimization.browser_calculation_report import calculation_id, check_report, check_saved_report
from opal.optimization.browser_queue import completed_browser_publication
from tests.components.optimization.browser_basis.calculation_support import prescribe_quantities, publish_single_calculation
from tests.components.optimization.browser_basis.test_calculation_report import _book, _calculate, _expected, _stage
from tests.components.optimization.browser_basis.test_result_exposure import fixture


pytestmark = pytest.mark.gate


def _file(work, rows, suffix, *, numeric_xml=None, headers=('group', 'score')):
    import hashlib
    grant = work.grants['signal']
    data = work.basis.ctx.data_dir / ('measured' + suffix)
    if suffix == '.xlsx':
        book = Workbook()
        sheet = book.active
        sheet.title = 'Measurements'
        sheet.append(headers)
        for row in rows:
            sheet.append(row)
        book.save(data)
        if numeric_xml is not None:
            source = BytesIO(data.read_bytes())
            with ZipFile(source) as original, ZipFile(data, 'w') as rewritten:
                for name in original.namelist():
                    content = original.read(name)
                    if name == 'xl/worksheets/sheet1.xml':
                        before, after = numeric_xml
                        assert before in content
                        content = content.replace(before, after)
                    rewritten.writestr(name, content)
    else:
        with data.open('w', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t' if suffix == '.tsv' else ',')
            writer.writerow(headers)
            writer.writerows(rows)
    work.basis.ctx.project_config.datasets['signal'].update(file=data.name, column_units={'score': 'mV'})
    grant.update(relative_path=data.name, sha256=hashlib.sha256(data.read_bytes()).hexdigest())
    work.messages()


def _run(tmp_path, rows, request, suffix='.csv', **kwargs):
    _, work, _ = fixture(tmp_path)
    _file(work, rows, suffix, **kwargs)
    if suffix == '.xlsx':
        request = dict(request, sheet='Measurements')
    prescribe_quantities(work, request)
    return work, _calculate(work, request)


@pytest.mark.parametrize('suffix', ['.csv', '.tsv', '.xlsx'])
def test_exact_text_group_codes_and_na_literal(tmp_path, suffix):
    """Only the literal code 01 enters group one; an actual group named NA remains addressable."""
    request = _expected(filters={'group': '01'}, comparison_filters={'group': 'NA'})
    work, row = _run(tmp_path, [('01', 2), ('1', 20), ('NA', 5)], request, suffix)
    assert _stage(work, [row['calculation_id']]) == {'status': 'staged'}
    assert (row['value'], row['n'], row['comparison_n']) == (-3, 1, 1)
    assert row['samples']['rows'] == [0] and row['comparison_samples']['rows'] == [2]
    assert ' = -3 mV' in work.report['content']


def test_mixed_excel_cell_types_need_unique_selector(tmp_path):
    """Excel text and numeric cells with identical visible selectors cannot silently become one group."""
    _, row = _run(tmp_path, [('1', 2), (1, 20), ('02', 5)],
                  _expected(filters={'group': '1'}, comparison_filters={'group': '02'}), '.xlsx')
    assert row['error'] == 'invalid_tool_input'


def test_numeric_workbook_group_and_exact_serialized_decimal(tmp_path):
    """Numeric worksheet selectors remain usable while a stored decimal beyond double precision stays exact."""
    request = _expected(filters={'group': '40'}, comparison_filters={'group': '60'})
    work, row = _run(tmp_path, [(40, 1.5), (60, 1)], request, '.xlsx',
                     numeric_xml=(b'<v>1.5</v>', b'<v>1.00000000000000000000001</v>'))
    assert _stage(work, [row['calculation_id']]) == {'status': 'staged'}
    assert row['exact_values'] == dict(first_value='1.00000000000000000000001', comparison_value='1',
                                       value='0.00000000000000000000001')
    assert row['approximate_numeric_fields'] == ['first_value']
    assert ' = +0.00000000000000000000001 mV' in work.report['content']


@pytest.mark.parametrize(('statistic','first','second','expected'),
                         [('sum_difference', [2**62, 2**62], [1], 2**63-1),
                          ('mean_difference', [2**53+1], [2**53], 1),
                          ('range_difference', [2**53, 2**53+1], [2**53], 1)])
def test_large_integer_contrasts_are_exact(tmp_path, statistic, first, second, expected):
    """Signed sums and adjacent integer measurements above binary64 precision keep their exact difference."""
    rows = [('A', value) for value in first] + [('B', value) for value in second]
    work, row = _run(tmp_path, rows, _expected(statistic=statistic))
    assert _stage(work, [row['calculation_id']]) == {'status': 'staged'}
    assert row['value'] == expected and row['exact_values']['value'] == str(expected)
    assert f'= +{expected} mV' in work.report['content']


def test_nonterminating_mean_records_exact_fraction_and_rounded_numeric_field(tmp_path):
    """The exact rational is shown in the finding and notebook; the numeric approximation is explicitly labeled."""
    request = _expected(statistic='mean', comparison_filters=None)
    work, row = _run(tmp_path, [('A', 0), ('A', 0), ('A', 1)], request)
    assert _stage(work, [row['calculation_id']]) == {'status': 'staged'}
    assert Fraction(row['exact_values']['value']) == Fraction(1, 3)
    assert row['value'] == 1/3 and row['approximate_numeric_fields'] == ['value']
    assert '= 1/3 mV' in work.report['content']
    assert _book(work)['cells'][2]['outputs'][0]['data']['application/json'] == row


@pytest.mark.parametrize(('operation','group','outcome'), [('count','A',0), ('count','absent',None),
                                                         ('mean','A',None), ('count_difference','A',-1)])
def test_present_empty_group_counts_are_distinct_from_absent_groups(tmp_path, operation, group, outcome):
    """A present selection has zero measurements, while an absent group or undefined mean cannot be reported."""
    request = _expected(statistic=operation, filters={'group': group},
                        units='mV' if operation=='mean' else 'observations',
                        comparison_filters={'group': 'B'} if operation.endswith('_difference') else None)
    _, row = _run(tmp_path, [('A', None), ('B', 3)], request)
    if outcome is None:
        assert row['error'] == 'invalid_tool_input'
    else:
        assert (row['value'], row['n'], row['samples']['rows']) == (outcome, 0, [])


@pytest.mark.parametrize('literal', ['1e-325', '1e309', 'Infinity', '1e999999'])
def test_unsupported_numeric_range_returns_explicit_failure(tmp_path, literal):
    """Non-finite, underflowing or overflowing final values cannot become a zero or infinite finding."""
    work, row = _run(tmp_path, [('A', literal)], _expected(statistic='mean', comparison_filters=None))
    assert row == {'error': 'unsupported_numeric_precision'} and work.report is None


def test_older_rounded_binding_remains_readable_but_cannot_be_recovered(tmp_path):
    """A binding without exact fields can be examined while only an exact result passes the recovery check."""
    work, row = _run(tmp_path, [('A', 5), ('B', 6)], _expected())
    _stage(work, [row['calculation_id']])
    old = {k: v for k, v in row.items() if k not in ('exact_values','approximate_numeric_fields')}
    old['calculation_id'] = calculation_id(old)
    report = dict(work.report, calculation_ids=[old['calculation_id']])
    book = _book(work)
    book['cells'][2]['outputs'][0]['data']['application/json'] = old
    sources = work.basis.state['sources']
    next(s for s in sources if s['channel']=='calculated')['calculation'] = old
    binding = check_report(report, book, sources, require_exact=False)
    finding = SimpleNamespace(content=report['content'], derived_from=[], metadata={'browser_report': binding})
    assert check_saved_report(finding, book, sources) and not check_saved_report(finding, book, sources, require_exact=True)


def _publish_for_task(root, statistic):
    """Publish one calculation for a claimed browser task, stopping before the worker completes that task."""
    ctx, planned, _ = fixture(root)
    inputs = [planned.grants['signal']]
    task = ctx.store.write_entry('background_task', json.dumps({'scope': asdict(planned.scope)}), 'owner',
                                 share_scope='private', metadata={
                                     'request_origin': 'browser', 'target_id': planned.scope.required_data[0],
                                     'expected_scope': 'workspace', 'inputs': inputs, 'investigation_status': 'executing'})
    work = browser_investigation.BrowserInvestigation(ctx, task, planned.scope, inputs, [], 'workspace')
    work.basis.before_delivery('system_prompt', {}, 'Answer the request.')
    work.messages()
    result = json.loads(work.execute('table_summary', dict(input_id='signal', value='score', statistic=statistic)))
    publish_single_calculation(work, result)
    return ctx, work, work.basis.publish(work.report, _book(work))


@pytest.mark.parametrize(('statistic', 'absent'), [('mean', ()), ('mean', ('exact_values', 'approximate_numeric_fields')),
                                                   ('count', ()), ('count', ('missing_value_rule',))])
def test_task_recovery_restores_only_an_exact_publication(tmp_path, monkeypatch, statistic, absent):
    """A publisher that never recorded the absent fields leaves a readable notebook that neither recovery of the
    unfinished task nor a repeated run returns, while the same publication with every field is returned by both."""
    def identify(answer):
        for field in absent:
            del answer[field]
        return calculation_id(answer)

    with monkeypatch.context() as earlier:
        earlier.setattr(browser_investigation, 'calculation_id', identify)
        earlier.setattr(browser_calculation_report, 'check_report', partial(check_report, require_exact=False))
        ctx, work, finding = _publish_for_task(tmp_path, statistic)
    task = work.basis.task_id
    recovered = completed_browser_publication(ctx, ctx.store.get_entry(task), ctx.project_config)
    ctx.store.update_entry_metadata_fields(task, dict(investigation_status='completed', investigation_finding_id=finding))
    notebook = json.loads(browser_artifact(ctx, 'owner', finding, 'notebook')[0])
    repeat = partial(browser_investigation.investigate_browser, None, ctx, task, work.scope,
                     inputs=list(work.grants.values()), guidance_ids=[], output_scope='workspace')

    assert check_saved_report(ctx.store.get_entry(finding), notebook)
    if absent:
        assert recovered is None
        with pytest.raises(BrowserOutputBlocked, match='calculation_unverified'):
            repeat()
    else:
        assert recovered == repeat() == finding


@pytest.mark.parametrize(('statistic','expected'), [('mean_difference', -1), ('count', 2), ('count_difference', 1)])
def test_measured_column_null_markers_do_not_erase_literal_group_codes(tmp_path, statistic, expected):
    """A group named NA has two observations among null markers, and every aggregate uses those same two rows."""
    rows = [('NA', 3), ('NA', 'NaN'), ('NA', 'N/A'), ('NA', 'NULL'), ('NA', 7), ('B', 6)]
    request = _expected(statistic=statistic, filters={'group': 'NA'},
                        comparison_filters=None if statistic == 'count' else {'group': 'B'},
                        units='observations' if statistic.startswith('count') else 'mV')
    work, result = _run(tmp_path, rows, request)
    assert _stage(work, [result['calculation_id']]) == {'status': 'staged'}
    assert result['value'] == expected and result['n'] == 2 and result['samples']['rows'] == [0, 4]


@pytest.mark.parametrize('batch_first', [False, True])
@pytest.mark.parametrize('conflicting_batch', ['red', 'blue'])
def test_typed_excel_group_ambiguity_is_decided_after_all_filters(tmp_path, batch_first, conflicting_batch):
    """A second filter can resolve identifier types in either key order; an actual remaining collision blocks."""
    rows = [('1', 2, 'blue'), (1, 20, conflicting_batch), ('02', 5, 'blue')]
    filters = {'batch': 'blue', 'group': '1'} if batch_first else {'group': '1', 'batch': 'blue'}
    request = _expected(filters=filters, comparison_filters={'group': '02', 'batch': 'blue'})
    work, result = _run(tmp_path, rows, request, '.xlsx', headers=('group', 'score', 'batch'))
    if conflicting_batch == 'blue':
        assert result['error'] == 'invalid_tool_input' and work.report is None
    else:
        assert _stage(work, [result['calculation_id']]) == {'status': 'staged'}
        assert (result['value'], result['samples']['rows'], result['comparison_samples']['rows']) == (-3, [0], [2])


def test_older_count_cannot_resume_without_measured_field_null_semantics(tmp_path):
    """An earlier count may be inspected, but recovery requires the count's explicit missing-value rule."""
    request = _expected(statistic='count', comparison_filters=None, units='observations')
    work, row = _run(tmp_path, [('A', 5), ('A', 'NaN')], request)
    _stage(work, [row['calculation_id']])
    old = {key: value for key, value in row.items() if key != 'missing_value_rule'}
    old['calculation_id'] = calculation_id(old)
    report = dict(work.report, calculation_ids=[old['calculation_id']])
    book = _book(work)
    book['cells'][2]['outputs'][0]['data']['application/json'] = old
    sources = work.basis.state['sources']
    next(s for s in sources if s['channel'] == 'calculated')['calculation'] = old
    binding = check_report(report, book, sources, require_exact=False)
    finding = SimpleNamespace(content=report['content'], derived_from=[], metadata={'browser_report': binding})
    assert check_saved_report(finding, book, sources) and not check_saved_report(finding, book, sources, require_exact=True)
