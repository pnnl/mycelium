"""Bind a browser finding to its requested quantities and executed notebook outputs.

A separate read of the question fixes the quantities before the investigator sees
any data values. Only exact, ordered group selections can satisfy a quantity.
Render every number from an executed result and verify the same binding again on
recovery. Start with stage_report, check_report and check_saved_report.
"""
import json

from opal.knowledge.browser_basis import canonical, sha256
from opal.optimization.browser_calculation_values import MISSING_VALUE_RULE


AGGREGATES = ('mean', 'sum', 'min', 'max', 'count', 'range')
DIFFERENCES = tuple(name + '_difference' for name in AGGREGATES)
STATISTICS = (*AGGREGATES, *DIFFERENCES)
FIELDS = ('input_id', 'sheet', 'column', 'statistic', 'filters', 'comparison_filters', 'units')


def calculation_id(result):
    """Identify the exact tool payload including its input hash, row sets, units and signed value."""
    payload = {k: v for k, v in result.items() if k != 'calculation_id'}
    return 'calc_' + sha256(canonical(payload))[:20]


def quantity(result):
    return {key: result.get(key) for key in FIELDS}


def _group(filters):
    return ', '.join(f'{key}={json.dumps(value, ensure_ascii=False)}' for key, value in sorted(filters.items())) or 'all rows'


def _number(result, field, *, signed=False):
    value = result[field]
    # Older bindings use their recorded number. New bindings preserve even
    # repeating means as rational text and long finite decimals without rounding.
    text = result.get('exact_values', {}).get(field, str(value).removesuffix('.0'))
    return '+' + text if signed and value > 0 else text


def _render(result):
    group = _group(result['filters'])
    statistic = result['statistic']
    units = result['units']
    value = _number(result, 'value', signed=statistic in DIFFERENCES)
    source = f"Input {result['input_id']} (SHA-256 {result['sha256']})"
    if result['sheet']:
        source += f", sheet {result['sheet']}"
    label = f"{result['column']} {statistic.removesuffix('_difference')}"
    if statistic not in DIFFERENCES:
        return f"{group} (n={result['n']}). {label} = {value} {units}. {source}."
    other = _group(result['comparison_filters'])
    first = _number(result, 'first_value')
    second = _number(result, 'comparison_value')
    return (f"{group} (n={result['n']}), {label} = {first} {units}. "
            f"{other} (n={result['comparison_n']}), {label} = {second} {units}. "
            f"Signed difference ({group} minus {other}) = {value} {units}. {source}.")


def stage_report(plan, calculated, calculation_ids, cites):
    """Require one executed result per requested quantity and render the report in request order."""
    if not isinstance(calculation_ids, list) or not 1 <= len(calculation_ids) <= 8:
        raise ValueError('Select one calculation ID per requested quantity.')
    if not all(isinstance(key, str) for key in calculation_ids) or len(set(calculation_ids)) != len(calculation_ids):
        raise ValueError('Duplicate or invalid calculation ID.')
    by_id = {item['calculation_id']: item for item in calculated}
    if set(calculation_ids) - by_id.keys():
        raise ValueError('A selected calculation was not executed.')
    selected = {canonical(quantity(by_id[key])): by_id[key] for key in calculation_ids}
    requested = [canonical(item) for item in plan['quantities']]
    if len(requested) != len(calculation_ids) or set(requested) != selected.keys():
        raise ValueError('The executed quantities do not match the request.')
    ordered = [selected[key] for key in requested]
    hashes = {item['sha256'] for item in ordered}
    evidence = sorted(key for key, digest in plan.get('dataset_records', {}).items() if digest in hashes)
    if set(cites) - set(evidence) - set(plan.get('question_records', [])):
        raise ValueError('The citation is not a registered source for these measurements.')
    lines = [_render(item) for item in ordered]
    if plan.get('title'):
        lines.insert(0, f"Report title {json.dumps(plan['title'], ensure_ascii=False)}")
    return dict(content='\n\n'.join(lines), cites=evidence, calculation_ids=[item['calculation_id'] for item in ordered])


def _notebook_results(notebook):
    results = []
    for cell in notebook['cells']:
        if cell.get('cell_type') != 'code' or cell.get('metadata', {}).get('opal', {}).get('tool') != 'table_summary':
            continue
        for output in cell['outputs']:
            item = output.get('data', {}).get('application/json')
            if isinstance(item, dict) and 'calculation_id' in item:
                results.append(item)
    return results


def check_report(report, notebook, sources, *, require_exact=True):
    """Require matching request, signed result, input-version receipt, numerical cell and rendered text."""
    try:
        plans = [item for item in sources if item['kind'] == 'request_plan']
        plan, = plans
        if sha256(canonical(plan['plan'])) != plan['version']:
            raise ValueError('Request plan digest mismatch.')
        rows = _notebook_results(notebook)
        calculated = []
        for item in sources:
            if item.get('channel') != 'calculated' or item.get('kind') != 'file':
                continue
            result = item['calculation']
            if (result['sha256'] != item['version'] or result['input_id'] != item['id']
                    or result.get('calculation_id') != calculation_id(result)
                    or result not in rows):
                raise ValueError('Missing matching executed output.')
            calculated.append(result)
        exact = all('exact_values' in item for item in calculated)
        if require_exact and not exact:
            raise ValueError('Exact calculation receipts are required to publish or recover.')
        proved = stage_report(plan['plan'], calculated, report['calculation_ids'], report['cites'])
        if require_exact:
            for item in calculated:
                if (item['calculation_id'] in proved['calculation_ids']
                        and item['statistic'] in ('count', 'count_difference')
                        and item.get('missing_value_rule') != MISSING_VALUE_RULE):
                    raise ValueError('A count requires its measured-field missing-value rule.')
        if report != proved:
            raise ValueError('Unbound report text or selection.')
        return dict(version=2 if exact else 1, plan=plan['plan'], plan_sha256=plan['version'],
                    calculation_ids=proved['calculation_ids'])
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError('Missing numerical publication evidence.') from error


def check_saved_report(finding, notebook, sources=None, *, require_exact=False):
    """Validate a historical binding for reading. Recovery must explicitly require exact arithmetic receipts."""
    try:
        binding = finding.metadata['browser_report']
        if sources is None:
            sources = [dict(kind='request_plan', version=binding['plan_sha256'], plan=binding['plan'])]
            for row in finding.metadata['browser_calculations']:
                sources.append(dict(kind='file', channel='calculated', id=row['input_id'],
                                    version=row['sha256'], calculation=row))
        report = dict(content=finding.content, calculation_ids=binding['calculation_ids'], cites=finding.derived_from)
        return binding == check_report(report, notebook, sources, require_exact=require_exact)
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
