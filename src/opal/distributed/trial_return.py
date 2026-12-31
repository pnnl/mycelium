"""Render a destination-approved edition of a paired-measurement trial result.

A trusted local publisher supplies the current standing approval and the immutable
execution, method and input bytes. The renderer independently validates the field
against those input bytes before opening the approved comparison. It only emits
the fixed text and metadata covered by this demo template.
"""
import csv
from fractions import Fraction
from io import StringIO
import re
from statistics import median

from opal.distributed.relay_protocol import canonical, digest, parse, MAX_BODY


class ReturnHeld(ValueError):
    """The local finding needs an applicable clearance or more evidence."""


def _require(condition, reason):
    if not condition:
        raise ReturnHeld(reason)


def _independent_measurement(data, offset):
    _require(type(offset) is int and abs(offset) <= 10**9 and len(data) <= 4*1024*1024, 'unbounded_input')
    reader = csv.DictReader(StringIO(data.decode('utf-8'), newline=''))
    _require(reader.fieldnames == ['row','before','after'], 'unsupported_table')
    labels, changes = set(), []
    incomplete = False
    for row in reader:
        key = row['row']
        _require(len(labels) < 4096 and key and key not in labels and None not in row, 'ambiguous_rows')
        labels.add(key)
        values = [row['before'],row['after']]
        if '' in values:
            incomplete = True
        for value in values:
            _require(value == '' or re.fullmatch(r'-?(?:0|[1-9][0-9]{0,11})',value or ''), 'invalid_measurement')
        if '' not in values:
            changes.append(Fraction(int(values[1]) - offset - int(values[0])))
    _require(bool(labels),'empty_table')
    if incomplete:
        return None
    value = median(changes)
    _require(value.denominator == 1,'non_integral_result')
    return int(value)


def _observed_measurement(receipt, output, input_id, input_hash, grants, method):
    _require(receipt['capture_status'] == 'complete' and receipt['reason'] == 'declared_inputs_confined'
             and receipt['exit_code'] == 0 and receipt['observer_complete'] is True
             and receipt['remote_input_unknown'] is False, 'unknown_exposure')
    _require(receipt['invocation'] == grants['invocation'] and receipt['task_id'] == grants['task']
             and receipt['revision'] == grants['revision'] and receipt['code_sha256'] == grants['code_sha256'],
             'execution_binding')
    observed = {x['identity']:x['sha256'] for x in receipt['inputs']}
    _require(len(observed) == len(receipt['inputs']) and observed == grants['input_versions']
             and observed[input_id] == input_hash and input_id in receipt['opened_inputs'], 'input_binding')
    # The executed mirror is a local store row. Its hash differs from the original wire
    # edition. The production caller resolves the private import receipt to bind both.
    mirror = grants.get('imported_mirror')
    if mirror is not None:
        _require(mirror['method'] == method and mirror['identity'] != input_id
                 and observed == {input_id: input_hash, mirror['identity']: mirror['sha256']},
                 'unapproved_influence')
    else:
        _require(set(observed.values()) <= {input_hash, method['version']}, 'unapproved_influence')
    manifest = receipt['outputs']['result']
    _require(len(output) == manifest['bytes'] and digest(output) == manifest['sha256'], 'unbound_output')
    measured = parse(output,4096)
    _require(set(measured) == {'quantity','unit','value','reason'} and measured['quantity'] == 'signed_median_change'
             and measured['unit'] == 'reading units', 'unapproved_output_fields')
    return measured


def _result(value, reference, demo):
    base = dict(quantity='signed_median_change',value=value,reference_value=reference,unit='reading units')
    if value is None:
        return ({**base,'outcome':'not_applicable','reason':'incomplete_pair'},
                'The paired-median method was not applicable because a paired reading was missing.',
                'No numerical comparison is available for incomplete pairs.')
    equal = value == reference
    word = 'matched' if equal else 'differed from'
    text = f'The measured signed median change of {value} reading units {word} the reference of {reference} reading units.'
    source = 'toy input' if demo else 'reviewed input'
    limitation = f'Agreement is limited to this {source}.' if equal else f'This disagreement concerns only this {source}.'
    return {**base,'outcome':'reproduced' if equal else 'not_reproduced','reason':None}, text, limitation


def _check_template(approval, network, audience):
    fields = {'outcome', 'quantity', 'value', 'unit', 'reference_value', 'reason'}
    outcomes = {'reproduced', 'not_reproduced', 'not_applicable'}
    _require(approval['audience'] == audience and approval['network'] == network, 'wrong_destination')
    _require(approval['template'] == 'paired-median-v1'
             and approval['quantity'] == 'signed_median_change'
             and approval['unit'] == 'reading units', 'wrong_template')
    bounds = approval['value_range']
    _require(type(bounds) is list and len(bounds) == 2 and all(type(v) is int for v in bounds)
             and -(10**13) <= bounds[0] <= bounds[1] <= 10**13, 'invalid_numeric_bounds')
    reasons = approval['allowed_reason_codes']
    _require(reasons in ([], ['incomplete_pair']), 'invalid_reason_codes')
    permitted = approval['permitted_fields']
    _require(isinstance(permitted, list) and len(permitted) == len(fields)
             and set(permitted) == fields, 'unapproved_output_fields')
    allowed = approval['allowed_outcomes']
    _require(isinstance(allowed, list) and bool(allowed) and set(allowed) <= outcomes, 'unapproved_outcome')


def render_demo_return(*, approval, network, audience, method, method_body, input_id, data, receipt,
                       output, grants, read_comparison, demo=True):
    """Compute the exact candidate bytes; the caller supplies trusted local grants and release eligibility."""
    try:
        _check_template(approval, network, audience)
        _require(approval['method'] == method and digest(method_body) == method['version'], 'approval_mismatch')
        input_hash = digest(data)
        _require(approval['input_sha256'] == input_hash,'input_not_approved')
        source = parse(method_body,MAX_BODY)
        offset = source['method']['parameters']['after_offset']
        measured = _observed_measurement(receipt, output, input_id, input_hash, grants, method)
        value = _independent_measurement(data,offset)
        _require(measured['value'] == value and type(measured['value']) is type(value), 'unverified_measurement')
        reference = None
        if value is None:
            _require(measured['reason'] == 'incomplete_pair' and 'incomplete_pair' in approval['allowed_reason_codes'],
                     'unapproved_reason')
        else:
            _require(measured['reason'] is None,'unexpected_reason')
            low, high = approval['value_range']
            _require(type(low) is int and type(high) is int and low <= value <= high,'value_out_of_bounds')
            raw = read_comparison()
            _require(digest(raw) == approval['comparison_sha256'],'unapproved_comparison')
            comparison = parse(raw.rstrip(b'\n'),4096)
            _require(set(comparison) == {'quantity','unit','value'} and comparison['quantity'] == measured['quantity']
                     and comparison['unit'] == measured['unit'], 'comparison_fields')
            reference = comparison['value']
            _require(type(reference) is int and low <= reference <= high, 'reference_out_of_bounds')
        result,text,limitation = _result(value, reference, demo)
        _require(result['outcome'] in approval['allowed_outcomes'], 'unapproved_outcome')
        # Permission to compute on a file does not itself grant permission to publish its fingerprint.
        public_hashes = approval.get('released_file_hashes', [])
        _require(public_hashes in ([], [input_hash]), 'unapproved_fingerprint')
        return canonical(dict(type='finding',author='system',text=text,condition='Paired toy calibration exercise.' if demo else 'One paired measurement dataset.',
                              limitations=limitation,file_hashes=public_hashes,deps=[method],links=[],method=None,
                              decision=None,result=result))
    except (KeyError, IndexError, TypeError, ValueError, UnicodeError) as error:
        if isinstance(error, ReturnHeld):
            raise
        raise ReturnHeld('invalid_approval_or_evidence') from None
