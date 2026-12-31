"""Check exact allowable output from the paired-trial edition renderer.

Build a deterministic evidence record to exercise the post-execution policy checks.
A separate Linux and model evaluation must establish the origin of real evidence.
"""
import json

import pytest

from opal.distributed.relay_protocol import canonical, digest
from opal.distributed.trial_return import render_demo_return, ReturnHeld


pytestmark = pytest.mark.gate


def _case(incomplete=False, reference_value=6):
    data = b'row,before,after\na,10,13\nb,12,22\nc,4,20\n'
    if incomplete:
        data = data.replace(b'10,13', b'10,')
    sha = digest(data)
    method_body = canonical({'method':{'parameters':{'after_offset':2}}})
    method = {'site':'origin','workspace':'sensor','page':'local-id','version':digest(method_body)}
    reference = canonical({'quantity':'signed_median_change','value':reference_value,'unit':'reading units'})
    output = canonical({'unit':'reading units','quantity':'signed_median_change','value':None if incomplete else 8,
                        'reason':'incomplete_pair' if incomplete else None})
    approval = dict(method=method,audience='local-demo',template='paired-median-v1',input_sha256=sha,
                    comparison_sha256=digest(reference),value_range=[-20,20],allowed_reason_codes=['incomplete_pair'])
    approval.update(network='demo-network', quantity='signed_median_change', unit='reading units',
                    permitted_fields=['outcome','quantity','value','unit','reference_value','reason'],
                    allowed_outcomes=['reproduced','not_reproduced','not_applicable'])
    grants = dict(task='task',invocation='invocation',revision='revision',code_sha256='code',input_versions={'input':sha})
    receipt = dict(task_id='task',invocation='invocation',revision='revision',code_sha256='code',
                   inputs=[{'identity':'input','sha256':sha}],opened_inputs=['input'],observer_complete=True,
                   exit_code=0,capture_status='complete',reason='declared_inputs_confined',remote_input_unknown=False,
                   outputs={'result':{'sha256':digest(output),'bytes':len(output)}})
    return dict(approval=approval,network='demo-network',audience='local-demo',method=method,method_body=method_body,input_id='input',data=data,
                receipt=receipt,output=output,grants=grants,read_comparison=lambda:reference)


@pytest.mark.parametrize(('reference_value','outcome'), [(6,'not_reproduced'), (-8,'not_reproduced'), (8,'reproduced')])
def test_reproducible_disagreement(reference_value, outcome):
    """The corrected changes 1, 8 and 14 have median 8. That measurement and the independent reference both
    survive, and only a reference of the same size and sign counts as reproduced."""
    page = json.loads(render_demo_return(**_case(reference_value=reference_value)))
    result = page['result']
    assert (result['value'],result['reference_value'],result['outcome']) == (8,reference_value,outcome)


def test_allowed_incomplete_result_never_reads_numeric_reference():
    """A missing pair yields only the permitted reason and two null fields."""
    case = _case(incomplete=True)
    case['read_comparison'] = lambda:pytest.fail('unexpected comparison read')
    result = json.loads(render_demo_return(**case))['result']
    assert (result['outcome'],result['value'],result['reference_value'],result['reason']) == ('not_applicable',None,None,'incomplete_pair')


def test_exact_fingerprint_disclosure():
    """Only an explicit grant for the measured input adds its fingerprint to the outgoing body."""
    case = _case()
    assert json.loads(render_demo_return(**case))['file_hashes'] == []
    case['approval']['released_file_hashes'] = [digest(case['data'])]
    assert json.loads(render_demo_return(**case))['file_hashes'] == [digest(case['data'])]


@pytest.mark.parametrize(('field','value'), [
    ('network','other'), ('unit','minutes'), ('quantity','total'), ('permitted_fields',['value']),
    ('allowed_outcomes',['reproduced']), ('released_file_hashes',['0'*64]),
])
def test_restrictive_policy_cannot_emit_the_full_result(field, value):
    """A destination granting a different measure, outcome or output schema holds the result."""
    case = _case()
    case['approval'][field] = value
    with pytest.raises(ReturnHeld):
        render_demo_return(**case)


@pytest.mark.parametrize('change',['audience','version','integer','extra_text','unopened','unknown_input','out_of_range','extra_grant'])
def test_unauthorized_measurement_stops_before_comparison(change):
    """Malformed or unapproved input, exposure and output stop release before any reference is opened."""
    case = _case()
    case['read_comparison'] = lambda:pytest.fail('opened comparison despite unapproved result')
    if change == 'audience':
        case['audience'] = 'other'
    elif change == 'version':
        case['method'] = {**case['method'],'version':'0'*64}
    elif change in ('integer','extra_text'):
        data=json.loads(case['output'])
        if change=='integer':
            data['value']=13
        else:
            data['annotation']='unapproved data'
        case['output']=canonical(data)
        case['receipt']['outputs']['result']={'bytes':len(case['output']),'sha256':digest(case['output'])}
    elif change == 'unopened':
        case['receipt']['opened_inputs'] = []
    elif change == 'unknown_input':
        case['receipt']['remote_input_unknown'] = True
    elif change == 'out_of_range':
        case['approval']['value_range'] = [-3,3]
    else:
        case['receipt']['inputs'].append({'identity':'unapproved','sha256':'1'*64})
    with pytest.raises(ReturnHeld):
        render_demo_return(**case)
