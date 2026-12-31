"""Test contract: adaptive transport, budget, report and attribution remain bounded and inspectable.

How: scripted provider responses exercise production tool executors and notebook publication.
Out of scope: model reasoning quality, scientific validity and network benefit; no real model is called.
"""

import inspect
import json
from types import SimpleNamespace as NS

import pytest

from opal import core_utils as core
from opal.background_investigator import BackgroundInvestigator, TaskScope
from opal.knowledge_store import KnowledgeStore
from opal.tool_executors import BACKGROUND_TOOL_DEFS, ImageBearingToolResult, build_tool_executors
from opal.investigation_budget import Budget, BudgetExhausted, Limits, request_budget
from opal.adaptive_investigator import AdaptiveInvestigator, validate_outcome
from opal.investigation_factory import make_investigator
from opal.investigation_context import WorkingContext

pytestmark = pytest.mark.gate


def _response(*blocks, stop='tool_use'):
    return NS(content=list(blocks), stop_reason=stop, usage=NS(input_tokens=10, output_tokens=20))


def _tool(name, arguments=None, identity='call_1'):
    return NS(type='tool_use', name=name, input=arguments or {}, id=identity)


def _text(text):
    return NS(type='text', text=text)


def _report(resolution='complete', remaining=()):
    return dict(entry_type='finding', content='Measured value is 42; evidence: step_001. Calibration remains unverified.',
                source_user='system', metadata_json=json.dumps(dict(tldr='Value 42; calibration unverified.',
                outcome=dict(resolution=resolution, remaining_work=list(remaining)))))


def _investigator(tmp_path, monkeypatch, responses, source='explicit', policy='adaptive'):
    store = KnowledgeStore(str(tmp_path / 'knowledge_store.jsonl'))
    tools = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path / 'schemas'))
    tools['run_python'] = lambda **arguments: json.dumps(dict(stdout='42'))
    definitions = [tool for tool in BACKGROUND_TOOL_DEFS if tool['function']['name'] in {'run_python', 'store_write'}]
    investigator = make_investigator(policy, tool_executors=tools, tool_definitions=definitions, knowledge_store=store, context_mode='none')
    requests = []
    queue = iter(responses)
    def request(client, **arguments):
        requests.append(arguments)
        response = next(queue)
        if isinstance(response, Exception):
            raise response
        return response
    monkeypatch.setattr(core, '_get_client', lambda: object())
    monkeypatch.setattr(core, '_create_unbudgeted_message', request)
    monkeypatch.setattr(core, '_usage_ledger_path_cache', tmp_path / 'usage.jsonl')
    scope = TaskScope('Measure a value', 'researcher', 'Reuse result', [], 'light', source)
    return investigator, scope, requests


@pytest.mark.parametrize('policy', ['adaptive'])
@pytest.mark.parametrize('source', ['explicit', 'inferred'])
def test_reserved_turns_publish_report_and_attribution(tmp_path, monkeypatch, policy, source):
    """A final-reserve write returns a real finding with the correct author/review state and notebook outcome."""
    responses = [_response(_tool('run_python')), _response(_tool('store_write', _report(), 'save')),
                 _response(_text('Saved.'), stop='end_turn')]
    candidate, scope, requests = _investigator(tmp_path, monkeypatch, responses, source, policy)
    entry_id = candidate.investigate(scope, max_iterations=3)
    finding = candidate._store.get_entry(entry_id)
    notebook = json.loads((tmp_path / candidate.last_notebook_path).read_text())
    assert (finding.source_user == ('researcher' if source == 'explicit' else 'system')
            and finding.metadata.get('pending_review', False) == (source == 'inferred')
            and candidate.last_outcome['resolution'] == 'complete'
            and notebook['metadata']['opal']['outcome'] == candidate.last_outcome
            and len(requests) == 3 and 'finishing phase' in json.dumps(requests[1]['messages'])
            and bool(notebook['metadata']['opal']['working_context']) == (policy == 'adaptive'))


def test_no_report_has_failed_outcome_and_notebook(tmp_path, monkeypatch):
    """Text-only replies never create a fabricated finding and still leave the failed-run audit notebook."""
    responses = [_response(_text('No supported answer.'), stop='end_turn') for _ in range(3)]
    candidate, scope, requests = _investigator(tmp_path, monkeypatch, responses)
    result = candidate.investigate(scope, max_iterations=3)
    assert result is None and candidate.last_outcome['resolution'] == 'failed' and (tmp_path / candidate.last_notebook_path).exists() and len(requests) == 3


def test_provider_error_preserves_executed_tool_notebook(tmp_path, monkeypatch):
    """A provider exception after useful computation propagates while retaining the result and failed outcome."""
    candidate, scope, _ = _investigator(tmp_path, monkeypatch, [_response(_tool('run_python')), RuntimeError('provider offline')])
    with pytest.raises(RuntimeError, match='provider offline'):
        candidate.investigate(scope, max_iterations=3)
    notebook = json.loads((tmp_path / candidate.last_notebook_path).read_text())
    assert candidate.last_outcome['resolution'] == 'failed' and notebook['metadata']['opal']['tool_chain'] == ['run_python']


def test_signed_blocks_and_images_replay_identically(tmp_path, monkeypatch):
    """The candidate preserves production thinking signatures and image tool-result blocks on the next request."""
    responses = [_response(NS(type='thinking', thinking='Inspect image', signature='signed'), _tool('run_python')),
                 _response(_tool('store_write', _report(), 'save')), _response(_text('Done'), stop='end_turn')]
    candidate, scope, requests = _investigator(tmp_path, monkeypatch, responses)
    image = [{'type': 'text', 'text': 'plane summary'}, {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'aGVsbG8='}}]
    candidate._executors['run_python'] = lambda **arguments: image
    candidate.investigate(scope, max_iterations=3)
    blocks = [message['content'] for message in requests[1]['messages'] if isinstance(message['content'], list)]
    assert blocks[0][0]['signature'] == 'signed' and blocks[1][0]['content'] == image


def test_unknown_tool_is_sanitized_without_execution(tmp_path, monkeypatch):
    """An unadvertised tool gets a corrective result and never replays as an invalid tool-use block."""
    responses = [_response(_tool('hidden_tool')), _response(_tool('store_write', _report(), 'save')),
                 _response(_text('Done'), stop='end_turn')]
    candidate, scope, requests = _investigator(tmp_path, monkeypatch, responses)
    candidate.investigate(scope, max_iterations=3)
    replay = requests[1]['messages']
    assert all(block.get('name') != 'hidden_tool' for message in replay if isinstance(message['content'], list) for block in message['content'])


@pytest.mark.parametrize('outcome', [None, {}, {'resolution': 'complete', 'remaining_work': ['unfinished']},
                                     {'resolution': 'blocked', 'remaining_work': []}])
def test_invalid_report_outcomes_are_rejected(outcome):
    """Malformed or internally contradictory resolution claims fail before a report is published."""
    with pytest.raises(ValueError):
        validate_outcome(outcome)


def test_constructor_and_call_signature_match_baseline():
    """Existing callers can pass the same dependencies and investigation keyword arguments."""
    baseline = inspect.signature(BackgroundInvestigator.__init__)
    candidate = inspect.signature(AdaptiveInvestigator.__init__)
    assert baseline == candidate and list(inspect.signature(BackgroundInvestigator.investigate).parameters) == list(inspect.signature(AdaptiveInvestigator.investigate).parameters)


def test_nested_calls_share_budget_and_preserve_finish_reserve(monkeypatch):
    """Nested request collectors cannot spend the final two requests reserved for investigator publication."""
    budget = Budget(Limits(model_calls=4))
    monkeypatch.setattr(core, '_create_unbudgeted_message', lambda client, **request: _response(_text('ok')))
    with request_budget(budget):
        for _ in range(2):
            with core.collect_llm_usage():
                core._create_message(None, max_tokens=10, model='selector', messages=[])
        with pytest.raises(BudgetExhausted):
            core._create_message(None, max_tokens=10, model='specialist', messages=[])
        budget.phase, budget.investigator_request = 'finishing', True
        for _ in range(2):
            core._create_message(None, max_tokens=10, model='investigator', messages=[])
        with pytest.raises(BudgetExhausted):
            core._create_message(None, max_tokens=10, model='investigator', messages=[])
    assert len(budget.calls) == 4 and budget.remaining()['model_calls'] == 0


def test_failed_requests_are_charged_and_adapter_restored(monkeypatch):
    """A failed provider request consumes budget and clears its execution context on exit."""
    def fail(*args, **kwargs):
        raise RuntimeError('unavailable')
    monkeypatch.setattr(core, '_create_unbudgeted_message', fail)
    budget = Budget()
    with pytest.raises(RuntimeError), request_budget(budget):
        core._create_message(None, max_tokens=10, messages=[])
    assert len(budget.calls) == 1 and budget.charged_tokens > 0 and core._create_unbudgeted_message is fail
    assert core._REQUEST_BUDGET.get() is None


def test_account_rejects_unwitnessed_claims_and_keeps_qualifications():
    """Working accounts require successful tool pointers; earlier unresolved qualifications stay in history."""
    working = WorkingContext()
    account = dict(established=[dict(claim='42', evidence=['step_001'])], unresolved=['calibration unknown'],
                   next_decision='Validate calibration', source_decisions=[])
    text = '<working_context>' + json.dumps(account) + '</working_context>'
    working.accept(text)
    working.observe(dict(name='run_python', result='42'))
    working.accept(text)
    assert working.history[0]['status'] == 'rejected' and working.history[1]['account']['unresolved'] == ['calibration unknown']


def test_duplicate_queries_require_changed_question():
    """The adaptive policy suppresses an identical normalized retrieval query while accepting a new dependency."""
    working = WorkingContext()
    first = working.duplicate_query('discover', dict(task='AX17 mapping'))
    duplicate = working.duplicate_query('discover', dict(task=' ax17   mapping '))
    changed = working.duplicate_query('discover', dict(task='AX17 calibration'))
    assert not first and duplicate and not changed


def test_policy_disabled_transport_matches_production(monkeypatch):
    """With checkpoint and completion policies disabled, identical provider blocks produce identical API replay."""
    from opal.investigation_loop import run_loop
    definitions = [dict(type='function', function=dict(name='inspect', description='Read', parameters=dict(type='object', properties={})))]
    responses = [_response(NS(type='thinking', thinking='Inspect', signature='signed'), _tool('inspect')),
                 _response(_text('Evidence received'), stop='end_turn')]
    trails = []
    monkeypatch.setattr(core, '_get_client', lambda: object())
    monkeypatch.setattr(core, '_record_call_usage', lambda *args, **kwargs: None)
    for candidate in (False, True):
        queue = iter(responses)
        monkeypatch.setattr(core, '_create_unbudgeted_message', lambda *args, **kwargs: next(queue))
        messages = [dict(role='user', content='Inspect evidence')]
        arguments = dict(system_prompt='Inspect', messages=messages, tools=definitions,
                         tool_executor=lambda *args: '{"observed":42}', max_iterations=3,
                         reasoning_effort='high', verbose=False)
        if candidate:
            run_loop(**arguments, budget=Budget(reserve_enabled=False), completion_policy=False)
        else:
            core.agent_loop(**arguments)
        trails.append(core._build_api_messages(messages))
    assert trails[0] == trails[1]


def test_model_override_does_not_change_selector_or_specialist(monkeypatch):
    """Only investigator requests receive the comparison model; nested selectors keep their configured identifier."""
    seen = []
    monkeypatch.setattr(core, '_create_unbudgeted_message', lambda client, **request: seen.append(request['model']) or _response(_text('ok')))
    budget = Budget(investigator_model='candidate-model', investigator_system='investigator', reserve_enabled=False)
    with request_budget(budget):
        core._create_message(None, system='selector', model='fixed-model', max_tokens=10)
        core._create_message(None, system='investigator', model='fixed-model', max_tokens=10)
        core._create_message(None, system='specialist', model='fixed-model', max_tokens=10)
    assert seen == ['fixed-model', 'candidate-model', 'fixed-model']


def test_checkpoint_history_does_not_acquire_future_evidence():
    """A saved checkpoint keeps its original pointers, and subsequent prompts expose at most twelve recent steps."""
    working = WorkingContext()
    working.observe(dict(name='read', result='first'))
    working.prompt({})
    for _ in range(20):
        working.observe(dict(name='read', result='later'))
    working.prompt({})
    checkpoints = [item for item in working.history if item['status'] == 'checkpoint']
    assert list(checkpoints[0]['evidence_pointers']) == ['step_001'] and len(checkpoints[1]['evidence_pointers']) == 12


def test_all_saved_reports_receive_inferred_attribution(tmp_path, monkeypatch):
    """If a task saves two reports, both retain pending review and the investigation notebook pointer."""
    responses = [_response(_tool('store_write', _report(), 'save1')),
                 _response(_tool('store_write', _report('partial', ['Check calibration']), 'save2')),
                 _response(_text('Done'), stop='end_turn')]
    candidate, scope, _ = _investigator(tmp_path, monkeypatch, responses, source='inferred')
    final_id = candidate.investigate(scope, max_iterations=3)
    findings = [candidate._store.get_entry(entry_id) for entry_id in candidate._accepted_reports]
    assert len(findings) == 2 and final_id == findings[-1].entry_id and all(
        finding.metadata['pending_review'] and finding.metadata['notebook_path'] == candidate.last_notebook_path
        for finding in findings)


def test_large_result_preview_preserves_original_and_image_blocks():
    """The adaptive view bounds large text from the original result, warns about omissions and retains native images."""
    from opal.investigation_context import decision_messages
    original = 'start' + 'x' * 20000 + 'unvalidated end'
    image = [{'type': 'image', 'source': {'type': 'base64', 'data': 'pixels'}}]
    messages = [dict(role='user', content='Original restrictions'),
                dict(role='assistant', tool_calls=[dict(name='read', result=original), dict(name='image', result=image)])]
    view = decision_messages(messages)
    preview = json.loads(view[1]['tool_calls'][0]['result'])
    assert (messages[1]['tool_calls'][0]['result'] == original and view[0] == messages[0]
            and len(view[1]['tool_calls'][0]['result']) < 12000 and preview['status'] == 'preview_only'
            and 'unvalidated end' in preview['ending'] and view[1]['tool_calls'][1]['result'] == image)
