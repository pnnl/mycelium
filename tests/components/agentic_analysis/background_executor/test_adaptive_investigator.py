"""Test contract: adaptive transport, budget, report and attribution remain bounded and inspectable, and both
investigators keep the ID of the report a run saved when the run then raises.

How: scripted provider responses exercise production tool executors and notebook publication.
Out of scope: model reasoning quality, scientific validity and network benefit; no real model is called.
"""

import inspect
import json
from types import SimpleNamespace as NS

import pytest

from opal import core_utils as core
from opal.agentic_analysis.background_investigator import BackgroundInvestigator, TaskScope
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import BACKGROUND_TOOL_DEFS, ImageBearingToolResult, build_tool_executors
from opal.agentic_analysis.investigation_budget import Budget, BudgetExhausted, Limits, request_budget
from opal.agentic_analysis.adaptive_investigator import AdaptiveInvestigator, validate_outcome
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.agentic_analysis.investigation_context import WorkingContext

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
    """Text-only replies write nothing to the store and leave an audit notebook with the failed outcome and the reply."""
    responses = [_response(_text('No supported answer.'), stop='end_turn') for _ in range(3)]
    candidate, scope, requests = _investigator(tmp_path, monkeypatch, responses)
    result = candidate.investigate(scope, max_iterations=3)
    audit = (tmp_path / candidate.last_notebook_path).read_text()
    assert result is None and candidate._store.read_entries() == [] and len(requests) == 3
    assert candidate.last_outcome['resolution'] == 'failed' and 'No supported answer.' in audit
    assert json.loads(audit)['metadata']['opal']['outcome'] == candidate.last_outcome


def test_provider_error_preserves_executed_tool_notebook(tmp_path, monkeypatch):
    """A provider exception after useful computation propagates. The notebook keeps the computed value and the error."""
    candidate, scope, _ = _investigator(tmp_path, monkeypatch, [_response(_tool('run_python')), RuntimeError('provider offline')])
    with pytest.raises(RuntimeError, match='provider offline'):
        candidate.investigate(scope, max_iterations=3)
    notebook = json.loads((tmp_path / candidate.last_notebook_path).read_text())
    audit = notebook['metadata']['opal']
    computed, = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    recorded_error = json.dumps(audit.get('execution_error'))
    assert candidate.last_outcome['resolution'] == 'failed' and audit['tool_chain'] == ['run_python']
    assert '42' in json.dumps(computed['outputs'])
    assert 'RuntimeError' in recorded_error and 'provider offline' in recorded_error


@pytest.mark.parametrize('policy', ['baseline', 'adaptive'])
def test_a_run_that_raises_after_saving_a_report_keeps_its_id(tmp_path, monkeypatch, policy):
    """Script a store_write and then a provider error for the parametrized investigator, then a second run that
    fails before writing. The first run must raise with last_finding_id naming the one finding in the store, which
    the worker reads to skip a retry, and the second must reset it to None. The transport is scripted, so this
    proves the bookkeeping after a raise and nothing about when a real model call fails."""
    responses = [_response(_tool('store_write', _report(), 'save')), RuntimeError('provider offline'),
                 RuntimeError('provider offline')]
    candidate, scope, _ = _investigator(tmp_path, monkeypatch, responses, policy=policy)
    with pytest.raises(RuntimeError, match='provider offline'):
        candidate.investigate(scope, max_iterations=3)
    saved = [entry.entry_id for entry in candidate._store.read_entries(entry_type='finding')]
    kept_after_raise = candidate.last_finding_id
    with pytest.raises(RuntimeError, match='provider offline'):
        candidate.investigate(scope, max_iterations=3)
    assert saved == [kept_after_raise] and candidate.last_finding_id is None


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
    """An unadvertised tool is never dispatched. The next request names it, lists the real tools and replays neither
    its tool-use block nor a result for it."""
    responses = [_response(_tool('hidden_tool')), _response(_tool('store_write', _report(), 'save')),
                 _response(_text('Done'), stop='end_turn')]
    candidate, scope, requests = _investigator(tmp_path, monkeypatch, responses)
    dispatched = []
    execute = candidate._execute_tool
    def record_dispatch(name, arguments, **context):
        dispatched.append(name)
        return execute(name, arguments, **context)
    monkeypatch.setattr(candidate, '_execute_tool', record_dispatch)
    candidate.investigate(scope, max_iterations=3)
    replay = [block for message in requests[1]['messages'] if isinstance(message['content'], list) for block in message['content']]
    texts = [block['text'] for block in replay if block['type'] == 'text']
    assert dispatched == ['store_write']
    assert all(block.get('name') != 'hidden_tool' and block['type'] != 'tool_result' for block in replay)
    assert any(all(name in text for name in ('hidden_tool', 'run_python', 'store_write')) for text in texts)


@pytest.mark.parametrize('outcome', [None, {}, {'resolution': 'complete', 'remaining_work': ['unfinished']},
                                     {'resolution': 'blocked', 'remaining_work': []}])
def test_invalid_report_outcomes_are_rejected(outcome):
    """Malformed or internally contradictory resolution claims fail before a report is published."""
    with pytest.raises(ValueError):
        validate_outcome(outcome)


def test_constructor_and_call_signature_match_baseline():
    """Existing callers can pass the same dependencies and investigation arguments, and omitted ones default alike."""
    baseline = inspect.signature(BackgroundInvestigator.__init__)
    candidate = inspect.signature(AdaptiveInvestigator.__init__)
    assert baseline == candidate and _call_interface(BackgroundInvestigator.investigate) == _call_interface(AdaptiveInvestigator.investigate)


def _call_interface(function):
    parameters = inspect.signature(function).parameters.values()
    return [(parameter.name, parameter.kind, parameter.default) for parameter in parameters]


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
    """With checkpoint and completion policies disabled, both loops send the caller's instructions, the complete tool
    definition and one written-out exchange: the signed thinking and tool request, the matching tool result, then the
    answer. Both keep that exchange."""
    from opal.agentic_analysis.investigation_loop import run_loop
    definitions = [dict(type='function', function=dict(name='inspect', description='Read', parameters=dict(
        type='object', properties=dict(sample=dict(type='string')), required=['sample'])))]
    responses = [_response(NS(type='thinking', thinking='Inspect', signature='signed'), _tool('inspect', dict(sample='AX17'))),
                 _response(_text('Evidence received'), stop='end_turn')]
    offered = [dict(name='inspect', description='Read', input_schema=dict(
        type='object', properties=dict(sample=dict(type='string')), required=['sample']))]
    exchange = [dict(role='user', content='Inspect evidence'),
                dict(role='assistant', content=[dict(type='thinking', thinking='Inspect', signature='signed'),
                                                dict(type='tool_use', id='call_1', name='inspect', input=dict(sample='AX17'))]),
                dict(role='user', content=[dict(type='tool_result', tool_use_id='call_1', content='{"observed":42}')]),
                dict(role='assistant', content='Evidence received')]
    expected_requests = [dict(system='Inspect', tools=offered, messages=exchange[:1]),
                         dict(system='Inspect', tools=offered, messages=exchange[:3])]
    trails, sent = [], []
    monkeypatch.setattr(core, '_get_client', lambda: object())
    monkeypatch.setattr(core, '_record_call_usage', lambda *args, **kwargs: None)
    for candidate in (False, True):
        queue = iter(responses)
        def reply(client, **request):
            sent.append({field: request.get(field) for field in ('system', 'tools', 'messages')})
            return next(queue)
        monkeypatch.setattr(core, '_create_unbudgeted_message', reply)
        messages = [dict(role='user', content='Inspect evidence')]
        arguments = dict(system_prompt='Inspect', messages=messages, tools=definitions,
                         tool_executor=lambda *args: '{"observed":42}', max_iterations=3,
                         reasoning_effort='high', verbose=False)
        if candidate:
            run_loop(**arguments, budget=Budget(reserve_enabled=False), completion_policy=False)
        else:
            core.agent_loop(**arguments)
        trails.append(core._build_api_messages(messages))
    assert sent == expected_requests * 2
    assert trails == [exchange, exchange]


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
    """If a task saves two reports, both stay system-authored and pending review, name the person they came from and
    point to the investigation notebook."""
    responses = [_response(_tool('store_write', _report(), 'save1')),
                 _response(_tool('store_write', _report('partial', ['Check calibration']), 'save2')),
                 _response(_text('Done'), stop='end_turn')]
    candidate, scope, _ = _investigator(tmp_path, monkeypatch, responses, source='inferred')
    final_id = candidate.investigate(scope, max_iterations=3)
    findings = candidate._store.read_entries(entry_type='finding')
    assert len(findings) == 2 and final_id == findings[-1].entry_id and all(
        finding.source_user == 'system' and finding.metadata.get('pending_review')
        and finding.metadata.get('derived_from_user') == 'researcher'
        and finding.metadata.get('notebook_path') == candidate.last_notebook_path
        for finding in findings)


def test_large_result_preview_preserves_original_and_image_blocks():
    """The adaptive view bounds large text from the original result, warns about omissions and retains native images."""
    from opal.agentic_analysis.investigation_context import decision_messages
    original = 'start' + 'x' * 20000 + 'unvalidated end'
    image = [{'type': 'image', 'source': {'type': 'base64', 'data': 'pixels'}}]
    messages = [dict(role='user', content='Original restrictions'),
                dict(role='assistant', tool_calls=[dict(name='read', result=original), dict(name='image', result=image)])]
    view = decision_messages(messages)
    preview = json.loads(view[1]['tool_calls'][0]['result'])
    assert (messages[1]['tool_calls'][0]['result'] == original and view[0] == messages[0]
            and len(view[1]['tool_calls'][0]['result']) < 12000 and preview['status'] == 'preview_only'
            and 'unvalidated end' in preview['ending'] and view[1]['tool_calls'][1]['result'] == image)
