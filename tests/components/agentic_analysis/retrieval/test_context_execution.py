"""Test contract: owned execution preserves original instructions and separates context delivery from use.

How: stub retrieval and agent execution to inspect messages and durable notebooks,
including failed tasks. This tests orchestration, not real model context usefulness.
"""

import hashlib
import json
from types import SimpleNamespace

import pytest

from opal.agentic_analysis.background_investigator import BackgroundInvestigator
from opal.knowledge.knowledge_store import KnowledgeStore

pytestmark = pytest.mark.gate


def test_failed_investigation_still_records_context_without_claiming_use(tmp_path, monkeypatch):
    """A provider failure leaves a notebook with injected sources and no invented derivation or use."""
    import opal.agentic_analysis.context_execution as context_execution
    import opal.agentic_analysis.background_investigator as investigation
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    source = store.write_entry('finding', 'CSV import check passed only for UTF-8.', 'bob')
    packet = dict(status='completed', entries=[dict(entry_id=source, content='UTF-8 only')], routes=[],
                  trace=dict(retrieved=[source], injected=[], used=[], model_calls=1))
    monkeypatch.setattr(context_execution, 'get_network_context', lambda *args, **kwargs: packet)
    captured = {}

    def fail(**kwargs):
        captured.update(kwargs)
        raise RuntimeError('agent unavailable')

    monkeypatch.setattr(investigation, 'agent_loop', fail)
    runner = BackgroundInvestigator({}, [], store, workspace_instructions=['Never modify input files.'])
    scope = SimpleNamespace(description='Assess UTF-8 import. Do not execute code.', consumer='alice',
                            benefit='Plan safely', required_data=[], estimated_cost='low', source='explicit')
    with pytest.raises(RuntimeError, match='agent unavailable'):
        runner.investigate(scope)
    notebook = json.loads((tmp_path / runner.last_notebook_path).read_text())
    trace = notebook['metadata']['opal']['network_context']['trace']

    assert scope.description in captured['messages'][0]['content']
    assert 'Never modify input files.' in captured['system_prompt']
    assert trace['injected'] == [source] and trace['used'] == []
    assert notebook['metadata']['opal']['execution_error'] == 'RuntimeError'


def test_history_bound_preserves_complete_tool_turns():
    """Only the eight most recent complete turns remain, and an oversized turn cannot leave orphan tool results."""
    from evals.session_runner import _bounded_completed_history
    messages = []
    for number in range(12):
        messages.extend([
            {'role': 'user', 'content': str(number)},
            {'role': 'assistant', 'tool_calls': [{'name': 'discover', 'arguments': {'task': str(number)}}]},
            {'role': 'tool', 'content': 'resolved'},
            {'role': 'assistant', 'content': 'answer'},
        ])

    recent = _bounded_completed_history(messages)
    oversized = _bounded_completed_history(messages + [{'role': 'user', 'content': 'x' * 64000}])

    assert recent == messages[-32:]
    assert oversized == []


def test_context_injection_stays_within_packet_budget():
    """Adding injected source IDs still fits the byte cap, and the packet drops the repeated task text before
    any evidence, leaving the SHA-256 of the whole task so the packet can still be matched to it."""
    from opal.agentic_analysis.context_execution import context_message
    entry_id = '12345678-1234-1234-1234-123456789abc'
    task = 'task ' * 600
    packet = dict(status='completed', task=task,
                  entries=[dict(entry_id=entry_id, content='source ' * 100)], routes=[],
                  trace=dict(injected=[], retrieved=[entry_id], used=[], budget=dict(packet_bytes=4000)))

    rendered = context_message(packet)

    assert len(json.dumps(packet).encode()) <= 4000
    assert packet['trace']['injected'] == [entry_id]
    assert entry_id in rendered and packet['entries'][0]['content'] in rendered
    assert packet.get('task_sha256') == hashlib.sha256(task.encode()).hexdigest()


def test_large_tool_result_keeps_the_users_selected_files_for_followup():
    """A large analysis transcript is compacted to its original request and final answer, preserving the selected pair."""
    from evals.session_runner import _bounded_completed_history
    request = {'role': 'user', 'content': 'Analyze alpha.csv and beta.csv only.'}
    answer = {'role': 'assistant', 'content': 'Both selected files passed QC.'}
    messages = [request,
                {'role': 'assistant', 'tool_calls': [{'name': 'run_investigation'}]},
                {'role': 'tool', 'content': 'measurement ' * 10000}, answer]

    retained = _bounded_completed_history(messages)

    assert retained == [request, answer]
    assert messages[2]['role'] == 'tool'
    assert len(json.dumps(retained).encode()) <= 64000


def test_recent_large_tool_turn_does_not_evict_earlier_scope():
    """Compaction retains the earlier dataset constraint together with the latest completed answer."""
    from evals.session_runner import _bounded_completed_history
    scope = [{'role': 'user', 'content': 'Use alpha.csv and beta.csv only.'},
             {'role': 'assistant', 'content': 'I will use those two files.'}]
    recent = [{'role': 'user', 'content': 'Run QC on both.'},
              {'role': 'assistant', 'tool_calls': [{'name': 'run_investigation'}]},
              {'role': 'tool', 'content': 'measurement ' * 10000},
              {'role': 'assistant', 'content': 'QC is complete.'}]

    retained = _bounded_completed_history(scope + recent)

    assert retained == scope + [recent[0], recent[-1]]
