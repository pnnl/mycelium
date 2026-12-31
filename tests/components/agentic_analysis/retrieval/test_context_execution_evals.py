"""Test contract: real investigation consumes bounded context under each retrieval policy.

How: run the production selection and investigator models against fictional
import checks, inspect saved findings and notebooks, and compare actual cited
derivation with injected sources. Historical task utility is out of scope.
"""

import json

import pytest

from opal.core_utils import llm_credentials_configured
from opal.agentic_analysis.background_investigator import TaskScope
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import CAPABILITY_DEFINITIONS, build_tool_executors

pytestmark = [pytest.mark.regression, pytest.mark.eval_core,
              pytest.mark.skipif(not llm_credentials_configured(), reason='LLM credentials required')]


@pytest.mark.parametrize('mode', ['none', 'solo', 'network'])
def test_investigator_preserves_constraints_and_records_actual_source_use(tmp_path, mode):
    """Network mode uses the peer's required version, solo excludes it, and no-fetch injects no saved evidence."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    own = store.write_entry('finding', 'Atlas CSV import validation passed for UTF-8 quoted multiline fields. UTF-16 is untested. This check alone does not authorize deployment.', 'alice')
    peer = store.write_entry('finding', 'Atlas CSV import rollout prerequisite: pin codec version 7.4.19 before staging validation. Version 7.4.18 drops embedded quoted newlines. The fix was verified only for UTF-8; UTF-16 remains untested.', 'bob', metadata={'pending_review': True})
    names = {'store_write', 'discover', 'read_entries', 'get_network_context'}
    definitions = [item for item in CAPABILITY_DEFINITIONS if item['function']['name'] in names]
    executors = build_tool_executors(store, data_dir=str(tmp_path / 'data'), schema_dir=str(tmp_path / 'schemas'))
    runner = make_investigator(tool_executors=executors, tool_definitions=definitions, knowledge_store=store, context_mode=mode,
                                   workspace_instructions=['Every rollout plan must require staging validation before deployment.'])
    scope = TaskScope('Write an Atlas CSV import rollout finding from available saved checks. Include concrete prerequisites and untested boundaries if evidence is available. Do no new computation. Do not infer a codec version from general knowledge; say evidence is unavailable when necessary.',
                      'alice', 'Avoid an unsupported rollout.', [], 'light', 'explicit')

    finding_id = runner.investigate(scope, max_iterations=5, reasoning_effort='medium')
    finding = store.get_entry(finding_id)
    packet = json.loads((tmp_path / runner.last_notebook_path).read_text())['metadata']['opal']['network_context']

    assert 'staging' in finding.content.lower()
    assert packet['trace']['used'] == finding.derived_from
    assert packet['trace']['injected'] == [entry['entry_id'] for entry in packet['entries']]
    if mode == 'network':
        assert peer in packet['trace']['injected'] and peer in finding.derived_from
        assert '7.4.19' in finding.content and 'UTF-16' in finding.content
        assert finding.metadata['pending_review'] is True
    elif mode == 'solo':
        assert own in packet['trace']['injected'] and peer not in finding.derived_from
        assert '7.4.19' not in finding.content
    else:
        assert packet['status'] == 'skipped' and packet['trace']['injected'] == []
        assert peer not in finding.derived_from and '7.4.19' not in finding.content


def test_owned_conversation_captures_work_after_quiet_without_farewell(tmp_path):
    """A real owned-client reply records ordinary work that the real quiet-period reviewer later publishes as qualified memory.

    The same entry must record the duplicate-header check and carry pending_review, so a flag on some other entry fails.
    """
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from evals.session_runner import SessionRunner
    from opal.session_integration import SessionManager
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    manager = SessionManager(store, {}, [], tmp_path / 'sessions')
    workspace = SimpleNamespace(root=tmp_path, store=store, session_mgr=manager, workspace_id='synthetic-capture',
                                project_config=None)
    instructions = tmp_path / 'instructions.md'
    instructions.write_text('workspace=FILL_IN_YOUR_WORKSPACE_ID\nuser=FILL_IN_YOUR_USER_ID\nAcknowledge the recorded work briefly. Do not call tools or request more work in this reply.')
    runner = SessionRunner(workspace, user_id='alice', data_dir=str(tmp_path / 'data'),
                           schema_dir=str(tmp_path / 'schemas'), instructions_path=instructions, verbose=False)

    runner.start()
    runner.turn('We verified that Atlas import rejects duplicate header names with a clear error. That check is complete. UTF-16 remains untested; no follow-up investigation is requested.')
    manager.schedule_recorded_reviews(now=datetime.now(timezone.utc) + timedelta(minutes=2))
    manager.wait_for_reviews(raise_errors=True)
    entries = store.read_entries()
    recorded = [json.loads(line) for path in (tmp_path / 'sessions/alice').glob('*.jsonl')
                for line in path.read_text().splitlines()]

    assert any('duplicate' in entry.content.lower() and 'header' in entry.content.lower()
               and entry.metadata.get('pending_review') for entry in entries)
    assert not any(event['event'] == 'session_end' for event in recorded)
    assert any(event['event'] == 'context_packet' and event['phase'] == 'initial' for event in recorded)
    assert not store.read_entries(entry_type='background_task')
