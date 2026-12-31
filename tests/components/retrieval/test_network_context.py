"""Test contract: bounded discovery filters scope, time, lineage, and read budgets.

How: use authoritative stores and deterministic selection payloads to inspect
which records can reach prompts. These tests do not establish semantic usefulness.
"""

import json

import pytest

import opal.network_context as context
from opal.knowledge_store import KnowledgeStore

pytestmark = pytest.mark.gate


def test_discovery_considers_supporting_evidence_without_matching_words(tmp_path):
    """A lexical match brings its immediate supporting record into consideration, but does not recursively walk every ancestor."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    earlier = store.write_entry('observation', 'Original sample measurements.', 'bob')
    support = store.write_entry('finding', 'The two measured groups move in opposite directions.',
                                'bob', derived_from=[earlier])
    conclusion = store.write_entry('interpretation', 'The Aurora mechanism explains accumulation.',
                                   'alice', derived_from=[support])

    result = context.discover(store, 'alice', 'Aurora mechanism')
    returned = {entry['entry_id'] for entry in result['entries']}

    assert returned == {conclusion, support}
    assert result['trace']['provenance_candidates'] == 1


def test_supporting_evidence_uses_existing_candidate_budget_and_solo_gate(tmp_path):
    """Supporting evidence cannot exceed a one-entry budget or bring a peer-derived conclusion into strict solo context."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    support = store.write_entry('finding', 'The measured groups move in opposite directions.', 'bob')
    conclusion = store.write_entry('interpretation', 'The Aurora mechanism explains accumulation.',
                                   'alice', derived_from=[support])

    bounded = context.discover(store, 'alice', 'Aurora mechanism', budget=context.ContextBudget(candidates=1))
    solo = context.discover(store, 'alice', 'Aurora mechanism', mode='solo')

    assert [entry['entry_id'] for entry in bounded['entries']] == [conclusion]
    assert bounded['trace']['provenance_candidates'] == 0
    assert solo['entries'] == []


def test_discovery_reaches_old_unthreaded_peer_evidence(tmp_path):
    """Relevant unthreaded peer evidence remains reachable beyond a large unrelated recent history."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    relevant = store.write_entry('finding', 'CSV import preserves quoted newlines in UTF-8.', 'bob')
    for number in range(60):
        store.write_entry('finding', f'Unrelated garden observation {number}', 'alice')
    result = context.discover(store, 'alice', 'Check CSV quoted-newline import reliability')

    assert relevant in {entry['entry_id'] for entry in result['entries']}
    assert len(result['entries']) <= 40


def test_hidden_and_peer_derived_summaries_never_reach_solo_prompt(tmp_path, monkeypatch):
    """Strict solo excludes peer-derived summaries before model selection and network hides private material."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    peer = store.write_entry('finding', 'CSV import: peer mechanism.', 'bob')
    mixed = store.write_entry('finding', 'CSV import: mixed synthesis.', 'alice', derived_from=[peer])
    store.write_entry('finding', 'CSV import: private secret.', 'bob', share_scope='private')
    own = store.write_entry('finding', 'CSV import: my local test.', 'alice')
    prompts = []
    monkeypatch.setattr(context, 'llm_call', lambda **kwargs: prompts.append(kwargs['task_prompt']) or {'selected': []})
    result = context.get_network_context(store, 'alice', 'CSV import', mode='solo')

    assert result['status'] == 'completed_empty'
    assert own in prompts[0]
    assert mixed not in prompts[0] and peer not in prompts[0]
    assert 'private secret' not in prompts[0]


def test_read_budget_reports_unavailable_and_oversized_entries(tmp_path):
    """A bounded read distinguishes inaccessible and oversized sources without emitting hidden content."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    hidden = store.write_entry('finding', 'secret', 'bob', share_scope='private')
    large = store.write_entry('finding', 'evidence ' * 3000, 'alice')
    result = context.read_context_entries(store, 'alice', [hidden, large])

    assert result['entries'] == []
    assert [outcome['status'] for outcome in result['outcomes']] == ['unavailable', 'over_budget']


def test_retrieval_failure_is_not_a_successful_empty_packet(tmp_path, monkeypatch):
    """A provider failure remains failed with no claim of successful abstention or downstream use."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    store.write_entry('finding', 'CSV import quote handling.', 'alice')

    def fail(**kwargs):
        raise RuntimeError('provider unavailable')

    monkeypatch.setattr(context, 'llm_call', fail)
    result = context.get_network_context(store, 'alice', 'CSV import')

    assert result['status'] == 'failed'
    assert result['trace']['used'] == []
    assert result['trace']['model_calls'] == 1


def test_selection_trims_candidates_instead_of_abandoning_a_useful_bounded_call(tmp_path, monkeypatch):
    """A small input cap still permits selection from fitting candidates and reports the omitted candidates explicitly."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    for number in range(10):
        store.write_entry('finding', f'CSV import result {number}: ' + 'UTF-8 quoted fields remain intact. ' * 40,
                          'alice', metadata={'resource_versions': {'matrix.csv': 'a' * 64},
                                             'resource_consistency': {'matrix.csv': 'stable'}})
    prompts = []

    def select(**kwargs):
        prompts.append(kwargs['task_prompt'])
        return {'selected': [{'entry_id': 'E001', 'reason': 'The matching import check helps.'}]}

    monkeypatch.setattr(context, 'llm_call', select)
    budget = context.ContextBudget(input_bytes=4000)
    packet = context.get_network_context(store, 'alice', 'CSV import', budget=budget)

    assert packet['entries'] and packet['status'] == 'partial'
    assert len(prompts[0].encode()) <= budget.input_bytes
    assert packet['trace']['omitted_candidates'] > 0
    assert packet['entries'][0]['resource_versions'] == {'matrix.csv': 'a' * 64}
    assert packet['entries'][0]['resource_consistency'] == {'matrix.csv': 'stable'}


def test_disabled_read_does_not_retrieve_memory(tmp_path):
    """The no-fetch policy applies to known-ID reads as well as initial discovery."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    source = store.write_entry('finding', 'CSV import quote handling.', 'alice')
    result = context.read_context_entries(store, 'alice', [source], mode='none')

    assert result['status'] == 'skipped'
    assert result['entries'] == []


def test_whole_read_response_bounds_statuses_and_retains_continuation(tmp_path):
    """A hundred long missing IDs cannot overflow the response cap; offsets resume the remaining outcomes."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    ids = [str(number) + 'x' * 120 for number in range(100)]
    budget = context.ContextBudget(packet_bytes=4000)

    result = context.read_context_entries(store, 'alice', ids, budget=budget)
    next_offset = result['next_offset']
    continued = context.read_context_entries(store, 'alice', ids[next_offset:], budget=budget)

    assert len(json.dumps(result).encode()) <= budget.packet_bytes
    assert result['status'] == 'partial'
    assert next_offset == len(result['outcomes']) and next_offset > 0
    assert continued['outcomes'][0]['context_id'] == ids[next_offset]


@pytest.mark.parametrize('mode', ['none', 'network'])
def test_entire_packet_obeys_small_budget_for_long_tasks(tmp_path, mode):
    """Even skipped and empty packets fit the byte cap when repeating the original task would exceed it."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    result = context.get_network_context(store, 'alice', 'quoted CSV ' * 1000,
                                         mode=mode, budget=context.ContextBudget(packet_bytes=4000))

    assert len(json.dumps(result).encode()) <= 4000
    assert result['trace']['injected'] == []
    assert result['status'] == ('skipped' if mode == 'none' else 'partial')


def test_current_correction_remains_eligible_when_its_predecessor_is_stale(tmp_path):
    """A current correction may cite the superseded record it corrects without reviving that record as a candidate."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    prior = store.write_entry('finding', 'CSV import supports UTF-16.', 'alice')
    corrected = store.write_entry('finding', 'CSV import correction: UTF-16 has not been tested.', 'alice', derived_from=[prior])
    store.flag_stale(prior, 'Corrected support claim', corrected)
    result = context.discover(store, 'alice', 'CSV import UTF-16 support')
    ids = {entry['entry_id'] for entry in result['entries']}

    assert corrected in ids
    assert prior not in ids
