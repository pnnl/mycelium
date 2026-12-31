"""Test contract: real Pollinate organizes completed, overlapping work without an objective taxonomy.

How: give the production semantic pass two distinct existing workstreams and one
shared result, then resolve persisted memberships. Delivery usefulness is tested
separately by the inbox regressions.
"""

import pytest

from opal.core_utils import complete_structured, llm_credentials_configured
from opal.knowledge_store import KnowledgeStore
from opal.pollinate_batch import BatchPollinateContext, ThreadState, run_batch_pollination

pytestmark = [pytest.mark.regression, pytest.mark.eval_core,
              pytest.mark.skipif(not llm_credentials_configured(), reason='LLM credentials required')]


def test_completed_result_can_advance_two_independent_workstreams(tmp_path):
    """A shared completed codec fix attaches to both import reliability and export compatibility workstreams."""
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    source = store.write_entry('finding', 'The shared CSV codec fix is verified: import now preserves quoted newlines, and export now round-trips those fields. These are separately tracked import-reliability and export-compatibility workstreams; this result completes the outstanding quoted-newline check in both. No open question remains for either check.', 'alice')
    threads = (ThreadState('import', 'Import reliability', 'Quoted multiline fields need validation on import.',
                           'Does import preserve quoted newlines?', (), (), 'import-v1', ''),
               ThreadState('export', 'Export compatibility', 'Export must round-trip multiline CSV fields.',
                           'Does export round-trip quoted newlines?', (), (), 'export-v1', ''))
    context = BatchPollinateContext('project', 'Maintain import and export contracts independently.', (), threads, ())
    result = run_batch_pollination(entries=[store.get_entry(source)], context=context,
                  complete=lambda prompt, schema: complete_structured(prompt, schema=schema,
                                              reasoning_effort='high', max_output_tokens=8000),
                  store=store, workspace_root=tmp_path)
    memberships = {state.thread_id for state in result.thread_states if source in state.observed_entry_ids}

    assert memberships == {'import', 'export'}
    assert result.material_updates
    assert all(not update.objective_ids for update in result.material_updates)


def test_later_correction_versions_the_existing_completed_workstream(tmp_path):
    """Two real organization batches retain one workstream identity while a later correction creates a new semantic version."""
    from dataclasses import replace
    from opal.thread_memory import candidate_thread_states, read_thread_members
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    initial = store.write_entry('finding', 'Atlas CSV import support check completed: UTF-8 preserves quoted multiline fields. UTF-16 has not been tested. Track this as the single Atlas CSV import compatibility workstream.', 'alice')
    context = BatchPollinateContext('project', 'Track Atlas CSV import compatibility as one workstream.', (), (), ())

    def complete(prompt, schema):
        return complete_structured(prompt, schema=schema, reasoning_effort='high', max_output_tokens=8000)

    first = run_batch_pollination(entries=[store.get_entry(initial)], context=context,
                                  complete=complete, store=store, workspace_root=tmp_path)
    correction = store.write_entry('finding', 'Atlas CSV import compatibility update: UTF-16 was tested today and also preserves quoted multiline fields. The prior untested-UTF-16 limitation is resolved; UTF-8 remains supported. This updates the existing Atlas CSV import compatibility workstream.', 'bob', derived_from=[initial])
    entries = [store.get_entry(correction)]
    second = run_batch_pollination(entries=entries, context=replace(context, existing_threads=candidate_thread_states(store, entries)),
                                   complete=complete, store=store, workspace_root=tmp_path)
    members = read_thread_members(store, first.thread_states[0].thread_id, viewer='alice')

    assert len(first.thread_states) == len(second.thread_states) == 1
    assert first.thread_states[0].thread_id == second.thread_states[0].thread_id
    assert first.thread_states[0].version != second.thread_states[0].version
    assert {initial, correction} <= {entry.entry_id for entry in members['entries']}
