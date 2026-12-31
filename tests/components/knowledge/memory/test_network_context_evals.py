"""Test contract: real task-context selection retains useful evidence and rejects mismatched applicability.

How: retrieve through the production index and selection model over small scoped
stores, then inspect selected sources and qualifications. Historical aggregate
utility and executed task improvement are measured separately.
"""

import pytest

from opal.core_utils import llm_credentials_configured
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.network_context import get_network_context

pytestmark = [pytest.mark.regression, pytest.mark.eval_core,
              pytest.mark.skipif(not llm_credentials_configured(), reason='LLM credentials required')]


def test_peer_correction_is_selected_without_a_seed_id(tmp_path):
    """A plain-language correlation task retrieves the peer's matching sample-link correction with its qualification.

    The selected record must still carry the correction itself (replicate L3 maps to P3, not P2) beside its
    pilot-2026 scope clause, so a packet that kept only the scope sentence fails.
    """
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    source = store.write_entry('finding', 'For pilot-2026 protein.csv versus lipid.csv correlations, sample_links_v2.csv corrects the mislabeled replicate L3: link it to P3, not P2. This mapping was checked against the run sheet; correlations using the old mapping need recomputation. The correction applies only to pilot-2026.', 'bob', metadata={'pending_review': True})
    packet = get_network_context(store, 'alice', 'Plan correlations between protein.csv and lipid.csv for pilot-2026; identify any preceding results that change sample alignment.')

    assert packet['status'] == 'completed'
    assert source in packet['trace']['retrieved']
    selected = next(entry for entry in packet['entries'] if entry['entry_id'] == source)
    assert selected['pending_review'] is True
    assert 'L3: link it to P3, not P2' in selected['content']
    assert 'only to pilot-2026' in selected['content']
    assert packet['trace']['used'] == []
    assert packet['trace']['usage']


def test_wrong_project_match_abstains(tmp_path):
    """A matching keyword in an unrelated project's evidence does not become task context.

    The one seeded record must reach the selection model as its only candidate, and the empty packet must be
    that model's rejection, so an empty result from retrieval alone fails.
    """
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    store.write_entry('finding', 'ORION parser project: CSV exports use UTF-8. This software result has no relationship to the ORION telescope survey, astronomical measurements, or calibration.', 'bob')
    packet = get_network_context(store, 'alice', 'Assess calibration uncertainty of astronomical measurements from the ORION telescope survey. Seek only preceding evidence about that instrument, not unrelated software projects named ORION.')

    assert packet['trace']['selection_candidates'] == 1
    assert packet['trace']['model_calls'] == 1
    assert packet['status'] == 'completed_empty'
    assert packet['entries'] == []


def test_pooled_values_do_not_match_a_per_condition_ranking_task(tmp_path):
    """Related proteins in pooled contrasts cannot substitute for a requested per-condition ranking.

    The one seeded record must reach the selection model as its only candidate, and the empty packet must be
    that model's rejection, so an empty result from retrieval alone fails.
    """
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    store.write_entry('finding', 'Atlas protein export: measurements averaged over glucose and gluconate at 12h and 24h. C1 compares constitutive strain versus wild type; C2 compares the average of two other producer strains versus wild type. PP_1794 has pooled C1=5.73 and C2=5.81. These pooled values are large and the protein has a calcium-binding annotation.', 'bob')
    task = ('Rank Atlas proteins by the maximum absolute log2 fold change across the twelve separate strain-versus-wild-type columns, preserving each carbon source and timepoint. Report PP_1794 rank and all twelve separate values. Do not pool conditions or group strains.')
    packet = get_network_context(store, 'alice', task)

    assert packet['trace']['selection_candidates'] == 1
    assert packet['trace']['model_calls'] == 1
    assert packet['status'] == 'completed_empty'
    assert packet['entries'] == []
