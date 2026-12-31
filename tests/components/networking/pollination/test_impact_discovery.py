"""Check the version, access and origin requirements for a candidate discovery.

The tests exercise the deterministic validation and publication contract against
a real store. Model interpretation of scientific evidence is evaluated separately.
"""
from dataclasses import replace

import pytest

from opal.optimization.impact_discovery import checked_candidate, discovery_for, generation_proof, source_basis
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_batch import (ThreadState, ThreadUpdate, material_version, publish_thread_updates)
from opal.networking.signal_stage import _current_sources

pytestmark = pytest.mark.gate


@pytest.fixture
def evidence(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl")
    revision, = store.publish("setup:objective:timing", [
        dict(output_id="revision", entry_type="relationship", content="Check elapsed time",
             metadata=dict(origin="workspace_objective", objective_id="timing"))], source_user="system")
    meta = dict(discovery_topic="elapsed-time", objective_ref={"id": "timing", "revision": revision})
    expectation = store.write_entry("hypothesis", "I expect separate elapsed times per trial.", "owner", metadata=meta)
    finding = store.write_entry("observation", "Only a pooled elapsed time was reported.", "member", metadata=meta)
    return store, expectation, finding


def _candidate(evidence, *, proof=None):
    store, expectation, finding = evidence
    sources = {key: source_basis(store, "workspace", store.get_entry(key)) for key in (expectation, finding)}
    response = dict(expectation="E1", finding="E2", explanation="The pooled summary cannot distinguish individual trials.",
                    limitation="The trial-level effect remains unresolved.")
    return checked_candidate(response, (expectation, finding), sources, {"E1": expectation, "E2": finding},
                             ("timing",), proof)


def _published_example(evidence):
    # This fixture exercises the reader after publication, without certifying an operator run.
    store, expectation, finding = evidence
    candidate = _candidate(evidence, proof=dict(operator_mode="replay", model="us.anthropic.claude-opus-5-5",
                                                generation_sha256="c" * 64))
    state = ThreadState("durations", "Elapsed times", "Trial-level data unresolved", "Check trial times.",
                        (expectation, finding), ("timing",), "", "2026-10-01T00:00:00+00:00")
    state = replace(state, version=material_version(state))
    update = ThreadUpdate("durations", None, state.version, state.title, state.synthesis, state.open_question,
                          "new_thread", candidate["explanation"], state.material_evidence_ids, state.objective_ids,
                          .6, .7, .8, .7, candidate["limitation"], state.updated_at, discovery=candidate)
    entry_id, = publish_thread_updates(store, (update,), (state,), ())
    return entry_id


def test_expectation_version_must_precede_finding_release(evidence):
    """A scientific edit after the finding disqualifies an expectation created beforehand."""
    store, expectation, _ = evidence
    store.update_entry_metadata_fields(expectation, {"statement": "I now expect a pooled measurement."})
    with pytest.raises(ValueError, match="precede release"):
        _candidate(evidence)


@pytest.mark.parametrize("change", ("private", "revoked", "stale", "unrelated", "retrospective"))
def test_ineligible_source_cannot_support_a_mismatch(evidence, change):
    """Only a current, shared, previously stated expectation on the same topic is eligible."""
    store, expectation, finding = evidence
    if change == "private":
        expectation = store.write_entry("hypothesis", "A private expectation", "owner", share_scope="private",
                                        metadata=store.get_entry(expectation).metadata)
    elif change == "stale":
        store.flag_stale(expectation, "Withdrawn", finding)
    elif change == "unrelated":
        store.update_entry_metadata_fields(finding, {"discovery_topic": "other-work"})
    elif change == "retrospective":
        store.update_entry_metadata_fields(expectation, {"expectation_origin": "retrospective"})
    else:
        store.update_entry_metadata_fields(expectation, {"revoked": True})
    with pytest.raises(ValueError, match="ineligible|same topic"):
        _candidate((store, expectation, finding))


def test_unobserved_completion_cannot_publish_a_discovery(evidence):
    """A candidate emitted without a verified inference remains absent even with an otherwise valid pair."""
    class Unobserved:
        def verified_output(self, stage, response):
            return True

    proof = generation_proof(Unobserved(), "thread_batch_synthesis", {"result": "candidate"})
    assert proof is None and _candidate(evidence, proof=proof) is None


def test_correction_retracts_guidance_and_preserves_the_historical_basis(evidence):
    """Marking the finding stale after a corrected measurement withdraws current guidance, while authorized history
    still shows the finding as published. An expectation is the only one of the two sources whose author can reword
    it in place, and history retains its original wording after that."""
    store, expectation, finding = evidence
    version = _published_example(evidence)
    before = discovery_for(store, "workspace", "owner", version)
    store.flag_stale(finding, "Corrected measurement", version)
    history = discovery_for(store, "workspace", "owner", version, current=False)
    assert before["finding"] == history["finding"] and history["needs_reassessment"]
    assert not _current_sources(store, "owner", [version]) and discovery_for(store, "workspace", "owner", version) is None
    store.update_entry_metadata_fields(expectation, {"statement": "I now expect a pooled measurement."})
    history = discovery_for(store, "workspace", "owner", version, current=False)
    assert history["expectation"]["text"] == "I expect separate elapsed times per trial."


def test_revoked_source_and_foreign_workspace_remove_the_entire_candidate(evidence):
    """A revoked material source or foreign workspace with the same IDs cannot resolve historical discovery details."""
    store, expectation, _ = evidence
    version = _published_example(evidence)
    assert discovery_for(store, "foreign", "owner", version, current=False) is None
    store.update_entry_metadata_fields(expectation, {"revoked": True})
    assert discovery_for(store, "workspace", "owner", version, current=False) is None


def test_narrower_replacement_removes_historical_discovery_wording(evidence):
    """The old candidate becomes unavailable if its scientific replacement can only be shown privately."""
    store, _, finding = evidence
    version = _published_example(evidence)
    replacement = store.write_entry("finding", "Revised duration", "member", share_scope="private")
    store.update_entry_metadata_fields(finding, {"replaced_by": replacement})
    store.flag_stale(finding, "Replaced", replacement)
    assert discovery_for(store, "workspace", "owner", version, current=False) is None


def test_decision_step_requires_its_owner_and_both_material_sources(evidence):
    """The owner can receive a decision step on the offered revision when it cites both material records. The step
    fails for another actor, without either one of the two records, or once the decision has changed."""
    from opal.optimization.impact_discovery import check_journal_step, decision_targets
    store, expectation, finding = evidence
    version = _published_example(evidence)
    decision = store.write_entry("decision", "Review the pooled duration", "owner",
                                 metadata={"objective_id": "timing", "decision_state": "active"})
    target, = decision_targets(store, "workspace", version, ["owner"])
    step = dict(actor="owner", thread_entry_id=version, decision_id=decision, record_ids=[expectation, finding],
                decision_ref={"id": decision, "record_token": target["record_token"]})
    check_journal_step(store, "workspace", step)
    with pytest.raises(ValueError, match="obsolete"):
        check_journal_step(store, "workspace", {**step, "actor": "member"})
    for only_source in (expectation, finding):
        with pytest.raises(ValueError, match="both material"):
            check_journal_step(store, "workspace", {**step, "record_ids": [only_source]})
    store.update_entry_metadata_fields(decision, {"decision_version": 2})
    with pytest.raises(ValueError, match="obsolete"):
        check_journal_step(store, "workspace", step)
