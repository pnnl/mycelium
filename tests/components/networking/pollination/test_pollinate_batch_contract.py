"""Test contract: one Pollinate task converts a knowledge batch into material thread updates.

How: exercise the new core with real Knowledge Store entries and a deterministic
structured-completion boundary, then verify evidence filtering, semantic versioning,
project progress, and atomic persistence. Out of scope: real-model judgment quality.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from opal import core_utils
from opal.optimization.impact_discovery import checked_candidate, comparison_schema
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking import pollinate as pollinate_module
from opal.networking import pollinate_batch as batch_module
from opal.networking.inbox import InboxStore
from opal.networking.pollinate_batch import (
    MAX_EVIDENCE_ITEMS,
    BatchPollinateContext,
    ObjectiveProgress,
    ProjectObjective,
    ThreadState,
    build_evidence_batch,
    load_batch_state,
    material_version,
    publish_thread_updates,
    run_batch_pollination,
)
from opal.networking.pollinate_batch_runtime import dispatch_batch_task
from opal.networking.pollinate_delivery_work import drain_one_delivery, queue_deliveries
from opal.project_config import ProjectConfig
from opal.session_integration import SessionManager


pytestmark = pytest.mark.gate


def test_batch_aliases_are_restored_before_strict_validation(tmp_path) -> None:
    """Let the model use short aliases while publishing only authoritative entry IDs."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    evidence_id = store.write_entry(
        "finding",
        "GND1 abundance supports oxidative PPP compensation after zwf deletion.",
        "erin",
    )
    context = BatchPollinateContext(
        workspace_id="pilot",
        project_description="Rank regulation controlling redox state.",
        objectives=(ProjectObjective("rank-redox", "Rank regulators of NADPH balance"),),
        existing_threads=(),
        prior_progress=(),
    )

    def complete(prompt, schema):
        assert '\"entry_id\": \"E001\"' in prompt
        assert evidence_id not in prompt
        return _material_response("E001")

    result = run_batch_pollination(
        entries=store.read_entries(),
        context=context,
        complete=complete,
    )

    assert result.decisions[0].entry_id == evidence_id
    assert result.material_updates[0].material_evidence_ids == (evidence_id,)
    assert result.objective_progress[0].evidence_entry_ids == (evidence_id,)


def test_unknown_batch_alias_is_rejected(tmp_path) -> None:
    """Fail closed when the model returns an alias that was never assigned."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    store.write_entry("finding", "A contextual redox result.", "erin")
    context = BatchPollinateContext(
        workspace_id="pilot",
        project_description="Rank regulation controlling redox state.",
        objectives=(ProjectObjective("rank-redox", "Rank regulators of NADPH balance"),),
        existing_threads=(),
        prior_progress=(),
    )

    with pytest.raises(ValueError, match="Entry decision is unknown: E999"):
        run_batch_pollination(
            entries=store.read_entries(),
            context=context,
            complete=lambda prompt, schema: _material_response("E999"),
        )


def test_identical_duplicate_entry_decisions_are_collapsed() -> None:
    """An exact repeated model decision is harmless when every evidence item remains covered."""
    decision = {
        "entry_id": "evidence-1",
        "action": "ignore_irrelevant",
        "thread_id": None,
        "new_thread_key": None,
        "reason": "It does not advance the configured objective.",
    }

    validated = batch_module._validate_decisions(
        [decision, dict(decision)],
        {"evidence-1"},
        {},
    )

    assert len(validated) == 1
    assert validated[0].entry_id == "evidence-1"


PRIOR_THREAD = ThreadState(
    thread_id="thread-rank-redox",
    title="Redox control after zwf deletion",
    synthesis="PPP compensation is the leading explanation.",
    open_question="Does GND1 restore NADPH balance?",
    material_evidence_ids=("prior-evidence",),
    objective_ids=("rank-redox",),
    version="v1",
    updated_at="2026-08-24T00:00:00+00:00",
)


@pytest.mark.parametrize(
    ("section", "omitted"),
    [
        ("thread_updates", "new_thread_key"),
        ("thread_updates", "thread_id"),
        ("entry_decisions", "new_thread_key"),
        ("entry_decisions", "thread_id"),
    ],
)
def test_response_schema_accepts_an_omitted_thread_target(section, omitted) -> None:
    """A reply that leaves a thread target out, rather than sending it as JSON null,
    satisfies the response schema in either section.

    The first case is the shape recorded in the reference runs, where a model
    revising an existing thread omitted new_thread_key and the whole synthesis was
    discarded; the other three are the same widening by symmetry and were never
    seen. The test passes when the validator does not raise, and it runs the
    schema through the validator complete_structured uses, because that call is
    the only place the schema is enforced: run_batch_pollination receives an
    already-parsed dict and never looks at it.
    """
    response = _existing_thread_response("E001")
    item = dict(response[section][0])
    item.pop(omitted)
    response[section] = [item]

    core_utils._validate_against_schema(response, batch_module._BATCH_SCHEMA, path="$")


@pytest.mark.parametrize("fields", [{}, {"discovery": None}], ids=["omitted", "null"])
def test_complete_batch_can_explicitly_report_no_discovery(fields):
    """Either form of absence passes structured validation and leaves the material update without a candidate."""
    response = _existing_thread_response("E001")
    update = response["thread_updates"][0]
    update.update(fields)
    schema = comparison_schema(batch_module._BATCH_SCHEMA, {"E001"})

    core_utils._validate_against_schema(response, schema, path="$")

    assert checked_candidate(update.get("discovery"), update["material_evidence_ids"], {}, {}, [], None) is None


@pytest.mark.parametrize("invalid", [{}, False, "", [], {"expectation": "E001"}])
def test_malformed_discovery_still_fails_the_complete_batch(invalid):
    """An invalid candidate in a nonempty response must still fail at the discovery field."""
    response = _existing_thread_response("E001")
    response["thread_updates"][0]["discovery"] = invalid
    schema = comparison_schema(batch_module._BATCH_SCHEMA, {"E001"})

    with pytest.raises(ValueError, match=r"thread_updates\[0\]\.discovery"):
        core_utils._validate_against_schema(response, schema, path="$")


def test_update_omitting_the_unused_thread_key_lands_on_the_same_thread(tmp_path) -> None:
    """Omitting the unused new_thread_key and sending it as JSON null must produce
    the same update on the same existing thread, since the parser reads both
    targets with .get and normalizes blanks and absence alike.
    """
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    evidence_id = store.write_entry(
        "finding", "NADPH falls 35 percent in the same zwf glucose condition.", "lummy",
    )
    context = BatchPollinateContext(
        workspace_id="pilot",
        project_description="Rank regulation controlling redox state.",
        objectives=(ProjectObjective("rank-redox", "Rank regulators of NADPH balance"),),
        existing_threads=(PRIOR_THREAD,),
        prior_progress=(),
    )

    with_null = run_batch_pollination(
        entries=store.read_entries(),
        context=context,
        complete=lambda prompt, schema: _existing_thread_response("E001"),
    )
    without_key = run_batch_pollination(
        entries=store.read_entries(),
        context=context,
        complete=lambda prompt, schema: _without_unused_thread_key(_existing_thread_response("E001")),
    )

    assert without_key.material_updates[0].thread_id == PRIOR_THREAD.thread_id
    assert without_key.material_updates[0].material_evidence_ids == (evidence_id,)
    assert _undated(without_key.material_updates) == _undated(with_null.material_updates)
    assert without_key.decisions == with_null.decisions


def test_update_naming_no_thread_target_is_rejected(tmp_path) -> None:
    """A thread update that names neither an existing thread nor a new key fails.

    The schema no longer rejects it for a missing key, so this contract now rests
    entirely on the validator.
    """
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    store.write_entry("finding", "NADPH falls 35 percent after zwf deletion.", "lummy")
    context = BatchPollinateContext(
        workspace_id="pilot",
        project_description="Rank regulation controlling redox state.",
        objectives=(ProjectObjective("rank-redox", "Rank regulators of NADPH balance"),),
        existing_threads=(PRIOR_THREAD,),
        prior_progress=(),
    )
    targetless = _without_unused_thread_key(_existing_thread_response("E001"))
    del targetless["thread_updates"][0]["thread_id"]

    with pytest.raises(ValueError, match="exactly one existing thread_id or new_thread_key"):
        run_batch_pollination(
            entries=store.read_entries(),
            context=context,
            complete=lambda prompt, schema: targetless,
        )


def test_material_decision_naming_no_thread_target_is_rejected() -> None:
    """An entry decision claiming a material update while naming neither an
    existing thread nor a new key fails, in the validator rather than the schema.
    """
    with pytest.raises(ValueError, match="requires exactly one thread target"):
        batch_module._validate_decisions(
            [{
                "entry_id": "evidence-1",
                "action": "material_update",
                "reason": "It advances the configured objective.",
            }],
            {"evidence-1"},
            {},
        )


def _undated(updates: tuple) -> tuple:
    """Updates with created_at fixed, so two runs differ only where the reply did."""
    return tuple(replace(update, created_at="") for update in updates)


def _existing_thread_response(evidence_id: str) -> dict:
    """One material update revising PRIOR_THREAD, with both thread targets present."""
    return {
        "entry_decisions": [
            {
                "entry_id": evidence_id,
                "action": "material_update",
                "thread_id": PRIOR_THREAD.thread_id,
                "new_thread_key": None,
                "reason": "The redox phenotype revises the thread.",
            }
        ],
        "thread_updates": [
            {
                "thread_id": PRIOR_THREAD.thread_id,
                "new_thread_key": None,
                "title": "Redox control after zwf deletion",
                "synthesis": "GND1 rises while NADPH falls after zwf deletion.",
                "open_question": "Does GND1 partially compensate for the NADPH loss?",
                "change_type": "support",
                "update_summary": "NADPH now supports the compensation thread.",
                "material_evidence_ids": [evidence_id],
                "objective_ids": ["rank-redox"],
                "novelty": 0.8,
                "scientific_importance": 0.9,
                "actionability": 0.8,
                "remaining_gap": "Perturb GND1 and measure NADPH recovery.",
            }
        ],
        "objective_progress": [
            {
                "objective_id": "rank-redox",
                "status": "active",
                "summary": "Proteomic and NADPH evidence now constrain the mechanism.",
                "unresolved_gaps": ["Perturb GND1."],
                "evidence_entry_ids": [evidence_id],
            }
        ],
    }


def _without_unused_thread_key(response: dict) -> dict:
    """Return a copy of the response with the update's null new_thread_key left out."""
    update = dict(response["thread_updates"][0])
    update.pop("new_thread_key")
    return {**response, "thread_updates": [update]}


def _material_response(evidence_id: str) -> dict:
    return {
        "entry_decisions": [
            {
                "entry_id": evidence_id,
                "action": "material_update",
                "thread_id": None,
                "new_thread_key": "gnd1-ppp-compensation",
                "reason": "The result advances the configured objective.",
            }
        ],
        "thread_updates": [
            {
                "thread_id": None,
                "new_thread_key": "gnd1-ppp-compensation",
                "title": "PPP compensation after zwf deletion",
                "synthesis": "GND1 abundance supports compensatory oxidative PPP activity.",
                "open_question": "Does GND1 restore NADPH balance?",
                "change_type": "new_connection",
                "update_summary": "Proteomics supports a compensatory PPP mechanism.",
                "material_evidence_ids": [evidence_id],
                "objective_ids": ["rank-redox"],
                "novelty": 0.8,
                "scientific_importance": 0.8,
                "actionability": 0.7,
                "remaining_gap": "Measure NADPH after perturbing GND1.",
            }
        ],
        "objective_progress": [
            {
                "objective_id": "rank-redox",
                "status": "active",
                "summary": "PPP compensation has proteomic support.",
                "unresolved_gaps": ["Test causality."],
                "evidence_entry_ids": [evidence_id],
            }
        ],
    }


def test_conflicting_duplicate_entry_decisions_are_rejected() -> None:
    """Two dispositions for one evidence item still fail before any thread is published."""
    first = {
        "entry_id": "evidence-1",
        "action": "ignore_irrelevant",
        "thread_id": None,
        "new_thread_key": None,
        "reason": "It does not advance the configured objective.",
    }
    second = {
        **first,
        "action": "material_update",
        "new_thread_key": "conflicting-thread",
        "reason": "It changes the configured objective.",
    }

    with pytest.raises(ValueError, match="duplicated with conflicting content"):
        batch_module._validate_decisions(
            [first, second],
            {"evidence-1"},
            {},
        )


REFERENCE_DISTROS = (
    Path(__file__).resolve().parents[4]
    / "evals/capabilities/fixtures/public_reference_workspace/distros"
)


def test_real_project_shape_normalizes_objectives_and_current_goals():
    """Read a full project config without losing its two objectives or a user's targets.
    The synthetic reference_pathways distro declares these two objectives in this order
    and gives the experimentalist this current goal and cell-culture expertise."""
    config = ProjectConfig(str(REFERENCE_DISTROS / "reference_pathways"))

    assert [(objective["id"], objective["outcome"]) for objective in config.project_objectives] == [
        ("explain-response", "Explain which measured features respond to the treatment."),
        ("separate-mechanisms", "Separate direct responses from downstream effects."),
    ]
    experimentalist = config.pollinate_user_profiles["experimentalist"]
    assert experimentalist["current_goals"] == ["Choose the next validation experiment"]
    assert "cell culture" in experimentalist["expertise"][0]


def test_profiles_expose_distinct_roles_and_routing_goals():
    """Load three specialized profiles with distinct role-aware routing targets.
    The reference_pathways distro has an analyst, an experimentalist, and a
    modeler, and each keeps the one current goal declared for them."""
    config = ProjectConfig(str(REFERENCE_DISTROS / "reference_pathways"))
    profiles = config.pollinate_user_profiles

    assert "computational analyst" in profiles["analyst"]["role"]
    assert "bench experimentalist" in profiles["experimentalist"]["role"]
    assert "metabolic modeler" in profiles["modeler"]["role"]
    assert {user_id: profile["current_goals"] for user_id, profile in profiles.items()} == {
        "analyst": ["Quantify the treatment response"],
        "experimentalist": ["Choose the next validation experiment"],
        "modeler": ["Frame responses in pathway terms"],
    }


def test_auto_captured_numbers_require_a_semantic_summary(tmp_path):
    """Exclude parameter-only captures, even one marked eligible, while admitting one carrying a conclusion."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    opaque_id = store.write_entry(
        "observation",
        "Auto-captured differential_abundance: file_path=data.csv, condition_a=A, condition_b=B",
        "jeff",
        metadata={"auto_captured": True, "result_preview": '[{"log2fc": 2.1}]'},
    )
    marked_opaque_id = store.write_entry(
        "observation",
        "Auto-captured differential_abundance: file_path=data.csv, condition_a=A, condition_b=C",
        "jeff",
        metadata={"auto_captured": True, "pollinate_eligible": True},
    )
    semantic_id = store.write_entry(
        "observation",
        "Auto-captured differential_abundance: file_path=data.csv, condition_a=A, condition_b=B",
        "jeff",
        metadata={
            "auto_captured": True,
            "summary_text": "A versus B produced 18 significant proteins; GND1 had the largest increase (log2FC 2.1).",
            "pollinate_eligible": True,
        },
    )

    batch = build_evidence_batch(store.read_entries())

    assert [item.entry_id for item in batch] == [semantic_id]
    assert {opaque_id, marked_opaque_id}.isdisjoint(item.entry_id for item in batch)


def test_short_human_scientific_entries_are_admitted(tmp_path):
    """Admit concise human findings and questions instead of treating length as meaning."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    finding_id = store.write_entry("finding", "GND1 up 2.1x; PPP rerouted.", "erin")
    question_id = store.write_entry("open_question", "Why does citrate rise in zwf?", "lummy")

    batch = build_evidence_batch(store.read_entries())

    assert {item.entry_id for item in batch} == {finding_id, question_id}


def test_material_version_tracks_an_accepted_delta_not_raw_membership():
    """Keep a thread version stable when only non-material membership changes."""
    thread = ThreadState(
        thread_id="thread-redox",
        title="Redox control",
        synthesis="PPP compensation is the leading explanation.",
        open_question="Does GND1 compensate for zwf deletion?",
        material_evidence_ids=("e1", "e2"),
        objective_ids=("rank-redox",),
        version="v1",
        updated_at="2026-08-24T00:00:00+00:00",
    )
    with_non_material_member = replace(thread, observed_entry_ids=("e1", "e2", "noise"))

    assert material_version(thread) == material_version(with_non_material_member)


def test_material_version_changes_when_the_remaining_scientific_gap_changes():
    """Treat a changed next unresolved gap as a material thread-state change."""
    thread = ThreadState(
        thread_id="thread-redox",
        title="Redox control",
        synthesis="PPP compensation is the leading explanation.",
        open_question="Does GND1 compensate for zwf deletion?",
        material_evidence_ids=("e1",),
        objective_ids=("rank-redox",),
        version="v1",
        updated_at="2026-08-24T00:00:00+00:00",
        remaining_gap="Measure NADPH.",
    )

    changed_gap = replace(thread, remaining_gap="Perturb GND1 and measure NADPH.")

    assert material_version(thread) != material_version(changed_gap)


def test_evidence_batch_fails_closed_instead_of_silently_dropping_entries(tmp_path):
    """Reject an oversized locked batch so its cursor cannot skip unprocessed evidence."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    for index in range(MAX_EVIDENCE_ITEMS + 1):
        store.write_entry(
            "finding",
            f"Contextual scientific finding {index} changes the active mechanism.",
            "erin",
        )

    with pytest.raises(ValueError, match="Split the task before synthesis"):
        build_evidence_batch(store.read_entries())


def test_batch_pollination_persists_only_material_updates(tmp_path):
    """Process two entries together and publish only the accepted scientific change."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    support_id = store.write_entry(
        "finding",
        "GND1 abundance rises in zwf deletion on glucose, consistent with PPP compensation.",
        "erin",
    )
    redundant_id = store.write_entry(
        "observation",
        "The same GND1 abundance value was copied into the review table.",
        "jeff",
    )
    context = BatchPollinateContext(
        workspace_id="pilot",
        project_description="Rank regulation controlling redox state.",
        objectives=(ProjectObjective("rank-redox", "Rank regulators of NADPH balance", "high"),),
        existing_threads=(),
        prior_progress=(),
    )
    seen_prompts = []

    def complete(prompt, schema):
        seen_prompts.append(prompt)
        return {
            "entry_decisions": [
                {
                    "entry_id": support_id,
                    "action": "material_update",
                    "thread_id": None,
                    "new_thread_key": "gnd1-ppp-compensation",
                    "reason": "Introduces a mechanistic cross-layer claim.",
                },
                {
                    "entry_id": redundant_id,
                    "action": "ignore_redundant",
                    "thread_id": None,
                    "new_thread_key": None,
                    "reason": "Restates an existing number without a new claim.",
                },
            ],
            "thread_updates": [
                {
                    "thread_id": None,
                    "new_thread_key": "gnd1-ppp-compensation",
                    "title": "PPP compensation after zwf deletion",
                    "synthesis": "GND1 abundance supports compensatory oxidative PPP activity after zwf deletion.",
                    "open_question": "Does increased GND1 restore NADPH balance after zwf deletion?",
                    "change_type": "new_connection",
                    "update_summary": "Erin's proteomics result links GND1 abundance to a compensatory PPP mechanism.",
                    "material_evidence_ids": [support_id],
                    "objective_ids": ["rank-redox"],
                    "novelty": 0.9,
                    "scientific_importance": 0.8,
                    "actionability": 0.7,
                    "remaining_gap": "Compare GND1 abundance with NADPH measurements.",
                }
            ],
            "objective_progress": [
                {
                    "objective_id": "rank-redox",
                    "status": "active",
                    "summary": "A PPP compensation mechanism now has proteomic support.",
                    "unresolved_gaps": ["Test association with NADPH measurements."],
                    "evidence_entry_ids": [support_id],
                }
            ],
        }

    result = run_batch_pollination(
        entries=store.read_entries(),
        context=context,
        complete=complete,
        store=store,
        workspace_root=tmp_path,
    )

    assert len(seen_prompts) == 1
    assert result.processed_entry_ids == (support_id, redundant_id)
    assert len(result.material_updates) == 1
    assert result.material_updates[0].material_evidence_ids == (support_id,)
    published = store.read_entries(entry_type="thread")
    assert len(published) == 1
    assert published[0].derived_from == [support_id]
    assert redundant_id not in published[0].derived_from

    state_path = tmp_path / "pollinate" / "batch_state.json"
    stale_sidecar = json.loads(state_path.read_text())
    stale_sidecar["threads"] = []
    stale_sidecar["objective_progress"] = []
    stale_sidecar["saved_at"] = "2000-01-01T00:00:00+00:00"
    state_path.write_text(json.dumps(stale_sidecar))
    rebuilt = load_batch_state(tmp_path, store)
    assert rebuilt["threads"] == result.thread_states
    assert rebuilt["objective_progress"] == result.objective_progress

    state_path.unlink()
    rebuilt_without_sidecar = load_batch_state(tmp_path, store)
    assert rebuilt_without_sidecar["threads"] == result.thread_states
    assert rebuilt_without_sidecar["objective_progress"] == result.objective_progress


def test_prior_progress_preserves_nonmaterial_evidence_citations_across_batches(tmp_path):
    """Accept carried progress citations even when they were not material thread evidence."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    material_id = store.write_entry(
        "finding", "GND1 rises after zwf deletion and changes the redox mechanism.", "erin",
    )
    contextual_id = store.write_entry(
        "observation", "The reviewed table confirms the zwf comparison used glucose.", "jeff",
    )
    objective = ProjectObjective("redox", "Rank redox regulators", "high")
    first_context = BatchPollinateContext("pilot", "Resolve redox control.", (objective,), (), ())

    def first_complete(prompt, schema):
        return {
            "entry_decisions": [
                {"entry_id": material_id, "action": "material_update", "thread_id": None,
                 "new_thread_key": "gnd1-redox", "reason": "Changes the mechanism."},
                {"entry_id": contextual_id, "action": "attach_non_material", "thread_id": None,
                 "new_thread_key": "gnd1-redox", "reason": "Preserves comparison context."},
            ],
            "thread_updates": [{
                "thread_id": None, "new_thread_key": "gnd1-redox",
                "title": "GND1 redox compensation",
                "synthesis": "GND1 abundance supports compensation after zwf deletion.",
                "open_question": "Does GND1 restore NADPH?", "change_type": "new_connection",
                "update_summary": "GND1 now supports a compensatory mechanism.",
                "material_evidence_ids": [material_id], "objective_ids": ["redox"],
                "novelty": 0.9, "scientific_importance": 0.9, "actionability": 0.8,
                "remaining_gap": "Measure NADPH after perturbing GND1.",
            }],
            "objective_progress": [{
                "objective_id": "redox", "status": "active",
                "summary": "The mechanism has support in the confirmed comparison.",
                "unresolved_gaps": ["Measure NADPH."],
                "evidence_entry_ids": [material_id, contextual_id],
            }],
        }

    first = run_batch_pollination(
        entries=store.read_entries(), context=first_context, complete=first_complete,
    )
    followup_id = store.write_entry(
        "finding", "NADPH falls 35 percent in the same zwf glucose condition.", "lummy",
    )
    thread = first.thread_states[0]
    second_context = BatchPollinateContext(
        "pilot", "Resolve redox control.", (objective,), (thread,), first.objective_progress,
    )

    def second_complete(prompt, schema):
        return {
            "entry_decisions": [{
                "entry_id": followup_id, "action": "material_update",
                "thread_id": thread.thread_id, "new_thread_key": None,
                "reason": "Adds the redox phenotype.",
            }],
            "thread_updates": [{
                "thread_id": thread.thread_id, "new_thread_key": None,
                "title": "GND1 redox compensation",
                "synthesis": "GND1 rises while NADPH falls after zwf deletion.",
                "open_question": "Does GND1 partially compensate for the NADPH loss?",
                "change_type": "support", "update_summary": "NADPH now supports the GND1 thread.",
                "material_evidence_ids": [followup_id], "objective_ids": ["redox"],
                "novelty": 0.8, "scientific_importance": 0.9, "actionability": 0.8,
                "remaining_gap": "Perturb GND1 and measure NADPH recovery.",
            }],
            "objective_progress": [{
                "objective_id": "redox", "status": "active",
                "summary": "Proteomic and NADPH evidence now constrain the mechanism.",
                "unresolved_gaps": ["Perturb GND1."],
                "evidence_entry_ids": [material_id, contextual_id, followup_id],
            }],
        }

    second = run_batch_pollination(
        entries=[store.get_entry(followup_id)], context=second_context, complete=second_complete,
    )

    assert second.objective_progress[0].evidence_entry_ids == (
        material_id, contextual_id, followup_id,
    )


def test_prior_observed_evidence_can_enter_progress_on_an_incremental_batch(tmp_path):
    """Accept related evidence shown in prior thread state when later progress cites it."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    prior_material_id = store.write_entry(
        "finding", "GND1 changes the active redox mechanism.", "erin",
    )
    prior_observed_id = store.write_entry(
        "observation", "The reviewed comparison used glucose.", "jeff",
    )
    followup_id = store.write_entry(
        "finding", "NADPH falls 35 percent after zwf deletion.", "lummy",
    )
    thread = ThreadState(
        thread_id="thread-redox",
        title="GND1 redox compensation",
        synthesis="GND1 supports a compensatory redox mechanism.",
        open_question="Does GND1 restore NADPH?",
        material_evidence_ids=(prior_material_id,),
        objective_ids=("redox",),
        version="v1",
        updated_at="2026-08-27T00:00:00+00:00",
        observed_entry_ids=(prior_material_id, prior_observed_id),
    )
    prior_progress = ObjectiveProgress(
        objective_id="redox",
        status="active",
        summary="GND1 has initial support.",
        unresolved_gaps=("Measure NADPH.",),
        evidence_entry_ids=(prior_material_id,),
    )
    context = BatchPollinateContext(
        "pilot",
        "Resolve redox control.",
        (ProjectObjective("redox", "Rank redox regulators", "high"),),
        (thread,),
        (prior_progress,),
    )

    def complete(prompt, schema):
        prior_aliases = {
            entry_id: f"P{index:03d}"
            for index, entry_id in enumerate(
                sorted((prior_material_id, prior_observed_id)),
                start=1,
            )
        }
        assert prior_material_id not in prompt
        assert prior_observed_id not in prompt
        assert prior_aliases[prior_observed_id] in prompt
        response = _single_thread_response(
            entry_id="E001",
            thread_id=thread.thread_id,
            new_thread_key=None,
            synthesis="GND1 rises while NADPH falls after zwf deletion.",
            evidence_ids=["E001"],
        )
        response["objective_progress"][0]["evidence_entry_ids"] = [
            prior_aliases[prior_material_id],
            prior_aliases[prior_observed_id],
            "E001",
        ]
        return response

    result = run_batch_pollination(
        entries=[store.get_entry(followup_id)],
        context=context,
        complete=complete,
    )

    assert result.objective_progress[0].evidence_entry_ids == (
        prior_material_id,
        prior_observed_id,
        followup_id,
    )


def test_unknown_progress_evidence_error_lists_only_a_bounded_preview(tmp_path):
    """Name up to eight rejected IDs and report how many additional IDs were omitted."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    evidence_id = store.write_entry(
        "finding", "GND1 changes the active redox mechanism.", "erin",
    )
    context = BatchPollinateContext(
        "pilot",
        "Resolve redox control.",
        (ProjectObjective("rank-redox", "Rank redox regulators", "high"),),
        (),
        (),
    )
    unknown_ids = [f"unknown-{index:02d}" for index in range(10)]

    def complete(prompt, schema):
        response = _material_response("E001")
        response["objective_progress"][0]["evidence_entry_ids"] = unknown_ids
        return response

    with pytest.raises(ValueError) as raised:
        run_batch_pollination(
            entries=[store.get_entry(evidence_id)],
            context=context,
            complete=complete,
        )

    message = str(raised.value)
    assert "unknown-00" in message
    assert "unknown-07" in message
    assert "unknown-08" not in message
    assert "(+2 more)" in message


def test_store_rebuild_prevents_duplicate_after_publish_before_sidecar_save(tmp_path):
    """Recover a published thread after a crash: publishing the same update again returns the saved version,
    and a later pass may treat the replayed evidence as redundant. One thread version remains."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    evidence_id = store.write_entry(
        "finding", "GND1 rises after zwf deletion and changes the redox mechanism.", "erin",
    )
    objective = ProjectObjective("redox", "Rank redox regulators", "high")
    initial_context = BatchPollinateContext(
        "pilot", "Resolve redox control.", (objective,), (), (),
    )
    initial = run_batch_pollination(
        entries=store.read_entries(),
        context=initial_context,
        complete=lambda prompt, schema: _single_thread_response(
            entry_id=evidence_id,
            new_thread_key="gnd1-redox-crash",
            synthesis="GND1 abundance changes the active redox mechanism.",
            evidence_ids=[evidence_id],
        ),
    )

    published = publish_thread_updates(
        store, initial.material_updates, initial.thread_states, initial.objective_progress,
    )
    republished = publish_thread_updates(
        store, initial.material_updates, initial.thread_states, initial.objective_progress,
    )
    assert not (tmp_path / "pollinate" / "batch_state.json").exists()
    rebuilt = load_batch_state(tmp_path, store)
    thread = rebuilt["threads"][0]

    def replay_complete(prompt, schema):
        return {
            "entry_decisions": [{
                "entry_id": evidence_id, "action": "ignore_redundant",
                "thread_id": thread.thread_id, "new_thread_key": None,
                "reason": "This exact evidence is already represented.",
            }],
            "thread_updates": [],
            "objective_progress": [{
                "objective_id": "redox", "status": "active",
                "summary": "GND1 remains an active redox mechanism.",
                "unresolved_gaps": ["Perturb GND1 and measure NADPH."],
                "evidence_entry_ids": [evidence_id],
            }],
        }

    replay = run_batch_pollination(
        entries=[store.get_entry(evidence_id)],
        context=BatchPollinateContext(
            "pilot", "Resolve redox control.", (objective,),
            rebuilt["threads"], rebuilt["objective_progress"],
        ),
        complete=replay_complete,
    )
    publish_thread_updates(
        store, replay.material_updates, replay.thread_states, replay.objective_progress,
    )

    assert republished == published
    assert replay.material_updates == ()
    assert len(store.read_entries(entry_type="thread")) == 1


def test_cumulative_pending_review_evidence_blocks_a_later_clean_thread_update(tmp_path):
    """Keep a thread undeliverable while any cumulative material evidence needs review: each batch's routing,
    queued after its dispatch as the worker queues it, completes in the delivery drain without a routing call and
    prepares nothing for scott."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    pending_id = store.write_entry(
        "finding",
        "An unreviewed contrast reports a 2.1-fold GND1 increase after zwf deletion.",
        "erin",
        metadata={"pending_review": True},
    )
    inbox = InboxStore(tmp_path, tmp_path / "sessions")
    profiles = {"scott": {"current_goals": ["Resolve the zwf redox mechanism."]}}
    stages = []

    def first_complete(prompt, schema, stage):
        stages.append(stage)
        if stage != "thread_batch_synthesis":
            raise AssertionError("Pending-review evidence reached recipient routing.")
        return _single_thread_response(
            entry_id=pending_id,
            new_thread_key="gnd1-redox-review",
            synthesis="An unreviewed contrast suggests GND1 rises after zwf deletion.",
            evidence_ids=[pending_id],
        )

    first_dispatch = dispatch_batch_task(
        store=store,
        workspace_root=tmp_path,
        workspace_id="pilot",
        project_description="Resolve redox control.",
        objectives=[{"id": "redox", "outcome": "Rank redox regulators"}],
        candidate_ids=[pending_id],
        scan_cursor=store.get_entry(pending_id).timestamp,
        complete=first_complete,
    )
    queue_deliveries(store, first_dispatch["organization_entry_id"], sorted(profiles))
    first_routing = drain_one_delivery(store, workspace_id="pilot", recipient_profiles=profiles,
                                       inbox_store=inbox, complete=first_complete)
    thread_id = load_batch_state(tmp_path, store)["threads"][0].thread_id
    clean_id = store.write_entry(
        "finding",
        "A reviewed NADPH assay independently shows a 35 percent decrease in the same zwf condition.",
        "lummy",
    )

    def second_complete(prompt, schema, stage):
        stages.append(stage)
        if stage != "thread_batch_synthesis":
            raise AssertionError("Cumulative pending-review evidence reached recipient routing.")
        return _single_thread_response(
            entry_id=clean_id,
            thread_id=thread_id,
            synthesis=(
                "The reviewed NADPH decrease is consistent with the still-unreviewed "
                "GND1 increase after zwf deletion."
            ),
            evidence_ids=[clean_id],
        )

    second_dispatch = dispatch_batch_task(
        store=store,
        workspace_root=tmp_path,
        workspace_id="pilot",
        project_description="Resolve redox control.",
        objectives=[{"id": "redox", "outcome": "Rank redox regulators"}],
        candidate_ids=[clean_id],
        scan_cursor=store.get_entry(clean_id).timestamp,
        complete=second_complete,
    )
    queue_deliveries(store, second_dispatch["organization_entry_id"], sorted(profiles))
    second_routing = drain_one_delivery(store, workspace_id="pilot", recipient_profiles=profiles,
                                        inbox_store=inbox, complete=second_complete)

    assert stages == ["thread_batch_synthesis", "thread_batch_synthesis"]
    assert first_routing["delivery_status"] == second_routing["delivery_status"] == "completed"
    assert first_routing["recipient_messages_prepared"] == 0
    assert second_routing["recipient_messages_prepared"] == 0
    assert inbox.unread("scott") == ()


def test_stale_locked_candidate_is_counted_without_failing_the_remaining_batch(
    tmp_path,
    monkeypatch,
):
    """Drain a locked batch after one candidate becomes stale without opening its circuit. The synthesis reads
    the current candidate's wording and none of the stale one's."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    stale_id = store.write_entry(
        "finding", "A provisional redox result will be superseded before dispatch.", "erin",
    )
    current_id = store.write_entry(
        "finding", "A reviewed NADPH decrease changes the active zwf mechanism.", "lummy",
    )
    acknowledgement = pollinate_module.run_pollinate_impl(
        store, tmp_path, triggered_by="test",
    )
    task = store.get_entry(acknowledgement["task_entry_id"])
    store.flag_stale(stale_id, "superseded before Pollinate dispatch", current_id)

    def complete(stage, prompt, *, schema, reasoning_effort):
        pollinate_module._ACTIVE_CALL_BUDGET.get().consume(stage)
        assert stale_id not in prompt and "provisional redox result" not in prompt
        assert "A reviewed NADPH decrease changes the active zwf mechanism." in prompt
        return _single_thread_response(
            entry_id=current_id,
            new_thread_key="reviewed-nadph-drop",
            synthesis="Reviewed NADPH evidence changes the active zwf mechanism.",
            evidence_ids=[current_id],
        )

    monkeypatch.setattr(pollinate_module, "_complete_pollinate_structured", complete)
    result = pollinate_module.dispatch_pollinate_task(
        store=store,
        workspace_root=tmp_path,
        workspace_id="pilot",
        project_description="Resolve redox control.",
        project_objectives=[{"id": "redox", "outcome": "Rank redox regulators"}],
        task_entry=task,
    )

    assert result["processed_candidates"] == 2
    assert result["semantic_candidates"] == 1
    assert result["ignored_nonsemantic_candidates"] == 1
    assert pollinate_module._load_pollinate_state(tmp_path).get("circuit", {}).get("open") is not True


def test_recommendations_are_queued_as_pollinate_evidence(tmp_path):
    """Admit an actionable recommendation to the single Pollinate evidence contract: the queued task names it."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    recommendation_id = store.write_entry(
        "recommendation", "Compare GND1 abundance with NADPH before selecting the next perturbation.", "erin",
    )

    result = pollinate_module.run_pollinate_impl(store, tmp_path, triggered_by="test")

    assert result["queued"] is True
    task = json.loads(store.get_entry(result["task_entry_id"]).content)
    assert task["candidate_entry_ids"] == [recommendation_id]


def _single_thread_response(
    *,
    entry_id: str,
    synthesis: str,
    evidence_ids: list[str],
    thread_id: str | None = None,
    new_thread_key: str | None = None,
) -> dict:
    return {
        "entry_decisions": [{
            "entry_id": entry_id,
            "action": "material_update",
            "thread_id": thread_id,
            "new_thread_key": new_thread_key,
            "reason": "The evidence changes the active redox mechanism.",
        }],
        "thread_updates": [{
            "thread_id": thread_id,
            "new_thread_key": new_thread_key,
            "title": "GND1 redox mechanism",
            "synthesis": synthesis,
            "open_question": "Does GND1 causally restore NADPH after zwf deletion?",
            "change_type": "new_connection" if new_thread_key else "support",
            "update_summary": synthesis,
            "material_evidence_ids": evidence_ids,
            "objective_ids": ["redox"],
            "novelty": 0.9,
            "scientific_importance": 0.9,
            "actionability": 0.8,
            "remaining_gap": "Perturb GND1 and measure NADPH.",
        }],
        "objective_progress": [{
            "objective_id": "redox",
            "status": "active",
            "summary": "GND1 and NADPH evidence constrain the redox mechanism.",
            "unresolved_gaps": ["Perturb GND1 and measure NADPH."],
            "evidence_entry_ids": evidence_ids,
        }],
    }


def test_batch_input_order_does_not_change_prompt_or_thread_identity(tmp_path):
    """Sort evidence canonically so one locked batch is independent of file order. An answer that cites only
    the alias E001 gets the same prompt and publishes the same thread and version from either order."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    first = store.write_entry("finding", "Citrate rises specifically in the zwf strain.", "erin")
    second = store.write_entry("finding", "NADPH falls specifically in the zwf strain.", "lummy")
    entries = store.read_entries()

    context = BatchPollinateContext(
        "pilot", "Resolve redox control.", (ProjectObjective("redox", "Rank redox regulators"),), (), (),
    )
    response = _single_thread_response(
        entry_id="E001", new_thread_key="zwf-redox", synthesis="The zwf strain changes redox state.",
        evidence_ids=["E001"],
    )
    response["entry_decisions"].append({
        "entry_id": "E002", "action": "ignore_irrelevant", "thread_id": None, "new_thread_key": None,
        "reason": "It does not change the thread.",
    })
    prompts = []

    def complete(prompt, schema):
        prompts.append(prompt)
        return response

    forward = build_evidence_batch(entries)
    reverse = build_evidence_batch(list(reversed(entries)))
    forward_thread, = run_batch_pollination(entries=entries, context=context, complete=complete).material_updates
    reverse_thread, = run_batch_pollination(
        entries=list(reversed(entries)), context=context, complete=complete,
    ).material_updates

    assert forward == reverse
    assert {item.entry_id for item in forward} == {first, second}
    assert prompts[0] == prompts[1]
    assert forward_thread.thread_id == reverse_thread.thread_id
    assert forward_thread.material_version == reverse_thread.material_version


def test_opt_in_dispatcher_synthesizes_the_locked_batch_in_one_call(tmp_path, monkeypatch):
    """Keep queue and circuit infrastructure while replacing N singleton calls with one batch."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    first = store.write_entry(
        "finding", "Citrate rises in zwf deletion and accompanies lower NADPH.", "erin",
    )
    second = store.write_entry(
        "finding", "GND1 abundance rises in the same zwf condition.", "lummy",
    )
    acknowledgement = pollinate_module.run_pollinate_impl(
        store, tmp_path, triggered_by="test",
    )
    task = store.get_entry(acknowledgement["task_entry_id"])
    calls = []

    def complete(stage, prompt, *, schema, reasoning_effort):
        pollinate_module._ACTIVE_CALL_BUDGET.get().consume(stage)
        calls.append((stage, prompt))
        assert first not in prompt and second not in prompt
        assert '\"entry_id\": \"E001\"' in prompt
        assert '\"entry_id\": \"E002\"' in prompt
        return {
            "entry_decisions": [
                {"entry_id": first, "action": "material_update", "thread_id": None,
                 "new_thread_key": "zwf-redox", "reason": "Links phenotype to redox."},
                {"entry_id": second, "action": "material_update", "thread_id": None,
                 "new_thread_key": "zwf-redox", "reason": "Adds enzyme evidence."},
            ],
            "thread_updates": [{
                "thread_id": None, "new_thread_key": "zwf-redox",
                "title": "zwf redox compensation",
                "synthesis": "Citrate, NADPH, and GND1 jointly support PPP compensation.",
                "open_question": "Does GND1 restore NADPH production?",
                "change_type": "new_connection",
                "update_summary": "Erin and Lummy connected citrate/NADPH changes to GND1 compensation.",
                "material_evidence_ids": [first, second],
                "objective_ids": ["redox"],
                "novelty": 0.9, "scientific_importance": 0.9, "actionability": 0.8,
                "remaining_gap": "Test GND1 against NADPH measurements.",
            }],
            "objective_progress": [{
                "objective_id": "redox", "status": "active",
                "summary": "PPP compensation has multi-user evidence.",
                "unresolved_gaps": ["Test GND1 against NADPH."],
                "evidence_entry_ids": [first, second],
            }],
        }

    monkeypatch.setattr(pollinate_module, "_complete_pollinate_structured", complete)

    result = pollinate_module.dispatch_pollinate_task(
        store=store,
        workspace_root=tmp_path,
        workspace_id="pilot",
        project_description="Explain redox control.",
        project_objectives=[{"id": "redox", "outcome": "Rank redox regulators"}],
        task_entry=task,
    )

    assert [stage for stage, _ in calls] == ["thread_batch_synthesis"]
    assert result["processed_candidates"] == 2
    assert result["material_thread_updates"] == 1
    assert result["llm_calls_used"] == 1
    assert len(store.read_entries(entry_type="thread")) == 1


def test_nine_material_threads_publish_and_route_without_opening_the_circuit(
    tmp_path,
    monkeypatch,
):
    """Publish a productive nine-thread batch in one call without opening the circuit, then, with its routing
    queued as the worker queues it, route it in one delivery call that enqueues one message for scott. The store
    holds each mechanism's own thread and evidence, and scott's message names the version of the thread chosen."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    evidence_ids = [
        store.write_entry(
            "finding",
            f"Mechanism {index} materially changes a distinct active project decision.",
            f"author-{index}",
        )
        for index in range(9)
    ]
    acknowledgement = pollinate_module.run_pollinate_impl(
        store, tmp_path, triggered_by="test",
    )
    task = store.get_entry(acknowledgement["task_entry_id"])
    thread_ids = [
        "thread_" + hashlib.sha256(
            f"pollinate-batch-v1:pilot:mechanism-{index}".encode()
        ).hexdigest()[:16]
        for index in range(9)
    ]

    def complete(stage, prompt, *, schema, reasoning_effort):
        pollinate_module._ACTIVE_CALL_BUDGET.get().consume(stage)
        if stage == "thread_batch_synthesis":
            return {
                "entry_decisions": [
                    {"entry_id": entry_id, "action": "material_update", "thread_id": None,
                     "new_thread_key": f"mechanism-{index}", "reason": "Changes a decision."}
                    for index, entry_id in enumerate(evidence_ids)
                ],
                "thread_updates": [
                    {
                        "thread_id": None, "new_thread_key": f"mechanism-{index}",
                        "title": f"Mechanism {index}",
                        "synthesis": f"Mechanism {index} changes the active project decision.",
                        "open_question": f"Should mechanism {index} be tested next?",
                        "change_type": "new_connection",
                        "update_summary": f"The team identified mechanism {index}.",
                        "material_evidence_ids": [entry_id], "objective_ids": ["redox"],
                        "novelty": 1.0 - index * 0.02,
                        "scientific_importance": 1.0 - index * 0.02,
                        "actionability": 0.9,
                        "remaining_gap": f"Test mechanism {index}.",
                    }
                    for index, entry_id in enumerate(evidence_ids)
                ],
                "objective_progress": [{
                    "objective_id": "redox", "status": "active",
                    "summary": "Nine distinct mechanisms now constrain the project decision.",
                    "unresolved_gaps": ["Select the highest-value perturbation."],
                    "evidence_entry_ids": evidence_ids,
                }],
            }
        assert all(re.search(rf'"thread_id"\s*:\s*"{thread_id}"', prompt) for thread_id in thread_ids)
        return {"decisions": [{
            "recipient_user_id": "scott", "action": "enqueue",
            "thread_id": thread_ids[0], "utility": 0.95,
            "target_advanced": "Select the highest-value redox mechanism.",
            "reason": "The top-ranked mechanism best advances Scott's decision.",
            "message": "The team identified the leading redox mechanism. Test it next.",
            "evidence_entry_ids": [evidence_ids[0]],
            "alternative_thread_ids": thread_ids[1:3],
            "alternative_summary": "Also consider mechanisms 1 and 2.",
        }]}

    monkeypatch.setattr(pollinate_module, "_complete_pollinate_structured", complete)
    inbox = InboxStore(tmp_path, tmp_path / "sessions")

    result = pollinate_module.dispatch_pollinate_task(
        store=store,
        workspace_root=tmp_path,
        workspace_id="pilot",
        project_description="Explain redox control.",
        project_objectives=[{"id": "redox", "outcome": "Rank redox regulators"}],
        task_entry=task,
    )
    queue_deliveries(store, result["organization_entry_id"], ["scott"])

    routing = _drain_delivery(store, inbox, {
        "scott": {"current_goals": ["Select the highest-value redox mechanism."]},
    })
    threads = store.read_entries(entry_type="thread")
    entry_id_by_thread = {entry.metadata["thread_id"]: entry.entry_id for entry in threads}
    delivered = inbox.prepared_items("scott")

    assert result["material_thread_updates"] == 9
    assert result["thread_updates_persisted"] == 9
    assert sorted((entry.metadata["thread_id"], entry.content, entry.derived_from) for entry in threads) == sorted(
        (thread_ids[index], f"The team identified mechanism {index}.", [evidence_ids[index]]) for index in range(9)
    )
    assert result["llm_calls_used"] == 1
    assert routing["recipient_decisions_enqueued"] == 1
    assert [(item.source_entry_id, item.message, item.evidence_entry_ids) for item in delivered] == [
        (entry_id_by_thread[thread_ids[0]], "The team identified the leading redox mechanism. Test it next.",
         (evidence_ids[0],)),
    ]
    assert pollinate_module.pollinate_circuit_status(tmp_path)["open"] is False


def test_batch_dispatch_routes_to_current_goal_and_session_fetches_without_inference(
    tmp_path,
    monkeypatch,
):
    """Run synthesis at Pollinate time and, with routing queued as the worker queues it, routing in the delivery
    drain, then surface the whole prepared message at session start without opening a model client and record
    exactly that delivery as shown."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    evidence_id = store.write_entry(
        "finding",
        "GND1 abundance rises after zwf deletion, supporting compensatory PPP activity.",
        "erin",
    )
    acknowledgement = pollinate_module.run_pollinate_impl(
        store, tmp_path, triggered_by="test",
    )
    task = store.get_entry(acknowledgement["task_entry_id"])
    stages = []

    def complete(stage, prompt, *, schema, reasoning_effort):
        pollinate_module._ACTIVE_CALL_BUDGET.get().consume(stage)
        stages.append(stage)
        if stage == "thread_batch_synthesis":
            return {
                "entry_decisions": [{
                    "entry_id": evidence_id, "action": "material_update",
                    "thread_id": None, "new_thread_key": "gnd1-redox",
                    "reason": "Introduces a supported regulatory mechanism.",
                }],
                "thread_updates": [{
                    "thread_id": None, "new_thread_key": "gnd1-redox",
                    "title": "GND1 redox compensation",
                    "synthesis": "GND1 abundance supports compensatory PPP activity.",
                    "open_question": "Does GND1 restore NADPH after zwf deletion?",
                    "change_type": "new_connection",
                    "update_summary": "Erin linked GND1 abundance to PPP redox compensation.",
                    "material_evidence_ids": [evidence_id], "objective_ids": ["redox"],
                    "novelty": 0.9, "scientific_importance": 0.9, "actionability": 0.8,
                    "remaining_gap": "Compare GND1 with NADPH measurements.",
                }],
                "objective_progress": [{
                    "objective_id": "redox", "status": "active",
                    "summary": "A compensatory PPP mechanism now has proteomic support.",
                    "unresolved_gaps": ["Compare with NADPH."],
                    "evidence_entry_ids": [evidence_id],
                }],
            }
        assert "Relate deletion phenotypes to redox control" in prompt
        thread_id = "thread_" + hashlib.sha256(
            b"pollinate-batch-v1:pilot:gnd1-redox"
        ).hexdigest()[:16]
        return {"decisions": [{
            "thread_id": thread_id,
            "recipient_user_id": "scott",
            "action": "enqueue",
            "utility": 0.92,
            "target_advanced": "Relate deletion phenotypes to redox control.",
            "reason": "Erin's evidence advances Scott's active mechanism target.",
            "message": "Erin linked GND1 abundance to PPP compensation. Compare it with the NADPH measurements next.",
            "evidence_entry_ids": [evidence_id],
            "alternative_thread_ids": [],
            "alternative_summary": "",
        }]}

    monkeypatch.setattr(pollinate_module, "_complete_pollinate_structured", complete)
    inbox = InboxStore(tmp_path, tmp_path / "sessions")

    result = pollinate_module.dispatch_pollinate_task(
        store=store,
        workspace_root=tmp_path,
        workspace_id="pilot",
        project_description="Explain redox control.",
        project_objectives=[{"id": "redox", "outcome": "Rank redox regulators"}],
        task_entry=task,
    )
    queue_deliveries(store, result["organization_entry_id"], ["scott"])
    dispatch_stages = list(stages)
    routing = _drain_delivery(store, inbox, {
        "scott": {
            "role": "experimentalist",
            "current_goals": ["Relate deletion phenotypes to redox control."],
        }
    })
    startup_model_calls = []

    def refuse_client():
        startup_model_calls.append("client requested")
        raise AssertionError("Session startup requested a model client.")

    monkeypatch.setattr(core_utils, "_get_client", refuse_client)
    prepared, = inbox.prepared_items("scott")
    greeting = SessionManager(
        store, {}, [], tmp_path / "sessions", workspace_root=tmp_path,
    ).start_session("scott")

    assert dispatch_stages == ["thread_batch_synthesis"]
    assert stages == ["thread_batch_synthesis", "recipient_message_policy"]
    assert result["llm_calls_used"] == 1
    assert routing["recipient_decisions_enqueued"] == 1
    assert startup_model_calls == []
    assert "Erin linked GND1 abundance to PPP compensation. Compare it with the NADPH measurements next." in greeting
    assert inbox.surfaced_delivery_ids("scott") == {prepared.delivery_id}
    assert inbox.unread("scott") == ()


def _drain_delivery(store, inbox, profiles) -> dict:
    """Run one queued delivery task as the worker's delivery drain does, under its own call budget of one."""
    with pollinate_module._pollinate_call_budget(1):
        return drain_one_delivery(store, workspace_id="pilot", recipient_profiles=profiles, inbox_store=inbox,
                                  complete=lambda prompt, schema, stage: pollinate_module._complete_pollinate_structured(
                                      stage, prompt, schema=schema, reasoning_effort="high"))
