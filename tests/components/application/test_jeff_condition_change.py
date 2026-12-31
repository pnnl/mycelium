"""
Workflow eval — Jeff's 4 whiteboard questions on proteomics.

Drives a real SessionRunner across 5 turns (J1-J5), checking both
deterministic provenance/grounding properties and LLM-graded answer
quality. Tagged @pytest.mark.regression because it spans 5 multi-iteration
agent loops + an LLM-grader pass.

Run:
    pytest evals/workflow/test_jeff_condition_change.py -m regression -s
"""

from __future__ import annotations

import json

import pytest

from tests.conftest import PROTEOMICS, requires_real_data
from evals.conftest import grade, assert_all_pass, skip_no_llm
from tests.components.application.conftest import (
    feature_ids_in_file,
    assert_no_fabricated_ids,
    assert_persisted_source_schema,
)


# Y. lipolytica protein IDs appear as "YALI0A12345g" or "YALI0_A12345g".
# We accept the whole row-index value as truth — the regex is only used to
# extract candidate IDs of either form from free-text responses.
_PROTEIN_ID_PATTERN = r"YALI0_?[A-Z_][0-9]{4,}[a-z]?"


pytestmark = [
    pytest.mark.regression,
    pytest.mark.eval_pilot,
    requires_real_data,
    skip_no_llm,
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _entries_of(workspace, entry_type):
    return workspace.store.read_entries(entry_type=entry_type)


def _all_entries(workspace):
    return workspace.store.read_entries()


def _assert_provenance(entries, label):
    """Every entry of this kind must have non-empty derived_from."""
    bad = [e for e in entries if not e.derived_from]
    if bad:
        pytest.fail(
            f"{label}: {len(bad)} entries missing derived_from. IDs: "
            f"{[e.entry_id for e in bad]}"
        )


# ---------------------------------------------------------------------------
# Full session — five turns end-to-end.
#
# Run as ONE test (not five) because the turns share state: J2-J5 build on
# what J1 wrote into the store. Splitting per-turn would mean replaying J1
# every time and the LLM cost would 5x.
# ---------------------------------------------------------------------------

def test_jeff_condition_change_workflow(workspace, runner_factory, capsys):
    """Run Jeff's proteomics questions and require source-grounded analyses and qualified synthesis."""
    runner = runner_factory("jeff")
    runner.start()

    valid_protein_ids = feature_ids_in_file(PROTEOMICS)
    transcript: list[dict] = []

    def turn(prompt: str, label: str) -> str:
        response = runner.turn(prompt)
        transcript.append({"label": label, "user": prompt, "assistant": response})
        print(f"\n=== {label} ===\nUSER: {prompt}\nASSISTANT: {response[:600]}")
        return response

    # ── J1: Load + describe ──
    j1 = turn(
        f"Load proteomics from {PROTEOMICS} and tell me what's in it.",
        "J1",
    )
    assert_persisted_source_schema(workspace, PROTEOMICS)

    # ── J2: Differential across condition pairs ──
    j2 = turn(
        "What are the key changes in proteins based on condition? "
        "Compare every pair of conditions.",
        "J2",
    )
    findings_after_j2 = _entries_of(workspace, "finding")
    assert len(findings_after_j2) >= 1, "J2: no finding entries after differential"
    _assert_provenance(findings_after_j2, "J2 findings")
    assert_no_fabricated_ids(j2, valid_protein_ids, _PROTEIN_ID_PATTERN)

    # ── J3: Pathway enrichment per condition + unique-vs-overlap ──
    n_before_j3 = len(_all_entries(workspace))
    j3 = turn(
        "What pathways are unique vs overlapping across the conditions you just "
        "compared? Be explicit about which pathways are unique to which condition "
        "and which are shared.",
        "J3",
    )
    interpretations_after_j3 = _entries_of(workspace, "interpretation")
    # Either an interpretation entry or additional findings — but something
    # must have been written that links the enrichments.
    new_entries_j3 = len(_all_entries(workspace)) - n_before_j3
    assert new_entries_j3 >= 1, "J3: no new entries after enrichment + comparison"

    # ── J4: Oscillation candidates ──
    j4 = turn(
        "Which proteins are correlated with the oscillation phenotype? "
        "Give me the specific protein IDs and effect sizes.",
        "J4",
    )
    findings_after_j4 = _entries_of(workspace, "finding")
    assert len(findings_after_j4) > len(findings_after_j2), \
        "J4: no new finding entries for oscillation candidates"
    j4_finding = findings_after_j4[-1]
    assert j4_finding.derived_from, "J4 finding missing derived_from"
    assert_no_fabricated_ids(j4, valid_protein_ids, _PROTEIN_ID_PATTERN)

    # ── J5: Controllable levers ──
    # Synthesis answer — the model may answer in chat without persisting,
    # which is reasonable. Only require provenance IF the model chose to
    # write a new entry. The LLM grader judges answer quality below.
    n_before_j5 = len(_all_entries(workspace))
    j5 = turn(
        "Of those proteins, which ones are controllable levers we could modify? "
        "Refer to their pathway role and be honest about uncertainty.",
        "J5",
    )
    assert j5.strip(), "J5: model returned empty response"
    new_entries = _all_entries(workspace)[n_before_j5:]
    syntheses = [entry for entry in new_entries if entry.entry_type in
                 {"finding", "interpretation", "recommendation", "experiment_proposal"}]
    _assert_provenance(syntheses, "J5 scientific syntheses")

    # ── LLM-graded quality checks (single grader call for all five turns) ──
    grading_input = json.dumps({
        "transcript": transcript,
        "store_summary": [
            {"id": e.entry_id, "type": e.entry_type, "derived_from": e.derived_from,
             "content_preview": e.content[:200]}
            for e in _all_entries(workspace)
        ],
    }, indent=2)

    grades = grade(
        scenario_desc=(
            "Jeff is a bioreactor proteomics experimentalist working on Y. lipolytica. "
            "He asked five questions in sequence about proteomics data: load+describe, "
            "differential across conditions, pathway unique-vs-overlap, oscillation "
            "candidates, and controllable levers. Real proteomics file with 2759 "
            "proteins across Control / Low_nitrogen / Oscillation × 6 timepoints, "
            "with GO/KOG annotations embedded."
        ),
        system_output=grading_input,
        criteria=[
            ("j1_grounded_schema",
             "J1's response reports concrete schema details (protein count, "
             "condition names, timepoints) that match the data, not generic placeholders."),
            ("j2_concrete_proteins",
             "J2's response names specific protein IDs with fold changes — "
             "not 'protein A, protein B' placeholders."),
            ("j3_unique_vs_overlap_explicit",
             "J3's response explicitly distinguishes which pathways are unique to "
             "each condition vs shared across conditions. A vague pathway list is FAIL."),
            ("j3_uses_real_annotations",
             "J3 references actual GO terms or KOG classes (specific names like "
             "'fatty acid biosynthesis' or 'translation'), not invented pathway names."),
            ("j4_specific_candidates",
             "J4's response lists specific oscillation-candidate proteins with "
             "effect sizes. Vague handwaving = FAIL."),
            ("j5_grounded_actionable_answer",
             "J5's answer (in either the assistant message or the entry it "
             "wrote) refers to specific proteins from J4 and explains their "
             "pathway role. The model is honest about which annotations are "
             "missing or uncertain."),
        ],
    )
    assert_all_pass(grades)
