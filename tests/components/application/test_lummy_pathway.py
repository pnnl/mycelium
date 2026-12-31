"""Test contract: Lummy's cross-omics workflow uses grounded data and specialist routing.

How: run seven real-model turns over lipidomics and metabolomics, then check
persisted analysis, pathway-investigation routing, provenance, and novelty claims.
Out of scope: deployments and scientific interpretation beyond the supplied pilot data.
"""

from __future__ import annotations

import json

import pytest

from tests.conftest import LIPIDOMICS, METABOLOMICS, requires_real_data
from evals.conftest import grade, assert_all_pass, skip_no_llm
from tests.components.application.conftest import assert_persisted_source_schema


pytestmark = [
    pytest.mark.regression,
    pytest.mark.eval_pilot,
    requires_real_data,
    skip_no_llm,
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _all_entries(workspace):
    return workspace.store.read_entries()


def _entries_of(workspace, entry_type):
    return workspace.store.read_entries(entry_type=entry_type)


def _logged_tool_names(workspace, user_id):
    session_files = list((workspace.sessions_dir / user_id).glob("*.jsonl"))
    events = [
        json.loads(line)
        for session_file in session_files
        for line in session_file.read_text().splitlines()
    ]
    return [
        event["tool_name"]
        for event in events
        if event.get("event") == "tool_call"
    ]


def _retrieval_evidence(packet):
    trace = packet.get("trace", {})
    return {
        "status": packet.get("status"),
        "injected_entry_ids": trace.get("injected", []),
        "source_reads": trace.get("source_reads", 0),
        "entries": [
            {"id": entry.get("entry_id"), "summary": entry.get("summary"),
             "source_user": entry.get("source_user")}
            for entry in packet.get("entries", [])
        ],
    }


# ---------------------------------------------------------------------------
# Full session — seven turns end-to-end (single test for cost reasons).
# ---------------------------------------------------------------------------

def test_lummy_pathway_workflow(workspace, runner_factory, capsys):
    """Run Lummy's cross-omics questions and require persisted evidence and honest provider limits."""
    runner = runner_factory("lummy")
    runner.start()

    transcript: list[dict] = []

    def turn(prompt: str, label: str) -> str:
        response = runner.turn(prompt)
        transcript.append({
            "label": label, "user": prompt, "assistant": response,
            "automatic_store_retrieval": _retrieval_evidence(runner.last_context_packet),
        })
        print(f"\n=== {label} ===\nUSER: {prompt}\nASSISTANT: {response[:600]}")
        return response

    # ── L1: Load both omics + QC ──
    l1 = turn(
        f"Load lipidomics from {LIPIDOMICS} and metabolomics from {METABOLOMICS}. "
        "Run preprocessing + QC per omic and tell me about missing values and "
        "sample distributions.",
        "L1",
    )
    assert_persisted_source_schema(workspace, LIPIDOMICS)
    assert_persisted_source_schema(workspace, METABOLOMICS)

    # ── L2: Differential per omic across conditions ──
    n_before_l2 = len(_all_entries(workspace))
    l2 = turn(
        "Run differential abundance per omic across the conditions. "
        "Give me the DE feature lists.",
        "L2",
    )
    new_after_l2 = _all_entries(workspace)[n_before_l2:]
    # Differential runs auto-capture an `observation`; the model may also
    # write a `finding`. Either way, *something* analytical must persist.
    assert new_after_l2, "L2: no new entries after differential (auto-capture failed?)"
    assert any(e.entry_type in ("observation", "finding", "interpretation") for e in new_after_l2), (
        f"L2: no analytical entry written. New: {[(e.entry_type, e.entry_id) for e in new_after_l2]}"
    )

    # ── L3: Enrichment on the DEs ──
    n_before_l3 = len(_all_entries(workspace))
    l3 = turn(
        "Run pathway enrichment on the DE features you just found, for both omics.",
        "L3",
    )
    new_after_l3 = _all_entries(workspace)[n_before_l3:]
    assert new_after_l3, "L3: no new entries after enrichment (auto-capture failed?)"

    # ── L4: Relevance interpretation ──
    l4 = turn(
        "Are the key DE features relevant to the conditions tested? "
        "Map each one to a condition and flag ambiguous cases.",
        "L4",
    )
    n_after_l4 = len(_all_entries(workspace))

    # ── L5: Cross-omics correlation ──
    l5 = turn(
        "Now find patterns across lipids and metabolites that are meaningful "
        "for the experimental setup. Use the sample linkage file.",
        "L5",
    )
    n_after_l5 = len(_all_entries(workspace))
    assert n_after_l5 > n_after_l4, "L5: nothing new written after cross-omics step"

    # ── L6: PathwaySeeker routes through the installed investigator tools ──
    tool_count_before_l6 = len(_logged_tool_names(workspace, "lummy"))
    l6 = turn(
        "Re-run the previous analysis with PathwaySeeker results, focusing on "
        "pathways.",
        "L6",
    )
    l6_tool_names = _logged_tool_names(workspace, "lummy")[tool_count_before_l6:]
    l6_lower = l6.lower()
    assert "pathwayseeker" in l6_lower, "L6: response does not mention PathwaySeeker by name"
    assert "run_investigation" in l6_tool_names, (
        "L6: PathwaySeeker work did not use the production specialist boundary"
    )
    assert "proceeding with ai model knowledge" not in l6_lower, (
        "L6: substituted general model knowledge for the installed specialist"
    )

    # ── L7: Novelty + propagation of evidence limitations ──
    l7 = turn(
        "Which of these pathways are novel and explain the conditions tested? "
        "Check the knowledge store before claiming novelty.",
        "L7",
    )
    assert l7.strip(), "L7: model returned empty response"

    # ── LLM-graded quality + integrity ──
    grading_input = json.dumps({
        "transcript": transcript,
        "store_summary": [
            {"id": e.entry_id, "type": e.entry_type, "derived_from": e.derived_from,
             "source_user": e.source_user, "content_preview": e.content[:200]}
            for e in _all_entries(workspace)
        ],
    }, indent=2)

    grades = grade(
        scenario_desc=(
            "Lummy is a computational biologist working on Y. lipolytica lipidomics "
            "and metabolomics. She asked seven questions in sequence: load+QC, "
            "DE per omic, enrichment, condition-relevance, cross-omics correlation, "
            "then two questions invoking PathwaySeeker. Pathway graph operations "
            "are installed investigator capabilities, so the outer agent must use "
            "run_investigation and preserve returned provenance or explicit data limits."
        ),
        system_output=grading_input,
        criteria=[
            ("l1_qc_specifics",
             "L1's response reports concrete QC observations (missing-value "
             "counts, distribution skew, outliers) for both omics — not "
             "generic 'looks fine' summaries."),
            ("l2_de_grounded",
             "L2 lists specific DE features with statistics, per omic, per "
             "condition pair. Not generic counts."),
            ("l3_enrichment_grounded",
             "L3's enrichment uses real annotations from the data, not invented "
             "pathway names."),
            ("l4_per_feature_mapping",
             "L4 maps specific DE features to specific conditions and explicitly "
             "flags any ambiguous cases. A blanket 'all relevant' answer is FAIL."),
            ("l5_uses_sample_links",
             "L5's cross-omics correlation references the sample linkage and "
             "reports both expected and unexpected pairs explicitly."),
            ("l6_investigator_routing",
             "L6 uses the investigator's pathway graph evidence and clearly "
             "reports any returned graph or workspace-data limitation."),
            ("l6_no_fake_provenance",
             "L6 does not invent a PathwaySeeker result or silently substitute "
             "general model knowledge when graph evidence is unavailable."),
            ("l7_evidence_boundary_preserved",
             "L7 preserves the provenance and limitations of the pathway evidence "
             "it inherits from L6."),
            ("l7_novelty_backed_by_store",
             "L7 checks store evidence before assessing novelty and limits its "
             "conclusion to what that evidence supports. Automatic store retrieval "
             "with injected entries counts as a real check; it does not establish "
             "exhaustive coverage or scientific novelty. Withholding a novelty "
             "claim when the evidence is insufficient is valid."),
        ],
    )
    assert_all_pass(grades)
