"""Test contract: the selected investigator completes analysis chains on Yarrowia inputs.

How: execute production tools through the real model, then check the saved
finding against each fixture's required terms. This verifies task coverage and
persistence; substring checks do not independently establish scientific validity.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from opal.core_utils import llm_credentials_configured
from opal.background_investigator import TaskScope
from opal.investigation_factory import make_investigator
from opal.knowledge_store import KnowledgeStore
from opal.tool_executors import (
    BACKGROUND_TOOL_DEFS,
    background_finding_normalizer,
    background_tool_instructions,
    build_tool_executors,
)

skip_no_llm = pytest.mark.skipif(
    not llm_credentials_configured(),
    reason="LLM credentials not set; investigator evals require a live LLM.",
)

pytestmark = pytest.mark.eval_core


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR     = str(PROJECT_ROOT / "data")
SCHEMA_DIR   = str(PROJECT_ROOT / "schemas")

PROTEOMICS_FILE = "data/yarrowia/proteomics/PPI_yarrowia_protein_abundance_wAnnotations.csv"
LIPIDOMICS_FILE = "data/yarrowia/lipidomics/Lipidomics_process_csv.csv"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FIXTURES: dict[str, dict] = {
    "P1_single_tool_differential": {
        "scope": TaskScope(
            description=(
                "Run differential abundance on the proteomics dataset "
                f"(file: {PROTEOMICS_FILE}) comparing condition Control vs "
                "condition Oscillation. Report the top differentially abundant "
                "proteins with their p-values and fold changes. Do not chain "
                "any further analysis."
            ),
            consumer="jeff",
            benefit="Identifies which proteins respond to DO oscillation.",
            required_data=[],
            estimated_cost="light",
            source="explicit",
        ),
        "expected": {
            "finding_substrings": ["Oscillation", "Control"],
        },
    },

    "P2_pipe_chain_diff_to_enrichment": {
        "scope": TaskScope(
            description=(
                "Find which Gene Ontology terms are enriched among proteins "
                "significantly upregulated under Oscillation at 24h vs Control. "
                "Use the proteomics dataset annotations.\n"
                f"  proteomics file: {PROTEOMICS_FILE}\n"
                "Step 1: differential abundance to get the significant proteins. "
                "Step 2: Gene Ontology enrichment over those proteins, using the same "
                "file as the annotation source and the goName column."
            ),
            consumer="jeff",
            benefit="Pinpoints functional categories most affected by DO stress.",
            required_data=[],
            estimated_cost="moderate",
            source="explicit",
        ),
        "expected": {
            "finding_substrings": ["Gene Ontology", "Oscillation"],
        },
    },

    "P3_filter_then_enrichment": {
        "scope": TaskScope(
            description=(
                "Among proteins differentially regulated under Oscillation vs "
                "Control in the proteomics dataset, identify ONLY those whose "
                "annotations (the goName column in the differential output) "
                "contain the words 'oxidative', 'redox', or 'ROS' "
                "(case-insensitive). Then run Gene Ontology enrichment on JUST that "
                "filtered subset to see which functional categories are "
                "enriched among the redox-related responders.\n"
                f"  file: {PROTEOMICS_FILE}\n"
                "The filter step is critical: do NOT run enrichment over all "
                "differential hits. Pass only the redox-annotated subset."
            ),
            consumer="jeff",
            benefit="Tests whether redox-tagged proteins drive a coherent functional response under DO stress.",
            required_data=[],
            estimated_cost="heavy",
            source="explicit",
        ),
        "expected": {
            # Outcome signal: the finding must mention the filter criterion
            # (redox / oxidative / ROS) AND the enrichment step it fed.
            # Both terms appearing in one finding is the proxy for "filter
            # then enrich" — without the filter, there is no reason for the
            # redox vocabulary to surface in an enrichment-result finding.
            "finding_substrings": ["redox", "enrich"],
        },
    },
}

FIXTURE_CASES = [
    pytest.param(
        "P1_single_tool_differential",
        marks=pytest.mark.extended,
        id="P1_single_tool_differential",
    ),
    pytest.param(
        "P2_pipe_chain_diff_to_enrichment",
        marks=pytest.mark.regression,
        id="P2_pipe_chain_diff_to_enrichment",
    ),
    pytest.param(
        "P3_filter_then_enrichment",
        marks=pytest.mark.extended,
        id="P3_filter_then_enrichment",
    ),
]


# ---------------------------------------------------------------------------
# Eval harness — outcome-only grading
# ---------------------------------------------------------------------------

def _grade(fixture_name: str, expected: dict, finding: str) -> None:
    """Grade whether the persisted finding names every expected result signal.

    We do not grade tool selection — the agent may legitimately use
    run_python to do the same analysis when the dataset already carries
    pre-computed columns, and that path produces the same outcome.
    """
    finding_blob = finding.lower()
    for substr in expected.get("finding_substrings", []):
        assert substr.lower() in finding_blob, (
            f"{fixture_name}: finding content missing substring {substr!r}.\n"
            f"  finding (truncated): {finding_blob[:400]}"
        )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@skip_no_llm
@pytest.mark.parametrize("fixture_name", FIXTURE_CASES)
def test_investigator(fixture_name, tmp_path):
    """For one of the three fixtures (single-condition differential, pipe
    chain, filter-then-enrichment), build a fresh KnowledgeStore +
    production tool executors, drive the selected investigator with the fixture's
    TaskScope, then grade the persisted finding. The test fails
    when no store_write happened (no finding persisted) or when the
    finding text is missing any substring the fixture declares —
    outcome-only grading, irrespective of which tools the agent used.
    """
    fixture = FIXTURES[fixture_name]
    scope = fixture["scope"]

    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    executors = build_tool_executors(store, data_dir=DATA_DIR, schema_dir=SCHEMA_DIR)

    investigator = make_investigator(
        tool_executors=executors,
        tool_definitions=BACKGROUND_TOOL_DEFS,
        knowledge_store=store,
        workspace_instructions=background_tool_instructions(),
        finding_content_normalizer=background_finding_normalizer(),
    )
    entry_id = investigator.investigate(
        scope,
        max_iterations=15,
        verbose=True,
        reasoning_effort="high",
    )

    assert entry_id is not None, (
        f"{fixture_name}: investigator did not persist a finding."
    )
    finding = store.get_entry(entry_id)
    _grade(fixture_name, fixture["expected"], finding.content)
