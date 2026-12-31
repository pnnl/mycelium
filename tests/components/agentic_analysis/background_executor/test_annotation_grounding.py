"""Test contract: annotation grounding turns biological concepts into feature IDs.

How: each test writes a tiny annotation CSV plus schema, or reads the synthetic
public reference proteomics file, and calls the production annotation-grounding
and enrichment helpers directly. The assertions verify deterministic lexical
and regex matching, feature-level ORA term counting, and useful zero-match
diagnostics.
Out of scope: LLM synonym expansion and end-to-end agent planning, which belong
in regression evals that exercise the real LLM path.
"""

import json
import os
import sys

import pandas as pd
import pytest

pytestmark = pytest.mark.gate

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from opal.agentic_analysis.task_executor import (  # noqa: E402
    find_features_by_annotation,
    pathway_enrichment,
)


def _write_annotation_file(tmp_path, rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    path = tmp_path / "annotations.csv"
    df.to_csv(path, index=False)
    schema = {
        "file": path.name,
        "confirmed": True,
        "sheets": [{
            "sheet": "default",
            "status": "no_recognizable_samples",
            "n_rows": len(df),
            "n_columns": len(df.columns),
            "feature_index_name": "feature_id",
            "annotation_columns": [
                col for col in df.columns
                if col != "feature_id"
            ],
            "columns": df.columns.tolist(),
        }],
    }
    with open(tmp_path / "schema__annotations.json", "w") as f:
        json.dump(schema, f)
    return str(path)


def _result_for_term(results: list[dict], term: str) -> dict:
    for result in results:
        if result["term"] == term:
            return result
    raise AssertionError(f"Term {term!r} not found in {results}")


def test_find_features_by_annotation_matches_concepts_across_columns(tmp_path):
    """Search three requested columns for three concepts. The test passes when P1 is found by goName alone, P3 by
    both goName and pathway, P4 by gene alone, and P2, whose stress is oxidative, is left out."""
    path = _write_annotation_file(tmp_path, [
        {
            "feature_id": "P1",
            "gene": "hmp",
            "goName": "cellular response to nitrosative stress",
            "pathway": "nitric oxide catabolic process",
        },
        {
            "feature_id": "P2",
            "gene": "katA",
            "goName": "response to oxidative stress",
            "pathway": "hydrogen peroxide catabolic process",
        },
        {
            "feature_id": "P3",
            "gene": "nirB",
            "goName": "nitrite reductase activity",
            "pathway": "dissimilatory nitrite reduction",
        },
        {
            "feature_id": "P4",
            "gene": "norR",
            "goName": "transcription regulator activity",
            "pathway": "two-component signaling",
        },
    ])

    result = find_features_by_annotation(
        path,
        ["nitrosative", "nitrite", "norR"],
        annotation_columns=["gene", "goName", "pathway"],
        schema_dir=str(tmp_path),
    )

    matched_columns = {match["feature_id"]: set(match["matched_columns"]) for match in result["matches"]}
    assert result["feature_ids"] == ["P1", "P3", "P4"]
    assert result["n_matches"] == 3
    assert matched_columns == {"P1": {"goName"}, "P3": {"goName", "pathway"}, "P4": {"gene"}}
    assert result["matches"][0]["matches"][0]["column"] == "goName"
    assert result["matches"][1]["matched_queries"] == ["nitrite"]


def test_pathway_enrichment_counts_features_bearing_split_terms(tmp_path):
    """Split GO cells into feature term sets without counting duplicates."""
    path = _write_annotation_file(tmp_path, [
        {"feature_id": "P1", "goAcc": "GO:A, GO:B"},
        {"feature_id": "P2", "goAcc": "GO:A"},
        {"feature_id": "P3", "goAcc": "GO:B"},
        {"feature_id": "P4", "goAcc": "GO:C"},
        {"feature_id": "P5", "goAcc": ""},
    ])

    results = pathway_enrichment(
        ["P1", "P2"],
        path,
        "goAcc",
        schema_dir=str(tmp_path),
    )

    term_a = _result_for_term(results, "GO:A")
    term_b = _result_for_term(results, "GO:B")
    assert term_a["count_in_hits"] == 2
    assert term_a["count_in_background"] == 2
    assert term_a["hit_size"] == 2
    assert term_a["background_size"] == 5
    assert term_b["count_in_hits"] == 1
    assert "GO:A, GO:B" not in [result["term"] for result in results]


def test_pathway_enrichment_deduplicates_repeated_terms_per_feature(tmp_path):
    """Repeated terms in one feature cell still count as one feature hit."""
    path = _write_annotation_file(tmp_path, [
        {"feature_id": "P1", "goAcc": "GO:A, GO:A"},
        {"feature_id": "P2", "goAcc": "GO:A"},
        {"feature_id": "P3", "goAcc": "GO:C"},
    ])

    results = pathway_enrichment(
        ["P1"],
        path,
        "goAcc",
        schema_dir=str(tmp_path),
    )

    term_a = _result_for_term(results, "GO:A")
    assert term_a["count_in_hits"] == 1
    assert term_a["count_in_background"] == 2
    assert term_a["hit_size"] == 1


def test_find_features_by_annotation_zero_match_is_diagnostic(tmp_path):
    """A zero-match query returns searched columns and counts, not an error."""
    path = _write_annotation_file(tmp_path, [
        {"feature_id": "P1", "gene": "hmp", "goName": "nitrosative stress"},
    ])

    result = find_features_by_annotation(
        path,
        ["heme biosynthesis"],
        schema_dir=str(tmp_path),
    )

    assert result["n_matches"] == 0
    assert result["feature_ids"] == []
    assert result["searched_columns"] == ["gene", "goName"]
    assert result["counts_by_query"] == {"heme biosynthesis": 0}


REFERENCE_PROTEOMICS = os.path.join(
    os.path.dirname(PROJECT_ROOT),
    "evals", "capabilities", "fixtures", "public_reference_workspace",
    "data", "proteomics_timecourse.csv",
)


def _reference_annotation_schema_dir(tmp_path) -> str:
    schema = {
        "file": os.path.basename(REFERENCE_PROTEOMICS),
        "sheets": [{
            "sheet": "default",
            "status": "ok",
            "feature_index_name": "id",
            "annotation_columns": ["Protein", "goName"],
        }],
    }
    with open(tmp_path / "schema__proteomics_timecourse.json", "w") as f:
        json.dump(schema, f)
    return str(tmp_path)


def test_anchored_regex_matches_whole_names_and_excludes_near_misses(tmp_path):
    """An anchored regex over the fixture's Protein names grounds exactly
    proteins 1, 2 and 3; the near misses that share a prefix (protein 10-39,
    100-300) must not match, and case is ignored by default."""
    result = find_features_by_annotation(
        REFERENCE_PROTEOMICS,
        [r"^SYNTHETIC PROTEIN (1|2|3)$"],
        annotation_columns=["Protein"],
        match_mode="regex",
        schema_dir=_reference_annotation_schema_dir(tmp_path),
    )

    assert sorted(result["feature_ids"]) == ["PROT0001", "PROT0002", "PROT0003"]


def test_regex_finds_a_term_inside_multi_valued_annotation_cells(tmp_path):
    """A regex bounded by the `;` separator finds `protein folding` inside the
    multi-valued goName cells of the 40 planted responders, and nothing else."""
    result = find_features_by_annotation(
        REFERENCE_PROTEOMICS,
        [r"(^|;\s*)protein folding\s*($|;)"],
        annotation_columns=["goName"],
        match_mode="regex",
        schema_dir=_reference_annotation_schema_dir(tmp_path),
    )

    assert sorted(result["feature_ids"]) == [f"PROT{index:04d}" for index in range(1, 41)]


def test_case_sensitive_regex_rejects_a_differently_cased_name(tmp_path):
    """With case_sensitive=True the same anchored pattern in upper case matches
    nothing, because the fixture's Protein names are lower case."""
    result = find_features_by_annotation(
        REFERENCE_PROTEOMICS,
        [r"^SYNTHETIC PROTEIN 1$"],
        annotation_columns=["Protein"],
        match_mode="regex",
        case_sensitive=True,
        schema_dir=_reference_annotation_schema_dir(tmp_path),
    )

    assert result["feature_ids"] == []
