"""Test contract: the five scientific analysis primitives in
opal.task_executor — differential_abundance, pca_analysis,
pathway_enrichment, temporal_clustering, cross_omics_correlation — each
returns correct results when called against a synthetic CSV plus a hand-
crafted schema that declares condition / timepoint / replicate per sample.
load_matrix_with_metadata is exercised under each tool to confirm it
reads the schema (not pattern-matched column names) and excludes
annotation columns from the data matrix. The cross-tool contract test at
the bottom asserts that the feature IDs emitted by differential_abundance
round-trip back into pathway_enrichment for the same file — a real bug
in this contract was caught here once and would re-surface silently
without this guard.

How: each fixture builds a small synthetic DataFrame with a known signal
(e.g. ten features upregulated under Oscillation), writes it to tmp_path
as a CSV, and writes a matching schema__<name>.json next to it. Tests
then call the production analysis function with that file path plus
schema_dir=tmp_path.

Out of scope: LLM-driven schema inference itself (covered under
data_ingest/test_schema_semantics.py); multi-sheet resolution (covered
under data_ingest/test_sheet_resolution.py).
"""

import os
import sys
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.gate

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from opal.task_executor import (
    differential_abundance,
    pca_analysis,
    pathway_enrichment,
    temporal_clustering,
    cross_omics_correlation,
    load_matrix_with_metadata,
)


CONDITION_MAP = {"Ctrl": "Control", "Low": "Low_nitrogen", "Osc": "Oscillation"}


def _parse_corpus_col(col: str) -> dict:
    """Parse a PPI_Ylip_<Cond>_<TP>hr_<Rep> name into {name, condition, timepoint, replicate}.
    Used only by test fixtures to build ground-truth schemas."""
    parts = col.split("_")
    return {
        "name": col,
        "condition": CONDITION_MAP[parts[2]],
        "timepoint": parts[3].replace("hr", ""),
        "replicate": parts[4],
    }


def _write_schema(csv_path: str, schema_dir: str, df: pd.DataFrame, annotation_cols: list[str]):
    """Write a hand-crafted schema__<name>.json for a synthetic CSV."""
    sample_cols = [c for c in df.columns if c not in annotation_cols]
    sample_entries = [_parse_corpus_col(c) for c in sample_cols]
    data_matrix = df[sample_cols]
    conditions = sorted({s["condition"] for s in sample_entries})
    timepoints = sorted({s["timepoint"] for s in sample_entries}, key=float)

    sheet = {
        "sheet": "default",
        "status": "ok",
        "n_features": int(df.shape[0]),
        "n_samples": len(sample_cols),
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "conditions": conditions,
        "n_conditions": len(conditions),
        "timepoints": timepoints,
        "n_timepoints": len(timepoints),
        "annotation_columns": annotation_cols,
        "n_annotation_columns": len(annotation_cols),
        "sample_columns": sample_entries,
        "feature_index_name": df.index.name or "(row index)",
        "feature_names_sample": df.index[:5].tolist(),
        "value_range": [
            round(float(data_matrix.min().min()), 4),
            round(float(data_matrix.max().max()), 4),
        ],
        "na_count": int(data_matrix.isna().sum().sum()),
    }
    schema = {
        "file": os.path.basename(csv_path),
        "file_path": os.path.abspath(csv_path),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "file_type": "csv",
        "sheets": [sheet],
        "n_sheets_with_data": 1,
        "total_features": sheet["n_features"],
        "total_samples": sheet["n_samples"],
    }
    schema_path = os.path.join(schema_dir, f"schema__{os.path.splitext(os.path.basename(csv_path))[0]}.json")
    with open(schema_path, "w") as f:
        json.dump(schema, f)


@pytest.fixture
def synthetic_omics(tmp_path):
    """100 features, 3 conditions, 3 timepoints, 3 replicates.
    First 10 features are upregulated in Oscillation by +3 (log2 scale)."""
    np.random.seed(42)
    cols = []
    for cond in ("Ctrl", "Low", "Osc"):
        for tp in ("3", "24", "72"):
            for rep in range(3):
                cols.append(f"PPI_Ylip_{cond}_{tp}hr_{rep:02d}")

    data = np.random.normal(20, 3, (100, len(cols)))
    for i in range(10):
        osc_cols = [j for j, c in enumerate(cols) if "_Osc_" in c]
        data[i, osc_cols] += 3

    df = pd.DataFrame(data, index=[f"Protein_{i:04d}" for i in range(100)], columns=cols)
    df.index.name = "protein_id"
    path = str(tmp_path / "synthetic.csv")
    df.to_csv(path)
    _write_schema(path, str(tmp_path), df, annotation_cols=[])
    return path


@pytest.fixture
def synthetic_annotated(tmp_path):
    """50 features with a string annotation column. First 10 are 'fatty acid biosynthesis'."""
    np.random.seed(42)
    cols = [f"PPI_Ylip_Ctrl_24hr_{i:02d}" for i in range(3)] + \
           [f"PPI_Ylip_Osc_24hr_{i:02d}" for i in range(3)]
    data = np.random.normal(20, 2, (50, len(cols)))

    df = pd.DataFrame(data, index=[f"Protein_{i:04d}" for i in range(50)], columns=cols)
    df.index.name = "protein_id"
    df["goName"] = (["fatty acid biosynthesis"] * 10 + ["TCA cycle"] * 10 +
                    ["nitrogen metabolism"] * 10 + ["lipid transport"] * 10 + ["unknown"] * 10)
    path = str(tmp_path / "annotated.csv")
    df.to_csv(path)
    _write_schema(path, str(tmp_path), df, annotation_cols=["goName"])
    return path


# ── Schema-based loading ──

def test_load_reads_schema(synthetic_omics, tmp_path):
    """load_matrix_with_metadata reads from schema, not pattern matching."""
    data_matrix, sample_meta = load_matrix_with_metadata(synthetic_omics, schema_dir=str(tmp_path))
    assert data_matrix.shape[1] == 27  # 3 cond * 3 tp * 3 rep
    assert "condition" in sample_meta.columns
    assert "name" in sample_meta.columns


def test_load_excludes_annotations(synthetic_annotated, tmp_path):
    """Annotation columns not in data matrix when read via schema."""
    data_matrix, _ = load_matrix_with_metadata(synthetic_annotated, schema_dir=str(tmp_path))
    assert "goName" not in data_matrix.columns
    assert data_matrix.shape[1] == 6


def test_load_missing_schema_raises(tmp_path):
    """FileNotFoundError when no schema file exists."""
    path = str(tmp_path / "no_schema.csv")
    pd.DataFrame({"PPI_Ylip_Ctrl_3hr_01": [1]}).to_csv(path)
    with pytest.raises(FileNotFoundError, match="No schema file"):
        load_matrix_with_metadata(path)


# ── Differential abundance ──

def test_differential_returns_ranked_results(synthetic_omics, tmp_path):
    """Results sorted by p-value, contain required fields."""
    results = differential_abundance(synthetic_omics, "Control", "Oscillation", schema_dir=str(tmp_path))
    assert len(results) > 0
    assert "log2_fold_change" in results[0]
    assert "p_value" in results[0]
    assert "feature" in results[0]
    assert results[0]["p_value"] <= results[-1]["p_value"]


def test_differential_detects_synthetic_signal(synthetic_omics, tmp_path):
    """The 10 synthetically upregulated proteins rank higher than average."""
    results = differential_abundance(synthetic_omics, "Control", "Oscillation", schema_dir=str(tmp_path))
    ranked_features = [r["feature"] for r in results]
    expected = {f"Protein_{i:04d}" for i in range(10)}
    ranks = [ranked_features.index(f) for f in expected if f in ranked_features]
    median_rank = sorted(ranks)[len(ranks) // 2]
    assert median_rank < len(results) // 2, (
        f"Upregulated proteins should rank in top half. Median rank: {median_rank}/{len(results)}"
    )


def test_differential_fold_change_direction(synthetic_omics, tmp_path):
    """At least four planted signals rank in the top ten and every such hit
    has a positive Oscillation-minus-Control fold change.
    """
    results = differential_abundance(synthetic_omics, "Control", "Oscillation", schema_dir=str(tmp_path))
    expected = {f"Protein_{i:04d}" for i in range(10)}
    planted_hits = [result for result in results[:10] if result["feature"] in expected]

    assert len(planted_hits) >= 4
    assert all(result["log2_fold_change"] > 0 for result in planted_hits)


def test_differential_matches_known_means_fold_change_and_welch_p_values(tmp_path):
    """Known equal-spread and unequal-spread groups return their exact means,
    fold changes, and rounded Welch p-values; the unequal case distinguishes
    Welch's test from the equal-variance alternative.
    """
    columns = [
        "PPI_Ylip_Ctrl_24hr_00",
        "PPI_Ylip_Ctrl_24hr_01",
        "PPI_Ylip_Ctrl_24hr_02",
        "PPI_Ylip_Osc_24hr_00",
        "PPI_Ylip_Osc_24hr_01",
        "PPI_Ylip_Osc_24hr_02",
    ]
    frame = pd.DataFrame(
        [
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 10, 20, 30],
            [1, 2, 3, 1, 2, 3],
        ],
        index=["known_shift", "unequal_spread", "unchanged"],
        columns=columns,
    )
    frame.index.name = "feature_id"
    path = str(tmp_path / "known_differential.csv")
    frame.to_csv(path)
    _write_schema(path, str(tmp_path), frame, annotation_cols=[])

    results = differential_abundance(
        path,
        "Control",
        "Oscillation",
        schema_dir=str(tmp_path),
    )
    known_shift = next(result for result in results if result["feature"] == "known_shift")
    unequal_spread = next(
        result for result in results if result["feature"] == "unequal_spread"
    )

    assert known_shift["mean_a"] == 2.0
    assert known_shift["mean_b"] == 5.0
    assert known_shift["log2_fold_change"] == 3.0
    assert known_shift["p_value"] == 0.021312
    assert unequal_spread["mean_a"] == 2.0
    assert unequal_spread["mean_b"] == 20.0
    assert unequal_spread["log2_fold_change"] == 18.0
    assert unequal_spread["p_value"] == 0.087875


def test_differential_invalid_condition_raises(synthetic_omics, tmp_path):
    """Call differential_abundance with one valid condition and one that
    does not exist in the schema. The sheet resolver must raise before any
    analysis runs, and the error message must include the conditions the
    sheet actually carries so the calling agent can correct the typo.
    """
    with pytest.raises(ValueError, match="Nonexistent") as exc:
        differential_abundance(synthetic_omics, "Control", "Nonexistent", schema_dir=str(tmp_path))
    # Error must include the actually-available conditions so the caller
    # can correct the typo.
    msg = str(exc.value)
    assert "Control" in msg and "Oscillation" in msg


# ── PCA ──

def test_pca_sample_count(synthetic_omics, tmp_path):
    """All samples present in PCA output."""
    result = pca_analysis(synthetic_omics, schema_dir=str(tmp_path))
    assert result["n_samples"] == 27
    assert len(result["samples"]) == 27


def test_pca_variance_explained(synthetic_omics, tmp_path):
    """Explained variance between 0 and 1."""
    result = pca_analysis(synthetic_omics, schema_dir=str(tmp_path))
    assert len(result["explained_variance_ratio"]) == 2
    assert 0 < result["total_variance_explained"] < 1


def test_pca_coordinates_and_metadata(synthetic_omics, tmp_path):
    """Each sample has PC coordinates and condition label."""
    result = pca_analysis(synthetic_omics, schema_dir=str(tmp_path))
    for s in result["samples"]:
        assert "PC1" in s and s["PC1"] is not None
        assert "PC2" in s and s["PC2"] is not None
        assert "condition" in s


def test_pca_separates_two_known_identical_groups(tmp_path):
    """Two identical Control samples and two identical Oscillation samples
    produce one-dimensional separation of 2√3 with all variance on PC1.
    """
    columns = [
        "PPI_Ylip_Ctrl_24hr_00",
        "PPI_Ylip_Ctrl_24hr_01",
        "PPI_Ylip_Osc_24hr_00",
        "PPI_Ylip_Osc_24hr_01",
    ]
    frame = pd.DataFrame(
        [[0, 0, 10, 10], [0, 0, 20, 20], [0, 0, 30, 30]],
        index=["feature_1", "feature_2", "feature_3"],
        columns=columns,
    )
    frame.index.name = "feature_id"
    path = str(tmp_path / "known_pca.csv")
    frame.to_csv(path)
    _write_schema(path, str(tmp_path), frame, annotation_cols=[])

    result = pca_analysis(path, schema_dir=str(tmp_path))
    control_pc1 = [
        sample["PC1"] for sample in result["samples"]
        if sample["condition"] == "Control"
    ]
    oscillation_pc1 = [
        sample["PC1"] for sample in result["samples"]
        if sample["condition"] == "Oscillation"
    ]

    assert result["explained_variance_ratio"] == [1.0, 0.0]
    assert control_pc1[0] == control_pc1[1]
    assert oscillation_pc1[0] == oscillation_pc1[1]
    assert abs(control_pc1[0] - oscillation_pc1[0]) == 3.4642


def test_pca_too_few_samples_raises(tmp_path):
    """Cannot compute 2 PCs from 1 sample."""
    df = pd.DataFrame({"PPI_Ylip_Ctrl_3hr_01": [1, 2, 3]}, index=["a", "b", "c"])
    df.index.name = "feature_id"   # schema requires a named feature index
    path = str(tmp_path / "tiny.csv")
    df.to_csv(path)
    _write_schema(path, str(tmp_path), df, annotation_cols=[])
    with pytest.raises(ValueError, match="Cannot compute"):
        pca_analysis(path, schema_dir=str(tmp_path), n_components=2)


# ── Pathway enrichment ──

def test_enrichment_detects_known_term(synthetic_annotated):
    """First 10 proteins are 'fatty acid biosynthesis' — should rank first."""
    protein_ids = [f"Protein_{i:04d}" for i in range(15)]
    results = pathway_enrichment(protein_ids, synthetic_annotated, "goName")
    top_terms = [r["term"] for r in results[:3]]
    assert "fatty acid biosynthesis" in top_terms


def test_enrichment_pvalue_valid(synthetic_annotated):
    """P-values between 0 and 1."""
    protein_ids = [f"Protein_{i:04d}" for i in range(15)]
    results = pathway_enrichment(protein_ids, synthetic_annotated, "goName")
    for r in results:
        assert 0 <= r["p_value"] <= 1


def test_enrichment_matches_known_fisher_table(tmp_path):
    """Four selected target-bearing features from a ten-feature background
    produce table [[4, 0], [1, 5]], p=0.023810, and two-fold enrichment.
    """
    columns = [
        "PPI_Ylip_Ctrl_24hr_00",
        "PPI_Ylip_Ctrl_24hr_01",
        "PPI_Ylip_Ctrl_24hr_02",
        "PPI_Ylip_Osc_24hr_00",
        "PPI_Ylip_Osc_24hr_01",
        "PPI_Ylip_Osc_24hr_02",
    ]
    frame = pd.DataFrame(
        np.ones((10, len(columns))),
        index=[f"feature_{index}" for index in range(10)],
        columns=columns,
    )
    frame.index.name = "feature_id"
    frame["goName"] = ["target"] * 5 + ["other"] * 5
    frame.loc["feature_0", "goName"] = "target; target"
    path = str(tmp_path / "known_enrichment.csv")
    frame.to_csv(path)
    _write_schema(path, str(tmp_path), frame, annotation_cols=["goName"])

    results = pathway_enrichment(
        [f"feature_{index}" for index in range(4)],
        path,
        "goName",
        schema_dir=str(tmp_path),
    )
    target = next(result for result in results if result["term"] == "target")

    assert target["count_in_hits"] == 4
    assert target["count_in_background"] == 5
    assert target["hit_size"] == 4
    assert target["background_size"] == 10
    assert target["p_value"] == 0.02381
    assert target["fold_enrichment"] == 2.0


def test_enrichment_no_matching_proteins_raises(synthetic_annotated):
    """ValueError when none of the input proteins exist."""
    with pytest.raises(ValueError, match="None of the"):
        pathway_enrichment(["FAKE_001", "FAKE_002"], synthetic_annotated, "goName")


# ── Temporal clustering ──

def test_temporal_clustering_assignments(synthetic_omics, tmp_path):
    """All features assigned, cluster counts sum correctly."""
    result = temporal_clustering(synthetic_omics, "Control", schema_dir=str(tmp_path), n_clusters=2)
    assert result["condition"] == "Control"
    assert result["n_clusters"] == 2
    total = sum(c["n_features"] for c in result["clusters"].values())
    assert total == result["n_features_clustered"]


def test_temporal_clustering_centroids(synthetic_omics, tmp_path):
    """Each cluster centroid has one value per timepoint."""
    result = temporal_clustering(synthetic_omics, "Control", schema_dir=str(tmp_path), n_clusters=2)
    for cluster in result["clusters"].values():
        assert len(cluster["centroid"]) == len(result["timepoints"])


def test_temporal_clustering_recovers_known_opposing_profiles(tmp_path):
    """Two duplicated increasing profiles and two duplicated decreasing
    profiles form two equal clusters with their exact raw centroids.
    """
    columns = [
        "PPI_Ylip_Ctrl_3hr_00",
        "PPI_Ylip_Ctrl_3hr_01",
        "PPI_Ylip_Ctrl_24hr_00",
        "PPI_Ylip_Ctrl_24hr_01",
        "PPI_Ylip_Ctrl_72hr_00",
        "PPI_Ylip_Ctrl_72hr_01",
    ]
    frame = pd.DataFrame(
        [
            [0, 0, 1, 1, 2, 2],
            [0, 0, 1, 1, 2, 2],
            [2, 2, 1, 1, 0, 0],
            [2, 2, 1, 1, 0, 0],
        ],
        index=["up_1", "up_2", "down_1", "down_2"],
        columns=columns,
    )
    frame.index.name = "feature_id"
    path = str(tmp_path / "known_temporal.csv")
    frame.to_csv(path)
    _write_schema(path, str(tmp_path), frame, annotation_cols=[])

    result = temporal_clustering(
        path,
        "Control",
        schema_dir=str(tmp_path),
        n_clusters=2,
    )
    cluster_sizes = sorted(cluster["n_features"] for cluster in result["clusters"].values())
    centroids = sorted(
        tuple(cluster["centroid"][timepoint] for timepoint in result["timepoints"])
        for cluster in result["clusters"].values()
    )

    assert cluster_sizes == [2, 2]
    assert centroids == [(0.0, 1.0, 2.0), (2.0, 1.0, 0.0)]


def test_temporal_clustering_bad_condition_raises(synthetic_omics, tmp_path):
    """Call temporal_clustering with a condition name that does not appear
    in the schema. The resolver must raise before clustering runs, and the
    error message must include the conditions the sheet actually carries.
    """
    with pytest.raises(ValueError, match="Nonexistent") as exc:
        temporal_clustering(synthetic_omics, "Nonexistent", schema_dir=str(tmp_path))
    msg = str(exc.value)
    assert "Control" in msg and "Oscillation" in msg


# ── Cross-omics correlation ──

@pytest.fixture
def synthetic_cross_omics(tmp_path):
    """Two synthetic omics files + a sample-link table that maps them.

    Both files share the same sample IDs (PPI_Ylip_*) — the link table just
    confirms the mapping. Feature 0 in dataset A is constructed to be
    perfectly correlated with feature 0 in dataset B; the rest are noise.
    """
    np.random.seed(0)
    sample_ids = [f"PPI_Ylip_Ctrl_24hr_{i:02d}" for i in range(3)] + \
                 [f"PPI_Ylip_Osc_24hr_{i:02d}" for i in range(3)]

    # Dataset A: 20 features. Feature_0 has a strong signal across samples.
    a = np.random.normal(20, 1, (20, len(sample_ids)))
    a[0, :] = np.linspace(10, 30, len(sample_ids))
    df_a = pd.DataFrame(a, index=[f"FeatA_{i:03d}" for i in range(20)],
                        columns=sample_ids)
    df_a.index.name = "feature_a_id"
    path_a = str(tmp_path / "omics_a.csv")
    df_a.to_csv(path_a)
    _write_schema(path_a, str(tmp_path), df_a, annotation_cols=[])

    # Dataset B: 20 features. Feature_0 mirrors A's feature_0 → correlation = 1.
    b = np.random.normal(50, 2, (20, len(sample_ids)))
    b[0, :] = np.linspace(10, 30, len(sample_ids)) * 2.0  # perfectly correlated
    df_b = pd.DataFrame(b, index=[f"FeatB_{i:03d}" for i in range(20)],
                        columns=sample_ids)
    df_b.index.name = "feature_b_id"
    path_b = str(tmp_path / "omics_b.csv")
    df_b.to_csv(path_b)
    _write_schema(path_b, str(tmp_path), df_b, annotation_cols=[])

    # Link table: matched sample IDs (same names in both files).
    links = pd.DataFrame({"id_a": sample_ids, "id_b": sample_ids})
    links_path = str(tmp_path / "links.csv")
    links.to_csv(links_path, index=False)

    return path_a, path_b, links_path


def test_correlation_finds_strong_pair(synthetic_cross_omics, tmp_path):
    """The constructed strong correlation between FeatA_000 and FeatB_000
    must rank near the top of the result list."""
    path_a, path_b, links_path = synthetic_cross_omics
    results = cross_omics_correlation(
        path_a, path_b, links_path,
        col_a="id_a", col_b="id_b",
        schema_dir=str(tmp_path),
    )
    assert results, "No correlations returned"
    top_pair = (results[0]["feature_a"], results[0]["feature_b"])
    assert top_pair == ("FeatA_000", "FeatB_000"), (
        f"Expected (FeatA_000, FeatB_000) at the top, got {top_pair}"
    )
    assert abs(results[0]["correlation"]) > 0.99, results[0]


def test_correlation_returns_required_fields(synthetic_cross_omics, tmp_path):
    path_a, path_b, links_path = synthetic_cross_omics
    results = cross_omics_correlation(
        path_a, path_b, links_path,
        col_a="id_a", col_b="id_b",
        schema_dir=str(tmp_path),
    )
    for r in results[:5]:
        assert {"feature_a", "feature_b", "correlation", "p_value", "n_samples"} <= r.keys()
        assert -1.0 <= r["correlation"] <= 1.0
        assert 0.0 <= r["p_value"] <= 1.0


def test_correlation_missing_link_column_raises(synthetic_cross_omics, tmp_path):
    """If the link file doesn't have the requested column, fail loudly."""
    path_a, path_b, links_path = synthetic_cross_omics
    with pytest.raises(ValueError, match="not found"):
        cross_omics_correlation(
            path_a, path_b, links_path,
            col_a="bogus_col", col_b="id_b",
            schema_dir=str(tmp_path),
        )


def test_correlation_too_few_matches_raises(tmp_path):
    """Build two synthetic datasets whose sample IDs are disjoint so the
    link table cannot match any pair of samples between them. Call
    cross_omics_correlation and confirm it raises ValueError mentioning
    "matched samples" — there must be no silent degradation to a zero-
    sample correlation.
    """
    # Build minimal A and B with disjoint sample IDs so nothing matches.
    samples_a = [f"PPI_Ylip_Ctrl_24hr_{i:02d}" for i in range(3)]
    samples_b = [f"PPI_Ylip_Osc_24hr_{i:02d}" for i in range(3)]
    df_a = pd.DataFrame(np.random.rand(5, 3), index=[f"X{i}" for i in range(5)], columns=samples_a)
    df_a.index.name = "fid"
    df_b = pd.DataFrame(np.random.rand(5, 3), index=[f"Y{i}" for i in range(5)], columns=samples_b)
    df_b.index.name = "fid"
    path_a = str(tmp_path / "a.csv"); df_a.to_csv(path_a)
    path_b = str(tmp_path / "b.csv"); df_b.to_csv(path_b)
    _write_schema(path_a, str(tmp_path), df_a, annotation_cols=[])
    _write_schema(path_b, str(tmp_path), df_b, annotation_cols=[])

    # Links reference samples that don't appear in both datasets.
    links = pd.DataFrame({"id_a": samples_a, "id_b": samples_a})  # id_b wrong on purpose
    links_path = str(tmp_path / "links.csv")
    links.to_csv(links_path, index=False)

    with pytest.raises(ValueError, match="matched samples"):
        cross_omics_correlation(
            path_a, path_b, links_path,
            col_a="id_a", col_b="id_b",
            schema_dir=str(tmp_path),
        )


# ── Cross-tool contract: differential output must be valid enrichment input ──

def test_differential_output_is_valid_enrichment_input(synthetic_annotated, tmp_path):
    """Run differential_abundance against the annotated fixture, take the
    top-ranked feature IDs, and pass them straight into pathway_enrichment
    for the same file. The test passes when enrichment accepts them and
    returns results — index-handling drift between the two functions (e.g.
    differential returning int-strings while enrichment reads the index
    as floats with NaN) would break this round-trip at gate speed instead
    of surfacing later during a multi-step workflow run.
    """
    results = differential_abundance(
        synthetic_annotated, "Control", "Oscillation",
        schema_dir=str(tmp_path),
    )
    assert results, "Differential produced no results"

    top_ids = [r["feature"] for r in results[:10]]
    # If enrichment can't find ANY of them, the two functions disagree on
    # what the file's feature IDs are. That's the bug we're guarding against.
    enriched = pathway_enrichment(top_ids, synthetic_annotated, "goName")
    assert enriched, (
        f"pathway_enrichment matched zero of differential's top IDs {top_ids[:5]}. "
        f"The two functions are reading the same file with incompatible indices."
    )
